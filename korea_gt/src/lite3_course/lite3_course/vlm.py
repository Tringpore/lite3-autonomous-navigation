"""Client for the course scene-understanding (VLM) server, without ROS, so it can be tested on photos.

Server (Lab 6 handout): http://198.51.100.141:8000 on the lab Wi-Fi, group id `group06`.
  GET  /health  -> {"status": "ok", "openai_configured": true, "model": ...}
  POST <endpoint> with the group id, an image (fits 1024 x 768) and a prompt ->
       {"success": true, "group_id": ..., "request_id": ..., "result": "<text>", "processing_time_s": ...}
       too big -> {"error": {"code": "image_dimensions_exceeded", ...}}
Rules: ONE query at a time per group, 3-8 s each, avoid excessive queries.

Request format checked against the Lab 6 client.py (lab_files.zip, in handouts/lab6_files/, not in
git): POST /analyze, multipart form fields `group_id` + `prompt`, file `image`. When the server
refuses (e.g. busy / rate limit) it may send a Retry-After header: returned as `retry_after` (s).

Uses only the standard library (urllib), so it runs in the robot-pc Humble container without httpx.
"""
import json
import re
import threading
import time
import urllib.error
import urllib.request
import uuid

MAX_W, MAX_H = 1024, 768
DEFAULT_SERVER = 'http://198.51.100.141:8000'
DEFAULT_GROUP = 'group06'
DEFAULT_ENDPOINT = '/analyze'                       # as in the Lab 6 client.py
DEFAULT_FIELDS = {'group': 'group_id', 'prompt': 'prompt', 'image': 'image'}   # as in client.py


def fit_size(w, h, max_w=MAX_W, max_h=MAX_H):
    """(w, h) scaled down (never up) to fit max_w x max_h, keeping the aspect ratio."""
    s = min(1.0, max_w / w, max_h / h)
    return max(1, int(w * s)), max(1, int(h * s))


def to_jpeg(img, quality=85):
    """BGR numpy image -> JPEG bytes that fit 1024 x 768."""
    import cv2
    h, w = img.shape[:2]
    nw, nh = fit_size(w, h)
    if (nw, nh) != (w, h):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError('JPEG encoding failed')
    return buf.tobytes()


def parse_result(text):
    """The model's answer -> dict. It is asked for JSON, but may wrap it in ```json fences or add
    words around it. Returns None if no JSON object can be found."""
    if isinstance(text, dict):
        return text
    if not isinstance(text, str):
        return None
    t = re.sub(r'```(?:json)?', '', text).strip()
    try:
        v = json.loads(t)
        return v if isinstance(v, dict) else None
    except ValueError:
        pass
    a, b = t.find('{'), t.rfind('}')
    if a < 0 or b <= a:
        return None
    try:
        v = json.loads(t[a:b + 1])
        return v if isinstance(v, dict) else None
    except ValueError:
        return None


def multipart(fields, files):
    """(body bytes, content type) for a multipart/form-data POST. files: {name: (filename, bytes, type)}."""
    boundary = uuid.uuid4().hex
    out = []
    for k, v in fields.items():
        out += [f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n'.encode(),
                str(v).encode(), b'\r\n']
    for k, (fname, data, ctype) in files.items():
        out += [f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"; filename="{fname}"\r\n'
                f'Content-Type: {ctype}\r\n\r\n'.encode(), data, b'\r\n']
    out.append(f'--{boundary}--\r\n'.encode())
    return b''.join(out), f'multipart/form-data; boundary={boundary}'


class Busy(Exception):
    """A query is already in flight (the server allows one per group)."""


class VLMClient:
    """ask() is safe to call from several threads: a second call while one is running raises Busy
    instead of sending a second query."""

    def __init__(self, server=DEFAULT_SERVER, group=DEFAULT_GROUP, endpoint=DEFAULT_ENDPOINT,
                 timeout=12.0, fields=None):
        self.server = server.rstrip('/')
        self.group, self.endpoint, self.timeout = group, endpoint, timeout
        self.fields = dict(DEFAULT_FIELDS, **(fields or {}))
        self._lock = threading.Lock()
        self.last_s = None                  # client-side seconds of the last answered query

    def health(self, timeout=3.0):
        """The /health JSON, or {'error': ...}."""
        try:
            with urllib.request.urlopen(self.server + '/health', timeout=timeout) as r:
                return json.loads(r.read().decode())
        except (urllib.error.URLError, OSError, ValueError) as e:
            return {'error': str(e)}

    @property
    def busy(self):
        return self._lock.locked()

    def ask(self, jpeg, prompt):
        """Send one image + prompt. Returns a dict:
          ok      True if the server answered success
          result  the model's text;  data  the parsed JSON object (or None)
          error   why not, if not ok;  seconds  client-side time
          http, retry_after   the HTTP status / Retry-After seconds when the server refused
        Raises Busy if another query is running."""
        if not self._lock.acquire(blocking=False):
            raise Busy('a VLM query is already running')
        t0 = time.monotonic()
        try:
            f = self.fields
            body, ctype = multipart({f['group']: self.group, f['prompt']: prompt},
                                    {f['image']: ('frame.jpg', jpeg, 'image/jpeg')})
            req = urllib.request.Request(self.server + self.endpoint, data=body, method='POST',
                                         headers={'Content-Type': ctype})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    reply = json.loads(r.read().decode())
            except urllib.error.HTTPError as e:
                try:
                    reply = json.loads(e.read().decode())
                except ValueError:
                    reply = {}
                err = reply.get('error') or reply.get('detail') or f'HTTP {e.code}'
                out = {'ok': False, 'error': json.dumps(err) if not isinstance(err, str) else err,
                       'seconds': time.monotonic() - t0, 'http': e.code}
                try:
                    out['retry_after'] = float(e.headers.get('Retry-After'))
                except (TypeError, ValueError):
                    pass
                return out
            except (urllib.error.URLError, OSError, ValueError) as e:   # timeout, refused, bad JSON
                return {'ok': False, 'error': str(e), 'seconds': time.monotonic() - t0}
            dt = time.monotonic() - t0
            self.last_s = dt
            if not reply.get('success'):
                return {'ok': False, 'error': json.dumps(reply.get('error', reply)), 'seconds': dt}
            text = reply.get('result')
            return {'ok': True, 'result': text, 'data': parse_result(text), 'seconds': dt,
                    'request_id': reply.get('request_id')}
        finally:
            self._lock.release()
