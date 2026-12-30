"""Checks for the VLM client, prompts and QR reader against a pretend server on localhost (no ROS,
no network, never the real server).

Usage: python3 vlm_check.py

The pretend server behaves like the Lab 6 handout's: /health, one POST endpoint taking group id +
prompt + image, rejecting images over 1024 x 768, answering after a delay, and counting how many
queries it ever had at the same time (must stay 1).
"""
import email.parser
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lite3_course import prompts  # noqa: E402
from lite3_course.qr import QRReader  # noqa: E402
from lite3_course.vlm import Busy, VLMClient, fit_size, parse_result, to_jpeg  # noqa: E402

failures = []


def expect(name, ok, detail=''):
    print(f'{"ok  " if ok else "FAIL"} {name}' + (f'   ({detail})' if detail else ''))
    if not ok:
        failures.append(name)


ANSWER = ('```json\n{"room_type": "kitchen", "room_evidence": ["stove", "sink"], '
          '"survivors": [{"x_frac": 0.8, "description": "photo of a man"}], "hazard": null, '
          '"qr_code_visible": false, "curtain": null, "confidence": 0.9}\n```')


class Fake:
    delay = 0.2
    down = False                       # True: answer 500 like a server whose AI backend is down
    inflight = 0
    max_inflight = 0
    requests = []
    lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, code, d):
        b = json.dumps(d).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        try:
            self.wfile.write(b)
        except BrokenPipeError:                 # the client timed out and hung up: expected
            pass

    def do_GET(self):
        if self.path == '/health':
            self.reply(200, {'status': 'ok', 'openai_configured': True, 'model': 'fake'})
        else:
            self.reply(404, {'detail': 'Not Found'})

    def do_POST(self):
        with Fake.lock:
            Fake.inflight += 1
            Fake.max_inflight = max(Fake.max_inflight, Fake.inflight)
        try:
            body = self.rfile.read(int(self.headers['Content-Length']))
            msg = email.parser.BytesParser().parsebytes(
                b'Content-Type: ' + self.headers['Content-Type'].encode() + b'\r\n\r\n' + body)
            parts = {p.get_param('name', header='content-disposition'): p.get_payload(decode=True)
                     for p in msg.get_payload()}
            Fake.requests.append(sorted(parts))
            if parts.get('prompt') == b'rate':
                self.send_response(429)
                self.send_header('Retry-After', '7')
                self.send_header('Content-Length', '2')
                self.end_headers()
                self.wfile.write(b'{}')
                return
            if Fake.down:
                return self.reply(500, {'detail': 'upstream error'})
            if self.path != '/analyze':
                return self.reply(404, {'detail': 'Not Found'})
            img = cv2.imdecode(np.frombuffer(parts.get('image', b''), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                return self.reply(400, {'success': False, 'error': {'code': 'bad_image'}})
            if img.shape[1] > 1024 or img.shape[0] > 768:
                return self.reply(400, {'success': False, 'group_id': parts['group_id'].decode(),
                                        'error': {'code': 'image_dimensions_exceeded',
                                                  'message': 'Image must fit within 1024x768; resize before uploading.'}})
            time.sleep(Fake.delay)
            self.reply(200, {'success': True, 'group_id': parts['group_id'].decode(), 'request_id': 'x',
                             'result': ANSWER, 'processing_time_s': Fake.delay})
        finally:
            with Fake.lock:
                Fake.inflight -= 1


def main():
    srv = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{srv.server_port}'
    c = VLMClient(url, 'group06', timeout=5.0)

    h = c.health()
    expect('health', h.get('status') == 'ok', h)
    expect('health of a dead server is an error, not a crash',
           'error' in VLMClient('http://127.0.0.1:9').health(timeout=0.5))

    expect('fit 1920x1080 -> 1024x576', fit_size(1920, 1080) == (1024, 576), fit_size(1920, 1080))
    expect('fit 640x480 unchanged', fit_size(640, 480) == (640, 480))
    expect('fit 800x1200 (portrait) -> 512x768', fit_size(800, 1200) == (512, 768), fit_size(800, 1200))
    big = np.full((1080, 1920, 3), 128, np.uint8)
    jpeg = to_jpeg(big)
    expect('to_jpeg shrinks to fit', cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1).shape[:2] == (576, 1024))

    r = c.ask(jpeg, prompts.scene_prompt())
    clean = prompts.check(r.get('data'))
    expect('query answered and parsed', r['ok'] and clean['room_type'] == 'kitchen'
           and clean['survivors'][0]['x_frac'] == 0.8, r)
    expect('sent group id, prompt and image', Fake.requests[-1] == ['group_id', 'image', 'prompt'], Fake.requests[-1])
    expect('kitchen reportable', prompts.reportable_room(clean))

    _, raw = cv2.imencode('.jpg', big)
    r = c.ask(raw.tobytes(), 'x')
    expect('oversize image refused with the server reason', not r['ok'] and 'image_dimensions_exceeded' in r['error'], r)

    r = c.ask(jpeg, 'rate')
    expect('refused with Retry-After -> retry_after', not r['ok'] and r.get('http') == 429
           and r.get('retry_after') == 7.0, r)

    Fake.delay, Fake.max_inflight = 0.8, 0
    got = []

    def go():
        try:
            got.append(c.ask(jpeg, 'x')['ok'])
        except Busy:
            got.append('busy')
    ts = [threading.Thread(target=go) for _ in range(3)]
    for t in ts:
        t.start()
        time.sleep(0.05)
    for t in ts:
        t.join()
    expect('one query at a time: the others get Busy', sorted(map(str, got)) == ['True', 'busy', 'busy']
           and Fake.max_inflight == 1, f'{got}, server saw {Fake.max_inflight} at once')

    Fake.delay = 2.0
    slow = VLMClient(url, 'group06', timeout=0.5)
    t0 = time.monotonic()
    r = slow.ask(jpeg, 'x')
    expect('timeout returns an error in time', not r['ok'] and time.monotonic() - t0 < 1.5, r)
    expect('not busy after a timeout', not slow.busy)
    time.sleep(1.6)                             # let the slow request finish on the server

    r = VLMClient(url, 'group06', endpoint='/wrong', timeout=2.0).ask(jpeg, 'x')
    expect('wrong endpoint gives a clear error', not r['ok'] and 'Not Found' in r['error'], r)

    expect('parse plain JSON', parse_result('{"a": 1}') == {'a': 1})
    expect('parse JSON with words around it', parse_result('Sure! {"a": 1} hope it helps') == {'a': 1})
    expect('parse garbage -> None', parse_result('no idea') is None and parse_result(None) is None)

    c2 = prompts.check({'room_type': 'Spaceship', 'survivors': [{'x_frac': 1.7}, {'x_frac': 0.2}, 'man'],
                        'hazard': {'type': 'unicorn', 'x_frac': 0.5}, 'confidence': '0.95', 'qr_code_visible': 'yes'})
    expect('check drops bad fields', c2['room_type'] is None and len(c2['survivors']) == 1 and c2['hazard'] is None
           and c2['confidence'] == 0.95 and c2['qr_code_visible'] is False and len(c2['problems']) == 4, c2)
    expect('check of None is empty', prompts.check(None)['survivors'] == [])
    expect('no evidence -> not reportable', not prompts.reportable_room(
        prompts.check({'room_type': 'medical', 'confidence': 0.9})))
    expect('low confidence -> not reportable', not prompts.reportable_room(
        prompts.check({'room_type': 'medical', 'room_evidence': ['cross'], 'confidence': 0.4})))
    expect('corridor never reportable', not prompts.reportable_room(
        prompts.check({'room_type': 'corridor', 'room_evidence': ['long'], 'confidence': 0.9})))
    expect('mission text goes into the prompt', 'first-aid' in prompts.scene_prompt('find the first-aid room'))

    qr = cv2.QRCodeEncoder.create().encode('survivor 2: kitchen')
    qr = cv2.resize(qr, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
    frame = np.full((480, 640), 255, np.uint8)
    h, w = qr.shape
    frame[100:100 + h, 400:400 + w] = qr
    found = QRReader().read(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    expect('QR decoded with its position', len(found) == 1 and found[0][0] == 'survivor 2: kitchen'
           and abs(found[0][1] - (400 + w / 2) / 640) < 0.03, found)
    expect('no QR -> nothing', QRReader().read(np.full((480, 640, 3), 255, np.uint8)) == [])

    srv.shutdown()
    print('\nALL PASSED' if not failures else '\nFAILED: ' + ', '.join(failures))
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
