"""A pretend scoring server for laptop rehearsals: POST /task_report, replies as the booklet v5 says.

  python3 test/fake_score_server.py [--port 8001] [--reject-all] [--http-reject]

Valid payload (report.validate: fixed vocabulary, fields per task_type, group##_XXXX) ->
  {"status": "accepted", "group_id": "group06", "task_id": "M01", "message": "Submission recorded"}
otherwise ->
  {"status": "rejected", "group_id": "group06", "task_id": "M01", "reason": "Invalid scene_type"}
with HTTP 200 (--http-reject: HTTP 400). Keeps the latest accepted payload per task, as the real
scoring does, and prints a table of them on every request. The group ID's pin is never printed.
Point the reporter at it: score_url:=http://127.0.0.1:8001/task_report (vision.launch.py) or
send_report --url http://127.0.0.1:8001/task_report.
"""
import argparse
import functools
import json
import os
import sys
print = functools.partial(print, flush=True)  # noqa: A001 (live output in a terminal or a log)
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lite3_course import report  # noqa: E402

KEYS = ('group_id', 'task_id', 'task_type', 'scene_type', 'label', 'pos', 'message')
latest = {}


def reason_for(p):
    if not isinstance(p, dict):
        return 'Body is not a JSON object'
    missing = [k for k in KEYS if k not in p]
    if missing:
        return f'Missing field(s): {", ".join(missing)}'
    if p['task_id'] not in ('M01', 'M02', 'M03', 'M04', 'M05'):
        return 'Invalid task_id'
    problems = report.validate(p)
    if problems:
        return 'Invalid ' + problems[0].split(' ')[0]      # e.g. "Invalid scene_type"
    return None


class Handler(BaseHTTPRequestHandler):
    reject_all = False
    http_reject = False

    def do_POST(self):
        if self.path.rstrip('/') != '/task_report':
            return self._send(404, {'detail': 'Not Found'})
        try:
            p = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
        except ValueError:
            p = None
        gid = str(p.get('group_id', '')).split('_')[0] if isinstance(p, dict) else ''
        tid = p.get('task_id', '') if isinstance(p, dict) else ''
        why = 'Rejected by --reject-all' if Handler.reject_all else reason_for(p)
        if why:
            print(f'REJECTED {tid}: {why}')
            return self._send(400 if Handler.http_reject else 200,
                              {'status': 'rejected', 'group_id': gid, 'task_id': tid, 'reason': why})
        latest[tid] = {k: p[k] for k in KEYS if k != 'group_id'}
        print(f'ACCEPTED {tid}')
        for t in sorted(latest):
            print(f'   {t}: {json.dumps(latest[t])}')
        return self._send(200, {'status': 'accepted', 'group_id': gid, 'task_id': tid,
                                'message': 'Submission recorded'})

    def _send(self, code, d):
        body = json.dumps(d).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8001)
    ap.add_argument('--reject-all', action='store_true')
    ap.add_argument('--http-reject', action='store_true', help='reject with HTTP 400 (default 200)')
    a = ap.parse_args()
    Handler.reject_all, Handler.http_reject = a.reject_all, a.http_reject
    srv = ThreadingHTTPServer(('127.0.0.1', a.port), Handler)
    print(f'pretend scoring server on http://127.0.0.1:{a.port}/task_report')
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
