"""The vision launch (scene_node + cv_findings + task_reporter) when things go wrong: a pretend VLM
server that misbehaves on purpose, a scoring server that is down for a while, a burst of triggers and a
camera that stops. ROS_DOMAIN_ID 96, localhost only; never the real servers or the robot.

  source ROS + the workspace's install/setup.bash, then python3 vision_faults_check.py

Checks: the three nodes stay up throughout; garbage or prose answers make no finding; a model error
(success: false) for 1.5 s loses no photo; an image refused with HTTP 413 is dropped and said so on
/scene/result; a 429 with Retry-After is waited out and the photo answered; a burst of 8 triggers is
answered once each, never two queries at once; a camera that stops gives 'no_image', not a stale photo;
the server down (500s): the node pauses 30 s, keeps the photos, answers them after; the scoring server
down: the report is retried and arrives once it is back, exactly once; no tracebacks in the logs.
Takes about 2 minutes.
"""
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ['ROS_DOMAIN_ID'] = '96'

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from lite3_interfaces.msg import Finding  # noqa: E402
from rclpy.node import Node  # noqa: E402
from sensor_msgs.msg import CompressedImage  # noqa: E402
from std_msgs.msg import String  # noqa: E402

GOOD = {'room_type': 'kitchen', 'room_evidence': ['stove', 'sink'], 'confidence': 0.9, 'hazard': None,
        'survivors': [{'x_frac': 0.5, 'description': 'man', 'confidence': 0.9}], 'objects': []}


class VLM(BaseHTTPRequestHandler):
    mode = 'good'            # good | garbage | prose | fail | 500 | 413 | 429 | slow
    inflight = max_inflight = 0
    lock = threading.Lock()
    hits_429 = 0

    def log_message(self, *a):
        pass

    def _send(self, code, d, headers=()):
        b = json.dumps(d).encode()
        self.send_response(code)
        for k, v in headers:
            self.send_header(k, v)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send(200, {'status': 'ok'})

    def do_POST(self):
        self.rfile.read(int(self.headers.get('Content-Length', 0)))
        with VLM.lock:
            VLM.inflight += 1
            VLM.max_inflight = max(VLM.max_inflight, VLM.inflight)
        try:
            time.sleep(0.4)
            m = VLM.mode
            if m == 'garbage':
                self._send(200, {'success': True, 'result': '{"room_type": "kitchen",, ]'})
            elif m == 'prose':
                self._send(200, {'success': True, 'result': 'I see a room with some furniture.'})
            elif m == 'fail':
                self._send(200, {'success': False, 'error': {'code': 'model_error'}})
            elif m == '500':
                self._send(500, {'detail': 'internal'})
            elif m == '413':
                self._send(413, {'error': {'code': 'image_dimensions_exceeded'}})
            elif m == '429':
                VLM.hits_429 += 1
                if VLM.hits_429 <= 2:
                    self._send(429, {'detail': 'one at a time'}, [('Retry-After', '1')])
                else:
                    self._send(200, {'success': True, 'result': json.dumps(GOOD)})
            else:
                self._send(200, {'success': True, 'result': json.dumps(GOOD)})
        finally:
            with VLM.lock:
                VLM.inflight -= 1


class Score(VLM):
    up = False
    posts = []
    tries = 0

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
        Score.tries += 1
        if not Score.up:
            self._send(503, {'detail': 'down'})
            return
        Score.posts.append(body)
        self._send(200, {'status': 'accepted', 'group_id': body['group_id'].split('_')[0],
                         'task_id': body['task_id'], 'message': 'Submission recorded'})


failures = []


def expect(name, ok, detail=''):
    print(f'{"ok  " if ok else "FAIL"} {name}' + (f'   ({detail})' if detail else ''))
    if not ok:
        failures.append(name)


class Probe(Node):
    def __init__(self):
        super().__init__('faults_probe')
        self.results, self.finds = [], []
        self.cam = self.create_publisher(CompressedImage, '/camera/color/image_raw/compressed', 10)
        self.trig = self.create_publisher(String, '/scene/trigger', 10)
        self.create_subscription(String, '/scene/result', lambda m: self.results.append(json.loads(m.data)), 10)
        self.create_subscription(Finding, '/findings', self.finds.append, 50)
        self.jpeg = cv2.imencode('.jpg', np.full((480, 640, 3), 128, np.uint8))[1].tobytes()
        self.camera_on = True
        self.create_timer(1 / 15, lambda: self.camera_on and self.cam.publish(
            CompressedImage(format='jpeg', data=self.jpeg)))

    def room(self, k, view='centre'):
        self.trig.publish(String(data=json.dumps({'reason': 'room_entered', 'view': view, 'room': [k, 1],
                                                  'room_xy': [float(k), 1.0], 'pose': [k, 0.0, 1.57]})))


def spin(n, secs, cond=lambda: False):
    end = time.monotonic() + secs
    while time.monotonic() < end and not cond():
        rclpy.spin_once(n, timeout_sec=0.05)
    return cond()


def main():
    vlm = ThreadingHTTPServer(('127.0.0.1', 0), VLM)
    score = ThreadingHTTPServer(('127.0.0.1', 0), Score)
    for s in (vlm, score):
        threading.Thread(target=s.serve_forever, daemon=True).start()
    tmp = tempfile.mkdtemp(prefix='vision_faults_')
    tasks = os.path.join(tmp, 'tasks.json')
    with open(tasks, 'w') as f:
        json.dump({'M01': {'task_type': 'survivor', 'scene_type': 'kitchen'}}, f)
    log = os.path.join(tmp, 'launch.log')
    launch = subprocess.Popen(
        ['ros2', 'launch', 'lite3_course', 'vision.launch.py', f'server:=http://127.0.0.1:{vlm.server_port}',
         'body_camera_url:=none', f'save_dir:={tmp}/scene_log', 'group_id:=group99_TEST', f'tasks_file:={tasks}', 'post:=true', 'guess:=false',
         f'score_url:=http://127.0.0.1:{score.server_port}/task_report'],
        stdout=open(log, 'w'), stderr=subprocess.STDOUT, env=dict(os.environ, HOME=tmp), start_new_session=True)
    rclpy.init()
    n = Probe()
    answered = lambda: [r for r in n.results if r.get('ok')]
    try:
        expect('nodes up', spin(n, 20.0, lambda: n.count_subscribers('/scene/trigger') > 0
                                 and n.count_publishers('/findings') > 0))
        spin(n, 1.0)
        # 200 + success but unusable (garbage JSON, prose): since 22 Nov (scene_queue.usable, audit 4) not
        # an answer: the photo is retried (backing off 2, 4, 8 s) and answered once the VLM gives a scene.
        # (Before: counted as answered with an empty scene, and the photo was lost.)
        n.results.clear()
        for k, mode in enumerate(('garbage', 'prose')):
            VLM.mode = mode
            n.room(k)
            spin(n, 3.0)
        expect('garbage and prose answers: no finding, not counted as answered (retried)',
               not n.finds and not answered(), [(f.id, f.evidence[:30]) for f in n.finds])
        VLM.mode = 'good'
        spin(n, 30.0, lambda: len(answered()) >= 2)
        expect('... and both answered once the VLM gives a scene', len(answered()) == 2,
               [r.get('status') for r in n.results])
        spin(n, 1.0)

        VLM.mode = 'fail'                     # a model error for ~1.5 s, then fine: kept and answered
        n.results.clear()
        n.room(3)
        spin(n, 1.5)
        VLM.mode = 'good'
        spin(n, 8.0, lambda: answered() and any(f.id == 'survivor_cell3_1' for f in n.finds))
        expect('a model error for 1.5 s: the photo is kept and answered',
               len(answered()) == 1 and not any(r.get('status') == 'dropped' for r in n.results)
               and any(f.id == 'survivor_cell3_1' for f in n.finds), n.results)

        VLM.mode = '413'
        n.results.clear()
        n.room(5)
        spin(n, 5.0, lambda: any(r.get('status') == 'dropped' for r in n.results))
        dropped = [r for r in n.results if r.get('status') == 'dropped']
        expect('an image refused (413): dropped at once, said so', len(dropped) == 1
               and dropped[0]['trigger'].get('room') == [5, 1], n.results)

        VLM.mode = '429'
        n.results.clear()
        n.room(6)
        spin(n, 10.0, answered)
        expect('429 + Retry-After: waited out, then answered', len(answered()) == 1 and VLM.hits_429 >= 3,
               (VLM.hits_429, n.results))

        VLM.mode, VLM.max_inflight = 'good', 0
        n.results.clear()
        for k in range(8):
            n.room(10 + k, view=f'v{k}')
            spin(n, 0.35)
        spin(n, 20.0, lambda: len(answered()) >= 8)
        views = sorted(r['trigger']['view'] for r in answered())
        expect('a burst of 8: each answered once, one query at a time',
               views == [f'v{k}' for k in range(8)] and VLM.max_inflight == 1, (views, VLM.max_inflight))

        n.camera_on = False
        n.results.clear()
        spin(n, 1.5)
        n.room(30)
        spin(n, 3.0, lambda: n.results)
        expect("camera stopped: 'no_image', no stale photo",
               [r.get('status') for r in n.results] == ['no_image'], n.results)
        n.camera_on = True
        spin(n, 1.0)

        VLM.mode = '500'                      # down: the node stops asking for 30 s, keeps the photos
        n.results.clear()
        n.room(40, view='during')
        spin(n, 12.0)
        n.room(41, view='during2')
        spin(n, 2.0)
        VLM.mode = 'good'
        spin(n, 45.0, lambda: len(answered()) >= 2)
        expect('server down (500s): photos kept through the pause, answered after it',
               sorted(r['trigger']['view'] for r in answered()) == ['during', 'during2']
               and not any(r.get('status') == 'dropped' for r in n.results), n.results)
        breaker = 'no queries for 30 s' in open(log).read()
        expect('... and it did pause (circuit breaker)', breaker)

        spin(n, 8.0)                          # the reporter keeps trying the down scoring server
        tries_down = Score.tries
        Score.up = True
        spin(n, 8.0, lambda: Score.posts)
        spin(n, 7.0)                          # two more ticks: no repeat
        expect('scoring server down: retried, sent once it is back, once', tries_down >= 2
               and len(Score.posts) == 1 and Score.posts[0]['task_id'] == 'M01', (tries_down, Score.posts))
        alive = launch.poll() is None and all(f'[{p}-' in open(log).read() for p in
                                              ('scene_node', 'cv_findings', 'task_reporter'))
        died = open(log).read().count('process has died')
        expect('the three nodes stayed up', alive and died == 0, died)
    finally:
        if launch.poll() is None:
            os.killpg(launch.pid, signal.SIGINT)
            try:
                launch.wait(10)
            except subprocess.TimeoutExpired:
                os.killpg(launch.pid, signal.SIGKILL)
        n.destroy_node()
        rclpy.try_shutdown()
    expect('no tracebacks', 'Traceback' not in open(log).read())
    print(f'\nlogs: {tmp}')
    print('ALL PASSED' if not failures else f'FAILED: {", ".join(failures)}')
    return 0 if not failures else 1


if __name__ == '__main__':
    sys.exit(main())
