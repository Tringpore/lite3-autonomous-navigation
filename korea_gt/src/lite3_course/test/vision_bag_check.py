"""The vision launch end to end on a recorded run: real camera, depth and TF from a bag, the real
scene_node + cv_findings + task_reporter (vision.launch.py), a pretend VLM server and a pretend scoring
server on localhost. ROS_DOMAIN_ID 98; never the real servers or the robot.

  source ROS + the workspace's install/setup.bash, then
  python3 vision_bag_check.py [--bag ~/bags/tiles_F3]

tiles_F3 (17 Nov): the robot looks into room (0, 1) from (1, 1), three photos (centre, left, right) at
60.6, 67.6 and 78.1 s. The bag is played from 55 s without its /scene/trigger; this script sends the
three room triggers as tile_executor does now (room, room_xy, view...), then one without a room
('manual', placed with depth + TF). Pretend answers: centre = clinic (2 objects) + a medical kit, left =
a survivor (one object: no scene of its own), right = a flammable sign; manual = a survivor. Each room
item's x_frac puts it on a ray through the room's cell (19 Nov: else it is not filed in the room).

Checks: each trigger answered once, with its room echoed; every room finding at the room tile's centre
with cell (0, 1); the manual one placed with depth + TF, position_known; the bag's two QR codes ('I'
before the look, 'J' during it, in the room); the task reports POSTed for the survivor (scene clinic
from the centre view, pos [0.0, 1.02]), the medical kit, the hazard and the QR near the survivor ('J'),
all valid, sent again only when the answer changed (M00 may go out first as 'I', before the survivor
is found); nothing on /cmd_vel or /simple_cmd.
"""
import argparse
import json
import os
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ['ROS_DOMAIN_ID'] = '98'

import rclpy  # noqa: E402
from geometry_msgs.msg import Twist  # noqa: E402
from lite3_interfaces.msg import Finding  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.serialization import deserialize_message  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402
from tf2_ros import StaticTransformBroadcaster  # noqa: E402
from visualization_msgs.msg import MarkerArray  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lite3_course import findings as F, report as R  # noqa: E402

ROOM = {'room': [0, 1], 'tile': [1, 1], 'frame': 'odom', 'room_pos': [0.0, 1.02],
        'room_xy': [0.0, 1.0]}
TRIGGERS = [(5.6, dict(ROOM, reason='room_entered', view='centre', pose=[0.954, 0.926, -3.11])),
            (12.6, dict(ROOM, reason='room_entered', view='left', pose=[0.93, 0.967, -2.384])),
            (23.1, dict(ROOM, reason='room_entered', view='right', pose=[0.874, 0.713, 2.349])),
            (27.0, {'reason': 'manual', 'pose': [0.874, 0.713, 2.349], 'frame': 'odom'})]
ANSWERS = [
    {'room_type': 'clinic', 'room_evidence': ['hospital bed', 'drip stand'], 'confidence': 0.9,
     'survivors': [], 'hazard': None, 'objects': [{'label': 'medical kit', 'x_frac': 0.4, 'confidence': 0.85}],
     'qr_code_visible': False, 'curtain': None},
    {'room_type': 'clinic', 'room_evidence': ['hospital bed'], 'confidence': 0.5,
     # (19 Nov V2: a room photo's item is in the room only if its ray passes through the room's cell. The
     # left view (yaw -2.384 from (0.93, 0.967)) has the room on the right of the image: x_frac 0.8 is
     # -159 deg, through the room; the 0.3 used before was -121 deg, past it towards (0, 0))
     'survivors': [{'x_frac': 0.8, 'description': 'printed photo of a man', 'confidence': 0.9}],
     'hazard': None, 'objects': [], 'qr_code_visible': False, 'curtain': None},
    {'room_type': 'clinic', 'room_evidence': ['cabinet'], 'confidence': 0.6, 'survivors': [],
     'hazard': {'type': 'flammable', 'x_frac': 0.6, 'description': 'red diamond', 'confidence': 0.8},
     'objects': [], 'qr_code_visible': False, 'curtain': None},
    {'room_type': 'corridor', 'room_evidence': [], 'confidence': 0.7,
     'survivors': [{'x_frac': 0.5, 'description': 'person', 'confidence': 0.9}], 'hazard': None,
     'objects': [], 'qr_code_visible': False, 'curtain': None}]
TASKS = {'M01': {'task_type': 'object', 'label': 'medical_kit', 'scene_type': 'clinic'},
         'M02': {'task_type': 'hazard', 'label': 'flammable'},
         'M03': {'task_type': 'survivor', 'scene_type': 'clinic'},
         'M00': {'task_type': 'qr', 'near': 'M03'}}       # sorts before the task it names
GROUP = 'group99_TEST'


class VLM(BaseHTTPRequestHandler):
    n = 0
    lock = threading.Lock()

    def log_message(self, *a):
        pass

    def do_GET(self):
        self._send({'status': 'ok', 'openai_configured': True, 'model': 'pretend'})

    def do_POST(self):
        self.rfile.read(int(self.headers.get('Content-Length', 0)))
        with VLM.lock:
            k, VLM.n = VLM.n, VLM.n + 1
        time.sleep(1.0)
        ans = ANSWERS[min(k, len(ANSWERS) - 1)]
        self._send({'success': True, 'group_id': 'group06', 'request_id': str(k),
                    'result': '```json\n' + json.dumps(ans) + '\n```', 'processing_time_s': 1.0})

    def _send(self, d):
        b = json.dumps(d).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)


class Score(VLM):
    posts = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
        Score.posts.append(body)
        self._send({'status': 'accepted', 'group_id': body['group_id'].split('_')[0],
                    'task_id': body['task_id'], 'message': 'Submission recorded'})


class Probe(Node):
    def __init__(self):
        super().__init__('vision_probe')
        self.results, self.finds, self.moves = [], [], []
        self.trig = self.create_publisher(String, '/scene/trigger', 10)
        self.create_subscription(String, '/scene/result', lambda m: self.results.append(json.loads(m.data)), 10)
        self.create_subscription(Finding, '/findings', self.finds.append, 50)
        self.markers = None
        self.create_subscription(MarkerArray, '/findings/markers', lambda m: setattr(self, 'markers', m), 10)
        self.create_subscription(Twist, '/cmd_vel', self.moves.append, 10)
        self.create_subscription(String, '/simple_cmd', self.moves.append, 10)
        self.static = StaticTransformBroadcaster(self)


failures = []


def expect(name, ok, detail=''):
    print(f'{"ok  " if ok else "FAIL"} {name}' + (f'   ({detail})' if detail else ''))
    if not ok:
        failures.append(name)


def spin_for(node, secs, cond=lambda: False):
    end = time.monotonic() + secs
    while time.monotonic() < end and not cond():
        rclpy.spin_once(node, timeout_sec=0.05)
    return cond()


def bag_statics(bag):
    db = [f for f in os.listdir(bag) if f.endswith('.db3')][0]
    c = sqlite3.connect(os.path.join(bag, db))
    tid = dict(c.execute('select name, id from topics'))
    out = []
    for (d,) in c.execute('select data from messages where topic_id=?', (tid['/tf_static'],)):
        out += deserialize_message(d, TFMessage).transforms
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bag', default=os.path.expanduser('~/bags/tiles_F3'))
    a = ap.parse_args()
    db = [f for f in os.listdir(a.bag) if f.endswith('.db3')][0]
    names = {r[0] for r in sqlite3.connect(os.path.join(a.bag, db)).execute('select name from topics')}
    if '/camera/color/image_raw/compressed' not in names:
        # 20 Nov: run bags are light (no colour camera; start_run.sh --full-bag records it)
        print(f'{a.bag}: no colour camera in this bag (a light run bag): nothing to check here; '
              'record with start_run.sh --full-bag')
        return 2
    vlm = ThreadingHTTPServer(('127.0.0.1', 0), VLM)
    score = ThreadingHTTPServer(('127.0.0.1', 0), Score)
    for s in (vlm, score):
        threading.Thread(target=s.serve_forever, daemon=True).start()
    tmp = tempfile.mkdtemp(prefix='vision_bag_')
    tasks = os.path.join(tmp, 'tasks.json')
    with open(tasks, 'w') as f:
        json.dump(TASKS, f)
    env = dict(os.environ, HOME=tmp)                       # ~/task_reports.jsonl, ~/scene_log here
    launch = subprocess.Popen(
        ['ros2', 'launch', 'lite3_course', 'vision.launch.py', 'mission:=find the medical kit',
         f'server:=http://127.0.0.1:{vlm.server_port}', 'body_camera_url:=none', f'save_dir:={tmp}/scene_log',
         f'group_id:={GROUP}', f'tasks_file:={tasks}', 'post:=true', 'guess:=false',  # real findings only
         f'score_url:=http://127.0.0.1:{score.server_port}/task_report'],
        stdout=open(os.path.join(tmp, 'launch.log'), 'w'), stderr=subprocess.STDOUT, env=env,
        start_new_session=True)
    rclpy.init()
    n = Probe()
    play = None
    try:
        n.static.sendTransform(bag_statics(a.bag))
        up = spin_for(n, 20.0, lambda: n.count_subscribers('/scene/trigger') > 0
                      and n.count_publishers('/findings') > 0)
        expect('scene_node and cv_findings up', up)
        topics = ['/camera/color/image_raw/compressed', '/camera/color/camera_info',
                  '/camera/depth_relay/image_raw', '/camera/depth_relay/camera_info', '/tf', '/odom']
        play = subprocess.Popen(['ros2', 'bag', 'play', a.bag, '--start-offset', '55',
                                 '--playback-duration', '30', '--topics'] + topics,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        t0 = time.monotonic()
        for at, tr in TRIGGERS:
            spin_for(n, max(0.0, at - (time.monotonic() - t0)))
            n.trig.publish(String(data=json.dumps(tr)))
        answered = lambda: [r for r in n.results if r.get('ok')]
        spin_for(n, 15.0, lambda: len(answered()) >= 4 and len(Score.posts) >= 4)
        spin_for(n, 4.0)                                    # a reporter tick more: no repeats
        ok = answered()
        views = sorted((r['trigger'] or {}).get('view', r['reason']) for r in ok)
        expect('each trigger answered once, room echoed', views == ['centre', 'left', 'manual', 'right']
               and all(r['trigger'].get('room') == [0, 1] for r in ok if r['reason'] == 'room_entered'),
               views)
        expect('no photo without an image', not any(r.get('status') == 'no_image' for r in n.results),
               [r for r in n.results if r.get('status') == 'no_image'])
        room = [f for f in n.finds if F.cell_of(f.evidence) == (0, 1) and f.kind != 'qr']
        qrs = {f.label: F.cell_of(f.evidence) for f in n.finds if f.kind == 'qr'}
        # (which frames get decoded varies run to run. 'J' is in the room by depth; 'I' is at the
        # room's corner by depth and read just before or during the look: either is right)
        expect("the bag's QR codes: 'I' read; 'J', if read, in the room",
               'I' in qrs and qrs['I'] in (None, (0, 1)) and qrs.get('J', (0, 1)) == (0, 1), qrs)
        other = [f for f in n.finds if F.cell_of(f.evidence) is None and f.kind != 'qr']
        expect('room findings at the room centre, cell (0, 1)',
               {f.kind for f in room} == {'room', 'object', 'survivor', 'hazard'}
               and all((f.position.x, f.position.y) == (0.0, 1.0) and f.position_known for f in room),
               [(f.kind, f.position.x, f.position.y, f.evidence[:40]) for f in n.finds])
        expect('the manual photo placed with depth + TF', len(other) == 1 and other[0].position_known
               and 0.0 < other[0].position_sigma < 1.0,
               [(f.kind, round(f.position.x, 2), round(f.position.y, 2), f.position_known,
                 round(f.position_sigma, 2)) for f in other])
        got = {p['task_id']: p for p in Score.posts}            # the latest per task is the one that counts
        sent = [p['task_id'] for p in Score.posts]
        expect('all four tasks reported; re-sent only when the answer changed',
               sorted(got) == ['M00', 'M01', 'M02', 'M03']
               and all(sent.count(t) == 1 for t in ('M01', 'M02', 'M03')) and sent.count('M00') <= 3
               and len({json.dumps(p, sort_keys=True) for p in Score.posts}) == len(Score.posts), sent)
        in_room = [t for t, c in qrs.items() if c == (0, 1)] or ['I']
        expect('the QR near the survivor (one in its room)', got.get('M00', {}).get('message') in in_room
               and got['M00']['pos'] is None and got['M00']['scene_type'] == 'clinic', got.get('M00'))
        expect('survivor: clinic (from the centre view), its room cell',
               got.get('M03', {}).get('scene_type') == 'clinic' and got['M03']['pos'] == [0.0, 1.02],
               got.get('M03'))
        expect('medical kit and hazard', got.get('M01', {}).get('label') == 'medical_kit'
               and got.get('M02', {}).get('label') == 'flammable'
               and got['M01']['pos'] == got['M02']['pos'] == [0.0, 1.02], (got.get('M01'), got.get('M02')))
        expect('all valid for the scoring server', all(R.validate(p) == [] for p in Score.posts),
               [R.validate(p) for p in Score.posts])
        log = os.path.join(tmp, 'task_reports.jsonl')
        expect('task_reports.jsonl written', os.path.exists(log)
               and len(open(log).readlines()) == len(Score.posts))
        expect('photos + answers saved', len([x for x in os.listdir(f'{tmp}/scene_log') if x.endswith('.json')]) == 4,
               os.listdir(f'{tmp}/scene_log'))
        spin_for(n, 2.5)                                    # a marker tick after the last finding
        ids = {f.id for f in n.finds}
        mk = [m for m in (n.markers.markers if n.markers else []) if m.action == 0]
        balls = [m for m in mk if m.type == 2]
        texts = [m.text for m in mk if m.type == 9]
        expect('RViz markers: two per finding, a square for the room, labels',
               len(mk) == 2 * len(ids) and sum(1 for m in mk if m.type == 1) == 1 and 'clinic' in texts
               and all(m.header.frame_id == 'map' for m in mk), (len(mk), len(ids), texts))
        # the room's own finds (survivor, hazard, kit, and QR codes read in the look) sit on a circle round
        # its centre (0, 1); the manual photo's survivor is placed by depth, wherever that is
        # (19 Nov: the manual one left out by its place: its depth point once landed 0.249 m from the
        # room centre, on the circle, and was taken for one of the room's)
        alone = [(f.position.x, f.position.y) for f in other]
        balls = [m for m in balls if all(abs(m.pose.position.x - x) + abs(m.pose.position.y - y) > 1e-3
                                         for x, y in alone)]
        near = [m for m in balls if 0.2 < ((m.pose.position.x) ** 2 + (m.pose.position.y - 1.0) ** 2) ** 0.5 < 0.45
                and abs(((m.pose.position.x) ** 2 + (m.pose.position.y - 1.0) ** 2) ** 0.5
                        - ((balls[0].pose.position.x) ** 2 + (balls[0].pose.position.y - 1.0) ** 2) ** 0.5) < 0.01]
        apart = all(((a.pose.position.x - b.pose.position.x) ** 2 + (a.pose.position.y - b.pose.position.y) ** 2)
                    ** 0.5 > 0.29 for a in near for b in near if a is not b)
        expect("RViz markers: the room's finds spread round its centre, apart", len(near) >= 3 and apart,
               [(m.ns, round(m.pose.position.x, 2), round(m.pose.position.y, 2)) for m in near])
        expect('never moves the robot', not n.moves)
    finally:
        for p in (play, launch):
            if p is not None and p.poll() is None:
                os.killpg(p.pid, signal.SIGINT)
                try:
                    p.wait(10)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
        n.destroy_node()
        rclpy.try_shutdown()
    print(f'\nlogs: {tmp}')
    print('ALL PASSED' if not failures else f'FAILED: {", ".join(failures)}')
    return 0 if not failures else 1


if __name__ == '__main__':
    sys.exit(main())
