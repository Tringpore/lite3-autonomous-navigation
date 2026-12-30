"""Any recorded run through the real vision (vision.launch.py), with a pretend VLM server on localhost:
what it would have found, and whether the geometry holds. ROS_DOMAIN_ID 95; never the real servers.

  source ROS + the workspace's install/setup.bash, then
  python3 vision_replay.py ~/bags/tiles_F4 [~/bags/tiles_F5 ...] [--every 8] [--rate 1.0] [--duration s]

A bag where FAST-LIO runs away (tiles_F4 from 63 s, F5 from 79 s, course_teleop_1 from 70 s: hundreds
of /odom jumps over 0.3 m) places things wherever the odometry says: play it with --duration up to the
jumps to test the vision's own geometry.

Per bag: the whole bag is played (colour + depth cameras, their camera_info, /tf, /odom, and its own
/scene/trigger if it has any; /tf_static is re-sent from the bag), plus a 'manual' photo every --every s
(no room: placed with depth + TF; the pose is the bag's latest /odom, as tile_executor sends it). The pretend VLM answers every photo with a survivor at x_frac 0.5 and a
hazard sign at x_frac 0.2 (no room type, so nothing is tagged with a cell unless the trigger names one).

Prints, per bag: photos asked / answered / no_image, the QR codes read, the findings placed with depth
(position_known) and how many of those lie in front of the camera and within 6 m of the robot (from the
photo's pose: anything else is a TF or depth bug), and the vision nodes' CPU use. Exit 1 if any node
dies, a traceback is logged, a photo is not answered, or a placed finding is behind / too far.
"""
import argparse
import json
import math
import os
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ['ROS_DOMAIN_ID'] = '95'

import rclpy  # noqa: E402
from lite3_interfaces.msg import Finding  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.serialization import deserialize_message  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402
from tf2_ros import StaticTransformBroadcaster  # noqa: E402

ANSWER = {'room_type': 'other', 'room_evidence': [], 'confidence': 0.3, 'objects': [],
          'survivors': [{'x_frac': 0.5, 'description': 'printed photo of a person', 'confidence': 0.9}],
          'hazard': {'type': 'radioactive', 'x_frac': 0.2, 'confidence': 0.8}, 'qr_code_visible': False}
TOPICS = ['/camera/color/image_raw/compressed', '/camera/color/camera_info', '/camera/depth_relay/image_raw',
          '/camera/depth_relay/camera_info', '/tf', '/odom']


class VLM(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, d):
        b = json.dumps(d).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send({'status': 'ok'})

    def do_POST(self):
        self.rfile.read(int(self.headers.get('Content-Length', 0)))
        time.sleep(1.0)
        self._send({'success': True, 'result': json.dumps(ANSWER)})


class Probe(Node):
    def __init__(self):
        super().__init__('replay_probe')
        self.results, self.finds = [], []
        self.trig = self.create_publisher(String, '/scene/trigger', 10)
        self.create_subscription(String, '/scene/result', lambda m: self.results.append(json.loads(m.data)), 10)
        self.create_subscription(Finding, '/findings', self.finds.append, 50)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.pose = None
        self.static = StaticTransformBroadcaster(self)

    def on_odom(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        self.pose = [p.x, p.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))]


def bag_info(bag):
    db = [f for f in os.listdir(bag) if f.endswith('.db3')][0]
    c = sqlite3.connect(os.path.join(bag, db))
    tid = dict(c.execute('select name, id from topics'))
    statics = []
    for (d,) in c.execute('select data from messages where topic_id=?', (tid.get('/tf_static', -1),)):
        statics += deserialize_message(d, TFMessage).transforms
    lo, hi = c.execute('select min(timestamp), max(timestamp) from messages').fetchone()
    return statics, (hi - lo) / 1e9, '/scene/trigger' in tid, '/camera/color/image_raw/compressed' in tid


def cpu(names):
    """{name: percent of one core since it started}."""
    out = {}
    for line in subprocess.run(['ps', '-eo', 'etimes=,times=,args='], capture_output=True, text=True).stdout.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3:
            for n in names:
                if f'lib/lite3_course/{n} ' in parts[2] + ' ' and int(parts[0]) > 0:
                    out[n] = round(100.0 * int(parts[1]) / int(parts[0]))
    return out


def spin(n, secs, cond=lambda: False):
    end = time.monotonic() + secs
    while time.monotonic() < end and not cond():
        rclpy.spin_once(n, timeout_sec=0.05)
    return cond()


def replay(n, bag, every, rate, vlm_port, duration=None):
    statics, dur, has_trig, has_colour = bag_info(bag)
    if not has_colour:
        # 20 Nov: run bags are light (no colour camera; start_run.sh --full-bag records it)
        return {'bag': os.path.basename(bag.rstrip('/')), 'skipped': 'no colour camera in this bag '
                '(a light run bag: record with start_run.sh --full-bag to replay the vision)',
                'pass': True}
    if duration:
        dur = min(dur, duration)
    tmp = tempfile.mkdtemp(prefix='vision_replay_')
    log = os.path.join(tmp, 'launch.log')
    launch = subprocess.Popen(['ros2', 'launch', 'lite3_course', 'vision.launch.py',
                               f'server:=http://127.0.0.1:{vlm_port}', 'body_camera_url:=none', f'save_dir:={tmp}/scene_log'],
                              stdout=open(log, 'w'), stderr=subprocess.STDOUT, env=dict(os.environ, HOME=tmp),
                              start_new_session=True)
    n.results.clear()
    n.finds.clear()
    spin(n, 20.0, lambda: n.count_subscribers('/scene/trigger') > 0 and n.count_publishers('/findings') > 0)
    spin(n, 1.0)
    n.static.sendTransform(statics)
    topics = TOPICS + (['/scene/trigger'] if has_trig else [])
    play = subprocess.Popen(['ros2', 'bag', 'play', bag, '-r', str(rate), '--playback-duration', str(dur),
                             '--topics'] + topics,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    t0, sent, use = time.monotonic(), 0, None
    while play.poll() is None and time.monotonic() - t0 < dur / rate + 30:
        if time.monotonic() - t0 >= 3.0 + sent * every and time.monotonic() - t0 < dur / rate - 2:
            n.trig.publish(String(data=json.dumps({'reason': 'manual', 'pose': n.pose})))
            sent += 1
        spin(n, 0.2)
    queued = [r for r in n.results if r.get('status') == 'queued']
    spin(n, 25.0, lambda: len([r for r in n.results if r.get('ok')]) >= len(queued))
    use = cpu(['scene_node', 'cv_findings', 'task_reporter'])
    if launch.poll() is None:
        os.killpg(launch.pid, signal.SIGINT)
        try:
            launch.wait(10)
        except subprocess.TimeoutExpired:
            os.killpg(launch.pid, signal.SIGKILL)
    text = open(log).read()
    ok = [r for r in n.results if r.get('ok')]
    pose_of = {os.path.join(f'{tmp}/scene_log', r['image']): r for r in ok}
    placed = [f for f in n.finds if f.position_known and f.kind in ('survivor', 'hazard')]
    sane, bad = 0, []
    for f in placed:
        r = pose_of.get(f.photo)
        tr = (r or {}).get('trigger') or {}
        if tr.get('room_xy') is not None:
            sane += 1                          # placed at a room's centre, not by depth
            continue
        # the robot's pose at the photo: the result's pose, else the odometry the probe saw nearest
        p = (r or {}).get('pose')
        if not p:
            bad.append((f.id, 'no pose'))
            continue
        dx, dy = f.position.x - p[0], f.position.y - p[1]
        d = math.hypot(dx, dy)
        ahead = dx * math.cos(p[2]) + dy * math.sin(p[2])
        if 0.0 < ahead and d <= 6.0:
            sane += 1
        else:
            bad.append((f.id, round(d, 2), round(ahead, 2)))
    qrs = sorted({f.label for f in n.finds if f.kind == 'qr'})
    rep = {'bag': os.path.basename(bag.rstrip('/')), 's': round(dur), 'asked': len(queued) +
           sum(1 for r in n.results if r.get('status') == 'no_image'),
           'answered': len(ok), 'no_image': sum(1 for r in n.results if r.get('status') == 'no_image'),
           'bag_triggers': sum(1 for r in ok if r['reason'] != 'manual'),
           'qr': qrs, 'placed': len(placed), 'placed_ok': sane, 'bad': bad[:5], 'cpu_%': use,
           'died': text.count('process has died'), 'tracebacks': text.count('Traceback'), 'logs': tmp}
    rep['pass'] = (rep['died'] == 0 and rep['tracebacks'] == 0 and rep['answered'] == len(queued)
                   and not bad)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bags', nargs='+')
    ap.add_argument('--every', type=float, default=8.0)
    ap.add_argument('--rate', type=float, default=1.0)
    ap.add_argument('--duration', type=float, default=0.0, help='play only the first s of each bag')
    a = ap.parse_args()
    vlm = ThreadingHTTPServer(('127.0.0.1', 0), VLM)
    threading.Thread(target=vlm.serve_forever, daemon=True).start()
    rclpy.init()
    n = Probe()
    reps = []
    try:
        for b in a.bags:
            reps.append(replay(n, os.path.expanduser(b), a.every, a.rate, vlm.server_port, a.duration))
            print(json.dumps(reps[-1]), flush=True)
    finally:
        n.destroy_node()
        rclpy.try_shutdown()
    print('ALL PASSED' if all(r['pass'] for r in reps) else 'FAILED: ' + ', '.join(r['bag'] for r in reps if not r['pass']))
    return 0 if all(r['pass'] for r in reps) else 1


if __name__ == '__main__':
    sys.exit(main())
