#!/usr/bin/env python3
"""
The tile course tree (trees/tiles_course.xml) on random simulated courses, through the whole ROS chain.

Per run, in its own ROS domain: lite3_tiles' sim bridge (the course + the terrain node's logic),
the tile_executor node, and bt_runner with tiles_course.xml. As lite3_tiles/tools/run_ros_random.py
(whose finish() reads the results), plus the tree's main_tree and parameters.

  python3 tiles_course_sim.py --seeds 3 7                       # TilesCourse: explore exit -> EXITED
  python3 tiles_course_sim.py --seeds 3 --main-tree TilesCourseExplore    # plain explore -> EXPLORED
  python3 tiles_course_sim.py --seeds 3 --in-process            # the robot setup (terrain node inside)
  python3 tiles_course_sim.py --seeds 3 --scene                 # + fake scene node: photos, findings
  python3 tiles_course_sim.py --seeds 3 --vision                # + the REAL vision (lite3_course
                                    vision.launch.py: scene_node, cv_findings, task_reporter dry run),
                                    a pretend camera and a pretend VLM server on localhost

Needs this workspace built and sourced (bt_runner via `ros2 pkg prefix lite3_bt`). Real time: one
run takes 3-15 min; runs go in parallel. A run passes when bt_runner exits 0 (the tree's SUCCESS)
with the executor's last status EXITED (explore exit) or EXPLORED.
"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def tiles_tools():
    """lite3_tiles/tools next to this package in the source tree."""
    return os.path.abspath(os.path.join(HERE, '..', '..', 'lite3_tiles', 'tools'))


sys.path.insert(0, tiles_tools())
import run_ros_random as rr  # noqa: E402


# --vision: every photo is a kitchen with a survivor and food (the reports need a room cell for each).
VLM_ANSWER = {'room_type': 'kitchen', 'room_evidence': ['stove', 'sink'], 'confidence': 0.9,
              'survivors': [{'x_frac': 0.5, 'description': 'printed photo of a man', 'confidence': 0.9}],
              'hazard': None, 'objects': [{'label': 'food', 'x_frac': 0.4, 'confidence': 0.8}],
              'qr_code_visible': False, 'curtain': None}
VISION_TASKS = {'M01': {'task_type': 'survivor'}, 'M02': {'task_type': 'object', 'label': 'food'}}


class PretendVLM(BaseHTTPRequestHandler):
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
        self._send({'status': 'ok', 'model': 'pretend'})

    def do_POST(self):
        self.rfile.read(int(self.headers.get('Content-Length', 0)))
        time.sleep(2.0)                                      # the real one: 3-8 s
        self._send({'success': True, 'result': json.dumps(VLM_ANSWER), 'processing_time_s': 2.0})


def start(seed, main_tree, tmp, domain, in_process, timeout_s, scene=False, vision_url=None):
    env = dict(os.environ, ROS_DOMAIN_ID=str(domain),
               PYTHONPATH=os.pathsep.join([rr.PKG_ROOT] + [os.path.join(rr.SRC, d) for d in (
                   'lite3_uneven_terrain', 'lite3_elevation_mapper', 'lite3_step_detector', 'lite3_climb')]
                   + [os.environ.get('PYTHONPATH', '')]))
    tag = f'{seed}_{main_tree or "exit"}{"_ip" if in_process else ""}'
    report = os.path.join(tmp, f'bridge_{tag}.json')
    logs = {k: open(os.path.join(tmp, f'{k}_{tag}.log'), 'w')
            for k in ('bridge', 'exec', 'bt', 'scene', 'vision', 'camera')}
    bridge_py = 'sim_sensor_bridge.py' if in_process else 'sim_ros_bridge.py'
    bridge = subprocess.Popen([sys.executable, os.path.join(rr.HERE, bridge_py), '--seed', str(seed),
                               '--report', report], env=env, stdout=logs['bridge'], stderr=subprocess.STDOUT)
    exec_args = [sys.executable, '-m', 'lite3_tiles.tile_executor_node']
    if in_process:
        exec_args += ['--ros-args', '-p', 'in_process:=true', '--params-file', rr.TERRAIN_YAML,
                      '-p', 'node.dry_run:=true', '-p', 'ground.max_below_feet:=0.05']
    ex = subprocess.Popen(exec_args, env=env, stdout=logs['exec'], stderr=subprocess.STDOUT)
    status_file = os.path.join(tmp, f'status_{tag}.txt')
    echo = subprocess.Popen(['ros2', 'topic', 'echo', '/tile_executor/status', '--field', 'data'],
                            env=dict(env, PYTHONUNBUFFERED='1'), stdout=open(status_file, 'w'),
                            stderr=subprocess.DEVNULL)
    # No fixed wait for the grid here: the tree's WaitForTileGrid waits for it.
    prefix = rr.bt_prefix()
    args = [os.path.join(prefix, 'lib', 'lite3_bt', 'bt_runner'), '--ros-args',
            '-p', f'tree:={os.path.join(prefix, "share", "lite3_bt", "trees", "tiles_course.xml")}',
            '-p', 'imu_min_hz:=5.0', '-p', f'groot_port:={1700 + 2 * domain}',
            '-p', f'explore_timeout_s:={timeout_s}', '-p', 'dry_run:=true']
    if main_tree:
        args += ['-p', f'main_tree:={main_tree}']
    procs = [bridge, ex, echo]
    if scene:                     # the scene teammate's stand-in: findings for each trigger
        procs.append(subprocess.Popen([sys.executable, os.path.join(HERE, 'fake_teammates.py'), '--scene'],
                                      env=env, stdout=logs['scene'], stderr=subprocess.STDOUT))
    else:
        args += ['-p', 'photo_s:=0.0']
    home = os.path.join(tmp, f'home_{tag}')   # ReportFindings' CSV
    os.makedirs(home, exist_ok=True)
    if vision_url:                # the real vision: tile_executor's room photos -> reports (dry run)
        tasks = os.path.join(home, 'tasks.json')
        with open(tasks, 'w') as f:
            json.dump(VISION_TASKS, f)
        procs.append(subprocess.Popen([sys.executable, os.path.join(HERE, 'fake_camera.py')], env=env,
                                      stdout=logs['camera'], stderr=subprocess.STDOUT))
        procs.append(subprocess.Popen(
            ['ros2', 'launch', 'lite3_course', 'vision.launch.py', f'server:={vision_url}',
             'body_camera_url:=none', f'save_dir:={home}/scene_log', 'group_id:=group99_TEST', f'tasks_file:={tasks}'],
            env=dict(env, HOME=home), stdout=logs['vision'], stderr=subprocess.STDOUT,
            start_new_session=True))
    bt = subprocess.Popen(args, env=dict(env, HOME=home), stdout=logs['bt'], stderr=subprocess.STDOUT)
    return {'seed': seed, 'tag': tag, 'procs': procs, 'bt': bt, 'report': report, 'home': home,
            'vision': bool(vision_url),
            'logs': {k: f.name for k, f in logs.items()},
            'status_file': status_file, 't0': time.time(), 'exit_mode': not main_tree}


def photo_counts(r):
    """Photo stops (executor log), triggers (tree log), findings rows (CSV)."""
    ex = open(r['logs']['exec']).read()
    bt = open(r['logs']['bt']).read()
    csvs = [f for f in os.listdir(r['home']) if f.startswith('findings_')]
    rows = len(open(os.path.join(r['home'], csvs[0])).read().splitlines()) - 1 if csvs else None
    out = {'holds': ex.count(': holding on '), 'skipped': ex.count(': skipped'),
           'expired': ex.count(': expired'), 'triggers': bt.count('/scene/trigger {'), 'findings': rows}
    if r.get('vision'):
        out.update(vision_counts(r, ex))
    return out


def vision_counts(r, ex):
    """--vision: room photos asked (executor log), photos / answers saved, the reports (dry run), and
    whether each report's pos is the centre of a room the executor photographed."""
    rooms = set()
    for line in ex.splitlines():
        if 'room photo: /scene/trigger ' in line:
            tr = json.loads(line.split('room photo: /scene/trigger ', 1)[1].strip())
            rooms.add((round(tr['room'][0] * 1.02, 2), round(tr['room'][1] * 1.02, 2)))
    log = os.path.join(r['home'], 'scene_log')
    files = os.listdir(log) if os.path.isdir(log) else []
    reports, guesses = [], []
    path = os.path.join(r['home'], 'task_reports.jsonl')
    if os.path.exists(path):
        rows = [json.loads(x) for x in open(path) if x.strip()]
        reports = [d['payload'] for d in rows if not d.get('info', {}).get('guess')]   # real findings only
        guesses = [d['payload'] for d in rows if d.get('info', {}).get('guess')]
    vlog = open(r['logs']['vision']).read()
    return {'room_photos': ex.count('room photo: /scene/trigger'),
            'photos': sum(f.endswith('.jpg') for f in files), 'answers': sum(f.endswith('.json') for f in files),
            'no_image': vlog.count('no_image'), 'reports': len(reports), 'guesses': len(guesses),
            'reports_in_rooms': all(p['pos'] is None or tuple(p['pos']) in rooms for p in reports),
            'tracebacks': vlog.count('Traceback')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[3, 7])
    ap.add_argument('--main-tree', default='', help='TilesCourseExplore: plain explore')
    ap.add_argument('--in-process', action='store_true')
    ap.add_argument('--timeout', type=float, default=1800.0, help='explore_timeout_s and the wall limit')
    ap.add_argument('--domain', type=int, default=140, help='first ROS domain (one per run)')
    ap.add_argument('--tmp', default='')
    ap.add_argument('--scene', action='store_true', help='fake scene node; photos on (else photo_s 0)')
    ap.add_argument('--vision', action='store_true',
                    help='the real lite3_course vision, a pretend camera and VLM server')
    a = ap.parse_args()
    tmp = a.tmp or tempfile.mkdtemp(prefix='tiles_course_')
    os.makedirs(tmp, exist_ok=True)
    url = None
    if a.vision:
        srv = ThreadingHTTPServer(('127.0.0.1', 0), PretendVLM)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f'http://127.0.0.1:{srv.server_port}'
    runs = [start(s, a.main_tree, tmp, a.domain + k, a.in_process, a.timeout, a.scene, url)
            for k, s in enumerate(a.seeds)]
    results = []
    while runs:
        time.sleep(2.0)
        for r in list(runs):
            if r['bt'].poll() is not None or time.time() - r['t0'] > a.timeout + 60:
                if r['bt'].poll() is None:
                    r['bt'].send_signal(signal.SIGINT)
                    time.sleep(2.0)
                if r.get('vision'):
                    time.sleep(8.0)               # the last photo's answer (2 s) and a reporter tick
                res = rr.finish(r)
                res['tag'] = r['tag']
                res.update(photo_counts(r))
                good = ('EXITED', 'EXPLORED') if r['exit_mode'] else ('EXPLORED',)
                res['ok'] = res['bt_exit'] == 0 and res['exec_status'] in good
                if r.get('vision'):
                    res['vision_ok'] = (res['answers'] == res['room_photos'] == res['photos']
                                        and res['no_image'] == 0 and res['reports_in_rooms']
                                        and res['tracebacks'] == 0
                                        and (res['reports'] >= 2 or res['room_photos'] == 0))
                    res['ok'] = res['ok'] and res['vision_ok']
                results.append(res)
                runs.remove(r)
    for r in results:
        print(json.dumps(r))
    print('logs in', tmp)
    sys.exit(0 if all(r['ok'] for r in results) else 1)


if __name__ == '__main__':
    main()
