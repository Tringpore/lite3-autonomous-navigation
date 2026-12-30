#!/usr/bin/env python3
r"""
Random tile courses through the whole ROS chain: sim bridge + tile_executor + bt_runner.

  python3 run_ros_random.py --seeds 3 7 11 [--tree tiles_explore.xml] [--timeout 900]
  python3 run_ros_random.py --seeds 3 7 --in-process     # the robot's one-process setup

--in-process: sim_sensor_bridge.py (raw sensor topics: odom, IMU, GridMap) and tile_executor
with the real uneven_terrain_node inside it (in_process:=true, the terrain package's
uneven_terrain.yaml, dry run), as tiles.launch.py starts them on the robot.

Per seed, in its own ROS domain: sim_ros_bridge.py (the course + the terrain node's logic),
the tile_executor node, and bt_runner with the explore tree (or --tree). Waits for bt_runner to
exit, then reports its result, the executor's last status, wall contact and the terrain node's
states. Needs lite3_bt built and sourced (bt_runner on the path via `ros2 pkg prefix lite3_bt`).
Real time: one explore run takes 5-15 min; seeds run in parallel.

--real-detector (21 Nov): the bridge serves no fake /curtain_detector/check; the real curtain
detector answers instead. One seed only, in ROS domain --domain (default 120). Before this, in
that domain, play a bag's camera topics only (the bag's /odom, /imu/data and /tf would fight the
simulator's) and start the detector (docs/CURTAIN_DETECT.md section 5.3):

  export ROS_DOMAIN_ID=120
  ros2 bag play ~/curtain1 --loop --topics /camera/color/image_raw/compressed \\
      /camera/color/camera_info /camera/depth_relay/image_raw /camera/depth_relay/camera_info &
  python3 -m lite3_tiles.survivor_live ~/models/v3/best_openvino_model --debug-save &
  python3 run_ros_random.py --seeds 3 --real-detector --tmp ~/sim_real_det

It waits up to 60 s for the service before it starts anything. The answers describe the bag's
scene, not the simulated course: this checks the call, its timing and the answer's format
through the real executor, not where the curtains are.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.abspath(os.path.join(HERE, '..'))
SRC = os.path.abspath(os.path.join(PKG_ROOT, '..'))
TERRAIN_YAML = os.path.join(SRC, 'lite3_uneven_terrain', 'config', 'uneven_terrain.yaml')


def bt_prefix():
    return subprocess.run(['ros2', 'pkg', 'prefix', 'lite3_bt'], capture_output=True,
                          text=True).stdout.strip()


def wait_for_detector(domain, wait_s=60.0):
    """Tell whether /curtain_detector/check is offered in `domain` (the real detector is up)."""
    env = dict(os.environ, ROS_DOMAIN_ID=str(domain))
    t0 = time.time()
    while time.time() - t0 < wait_s:
        out = subprocess.run(['ros2', 'service', 'list', '--no-daemon'], env=env,
                             capture_output=True, text=True).stdout.split()
        if '/curtain_detector/check' in out:
            return True
        time.sleep(2.0)
    return False


def start(seed, tree, tmp, domain, in_process=False, curtains=0.0, fake_detector=True):
    paths = [PKG_ROOT] + [os.path.join(SRC, d) for d in (
        'lite3_uneven_terrain', 'lite3_elevation_mapper', 'lite3_step_detector', 'lite3_climb')]
    env = dict(os.environ, ROS_DOMAIN_ID=str(domain),
               PYTHONPATH=os.pathsep.join(paths + [os.environ.get('PYTHONPATH', '')]))
    report = os.path.join(tmp, f'bridge_{seed}.json')
    logs = {k: open(os.path.join(tmp, f'{k}_{seed}.log'), 'w') for k in ('bridge', 'exec', 'bt')}
    bridge_py = 'sim_sensor_bridge.py' if in_process else 'sim_ros_bridge.py'
    bridge = subprocess.Popen([sys.executable, os.path.join(HERE, bridge_py),
                               '--seed', str(seed), '--report', report,
                               '--curtains', str(curtains)]
                              + ([] if fake_detector else ['--no-fake-detector']), env=env,
                              stdout=logs['bridge'], stderr=subprocess.STDOUT)
    exec_args = [sys.executable, '-m', 'lite3_tiles.tile_executor_node']
    if in_process:
        exec_args += ['--ros-args', '-p', 'in_process:=true', '--params-file', TERRAIN_YAML,
                      '-p', 'node.dry_run:=true', '-p', 'ground.max_below_feet:=0.05']
    ex = subprocess.Popen(exec_args, env=env,
                          stdout=logs['exec'], stderr=subprocess.STDOUT)
    status_file = os.path.join(tmp, f'status_{seed}.txt')
    echo = subprocess.Popen(['ros2', 'topic', 'echo', '/tile_executor/status', '--field', 'data'],
                            env=dict(env, PYTHONUNBUFFERED='1'), stdout=open(status_file, 'w'),
                            stderr=subprocess.DEVNULL)
    time.sleep(12.0)                                  # bridge priming + grid set
    tree_path = os.path.join(bt_prefix(), 'share', 'lite3_bt', 'trees', tree)
    bt = subprocess.Popen([os.path.join(bt_prefix(), 'lib', 'lite3_bt', 'bt_runner'),
                           '--ros-args', '-p', f'tree:={tree_path}', '-p', 'imu_min_hz:=5.0',
                           # Groot2 takes the port and the next one: space them by 2
                           '-p', f'groot_port:={1700 + 2 * domain}'], env=env, stdout=logs['bt'],
                          stderr=subprocess.STDOUT)
    return {'seed': seed, 'procs': [bridge, ex, echo], 'bt': bt, 'report': report,
            'status_file': status_file, 't0': time.time()}


def finish(run):
    for p in run['procs'] + [run['bt']]:
        if p.poll() is None:
            p.send_signal(signal.SIGINT)
    time.sleep(2.0)
    for p in run['procs'] + [run['bt']]:
        if p.poll() is None:
            p.kill()
    rep = {}
    if os.path.exists(run['report']):
        rep = json.load(open(run['report']))
    last = ''
    if os.path.exists(run['status_file']):
        lines = [x for x in open(run['status_file']).read().splitlines() if x.startswith('{')]
        last = lines[-1] if lines else ''
    st = json.loads(last) if last else {}
    return {'seed': run['seed'], 'bt_exit': run['bt'].returncode,
            'exec_status': st.get('status'), 'steps': len(st.get('steps_done', [])),
            'contact': rep.get('contact'), 'sim_t': rep.get('t'),
            'aborted': 'ABORTED' in rep.get('states', []),
            'states': rep.get('states', []),
            'wall_s': round(time.time() - run['t0'])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[3, 7, 11])
    ap.add_argument('--tree', default='tiles_explore.xml')
    ap.add_argument('--timeout', type=float, default=1200.0)
    ap.add_argument('--in-process', action='store_true',
                    help='the robot setup: raw sensors, terrain node inside tile_executor')
    ap.add_argument('--curtains', type=float, default=0.0,
                    help='chance of a curtain across an opening (fake detector answers)')
    ap.add_argument('--tmp', default='', help='folder for the logs (default: a new temp dir)')
    ap.add_argument('--real-detector', action='store_true',
                    help='no fake curtain detector: the real one answers (one seed, --domain)')
    ap.add_argument('--domain', type=int, default=120,
                    help='ROS domain of the first seed (the next ones count up from it)')
    a = ap.parse_args()
    if a.real_detector:
        if len(a.seeds) != 1:
            sys.exit('--real-detector: one seed only (the detector answers in one domain)')
        print(f'waiting for the real /curtain_detector/check in ROS domain {a.domain} ...')
        if not wait_for_detector(a.domain):
            sys.exit(f'no /curtain_detector/check in ROS domain {a.domain} after 60 s: start the '
                     'detector (and the bag) in that domain first')
    tmp = a.tmp or tempfile.mkdtemp(prefix='ros_random_')
    os.makedirs(tmp, exist_ok=True)
    runs = [start(s, a.tree, tmp, a.domain + k, a.in_process, a.curtains,
                  fake_detector=not a.real_detector)
            for k, s in enumerate(a.seeds)]
    results = []
    while runs:
        time.sleep(2.0)
        for r in list(runs):
            if r['bt'].poll() is not None or time.time() - r['t0'] > a.timeout:
                results.append(finish(r))
                runs.remove(r)
    for r in results:
        print(json.dumps(r))
    print('logs in', tmp)


if __name__ == '__main__':
    main()
