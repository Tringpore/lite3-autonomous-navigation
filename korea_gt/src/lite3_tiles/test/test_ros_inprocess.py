"""
The robot's one-process setup end to end (8 Nov): tile_executor with the real terrain node inside.

tools/sim_sensor_bridge.py publishes what the robot and the stack publish (/odom with z and
tilt, /imu/data, the elevation mapper's GridMap) for random course 138 (start room, a flat tile,
a module, a flat tile, straight ahead) and moves on the terrain node's dry-run output.
tile_executor runs with in_process:=true and the terrain package's own uneven_terrain.yaml, as
tiles.launch.py starts it. 'goal 3 0' must arrive through the module: approach, rugged gait,
crossing, flat again, all by the real uneven_terrain_node code. Real time, ~1-2 min. Skipped
without rclpy, grid_map_msgs or the terrain package.
"""

import json
import os
import subprocess
import sys
import tempfile
import time

import pytest

rclpy = pytest.importorskip('rclpy')
pytest.importorskip('grid_map_msgs.msg')

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, '..'))
SRC = os.path.abspath(os.path.join(PKG, '..'))
TERRAIN = os.path.join(SRC, 'lite3_uneven_terrain')
pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(TERRAIN, 'lite3_uneven_terrain')),
                                reason='lite3_uneven_terrain not found')


def run_inprocess(extra=(), domain='87', stop_at=None, resume=False):
    """
    Start the bridge and the executor (extra: more -p NAME:=VALUE), goal 3 0; (last, log, rep).

    stop_at: a terrain node state ('APPROACH', 'CROSSING'): send 'stop' when it shows up in the
    log, then watch the robot 8 s; rep gets 'stopped_at' and 'after' (bridge poses).
    resume: then 'goal 3 0' again (a resume where it stopped) and wait for the arrival.
    """
    paths = [PKG] + [os.path.join(SRC, d) for d in (
        'lite3_uneven_terrain', 'lite3_elevation_mapper', 'lite3_step_detector', 'lite3_climb')]
    env = dict(os.environ, ROS_DOMAIN_ID=domain, ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST',
               ROS_LOCALHOST_ONLY='1',
               PYTHONPATH=os.pathsep.join(paths + [os.environ.get('PYTHONPATH', '')]))
    tmp = tempfile.mkdtemp(prefix='inproc_')
    report = os.path.join(tmp, 'bridge.json')
    logs = {k: open(os.path.join(tmp, f'{k}.log'), 'w') for k in ('bridge', 'exec', 'echo')}
    procs = [subprocess.Popen([sys.executable, os.path.join(PKG, 'tools', 'sim_sensor_bridge.py'),
                               '--seed', '138', '--report', report], env=env,
                              stdout=logs['bridge'], stderr=subprocess.STDOUT),
             subprocess.Popen([sys.executable, '-m', 'lite3_tiles.tile_executor_node',
                               '--ros-args', '-p', 'in_process:=true', '--params-file',
                               os.path.join(TERRAIN, 'config', 'uneven_terrain.yaml'),
                               '-p', 'node.dry_run:=true', '-p',
                               'ground.max_below_feet:=0.05']
                              + [x for e in extra for x in ('-p', e)], env=env,
                              stdout=logs['exec'], stderr=subprocess.STDOUT)]
    status_file = os.path.join(tmp, 'status.txt')
    procs.append(subprocess.Popen(['ros2', 'topic', 'echo', '/tile_executor/status', '--field',
                                   'data'], env=dict(env, PYTHONUNBUFFERED='1'),
                                  stdout=open(status_file, 'w'),
                                  stderr=subprocess.DEVNULL))
    try:
        time.sleep(10.0)
        subprocess.run(['ros2', 'topic', 'pub', '-t', '3', '-r', '2', '/tile_executor/command',
                        'std_msgs/msg/String', "{data: 'goal 3 0'}"], env=env,
                       capture_output=True, timeout=30)
        last = {}
        t0 = time.time()
        stopped = None
        while time.time() - t0 < 180.0:
            time.sleep(0.5 if stop_at else 2.0)
            if stop_at and stopped is None and \
                    f'-> {stop_at}]' in open(os.path.join(tmp, 'exec.log')).read():
                subprocess.run(['ros2', 'topic', 'pub', '-t', '3', '-r', '2',
                                '/tile_executor/command', 'std_msgs/msg/String',
                                "{data: 'stop'}"], env=env, capture_output=True, timeout=30)
                stopped = time.time()
                time.sleep(5.5)                 # the bridge writes its report every 5 s
                at = json.load(open(report))
                time.sleep(8.0)
                after = json.load(open(report))
                if not resume:
                    break
                subprocess.run(['ros2', 'topic', 'pub', '-t', '3', '-r', '2',
                                '/tile_executor/command', 'std_msgs/msg/String',
                                "{data: 'goal 3 0'}"], env=env, capture_output=True, timeout=30)
                stop_at = None
                continue
            lines = [x for x in open(status_file).read().splitlines() if x.startswith('{')]
            if lines:
                last = json.loads(lines[-1])
            # The executor's own log too: under load `ros2 topic echo` dropped every status line
            # but the first (12 Nov, 4 runs), and the test failed on a robot that had arrived.
            log_now = open(os.path.join(tmp, 'exec.log')).read()
            if resume and stopped is not None:
                log_now = log_now[log_now.find('RESUME:'):] if 'RESUME:' in log_now else ''
            if '[EXEC] arrived at' in log_now:
                last = dict(last, status='ARRIVED')
            elif '[EXEC] no way' in log_now or 'ABORTED' in log_now:
                last = dict(last, status='FAILED')
            if last.get('status') in ('ARRIVED', 'FAILED'):
                break
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(5.0)
            except subprocess.TimeoutExpired:
                p.kill()
    log = open(os.path.join(tmp, 'exec.log')).read()
    rep = json.load(open(report))
    if (stop_at or resume) and stopped is not None:
        rep = dict(rep, stopped_at=at, after=after)
    return last, log, rep


def test_one_process_crosses_a_module_with_the_real_terrain_node():
    last, log, rep = run_inprocess()
    assert last.get('status') == 'ARRIVED', (last, log[-3000:])
    assert 'terrain node in this process' in log
    for state in ('APPROACH', 'SWITCH_TO_RUGGED', 'CROSSING'):
        assert f'-> {state}]' in log, state
    # back to the flat gait: the node's own switch, or the executor's finish on the goal tile
    # (21 Nov: no curtain check standing in the rugged gait any more, which had let the node's
    # SWITCH_TO_FLAT run during the photo)
    assert '-> SWITCH_TO_FLAT]' in log or ('finish the crossing' in log and '-> FLAT]' in log)
    assert rep['contact'] == 0, rep
    assert '[KIND]' in log                           # ladder_detect on by default (16 Nov)


def test_one_process_with_ladder_detect_and_side_cross():
    # PLAN_ladder.md: the node runs the module identifier on the terrain node's own height
    # map (in process). Course 138's module lies straight ahead: no SideCross, still arrives.
    last, log, rep = run_inprocess(('ladder_detect:=true', 'side_cross:=true'), domain='88')
    assert last.get('status') == 'ARRIVED', (last, log[-3000:])
    assert '[KIND] tile' in log, log[-3000:]
    assert 'SIDE over' not in log
    assert 'Traceback' not in log, log[-3000:]
    assert rep['contact'] == 0, rep


def test_one_process_with_ladder_arc_on():
    # 19 Nov (arc.py): the parameters reach the executor; course 138's module lies straight
    # ahead, so no arc: the run is as before.
    last, log, rep = run_inprocess(('ladder_arc:=true', 'arc_speed:=0.15'), domain='90')
    assert last.get('status') == 'ARRIVED', (last, log[-3000:])
    assert 'ladder_arc: over an identified ladder' in log and '0.15 m/s' in log, log[-3000:]
    assert 'ARC over' not in log
    assert 'Traceback' not in log, log[-3000:]
    assert rep['contact'] == 0, rep


def test_one_process_with_the_fastlio_watchdog_on_changes_nothing_when_fine():
    # fastlio_restart:=true map_tf:=true (odom_watchdog.py): with the odometry fine the run is
    # as before; no restart, no re-anchoring, map -> odom published (identity).
    last, log, rep = run_inprocess(('fastlio_restart:=true', 'map_tf:=true'), domain='89')
    assert last.get('status') == 'ARRIVED', (last, log[-3000:])
    assert 'Traceback' not in log, log[-3000:]
    assert '[ODOM] FAST-LIO' not in log and 're-anchored' not in log, log[-3000:]
    assert rep['contact'] == 0, rep


@pytest.mark.parametrize('state', ['APPROACH', 'CROSSING'])
def test_stop_mid_approach_or_crossing_holds_the_robot(state):
    # 17 Nov: in APPROACH the terrain node drives itself to its staging pose (then rugged gait
    # and onto the module), in CROSSING it walks on and ignores a zero planner unless it was
    # blocked: 'stop' (or the end of a mission) there did not hold the robot.
    last, log, rep = run_inprocess(domain='45' if state == 'APPROACH' else '46', stop_at=state)
    assert 'stopped_at' in rep, log[-3000:]
    a, b = rep['stopped_at']['pose'], rep['after']['pose']
    moved = ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
    assert moved < 0.05, (moved, a, b, log[-3000:])
    assert 'no mission' in log, log[-3000:]
    assert 'Traceback' not in log


def test_stop_mid_crossing_then_resume_arrives():
    """Resume where it stopped on the module (22 Nov: teleop at a penalty), the goal again."""
    last, log, rep = run_inprocess(domain='90', stop_at='CROSSING', resume=True)
    assert 'stopped_at' in rep, log[-3000:]
    assert 'RESUME: on' in log and '[MISSION] resume:' in log, log[-3000:]
    assert last.get('status') == 'ARRIVED', (last, log[-3000:])
    assert 'Traceback' not in log, log[-3000:]
    assert rep['contact'] == 0, rep
