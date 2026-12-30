"""Replay recorded stair runs through the climbing routine's decisions and say what it would have done.

Usage (after sourcing ROS + ~/korea_gt/install/setup.bash):
  python3 routine_replay.py <bag>[:D] [<bag>[:D] ...]   [--speed 0.15]

The robot in the bag was driven by climb_test (straight, timed), so the routine can't change what
happened; this only shows when and why it would have stepped in. The snapshot uses the step
detector's messages from before the run started. Bags where the detector only said HIDDEN (robot
too close) take the riser distance D from the command line, e.g. climb_F_051_1:0.51.
Prints the routine's events (committed, back off, on top...) with the time since the run started.
"""
import argparse
import json
import math
import os
import sys

os.environ.setdefault('ROS_DOMAIN_ID', '99')

import rosbag2_py
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Imu
from std_msgs.msg import String

from lite3_climb.climb_test import tilt_from_imu
from lite3_climb.riser_distance import yaw_of
from lite3_climb.routine import CLIMB, Config, Routine


def read(path):
    storage = 'mcap' if any(f.endswith('.mcap') for f in os.listdir(path)) else 'sqlite3'
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=path, storage_id=storage), rosbag2_py.ConverterOptions('', ''))
    out = []
    while r.has_next():
        topic, data, t = r.read_next()
        t *= 1e-9
        if topic == '/odom':
            p = deserialize_message(data, Odometry).pose.pose
            out.append((t, 'pose', (p.position.x, p.position.y, yaw_of(p.orientation))))
        elif topic == '/imu/data':
            out.append((t, 'imu', tilt_from_imu(deserialize_message(data, Imu))[0]))
        elif topic == '/step_detector/detection':
            out.append((t, 'det', json.loads(deserialize_message(data, String).data)))
        elif topic == '/cmd_vel':
            out.append((t, 'cmd', deserialize_message(data, Twist).linear.x))
    return out


def read_twist(path):
    """[(t, vx, vy, wz)] of /cmd_vel."""
    storage = 'mcap' if any(f.endswith('.mcap') for f in os.listdir(path)) else 'sqlite3'
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=path, storage_id=storage), rosbag2_py.ConverterOptions('', ''))
    r.set_filter(rosbag2_py.StorageFilter(topics=['/cmd_vel']))
    out = []
    while r.has_next():
        _, data, t = r.read_next()
        m = deserialize_message(data, Twist)
        out.append((t * 1e-9, m.linear.x, m.linear.y, m.angular.z))
    return out


def replay(path, D, cfg):
    msgs = read(path)
    t0 = next((t for t, k, v in msgs if k == 'cmd' and v > 0.01), None)
    if t0 is None:
        print('  no climb_test run in this bag')
        return
    r = Routine(cfg, auto_climb=False)
    started = False
    end = None
    for t, kind, v in msgs:
        if not started and t >= t0:
            if D is not None:                       # detector only said HIDDEN: use the tape
                _, x, y, yaw = r.mem.pose
                r.mem.normal = (math.cos(yaw), math.sin(yaw))
                r.mem.riser = (x + D * r.mem.normal[0], y + D * r.mem.normal[1])
                r.snap = [(D, 0.14, 0.0, 0.0)] * cfg.snapshot_min
            r.step(t)
            r.begin_climb(t)
            started = True
            if r.stage != CLIMB:
                break
        if kind == 'pose':
            r.on_pose(t, *v)
        elif kind == 'imu':
            r.on_imu(t, v)
        elif kind == 'det':
            r.on_detection(t, v)
        if started:
            r.step(t)
            if r.stage != CLIMB:
                end = t
                break
    for t, text in r.events[1:]:
        print(f'  {t - t0:+6.2f} s  {text}')
    if r.stage == CLIMB:
        p, _ = r.progress()
        print(f'  (bag ends still climbing: p {p:+.2f} m, pitch {r.pitch:+.1f}, max {r.max_pitch:+.1f})')
    return r.stage, (end - t0) if end else None


def forward_runs(msgs, gap=0.3):
    """(start, end) of each stretch of forward commands (a climb_routine attempt), split where the
    command stops being forward for more than gap s (backing off, centring, standing)."""
    runs, start, last = [], None, None
    for t, kind, v in msgs:
        if kind != 'cmd':
            continue
        if v > 0.01:
            if start is None or t - last > gap:
                if start is not None:
                    runs.append((start, last))
                start = t
            last = t
    if start is not None:
        runs.append((start, last))
    return runs


def replay_attempts(path, cfg):
    """For a bag of climb_routine runs: every forward attempt, judged by the current decisions.
    The first attempt takes its snapshot from the detections before it; later ones are retries from
    the remembered riser, as in the routine. Prints what the current code would have done in each
    attempt, and what the robot did next in the bag (the code that ran then decided that)."""
    msgs = read(path)
    runs = forward_runs(msgs)
    if not runs:
        print('  no forward commands in this bag')
        return
    r = Routine(cfg, auto_climb=False)
    k, in_run, shown = 0, False, 1
    for t, kind, v in msgs:
        if kind == 'pose':
            r.on_pose(t, *v)
        elif kind == 'imu':
            r.on_imu(t, v)
        elif kind == 'det':
            r.on_detection(t, v)
        if k < len(runs) and not in_run and t >= runs[k][0]:
            if k == 0:
                r.step(t)
                r.begin_climb(t)
            else:                          # a retry: RETRY's own check starts the climb
                r.stage, r.stage_t = 'RETRY', t - cfg.retry_s
                r.retries += 1
                r.step(t)
            in_run = True
            if r.stage != CLIMB:
                for tt, text in r.events[shown:]:
                    print(f'  attempt {k + 1}  {tt - runs[0][0]:+6.2f} s  {text}')
                print(f'  attempt {k + 1}  -> the current code would have finished here')
                return
            continue
        if in_run:
            r.step(t)
            if r.stage != CLIMB or t >= runs[k][1] + 0.25:   # + a moment: the old code had just decided
                t0 = runs[0][0]
                for tt, text in r.events[shown:]:
                    print(f'  attempt {k + 1}  {tt - t0:+6.2f} s  {text}')
                shown = len(r.events)
                if r.stage == CLIMB:
                    p, _ = r.progress()
                    print(f'  attempt {k + 1}  {t - t0:+6.2f} s  (the robot stopped going forward here: '
                          f'p {p:+.2f} m, pitch {r.pitch:+.1f})')
                if r.stage in ('DONE', 'GAVE_UP', 'ABORTED'):
                    print(f'  attempt {k + 1}  -> the current code would have finished here')
                    return
                r.stage = 'RETRY'          # the robot backed off (old code): carry on with the next
                r.stage_t = t
                k += 1
                in_run = False
                if k >= len(runs):
                    return


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bags', nargs='+', help='bag folder, optionally :D (riser distance, m)')
    ap.add_argument('--speed', type=float, default=0.15)
    ap.add_argument('--step-speed', type=float, default=0.0)
    ap.add_argument('--top-speed', type=float, default=0.0)
    ap.add_argument('--max-turn', type=float, default=5.0,
                    help='deg; raise it for --align runs (the replay snapshot is from before the turn)')
    ap.add_argument('--old-stop', action='store_true',
                    help='the stop on top as before 29 Oct (FAST-LIO only, no levelling-off stop)')
    ap.add_argument('--attempts', action='store_true',
                    help='climb_routine bags: judge every forward attempt (retries), not just the first')
    a = ap.parse_args()
    for item in a.bags:
        path, _, d = item.partition(':')
        path = os.path.expanduser(path)
        print(f'== {os.path.basename(os.path.normpath(path))}' + (f' (riser {d} m from the tape)' if d else ''))
        cfg = Config(speed=a.speed, step_speed=a.step_speed, top_speed=a.top_speed)
        cfg.max_turn_deg = a.max_turn
        if a.old_stop:
            cfg.backup_k, cfg.level_off_peak = 0.0, 999.0
        if d:
            cfg.standoff_min = 0.3      # placed by tape, closer than the real routine allows
        if a.attempts:
            replay_attempts(path, cfg)
        else:
            replay(path, float(d) if d else None, cfg)


if __name__ == '__main__':
    sys.exit(main())
