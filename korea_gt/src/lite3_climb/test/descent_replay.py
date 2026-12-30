"""Replay recordings through the descent routine's decisions (lite3_climb.descent).

Usage (after sourcing ROS + ~/korea_gt/install/setup.bash):
  python3 descent_replay.py snapshot ~/bags/top_still
      Re-runs the mapper + step detector on the bag (lite3_step_detector/test/step_eval.py) and
      prints what SNAPSHOT_DOWN decides from the views while level on top, for every window of
      level_keep views (like the last ones of SETTLE).
  python3 descent_replay.py descend ~/bags/climb_teleop --start 18 --bottom 2.15,2.25,2.35
      Starts DESCEND at --start s into the bag with the bottom edge put by hand at each odom x in
      --bottom (no snapshot was possible in that bag), and prints the decisions along the recorded
      hand-driven descent: on the stairs, stalls, aborts, where DONE would have fired.
"""
import argparse
import math
import os
import sys

os.environ.setdefault('ROS_DOMAIN_ID', '99')

import rosbag2_py
from nav_msgs.msg import Odometry
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Imu

from lite3_climb.climb_test import tilt_from_imu
from lite3_climb.descent import DESCEND, Config, Descent
from lite3_climb.riser_distance import yaw_of

HERE = os.path.dirname(os.path.abspath(__file__))


def snapshot(bag, every):
    sys.path.insert(0, os.path.join(HERE, '..', '..', 'lite3_step_detector', 'test'))
    import rclpy
    import step_eval
    from lite3_step_detector.detector import Config as DetConfig
    rows = step_eval.run(os.path.expanduser(bag), every, DetConfig())
    if rclpy.ok():
        rclpy.shutdown()
    level = []
    cfg = Config()
    for t, (x, y, yaw, z, pitch_down), det in rows:
        if abs(pitch_down) < cfg.level_pitch:
            level.append((t, det.to_dict(), (t, x, y, yaw)))
        pose = (t, x, y, yaw)
    print(f'{bag}: {len(rows)} detector runs, {len(level)} level')
    d = Descent(cfg)
    d.pose = pose
    win = cfg.level_keep
    whys = [d.take_snapshot(rows[-1][0], level[i:i + win])
            for i in range(0, max(1, len(level) - win + 1), max(1, win // 2))]
    ok = sum(w is None for w in whys)
    print(f'  {ok} of {len(whys)} windows say go' + (f'; e.g. refuses: {next(w for w in whys if w)}'
                                                     if ok < len(whys) else ''))
    if d.snapshot:
        s = d.snapshot
        print(f'    {s["steps_seen"]}; bottom edge {s["dist"]:.2f} m ahead ({s["views"]} views), '
              f'turn {s["turn_deg"]:+.1f} deg')


def read(bag):
    path = os.path.expanduser(bag)
    storage = 'mcap' if any(f.endswith('.mcap') for f in os.listdir(path)) else 'sqlite3'
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=path, storage_id=storage), rosbag2_py.ConverterOptions('', ''))
    out = []
    while r.has_next():
        topic, data, t = r.read_next()
        t *= 1e-9
        if topic == '/imu/data':
            pitch, roll, _ = tilt_from_imu(deserialize_message(data, Imu))
            out.append((t, 'imu', (pitch, roll)))
        elif topic == '/odom':
            p = deserialize_message(data, Odometry).pose.pose
            out.append((t, 'pose', (p.position.x, p.position.y, yaw_of(p.orientation), p.position.z)))
    return out


def descend(bag, start, bottoms):
    msgs = read(bag)
    t0 = msgs[0][0]
    for bx in bottoms:
        d = Descent(Config(), start=DESCEND)
        started = False
        pmin, qmax = 0.0, -9.0
        for t, kind, v in msgs:
            if t - t0 < start:
                if kind == 'pose':
                    last = v
                continue
            if not started:
                x, y, yaw, z = last
                d.pose = (t, x, y, yaw)
                d.snapshot = {'bottom': (bx, y), 'normal': (math.cos(yaw), math.sin(yaw)), 'start': (x, y)}
                started = True
                d.step(t)
                print(f'== bottom edge put at odom x {bx:+.2f}: descent starts at x {x:+.2f} '
                      f'(q {(x - bx) * math.cos(yaw):+.2f} m), yaw {math.degrees(yaw):+.1f} deg')
            if kind == 'imu':
                d.on_imu(t, *v)
                pmin = min(pmin, v[0])
            else:
                d.on_pose(t, *v)
            d.step(t)
            if d.pose is not None and d.snapshot:
                qmax = max(qmax, d.progress()[0])
            if d.stage not in (DESCEND,):
                break
        shown = 1
        for t, e in d.events[shown:]:
            print(f'   {t - t0:6.2f} s  {e}')
        if d.stage == DESCEND:
            print(f'   (bag ends still descending: q max {qmax:+.2f} m)')
        print(f'   lowest pitch {pmin:+.1f} deg')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['snapshot', 'descend'])
    ap.add_argument('bag')
    ap.add_argument('--every', type=float, default=0.25, help='snapshot: s between detector runs')
    ap.add_argument('--start', type=float, default=18.0, help='descend: s into the bag')
    ap.add_argument('--bottom', default='2.25', help='descend: odom x of the bottom edge, comma list')
    a = ap.parse_args()
    if a.mode == 'snapshot':
        snapshot(a.bag, a.every)
    else:
        descend(a.bag, a.start, [float(b) for b in a.bottom.split(',')])


if __name__ == '__main__':
    main()
