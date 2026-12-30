"""Where did the front feet land, relative to the start line and to the first riser?

Usage (laptop or robot-pc, after sourcing ROS + ~/korea_gt/install/setup.bash):
  python3 foot_timing.py <bag> [<bag> ...] --check     # robot standing still: is the leg model right?
  python3 foot_timing.py <bag> [<bag> ...]             # each climb_test run in the bags

Needs /joint_states and /odom in the bag (+ /cmd_vel to find the runs, and /step_detector/detection
for the riser). Foot positions come from lite3_climb.feet (leg angles + leg lengths), placed in odom
with the FAST-LIO pose. Touchdowns are found from each foot's height in base_link.

For every run it prints the front feet's touchdowns as "s" = metres along the robot's heading from
where base_link stood when the run started, and, if the step detector saw the stairs before the
run, "to riser" = how far short of the first riser each foot landed. With several runs from the same
standstill start it also prints how repeatable the n-th front-foot touchdown is (spread in cm):
small spread = the feet reach the riser the same way every time.
"""
import argparse
import json
import math
import os
import sys

os.environ.setdefault('ROS_DOMAIN_ID', '99')

import numpy as np
import rosbag2_py
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.serialization import deserialize_message
from scipy.spatial.transform import Rotation, Slerp
from sensor_msgs.msg import JointState
from std_msgs.msg import String

from lite3_climb.feet import LEGS, feet_from_joint_state, touchdowns

FRONT = ('FL', 'FR')


def read(path):
    storage = 'mcap' if any(f.endswith('.mcap') for f in os.listdir(path)) else 'sqlite3'
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=path, storage_id=storage), rosbag2_py.ConverterOptions('', ''))
    js, od, cmd, det = [], [], [], []
    while r.has_next():
        topic, data, t = r.read_next()
        t *= 1e-9
        if topic == '/joint_states':
            m = deserialize_message(data, JointState)
            f = feet_from_joint_state(m.name, m.position)
            js.append((t, np.array([f[leg] for leg in LEGS])))
        elif topic == '/odom':
            p = deserialize_message(data, Odometry).pose.pose
            od.append((t, (p.position.x, p.position.y, p.position.z),
                       (p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w)))
        elif topic == '/cmd_vel':
            cmd.append((t, deserialize_message(data, Twist).linear.x))
        elif topic == '/step_detector/detection':
            det.append((t, json.loads(deserialize_message(data, String).data)))
    return js, od, cmd, det


class Pose:
    """base_link pose in odom at any time, interpolated from /odom."""

    def __init__(self, od):
        self.t = np.array([o[0] for o in od])
        self.p = np.array([o[1] for o in od])
        self.slerp = Slerp(self.t, Rotation.from_quat([o[2] for o in od]))

    def at(self, t):
        t = np.clip(t, self.t[0], self.t[-1])
        p = np.stack([np.interp(t, self.t, self.p[:, k]) for k in range(3)], axis=-1)
        return p, self.slerp(t)


def runs_of(cmd):
    """(start, end) of each stretch of forward commands, split at gaps over 3 s."""
    t = np.array([c[0] for c in cmd if c[1] > 0.01])
    if not len(t):
        return []
    cut = np.where(np.diff(t) > 3.0)[0]
    starts, ends = np.r_[t[0], t[cut + 1]], np.r_[t[cut], t[-1]]
    return list(zip(starts, ends))


def check(js):
    feet = np.array([f for _, f in js])
    print(f'  {len(js)} joint states. Mean foot position in base_link (x forward, y left, z up), cm:')
    for i, leg in enumerate(LEGS):
        m, s = 100 * feet[:, i].mean(0), 100 * feet[:, i].std(0)
        print(f'    {leg}: x {m[0]:+6.1f}  y {m[1]:+6.1f}  z {m[2]:+6.1f}   (spread {s.max():.1f})')
    ok = (np.all(np.abs(np.abs(feet[:, :, 0].mean(0)) - 0.17) < 0.08)
          and np.all((feet[:, :, 2].mean(0) < -0.22) & (feet[:, :, 2].mean(0) > -0.40)))
    print('  ' + ('looks right: feet ~0.17 m ahead/behind and below base_link' if ok else
                  'DOES NOT look right: check the joint names / signs in lite3_climb/feet.py'))
    return ok


def analyse_run(js, pose, det, t0, t1, settle=3.0):
    sel = [(t, f) for t, f in js if t0 - 0.5 <= t <= t1 + settle]
    if len(sel) < 20:
        return None
    t = np.array([s[0] for s in sel])
    feet_b = np.array([s[1] for s in sel])                         # (n, 4, 3) in base_link
    p, R = pose.at(t)
    feet_w = np.einsum('nij,nkj->nki', R.as_matrix(), feet_b) + p[:, None, :]
    p0, R0 = pose.at(np.array([t0]))
    yaw0 = R0.as_euler('zyx')[0][0]
    head = np.array([math.cos(yaw0), math.sin(yaw0), 0.0])
    s = (feet_w - p0[0]) @ head                                    # along the start heading

    riser = None
    before = [d for d in det if d[0] < t0]
    if before:
        td, d = before[-1]
        ups = [e for e in d['edges'] if e['kind'] == 'up' and e['distance'] is not None
               and not e.get('via_gap')]       # a HIDDEN step has no real distance
        if ups:
            pd, Rd = pose.at(np.array([td]))
            yd = Rd.as_euler('zyx')[0][0] + math.radians(d.get('corridor_turn_deg') or 0.0)
            pt = pd[0] + ups[0]['distance'] * np.array([math.cos(yd), math.sin(yd), 0.0])
            riser = float((pt - p0[0]) @ head)

    out = {'riser': riser, 'hz': (len(t) - 1) / (t[-1] - t[0]), 'feet': {}}
    for i, leg in enumerate(LEGS):
        idx = touchdowns(t, feet_b[:, i, 2])
        out['feet'][leg] = [(t[k] - t0, s[k, i]) for k in idx if t[k] >= t0 - 0.2]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bags', nargs='+')
    ap.add_argument('--check', action='store_true', help='standing still: print mean foot positions')
    ap.add_argument('--show', type=int, default=6, help='front-foot touchdowns to show per run')
    a = ap.parse_args()

    results = []
    for path in a.bags:
        path = os.path.expanduser(path)
        js, od, cmd, det = read(path)
        print(f'== {os.path.basename(os.path.normpath(path))}')
        if not js:
            print('  no /joint_states in this bag: record it (see HANDOFF, foot-timing test)')
            continue
        if a.check:
            check(js)
            continue
        if len(od) < 2:
            print('  no /odom: start FAST-LIO before recording')
            continue
        pose = Pose(od)
        for n, (t0, t1) in enumerate(runs_of(cmd), 1):
            r = analyse_run(js, pose, det, t0, t1)
            if r is None:
                print(f'  run {n}: too few joint states')
                continue
            results.append(r)
            riser = r['riser']
            print(f'  run {n}: {t1 - t0:.1f} s of driving, joint states {r["hz"]:.0f} Hz'
                  + (f', first riser at s = {riser:.3f} m' if riser is not None else ', no riser seen'))
            for leg in FRONT:
                cells = []
                for tt, ss in r['feet'][leg][:a.show]:
                    cells.append(f'{tt:4.2f}s s={ss:+.3f}' + (f' ({100 * (riser - ss):+5.1f} cm to riser)'
                                                             if riser is not None else ''))
                print(f'    {leg} touchdowns: ' + ('; '.join(cells) if cells else 'none found'))

    if len(results) > 1:
        to_riser = all(r['riser'] is not None for r in results)
        what = 'distance short of the riser' if to_riser else 's from the start position'
        print(f'\nRepeatability across runs (same standstill start): n-th touchdown after the start, {what}')
        for leg in FRONT:
            seqs = [[(r['riser'] - ss) if to_riser else ss for tt, ss in r['feet'][leg] if tt > 0.0]
                    for r in results]
            k = min(len(q) for q in seqs)
            for i in range(min(k, a.show)):
                v = np.array([q[i] for q in seqs])
                print(f'  {leg} #{i + 1}: mean {100 * v.mean():+.1f} cm, spread (max - min) {100 * np.ptp(v):.1f} cm')


if __name__ == '__main__':
    sys.exit(main())
