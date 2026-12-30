"""What the align loop would decide at the snapshots of recorded runs (bags of `climb_routine
--align` / bt_run_*), and how far off square and centre the recorded robot really started its climb.

Usage (after sourcing ROS + ~/korea_gt/install/setup.bash):
  python3 align_replay.py ~/bags/full_pre7 ~/bags/bt_run_1 ...

The bag's robot was driven by the code of that day, so only the routine's FIRST align decision is a
fair comparison (after it the recorded robot moved differently). The second part reads the
detector's own angle and centre in the 2 s before the recorded robot started to climb (first
forward command after its last turn / sidestep): what it actually climbed from.
"""
import argparse
import math
import os
import sys

os.environ.setdefault('ROS_DOMAIN_ID', '99')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from routine_replay import read  # noqa: E402

from lite3_climb.routine import CLIMB, Config, Routine  # noqa: E402


def med(v):
    v = sorted(v)
    return v[len(v) // 2] if v else math.nan


def first_decision(msgs):
    """Start where the recorded routine started (its first /cmd_vel), like it did."""
    r = Routine(Config(align=True, approach=True))
    t0 = next((t for t, k, v in msgs if k == 'cmd'), msgs[0][0])
    for t, kind, v in msgs:
        if t < t0:
            continue
        if kind == 'pose':
            r.on_pose(t, *v)
        elif kind == 'imu':
            r.on_imu(t, v)
        elif kind == 'det':
            r.on_detection(t, v)
        r.step(t)
        for te, e in r.events:
            if ': align 1:' in e or e.startswith('CLIMB:') or e.startswith('GAVE_UP'):
                return te - t0, e
    return None, 'no decision in the bag'


def climb_start(msgs, path):
    """(t, square, centre) the recorded robot started climbing from: the 2 s before its first
    forward command after the last turn / sidestep, before it tilted up onto the stairs."""
    from routine_replay import read_twist
    tw = read_twist(path)
    up = next((t for t, k, v in msgs if k == 'imu' and v > 10.0), None)
    if up is None:
        return None
    last_move = max((t for t, vx, vy, wz in tw if t < up and (abs(vy) > 0.005 or abs(wz) > 0.01)), default=None)
    start = next((t for t, vx, vy, wz in tw if t < up and vx > 0.01 and (last_move is None or t > last_move)), None)
    if start is None:
        return None
    dets = [v for t, k, v in msgs if k == 'det' and start - 2.0 <= t <= start]
    sq = [d.get('yaw_to_square_deg') for d in dets if d.get('yaw_to_square_deg') is not None]
    ce = [d.get('stairs_centre') for d in dets if d.get('stairs_centre') is not None]
    t0 = next((t for t, k, v in msgs if k == 'cmd'), msgs[0][0])
    return start - t0, med(sq), med(ce)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bags', nargs='+')
    a = ap.parse_args()
    for bag in a.bags:
        msgs = read(os.path.expanduser(bag))
        t, e = first_decision(msgs)
        cs = climb_start(msgs, os.path.expanduser(bag))
        print(f'== {os.path.basename(bag.rstrip("/"))}')
        print(f'   new align, first decision: {e}' + (f' (at {t:.1f} s)' if t is not None else ''))
        if cs:
            print(f'   recorded robot started climbing at {cs[0]:.1f} s: {cs[1]:+.1f} deg off square, '
                  f'stairs centre {100 * cs[2]:+.0f} cm')


if __name__ == '__main__':
    main()
