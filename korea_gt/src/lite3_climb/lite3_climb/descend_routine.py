"""Go down the far side of the stairs: forwards, H-Step, slowly, judged by pitch (FAST-LIO is unreliable
going down). The decisions are in lite3_climb.descent (replayable on bags); this node adds the ROS
side, reusing climb_routine's sensor handling and safety stops.

Usage (robot-pc; stack running; robot standing LEVEL ON TOP of the stairs, facing the way down,
in lite3_auto with H-Step on):
  ros2 run lite3_climb descend_routine --down-speed 0.10
  ros2 run lite3_climb descend_routine --down-speed 0.10 --dry-run   # nothing that moves the robot
  ros2 run lite3_climb climb_routine --speed 0.15 --descend           # climb, then straight on down

Sequence: SETTLE (level 2 s, keeping the detector's views) -> SNAPSHOT_DOWN (a drop at the feet and
lower ground ahead = a staircase down; --check-only stops here) -> DESCEND -> DONE (level
again after the stairs + 1 s), then 3 s of zero speed while still watching.
Stops at once, and switches to manual mode, if: you press Enter or Ctrl-C, pitch outside
-55..+25 deg, |roll| > --max-roll, the IMU or odom goes silent, or the descent logic aborts (tipping
forwards, > 25 s on the stairs). Writes ~/climb_tests/<time>_descent_<label>.csv.
"""
import argparse
import csv
import math
import os
import sys
import time

import rclpy
from rclpy.signals import SignalHandlerOptions

from lite3_climb.descent import ABORTED, DONE, GAVE_UP, Config, Descent


def add_descent_args(ap):
    ap.add_argument('--down-speed', type=float, default=0.10, help='m/s down the stairs (max 0.2)')
    ap.add_argument('--down-min-pitch', type=float, default=-55.0,
                    help='safety stop below this pitch going down, deg (the logic aborts at -50)')
    ap.add_argument('--no-nose-down', action='store_true',
                    help='only start from level on top (default: a steady nose-down robot on top, front legs '
                         'already on the steps down, goes straight on without the drop check)')
    ap.add_argument('--drop-min', type=float, default=0.0,
                    help='m: smallest drop at the feet that counts as stairs down (0 = default 0.18; '
                         'the course lands on a raised module floor, read ~9 cm on 3 Nov)')
    ap.add_argument('--check-only', action='store_true',
                    help='settle, judge the staircase down (snapshot), then stop (never walks): staged testing')


def run_descent(node, a):
    if not 0 < a.down_speed <= 0.2:
        sys.exit('--down-speed must be in (0, 0.2] m/s')
    extra = {'hidden_drop_min': a.drop_min} if getattr(a, 'drop_min', 0.0) > 0 else {}
    d = Descent(Config(speed=a.down_speed, check_only=a.check_only, nose_down_ok=not a.no_nose_down, **extra,
                       max_down_pitch=max(a.down_min_pitch + 5.0, -60.0)))
    node.descent = d
    node.pitch_lo, node.pitch_hi = a.down_min_pitch, 25.0
    print(f'Descent at {a.down_speed:.2f} m/s' + ('   [DRY RUN]' if a.dry_run else ''), flush=True)
    rows, reason, shown = [], None, 0
    t0 = time.monotonic()
    while time.monotonic() - t0 < 120.0:
        now = time.monotonic()
        reason = node.safety()
        if reason:
            break
        vx, vy, wz = d.step(now)
        for _, text in d.events[shown:]:
            print(f'  {now - t0:5.1f} s  {text}', flush=True)
        shown = len(d.events)
        if d.stage in (DONE, GAVE_UP, ABORTED):
            break
        node.send(vx, vy, wz)
        _, pitch, roll = node.imu
        _, x, y, z, _ = node.odom
        q = d.progress()[0] if d.snapshot and d.pose else math.nan
        node.report('descent', d.stage, pitch, roll, q)
        rows.append((round(now - t0, 3), d.stage, round(vx, 3), round(pitch, 2), round(roll, 2),
                     round(x, 3), round(y, 3), round(z, 3), round(q, 3)))
        node.spin_for(0.05)
    else:
        reason = 'descent ran for 120 s'

    # Abort (manual mode) for a safety stop or ABORTED; GAVE_UP = still standing on top; DONE = down.
    abort = reason is not None or d.stage == ABORTED
    node.stop(abort=abort)
    settle_reason = None
    settle_end = time.monotonic() + a.settle
    while time.monotonic() < settle_end:
        node.send(0.0)
        why = node.safety()
        _, pitch, roll = node.imu
        _, x, y, z, _ = node.odom
        rows.append((round(time.monotonic() - t0, 3), 'SETTLE', 0.0, round(pitch, 2), round(roll, 2),
                     round(x, 3), round(y, 3), round(z, 3), math.nan))
        node.report('descent', 'SETTLE', pitch, roll, math.nan)
        if why and not abort and not settle_reason:
            settle_reason = why
            node.stop(abort=True)
        node.spin_for(0.05)

    os.makedirs(os.path.expanduser('~/climb_tests'), exist_ok=True)
    name = time.strftime('%Y%m%d_%H%M%S') + '_descent' + (f'_{a.label}' if a.label else '') + ('_dryrun' if a.dry_run else '')
    path = os.path.expanduser(f'~/climb_tests/{name}.csv')
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['t_s', 'stage', 'cmd_vx', 'pitch_up_deg', 'roll_deg', 'odom_x', 'odom_y', 'odom_z',
                    'past_bottom_edge_m'])
        w.writerows(rows)
    print()
    for t, text in d.events:
        print(f'  event: {text}')
    if reason:
        print(f'STOPPED: {reason}')
    if settle_reason:
        print(f'STOPPED while settling: {settle_reason}')
    print(f'Descent result: {d.stage}' + (f' ({d.reason})' if d.reason else '') + f'. Log: {path}')
    print('Next: lite3_manual if you have not already.')
    return {'descent': d.stage, 'reason': reason or settle_reason or d.reason, 'stopped': bool(reason or settle_reason)}


def main():
    from lite3_climb.climb_routine import ClimbRoutine
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--max-roll', type=float, default=20.0)
    ap.add_argument('--settle', type=float, default=3.0, help='s of watching after zero speed')
    ap.add_argument('--imu-topic', default='/imu/data')
    ap.add_argument('--cmd-topic', default='/cmd_vel')
    ap.add_argument('--dry-run', action='store_true', help='publish on /cmd_vel_dryrun, no /simple_cmd')
    ap.add_argument('--label', default='')
    ap.add_argument('--yes', action='store_true', help=argparse.SUPPRESS)  # automated tests only
    add_descent_args(ap)
    a = ap.parse_args([x for x in sys.argv[1:] if not x.startswith('--ros-args')])
    a.descend_only, a.speed, a.steer, a.max_pitch = True, 0.1, False, 90.0
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)   # Ctrl-C: see climb_routine.main
    node = ClimbRoutine(a)
    try:
        node.spin_for(1.0)      # 14 Nov: was 2.0 (10+ Hz topics)
        if node.imu is None:
            sys.exit(f'No IMU data on {a.imu_topic} for 1 s: not starting.')
        if node.odom is None:
            sys.exit('No /odom for 2 s: start the stack (korea_gt_bringup stack.launch.py). Not starting.')
        if node.det_t is None:
            sys.exit('No /step_detector/detection for 2 s: start the stack. Not starting.')
        listeners = node.count_subscribers(node.cmd_topic)
        if not a.dry_run and listeners == 0:
            sys.exit(f'Nothing subscribes to {node.cmd_topic}: the robot would not hear us. Not starting.')
        if not a.dry_run and node.simple_pub is None:
            sys.exit('Cannot send the manual-mode stop: source ~/lite3_ws/install/setup.bash first. Not starting.')
        _, pitch, roll = node.imu
        print(f'IMU ok: pitch {pitch:+.1f}, roll {roll:+.1f} deg. Odom ok. Detector ok.')
        if not a.yes:
            print('\nChecklist: robot standing level on top, facing the way down, in lite3_auto with '
                  'H-Step; spotter beside the stairs.\nDuring the run: press Enter to STOP (sends manual mode).')
            if input("Type 'go' + Enter to start, anything else cancels: ").strip().lower() != 'go':
                print('Cancelled, nothing sent.')
                return
            for n in (3, 2, 1):
                print(f'  {n}...')
                node.spin_for(1.0)
        node.spin_for(0.2)
        run_descent(node, a)
    except KeyboardInterrupt:
        print('\nCtrl-C: stopping')
        node.stop(abort=True)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
