"""Climb the stairs with feedback: snapshot from ~1 m, climb, back off at the bottom if it hesitates
or slides, stop on top by position. The decisions are in lite3_climb.routine (replayable on bags);
this node adds the ROS side and climb_test's safety stops.

Usage (robot-pc; FAST-LIO, mapper and step detector running; robot standing square to the stairs
0.8-1.2 m from the first riser, in lite3_auto):
  ros2 run lite3_climb climb_routine --speed 0.15
  ros2 run lite3_climb climb_routine --speed 0.15 --dry-run   # sends nothing that moves the robot

It sends the H-Step code (0x21010407) itself (not with --dry-run or --no-gait), then:
  SNAPSHOT 2 s standing -> CLIMB -> on top: DONE, then 3 s of zero speed while still watching.
  Hesitation / sideways slide at the bottom -> walk back 0.2 m, new snapshot, retry (max 2).
With --descend, after DONE on top it goes straight on with the descent (descend_routine.py):
  settle level -> check the drop ahead (snapshot) -> walk down by pitch -> done at the bottom.
Stops at once, and switches to manual mode, if: you press Enter or Ctrl-C, |pitch| > --max-pitch,
|roll| > --max-roll, the IMU or odom goes silent, or it's on the stairs for 10 s without reaching the
top. Writes ~/climb_tests/<time>_routine_<label>.csv.
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Imu
from std_msgs.msg import String

from lite3_climb.climb_test import MANUAL_CODE, SIMPLE_QOS, key_pressed, tilt_from_imu
from lite3_climb.riser_distance import yaw_of
from lite3_climb.routine import ABORTED, BACK_OFF, CLIMB, DONE, GAVE_UP, SNAPSHOT, Config, Routine

HSTEP_CODE = 0x21010407     # RUG H-Step, confirmed on Robot 3 on 27 Oct (HANDOFF §0.6 Step B2)


class ClimbRoutine(Node):
    def __init__(self, a):
        super().__init__('climb_routine')
        self.a = a
        self.cmd_topic = '/cmd_vel_dryrun' if a.dry_run else a.cmd_topic
        self.cmd_pub = self.create_publisher(Twist, self.cmd_topic, 10)
        self.simple_pub = None
        if not a.dry_run:
            try:
                from transfer_interfaces.msg import MotionSimpleCMD
                self.MotionSimpleCMD = MotionSimpleCMD
                self.simple_pub = self.create_publisher(MotionSimpleCMD, '/simple_cmd', SIMPLE_QOS)
            except ImportError:
                self.get_logger().warn('transfer_interfaces not found (source ~/lite3_ws/install/'
                                       'setup.bash): no H-Step code, no automatic manual mode')
        self.configure(a)
        self.imu = None           # (receive time, pitch, roll)
        self.odom = None          # (receive time, x, y, z, yaw)
        self.det_t = None
        self.create_subscription(Imu, a.imu_topic, self.on_imu, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(String, '/step_detector/detection', self.on_det, 10)
        # Hooks for running it from an action (climb_action_server); the terminal use leaves them be.
        self.use_keyboard = True           # Enter stops the run
        self.stop_request = None           # callable -> reason to stop at once (e.g. cancelled), or None
        self.progress_cb = None            # callable(phase, stage, pitch, roll, progress_m)

    def configure(self, a):
        """Fresh routine state for a run with these arguments (the action server reuses one node, so
        its subscriptions stay up between goals). The /cmd_vel topic is fixed when the node is made."""
        self.a = a
        self.routine = None if getattr(a, 'descend_only', False) else Routine(Config(
            speed=a.speed, steer=a.steer, align=getattr(a, 'align', False),
            approach=not getattr(a, 'no_approach', False), step_speed=getattr(a, 'step_speed', 0.0),
            top_speed=getattr(a, 'top_speed', 0.0),
            standoff_min=getattr(a, 'standoff_min', None) or Config.standoff_min,
            max_retries=Config.max_retries if getattr(a, 'max_retries', None) is None
            else a.max_retries))
        self.descent = None                # set by descend_routine.run_descent
        self.pitch_lo, self.pitch_hi = -a.max_pitch, a.max_pitch

    def report(self, phase, stage, pitch, roll, progress):
        if self.progress_cb:
            self.progress_cb(phase, stage, pitch, roll, progress)

    def on_imu(self, msg):
        pitch, roll, _ = tilt_from_imu(msg)
        self.imu = (time.monotonic(), pitch, roll)
        if self.routine:
            self.routine.on_imu(time.monotonic(), pitch)
        if self.descent:
            self.descent.on_imu(time.monotonic(), pitch, roll)

    def on_odom(self, msg):
        p = msg.pose.pose
        self.odom = (time.monotonic(), p.position.x, p.position.y, p.position.z, yaw_of(p.orientation))
        if self.routine:
            self.routine.on_pose(time.monotonic(), p.position.x, p.position.y, yaw_of(p.orientation))
        if self.descent:
            self.descent.on_pose(time.monotonic(), p.position.x, p.position.y, yaw_of(p.orientation), p.position.z)

    def on_det(self, msg):
        self.det_t = time.monotonic()
        det = json.loads(msg.data)
        if self.routine:
            self.routine.on_detection(time.monotonic(), det)
        if self.descent:
            self.descent.on_detection(time.monotonic(), det)

    def spin_for(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.01)

    def send(self, vx, vy=0.0, wz=0.0):
        t = Twist()
        t.linear.x, t.linear.y, t.angular.z = float(vx), float(vy), float(wz)
        self.cmd_pub.publish(t)

    def simple(self, code, times=3, gap=0.1, value=0):
        if self.simple_pub is None:
            return
        for _ in range(times):
            self.simple_pub.publish(self.MotionSimpleCMD(cmd_code=code, size=int(value), type=0))
            self.spin_for(gap)

    def send_gait(self, code=None):
        """Send a gait code (default H-Step) so that it actually arrives. On 27 Oct a single message
        sent as soon as the course bridge appeared never reached the robot side (domain 63): the
        bridge links /simple_cmd on demand and its robot-side half needs a moment to connect.
        So: wait for the bridge, wait 1.5 s more, then send 3 times 0.5 s apart.
        Returns the number of listeners seen (0 = nobody would hear it)."""
        code = HSTEP_CODE if code is None else code
        waited = 0.0
        while self.count_subscribers('/simple_cmd') == 0 and waited < 3.0:
            self.spin_for(0.1)
            waited += 0.1
        listeners = self.count_subscribers('/simple_cmd')
        if listeners == 0:
            return 0
        if waited > 0.0:
            self.spin_for(1.5)      # the bridge just appeared: its robot side needs a moment
        self.simple(code, times=3, gap=0.5)   # 3 sends 0.5 s apart kept (27 Oct: one was lost)
        return listeners

    def stop(self, abort):
        for _ in range(20):                    # 1 s of zero speed
            self.send(0.0)
            self.spin_for(0.05)
        if abort:
            self.simple(MANUAL_CODE)
            if self.simple_pub is not None:
                print('>>> sent manual mode (like lite3_manual). Check the robot.')

    def safety(self):
        """Reason to stop at once, or None (climb_test's checks plus odom)."""
        if self.use_keyboard and key_pressed():
            return 'operator pressed Enter'
        if self.stop_request:
            why = self.stop_request()
            if why:
                return why
        now = time.monotonic()
        imu_t, pitch, roll = self.imu
        if now - imu_t > 0.5:
            return 'IMU silent for 0.5 s'
        if now - self.odom[0] > 0.5:
            return 'odom (FAST-LIO) silent for 0.5 s'
        if not self.pitch_lo <= pitch <= self.pitch_hi:
            return f'pitch {pitch:+.1f} deg outside {self.pitch_lo:+.0f}..{self.pitch_hi:+.0f} deg'
        if abs(roll) > self.a.max_roll:
            return f'roll {roll:+.1f} deg over the {self.a.max_roll} deg limit'
        return None


def make_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--speed', type=float, required=True, help='climbing speed, m/s (max 0.3)')
    ap.add_argument('--max-pitch', type=float, default=55.0)   # H-Step climbs peak at 38-46 deg (29 Oct)
    ap.add_argument('--max-roll', type=float, default=20.0)
    ap.add_argument('--settle', type=float, default=3.0, help='s of watching after zero speed')
    ap.add_argument('--top-settle', type=float, default=0.5,
                    help='with --descend after DONE: s of watching before the descent starts (its own '
                         'SETTLE then needs 2 s level, so a robot that is still moving is caught there)')
    ap.add_argument('--steer', action='store_true',
                    help='hold heading and line with angular.z / linear.y (not yet tested on the robot)')
    ap.add_argument('--no-gait', action='store_true', help="don't send the H-Step code")
    ap.add_argument('--align', action='store_true',
                    help='turn square and sidestep onto the stairs\' centre before climbing (needs angular.z / '
                         'linear.y to work on the robot)')
    ap.add_argument('--no-approach', action='store_true',
                    help='climb from where it stands (0.6-1.4 m) instead of walking to 1.0 m first '
                         '(forwards from 1.2-2.0 m, backwards from 0.6-0.8 m)')
    ap.add_argument('--standoff-min', type=float, default=None,
                    help='m, closest first riser to start from (default 0.6; the tile executor '
                         'climbs from ~0.45 m with --no-approach when a wall is right behind)')
    ap.add_argument('--max-retries', type=int, default=None,
                    help='back-off retries (default 2; 0 with a wall right behind the robot)')
    ap.add_argument('--step-speed', type=float, default=0.0,
                    help='m/s from 0.35 m before the first riser (0 = same as --speed)')
    ap.add_argument('--top-speed', type=float, default=0.0,
                    help='m/s once on the stairs and 0.30 m past the first riser (0 = same as --speed)')
    ap.add_argument('--imu-topic', default='/imu/data')
    ap.add_argument('--cmd-topic', default='/cmd_vel')
    ap.add_argument('--dry-run', action='store_true', help='publish on /cmd_vel_dryrun, no /simple_cmd')
    ap.add_argument('--label', default='')
    ap.add_argument('--yes', action='store_true', help=argparse.SUPPRESS)  # automated tests only
    ap.add_argument('--descend', action='store_true', help='after DONE on top, go straight on with the descent')
    from lite3_climb.descend_routine import add_descent_args
    add_descent_args(ap)
    return ap


def check_args(a):
    """Reason the arguments are not allowed, or None."""
    vmax = 0.3 + 1e-6                 # the action's float32 makes 0.3 into 0.30000001
    if not 0 < a.speed <= vmax or not 0 <= a.settle <= 10 or not 0 <= a.top_settle <= 10 \
            or not 0 <= a.step_speed <= vmax or not 0 <= a.top_speed <= vmax:
        return 'speeds must be in (0, 0.3] m/s and settle in [0, 10] s'
    return None


def main():
    a = make_parser().parse_args([x for x in sys.argv[1:] if not x.startswith('--ros-args')])
    why = check_args(a)
    if why:
        sys.exit(why)
    # Our own Ctrl-C: rclpy's handler would shut ROS down first, and the stop + manual mode below
    # could no longer be sent (5 Nov fake-world test)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = ClimbRoutine(a)
    try:
        run(node, a)
    except KeyboardInterrupt:
        print('\nCtrl-C: stopping')
        node.stop(abort=True)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def run(node, a):
    """The whole run. Returns {'climb': stage, 'descent': stage or '', 'reason': why it stopped or
    gave up, 'stopped': True if a safety stop / Enter / cancel ended it}; refusals before starting
    raise SystemExit with the reason (the terminal prints it)."""
    r = node.routine
    print(f'Climbing routine at {a.speed:.2f} m/s' + ('   [DRY RUN: nothing goes to the robot]' if a.dry_run else ''))
    node.spin_for(1.0)          # 14 Nov: was 2.0; IMU, odom and detector run at 10+ Hz (10x margin)
    if node.imu is None:
        sys.exit(f'No IMU data on {a.imu_topic} for 1 s: not starting.')
    if node.odom is None:
        sys.exit('No /odom for 1 s: start FAST-LIO (lite3_bringup) first. Not starting.')
    if node.det_t is None:
        sys.exit('No /step_detector/detection for 1 s: start the mapper and step detector. Not starting.')
    listeners = node.count_subscribers(node.cmd_topic)
    if not a.dry_run and listeners == 0:
        sys.exit(f'Nothing subscribes to {node.cmd_topic}: the robot would not hear us. Not starting.')
    _, pitch, roll = node.imu
    print(f'IMU ok: pitch {pitch:+.1f}, roll {roll:+.1f} deg. Odom ok. Detector ok. '
          f'{node.cmd_topic} listeners: {listeners}.')
    if not a.yes:
        print('\nChecklist: robot standing 0.8-1.2 m (up to 2 m: it walks closer) from the first riser, '
              'square and centred (or --align), in '
              'lite3_auto; spotter beside the stairs; other group not controlling.\n'
              'During the run: press Enter to STOP (sends manual mode).')
        if input("Type 'go' + Enter to start, anything else cancels: ").strip().lower() != 'go':
            print('Cancelled, nothing sent.')
            return {'climb': '', 'descent': '', 'reason': 'cancelled at the go prompt', 'stopped': False}
        for n in (3, 2, 1):    # also reads the sensors again: nothing was read while waiting for 'go'
            print(f'  {n}...')
            node.spin_for(1.0)
    node.spin_for(0.2)
    if node.imu is None or time.monotonic() - node.imu[0] > 0.5 or time.monotonic() - node.odom[0] > 0.5:
        sys.exit('IMU or odom stopped arriving while waiting to start: not starting.')
    if not a.no_gait and not a.dry_run:
        if node.simple_pub is None:
            sys.exit('Cannot send the H-Step code: source ~/lite3_ws/install/setup.bash first. Not starting.')
        print('Sending H-Step (0x21010407): waiting for the bridge, then 3 times 0.5 s apart...', flush=True)
        listeners = node.send_gait()
        if listeners == 0:
            sys.exit('Nothing listens on /simple_cmd: the robot would not get the gait. Not starting.')
        print(f'  sent 3x, /simple_cmd listeners: {listeners}', flush=True)
        node.spin_for(1.0)          # the gait change (was 1.5)
        print('  -> check by eye that it is high-stepping now; if not, press Enter to stop.', flush=True)

    rows, reason, shown = [], None, len(r.events)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 90.0:
        now = time.monotonic()
        reason = node.safety()
        if reason:
            break
        vx, vy, wz = r.step(now)
        for _, text in r.events[shown:]:
            print(f'  {now - t0:5.1f} s  {text}', flush=True)
        shown = len(r.events)
        if r.stage in (DONE, GAVE_UP, ABORTED):
            break
        node.send(vx, vy, wz)
        _, pitch, roll = node.imu
        p, lat = r.progress() if r.mem.riser is not None and r.mem.pose is not None else (math.nan, math.nan)
        node.report('climb', r.stage, pitch, roll, p)
        _, x, y, z, _ = node.odom
        rows.append((round(now - t0, 3), r.stage, round(vx, 3), round(vy, 3), round(wz, 3), round(pitch, 2),
                     round(roll, 2), round(x, 3), round(y, 3), round(z, 3), round(p, 3), round(lat, 3),
                     round(r.backup_p, 3) if r.backup_p is not None and r.committed else math.nan))
        node.spin_for(0.05)
    else:
        reason = 'routine ran for 90 s'

    # Stop. Abort (manual mode) for a safety stop or a timeout on the stairs; not for a refusal at
    # the bottom (GAVE_UP: standing on the floor) or a normal finish (DONE).
    abort = reason is not None or r.stage == ABORTED
    node.stop(abort=abort)
    settle_reason = None
    # Going straight on down: the descent's SETTLE (level for 2 s) does the same watching, so only a
    # short wait here (29 Oct: 3 s here + 2 s there = 6.3 s standing still on top, already level).
    going_down = a.descend and r.stage == DONE and not reason
    settle_end = time.monotonic() + (a.top_settle if going_down else a.settle)
    while time.monotonic() < settle_end:         # H-Step coasts ~5 cm: keep watching
        node.send(0.0)
        why = node.safety()
        _, pitch, roll = node.imu
        _, x, y, z, _ = node.odom
        rows.append((round(time.monotonic() - t0, 3), 'SETTLE', 0.0, 0.0, 0.0, round(pitch, 2),
                     round(roll, 2), round(x, 3), round(y, 3), round(z, 3), math.nan, math.nan, math.nan))
        node.report('climb', 'SETTLE', pitch, roll, math.nan)
        if why and not abort and not settle_reason:
            settle_reason = why
            node.stop(abort=True)
        node.spin_for(0.05)

    os.makedirs(os.path.expanduser('~/climb_tests'), exist_ok=True)
    name = time.strftime('%Y%m%d_%H%M%S') + '_routine' + (f'_{a.label}' if a.label else '') + ('_dryrun' if a.dry_run else '')
    path = os.path.expanduser(f'~/climb_tests/{name}.csv')
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['t_s', 'stage', 'cmd_vx', 'cmd_vy', 'cmd_wz', 'pitch_up_deg', 'roll_deg',
                    'odom_x', 'odom_y', 'odom_z', 'past_riser_m', 'sideways_m', 'backup_p_m'])
        w.writerows(rows)
    print()
    for t, text in r.events:
        print(f'  event: {text}')
    if reason:
        print(f'STOPPED: {reason}')
    if settle_reason:
        print(f'STOPPED while settling: {settle_reason}')
    print(f'Result: {r.stage}' + (f' ({r.reason})' if r.reason else '') + f'. Log: {path}')
    result = {'climb': r.stage, 'descent': '', 'reason': reason or settle_reason or r.reason,
              'stopped': bool(reason or settle_reason)}
    if a.descend and r.stage == DONE and not reason and not settle_reason:
        from lite3_climb.descend_routine import run_descent
        print('\n=== On top: going on with the descent ===', flush=True)
        d = run_descent(node, a)
        result.update(descent=d['descent'], reason=d['reason'], stopped=d['stopped'])
        return result
    print('Next: lite3_manual if you have not already.')
    return result


if __name__ == '__main__':
    main()
