"""Manual climb test: drive the Lite3 straight ahead at a fixed slow speed, for a fixed distance,
with safety stops, and log what the IMU did. The operator does everything else by hand (gait mode,
lining up, lite3_auto / lite3_manual).

Usage (robot-pc, robot standing, already in the wanted gait and in lite3_auto):
  ros2 run lite3_climb climb_test --speed 0.15 --distance 1.2
  ros2 run lite3_climb climb_test --speed 0.15 --distance 1.2 --dry-run   # sends nothing to the robot

What it does:
  1. Checks: IMU data arriving, something listening on /cmd_vel (the robot), shows the current tilt.
  2. Waits for you to type `go` (anything else cancels), then counts down 3 s.
  3. Publishes /cmd_vel at 20 Hz: forward `speed` (ramped up over 0.5 s), sideways 0, turning 0,
     for distance / speed seconds.
  4. Stops at once (zero speed for 1 s) if: you press Enter or Ctrl-C, |pitch| or |roll| goes over
     the limit, the IMU goes silent for 0.5 s, or (if enabled) the front ultrasonic reads too close.
     After the drive it keeps sending zero speed and keeps watching (same checks) and logging for
     --settle seconds (default 3): in H-Step the robot walks on ~5 cm for 2-3 s after zero speed,
     and on the stairs that coast is where the pitch peaked (+32 deg after +22 deg at the stop).
     (Default pitch limit 55 deg: H-Step climbs peak at 38-46 deg while coasting up; 45 deg cut off
     4 of 5 one-step tries on 29 Oct and the robot sat down on the stairs.)
     On any such abort it also switches the robot to manual mode (/simple_cmd, like lite3_manual),
     unless --no-manual-on-abort.
  5. Prints a summary and writes a CSV (time, command, pitch, roll, odom) for the climbing routine.

Pitch here is "nose up = positive". It comes from the IMU's orientation if it has one, else from
its accelerometer (only right when not accelerating hard). Check the sign on the flat test.
"""
import argparse
import csv
import math
import os
import select
import sys
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Imu
from std_msgs.msg import Float64

MANUAL_CODE = 0x21010C02   # what the lite3_manual alias sends on /simple_cmd (Session 3 handout)
# /simple_cmd: reliable + transient local works with both kinds of listener. On 29 Oct the course
# bridge's /simple_cmd link asked for transient local (`ros2 topic pub`, i.e. lite3_auto, uses it), so a
# default (volatile) publisher's H-Step and manual-mode codes were silently dropped.
SIMPLE_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def tilt_from_imu(msg):
    """(pitch nose-up deg, roll left-up deg, source) from a sensor_msgs/Imu."""
    q = msg.orientation
    if abs(q.x) + abs(q.y) + abs(q.z) + abs(q.w) > 0.5:     # orientation filled in
        pitch_down = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
        roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
        return -math.degrees(pitch_down), math.degrees(roll), 'orientation'
    a = msg.linear_acceleration                            # gravity: level = (0, 0, +g)
    pitch_down = math.atan2(-a.x, a.z)
    roll = math.atan2(a.y, a.z)
    return -math.degrees(pitch_down), math.degrees(roll), 'accelerometer'


class ClimbTest(Node):
    def __init__(self, a):
        super().__init__('climb_test')
        self.a = a
        cmd_topic = '/cmd_vel_dryrun' if a.dry_run else a.cmd_topic
        self.cmd_pub = self.create_publisher(Twist, cmd_topic, 10)
        self.manual_pub = None
        if not a.dry_run and a.manual_on_abort:
            try:
                from transfer_interfaces.msg import MotionSimpleCMD
                self.MotionSimpleCMD = MotionSimpleCMD
                self.manual_pub = self.create_publisher(MotionSimpleCMD, '/simple_cmd', SIMPLE_QOS)
            except ImportError:
                self.get_logger().warn('transfer_interfaces not found (source ~/lite3_ws/install/'
                                       'setup.bash): no automatic switch to manual on abort')
        self.imu = None          # (receive time, pitch, roll, source)
        self.odom = None
        self.front = None        # (receive time, metres)
        self.create_subscription(Imu, a.imu_topic, self.on_imu, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(Float64, '/us_publisher/ultrasound_distance', self.on_front,
                                 qos_profile_sensor_data)

    def on_imu(self, msg):
        self.imu = (time.monotonic(), *tilt_from_imu(msg))

    def on_odom(self, msg):
        p = msg.pose.pose.position
        self.odom = (p.x, p.y, p.z)

    def on_front(self, msg):
        self.front = (time.monotonic(), msg.data)

    def spin_for(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.01)

    def send(self, vx):
        t = Twist()
        t.linear.x = float(vx)
        self.cmd_pub.publish(t)

    def stop(self, abort):
        for _ in range(20):                    # 1 s of zero speed
            self.send(0.0)
            self.spin_for(0.05)
        if abort and self.manual_pub is not None:
            for _ in range(3):
                self.manual_pub.publish(self.MotionSimpleCMD(cmd_code=MANUAL_CODE, type=0))
                self.spin_for(0.1)
            print('>>> sent manual mode (like lite3_manual). Check the robot is standing still.')


def key_pressed():
    return bool(select.select([sys.stdin], [], [], 0)[0]) and sys.stdin.readline() is not None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--speed', type=float, required=True, help='forward speed, m/s (max 0.3)')
    ap.add_argument('--distance', type=float, required=True, help='distance to drive, m (max 2.5)')
    ap.add_argument('--max-pitch', type=float, default=55.0,
                    help='abort above this |pitch|, deg (H-Step climbs peak at 38-46 deg; '
                         '45 stopped normal climbs on 29 Oct)')
    ap.add_argument('--max-roll', type=float, default=20.0, help='abort above this |roll|, deg')
    ap.add_argument('--min-front', type=float, default=0.0,
                    help='abort if the front ultrasonic reads closer than this, m (0 = off; keep '
                         'off for stairs, it will see the riser)')
    ap.add_argument('--settle', type=float, default=3.0,
                    help='after the drive, keep sending zero speed and watching/logging this long, s '
                         '(H-Step coasts ~5 cm for 2-3 s, 27 Oct)')
    ap.add_argument('--imu-topic', default='/imu/data')
    ap.add_argument('--cmd-topic', default='/cmd_vel')
    ap.add_argument('--dry-run', action='store_true', help='publish on /cmd_vel_dryrun instead')
    ap.add_argument('--no-manual-on-abort', dest='manual_on_abort', action='store_false')
    ap.add_argument('--label', default='', help='name for this run, used in the CSV file name')
    ap.add_argument('--yes', action='store_true', help=argparse.SUPPRESS)  # for automated tests only
    a = ap.parse_args([x for x in sys.argv[1:] if not x.startswith('--ros-args')])
    if not 0 < a.speed <= 0.3 or not 0 < a.distance <= 2.5 or not 0 <= a.settle <= 10:
        sys.exit('speed must be in (0, 0.3] m/s, distance in (0, 2.5] m and settle in [0, 10] s')

    # Our own Ctrl-C: rclpy's handler would shut ROS down first, and the stop + manual mode below
    # could no longer be sent (5 Nov fake-world test)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = ClimbTest(a)
    try:
        run(node, a)
    except KeyboardInterrupt:
        print('\nCtrl-C: stopping')
        node.stop(abort=True)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def check(node, a):
    """(reason to abort or None, pitch, roll) from the latest sensor data."""
    reason = 'operator pressed Enter' if key_pressed() else None
    imu_t, pitch, roll, _ = node.imu
    if time.monotonic() - imu_t > 0.5:
        reason = 'IMU silent for 0.5 s'
    elif abs(pitch) > a.max_pitch:
        reason = f'pitch {pitch:+.1f} deg over the {a.max_pitch} deg limit'
    elif abs(roll) > a.max_roll:
        reason = f'roll {roll:+.1f} deg over the {a.max_roll} deg limit'
    elif a.min_front > 0 and node.front and node.front[1] < a.min_front:
        reason = f'front ultrasonic {node.front[1]:.2f} m < {a.min_front} m'
    return reason, pitch, roll


def log_row(node, t, vx, pitch, roll):
    o = node.odom or (math.nan,) * 3
    return (round(t, 3), vx, round(pitch, 2), round(roll, 2), *[round(v, 3) for v in o],
            round(node.front[1], 3) if node.front else '')


def run(node, a):
    duration = a.distance / a.speed + 0.25          # + half the 0.5 s ramp-up, so the distance is right
    print(f'Plan: {a.speed:.2f} m/s straight ahead for {a.distance:.2f} m = {duration:.1f} s'
          + ('   [DRY RUN: nothing goes to the robot]' if a.dry_run else ''))

    # 1. Checks.
    node.spin_for(2.0)
    if node.imu is None:
        sys.exit(f'No IMU data on {a.imu_topic} for 2 s: not starting.')
    listeners = node.count_subscribers(a.cmd_topic)
    if not a.dry_run and listeners == 0:
        sys.exit(f'Nothing subscribes to {a.cmd_topic}: the robot would not hear us. Not starting.')
    _, pitch, roll, src = node.imu
    print(f'IMU ok ({src}): pitch {pitch:+.1f} deg, roll {roll:+.1f} deg.  '
          f'{a.cmd_topic} listeners: {listeners}.  Odom: {"yes" if node.odom else "no (fine)"}.')
    if abs(pitch) > 10 or abs(roll) > 10:
        print('!! The robot is not level. Sitting? On a slope? Check before going on.')

    # 2. Confirmation.
    if not a.yes:
        print('\nChecklist: gait mode set by hand, robot in lite3_auto, lined up, area clear, '
              'spotter ready, other group not controlling.\nDuring the run: press Enter to STOP.')
        if input("Type 'go' + Enter to start, anything else cancels: ").strip().lower() != 'go':
            print('Cancelled, nothing sent.')
            return
        for n in (3, 2, 1):
            print(f'  {n}...')
            node.spin_for(1.0)

    # 3./4. Drive, watch, log.
    rows, reason = [], None
    t0 = time.monotonic()
    max_pitch = max_roll = 0.0
    while True:
        t = time.monotonic() - t0
        if t >= duration:
            break
        reason, pitch, roll = check(node, a)
        if reason:
            break
        vx = a.speed * min(1.0, t / 0.5)              # 0.5 s ramp up
        node.send(vx)
        max_pitch, max_roll = max(max_pitch, abs(pitch)), max(max_roll, abs(roll))
        rows.append(log_row(node, t, vx, pitch, roll))
        node.spin_for(0.05)

    elapsed = time.monotonic() - t0
    n_drive = len(rows)
    drive_pitch = max_pitch
    if reason:
        node.stop(abort=True)
    # Settle: zero speed, same checks, still logging (H-Step keeps walking for 2-3 s).
    settle_reason = None
    settle_end = time.monotonic() + a.settle
    while time.monotonic() < settle_end:
        t = time.monotonic() - t0
        node.send(0.0)
        r, pitch, roll = check(node, a)
        max_pitch, max_roll = max(max_pitch, abs(pitch)), max(max_roll, abs(roll))
        rows.append(log_row(node, t, 0.0, pitch, roll))
        if r and not reason and not settle_reason:      # already in manual after a drive abort
            settle_reason = r
            node.stop(abort=True)
        node.spin_for(0.05)
    if not reason and not settle_reason:
        node.stop(abort=False)

    # 5. Summary + CSV.
    os.makedirs(os.path.expanduser('~/climb_tests'), exist_ok=True)
    name = time.strftime('%Y%m%d_%H%M%S') + (f'_{a.label}' if a.label else '') + ('_dryrun' if a.dry_run else '')
    path = os.path.expanduser(f'~/climb_tests/{name}.csv')
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['t_s', 'cmd_vx', 'pitch_up_deg', 'roll_deg', 'odom_x', 'odom_y', 'odom_z', 'front_m'])
        w.writerows(rows)
    print(f'\n{"ABORTED: " + reason if reason else "Finished normally"} after {elapsed:.1f} s of '
          f'driving (planned {duration:.1f} s), then {a.settle:.1f} s of zero speed, still watching')
    if settle_reason:
        print(f'ABORTED while settling: {settle_reason}')
    print(f'Max |pitch| {max_pitch:.1f} deg (while driving {drive_pitch:.1f}), max |roll| '
          f'{max_roll:.1f} deg. Log: {path}')

    def moved(i):
        dx, dy, dz = (rows[i][4] - rows[0][4], rows[i][5] - rows[0][5], rows[i][6] - rows[0][6])
        return math.hypot(dx, dy), dz
    if n_drive and math.isfinite(rows[0][4]) and math.isfinite(rows[-1][4]):
        (d0, z0), (d1, z1) = moved(n_drive - 1), moved(len(rows) - 1)
        print(f'Odom moved {d0:.2f} m forward-ish, {z0:+.2f} m up at zero speed; {d1:.2f} m, '
              f'{z1:+.2f} m up after settling (FAST-LIO; compare with a tape measure)')
    print('Next: switch to manual (lite3_manual) if you have not already.')


if __name__ == '__main__':
    main()
