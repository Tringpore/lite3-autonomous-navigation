"""Run the whole course: walk, keep to the course line, steer round walls, and hand each
obstacle to its routine. The decisions are in lite3_course.executive (tested on a pretend robot);
this node adds the ROS side, the safety stops and the routine hand-over.

NOT YET RUN ON THE ROBOT (written 30-31 Oct on branch course-prep). First runs: --dry-run, then a
short flat --course-length with a spotter.

Usage (robot-pc; korea_gt course_stack running; robot standing at the start, facing along the
course, in lite3_auto):
  ros2 run lite3_course course_runner --course-length 8 --dry-run
  ros2 run lite3_course course_runner --course-length 8 --cruise-speed 0.3

Hand-over:
  stairs                  -> `ros2 run lite3_climb climb_routine --yes <--stairs-args>` as a child
                             process (its output is shown live; Enter still stops it). Success =
                             "Result: DONE" (and "Descent result: DONE" with --descend).
  step_up/step_down/box   -> no routine yet: --other pause (default) stops, switches to manual
                             mode for the operator to drive it across by remote, and waits for
                             'c' + Enter; --other fail ends the run.
Stops at once (manual mode) on: Enter, Ctrl-C, |pitch| > --max-pitch or |roll| > --max-roll while
cruising, IMU / odom / detector silent. Writes ~/course_runs/<time>_<label>.csv.
"""
import argparse
import csv
import json
import math
import os
import shlex
import subprocess
import sys
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu
from std_msgs.msg import String

from lite3_climb.climb_test import MANUAL_CODE, SIMPLE_QOS, key_pressed, tilt_from_imu
from lite3_climb.riser_distance import yaw_of

from .executive import FAILED, FINISHED, STAIRS, Config, Executive, Obs

AUTO_CODE = 0x21010C03          # lite3_auto
DEFAULT_STAIRS = '--speed 0.15 --step-speed 0.25 --top-speed 0.10 --align --descend --down-speed 0.10'


class CourseRunner(Node):
    def __init__(self, a):
        super().__init__('course_runner')
        self.a = a
        self.cmd_topic = '/cmd_vel_dryrun' if a.dry_run else '/cmd_vel'
        self.cmd_pub = self.create_publisher(Twist, self.cmd_topic, 10)
        self.simple_pub = None
        if not a.dry_run:
            try:
                from transfer_interfaces.msg import MotionSimpleCMD
                self.MotionSimpleCMD = MotionSimpleCMD
                self.simple_pub = self.create_publisher(MotionSimpleCMD, '/simple_cmd', SIMPLE_QOS)
            except ImportError:
                self.get_logger().warn('transfer_interfaces not found (source ~/lite3_ws/install/setup.bash): '
                                       'no gait codes, no automatic manual mode')
        self.imu = self.odom = None
        self.det = None
        self.det_t = -math.inf
        self.corridor = None
        self.create_subscription(Imu, '/imu/data', self.on_imu, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(String, '/step_detector/detection', self.on_det, 10)
        self.create_subscription(String, '/traversability/corridor', self.on_corridor, 10)

    # --- inputs ---------------------------------------------------------------------------------
    def on_imu(self, msg):
        pitch, roll, _ = tilt_from_imu(msg)
        self.imu = (time.monotonic(), pitch, roll)

    def on_odom(self, msg):
        p = msg.pose.pose.position
        self.odom = (time.monotonic(), p.x, p.y, p.z, yaw_of(msg.pose.pose.orientation))

    def on_det(self, msg):
        self.det, self.det_t = json.loads(msg.data), time.monotonic()

    def on_corridor(self, msg):
        c = json.loads(msg.data)
        self.corridor = (c.get('left'), c.get('right'), time.monotonic())

    # --- outputs --------------------------------------------------------------------------------
    def spin_for(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.01)

    def send(self, vx, vy=0.0, wz=0.0):
        t = Twist()
        t.linear.x, t.linear.y, t.angular.z = float(vx), float(vy), float(wz)
        self.cmd_pub.publish(t)

    def simple(self, code, times=3, gap=0.3):
        if self.simple_pub is None:
            return
        for _ in range(times):
            self.simple_pub.publish(self.MotionSimpleCMD(cmd_code=code, size=0, type=0))
            self.spin_for(gap)

    def stop(self, abort):
        for _ in range(20):
            self.send(0.0)
            self.spin_for(0.05)
        if abort:
            self.simple(MANUAL_CODE)
            if self.simple_pub is not None:
                print('>>> sent manual mode (like lite3_manual). Check the robot.', flush=True)

    def safety(self):
        if key_pressed():
            return 'operator pressed Enter'
        now = time.monotonic()
        if self.imu is None or now - self.imu[0] > 0.5:
            return 'IMU silent for 0.5 s'
        if self.odom is None or now - self.odom[0] > 0.5:
            return 'odom (FAST-LIO) silent for 0.5 s'
        _, pitch, roll = self.imu
        if abs(pitch) > self.a.max_pitch:
            return f'pitch {pitch:+.1f} deg beyond {self.a.max_pitch:.0f} while cruising'
        if abs(roll) > self.a.max_roll:
            return f'roll {roll:+.1f} deg beyond {self.a.max_roll:.0f}'
        return None

    def obs(self, now):
        _, x, y, _, yaw = self.odom
        corr = None
        if self.corridor is not None and now - self.corridor[2] < 1.0:
            corr = self.corridor[:2]
        return Obs(now, x, y, yaw, self.det, self.det_t, corr)

    # --- hand-over ------------------------------------------------------------------------------
    def run_stairs(self, n):
        cmd = ['ros2', 'run', 'lite3_climb', 'climb_routine', '--yes'] + shlex.split(self.a.stairs_args) + \
              ['--label', f'{self.a.label or "course"}_stairs{n}']
        if self.a.dry_run:
            cmd.append('--dry-run')
        print(f'\n=== stairs: {" ".join(cmd)} ===', flush=True)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        climb, down, stopped = None, None, False
        for line in proc.stdout:                     # Enter still reaches the child (shared stdin)
            print('  | ' + line.rstrip(), flush=True)
            if line.startswith('Result:'):
                climb = line.split()[1].rstrip('.')
            elif line.startswith('Descent result:'):
                down = line.split()[2].rstrip('.')
            elif line.startswith('STOPPED'):
                stopped = True
        proc.wait()
        want_down = '--descend' in self.a.stairs_args
        ok = climb == 'DONE' and not stopped and (down == 'DONE' or not want_down)
        why = f'climb {climb}' + (f', descent {down}' if want_down else '') + (', STOPPED' if stopped else '')
        return ok, why

    def pause_for_operator(self, kind):
        print(f'\n=== {kind}: no routine yet. Switching to manual: drive it across by remote, stop it '
              f'square on the far side, then type c + Enter (anything else ends the run). ===', flush=True)
        self.stop(abort=True)
        answer = input('> ').strip().lower()
        if answer != 'c':
            return False, f'operator ended the run at the {kind}'
        self.simple(AUTO_CODE)
        self.spin_for(1.0)
        return True, f'{kind} crossed by the operator'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--course-length', type=float, default=0.0, help='m along the course line to the finish (0 = none)')
    ap.add_argument('--cruise-speed', type=float, default=0.30)
    ap.add_argument('--approach-speed', type=float, default=0.15)
    ap.add_argument('--heading-deg', type=float, default=None, help='course heading in odom (default: start heading)')
    ap.add_argument('--stairs-args', default=DEFAULT_STAIRS, help='options passed to climb_routine')
    ap.add_argument('--other', choices=('pause', 'fail'), default='pause',
                    help='step_up / step_down / box: pause for the operator, or end the run')
    ap.add_argument('--cruise-gait', default='none',
                    help="gait code sent before cruising, e.g. 0x21010307 (flat medium; untested), or 'none'")
    ap.add_argument('--max-pitch', type=float, default=25.0, help='abort beyond this |pitch| while cruising')
    ap.add_argument('--max-roll', type=float, default=20.0)
    ap.add_argument('--max-time', type=float, default=600.0)
    ap.add_argument('--dry-run', action='store_true', help='publish on /cmd_vel_dryrun, no /simple_cmd')
    ap.add_argument('--label', default='')
    a = ap.parse_args()
    if not 0 < a.cruise_speed <= 0.8 or not 0 < a.approach_speed <= 0.3:
        sys.exit('cruise speed must be in (0, 0.8] and approach speed in (0, 0.3] m/s')
    cfg = Config(cruise_speed=a.cruise_speed, approach_speed=a.approach_speed, course_length=a.course_length,
                 heading=math.nan if a.heading_deg is None else math.radians(a.heading_deg))
    rclpy.init()
    node = CourseRunner(a)
    try:
        run(node, a, Executive(cfg))
    except KeyboardInterrupt:
        print('\nCtrl-C: stopping')
        node.stop(abort=True)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def run(node, a, ex):
    print('Course runner' + ('   [DRY RUN: nothing goes to the robot]' if a.dry_run else ''), flush=True)
    node.spin_for(2.0)
    missing = [n for n, v in (('IMU /imu/data', node.imu), ('odom /odom', node.odom),
                              ('step detector', node.det)) if v is None]
    if missing:
        sys.exit(f'No data from: {", ".join(missing)}. Start the course stack first. Not starting.')
    if node.corridor is None:
        print('  (no /traversability/corridor: sidesteps assume room on both sides)')
    if not a.dry_run and node.count_subscribers(node.cmd_topic) == 0:
        sys.exit(f'Nothing subscribes to {node.cmd_topic}: the robot would not hear us. Not starting.')
    print('\nChecklist: robot standing at the start facing along the course, in lite3_auto; course clear of '
          'people; spotter walking alongside; other group not controlling.\nDuring the run: press Enter to STOP.')
    if input("Type 'go' + Enter to start, anything else cancels: ").strip().lower() != 'go':
        print('Cancelled, nothing sent.')
        return
    if a.cruise_gait.lower() != 'none' and not a.dry_run:
        node.simple(int(a.cruise_gait, 0))

    rows, reason, shown, n_stairs = [], None, 0, 0
    t0 = time.monotonic()
    while time.monotonic() - t0 < a.max_time:
        now = time.monotonic()
        reason = node.safety()
        if reason:
            break
        cmd = ex.step(node.obs(now))
        for _, text in ex.events[shown:]:
            print(f'  {now - t0:6.1f} s  {text}', flush=True)
        shown = len(ex.events)
        if cmd.handoff:
            node.stop(abort=False)
            if cmd.handoff == STAIRS:
                n_stairs += 1
                ok, why = node.run_stairs(n_stairs)
            elif a.other == 'pause':
                ok, why = node.pause_for_operator(cmd.handoff)
            else:
                ok, why = False, f'no routine for {cmd.handoff} (--other fail)'
            node.spin_for(0.5)
            _, x, y, _, _ = node.odom
            ex.resume(time.monotonic(), ok, x, y, why)
            if ok and a.cruise_gait.lower() != 'none' and not a.dry_run:
                node.simple(int(a.cruise_gait, 0))
            continue
        if ex.stage in (FINISHED, FAILED):
            break
        node.send(cmd.vx, cmd.vy, cmd.wz)
        _, x, y, z, yaw = node.odom
        _, pitch, roll = node.imu
        rows.append((round(now - t0, 3), ex.stage, round(cmd.vx, 3), round(cmd.vy, 3), round(cmd.wz, 3),
                     round(x, 3), round(y, 3), round(z, 3), round(math.degrees(yaw), 1), round(pitch, 1),
                     round(roll, 1), round(ex.lat_target, 3)))
        node.spin_for(0.05)
    else:
        reason = f'ran for {a.max_time:.0f} s'

    abort = reason is not None or ex.stage == FAILED
    node.stop(abort=abort)
    total = time.monotonic() - t0
    os.makedirs(os.path.expanduser('~/course_runs'), exist_ok=True)
    name = time.strftime('%Y%m%d_%H%M%S') + (f'_{a.label}' if a.label else '') + ('_dryrun' if a.dry_run else '')
    path = os.path.expanduser(f'~/course_runs/{name}.csv')
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['t_s', 'stage', 'cmd_vx', 'cmd_vy', 'cmd_wz', 'odom_x', 'odom_y', 'odom_z', 'yaw_deg',
                    'pitch_deg', 'roll_deg', 'lat_target_m'])
        w.writerows(rows)
    print()
    if reason:
        print(f'STOPPED: {reason}')
    print(f'Course result: {ex.stage}' + (f' ({ex.reason})' if ex.reason else '') + f' in {total:.1f} s. '
          f'Handed over: {ex.handoffs or "nothing"}. Log: {path}')
    print('Next: lite3_manual if you have not already.')


if __name__ == '__main__':
    main()
