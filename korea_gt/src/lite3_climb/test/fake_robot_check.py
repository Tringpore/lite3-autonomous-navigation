"""Run climb_test against a pretend robot (laptop only, ROS_DOMAIN_ID 99) and check its behaviour.

Usage: source ROS plus a workspace with transfer_interfaces built (robot-pc: ~/lite3_ws; laptop: a
copy built from its two .msg files), then
  python3 fake_robot_check.py

The pretend robot publishes /imu/data (orientation from a scripted pitch) and /odom (integrating
/cmd_vel), and, like H-Step on 27 Oct, keeps walking for 2.5 s after the speed drops to zero.
It counts the manual-mode commands on /simple_cmd. Cases:
  1. normal run, pitch peaks at +32 deg during the coast: no abort, max pitch reported as 32
  2. pitch goes over the limit during the coast: aborts while settling, sends manual
  3. IMU stops during the coast: aborts while settling, sends manual
  4. pitch over the limit while driving: aborts at once, sends manual once, still logs the coast
"""
import csv
import glob
import math
import os
import subprocess
import sys
import tempfile
import threading
import time

os.environ['ROS_DOMAIN_ID'] = '99'   # never talk to a real robot

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu
from transfer_interfaces.msg import MotionSimpleCMD
from lite3_climb.climb_test import SIMPLE_QOS

HERE = os.path.dirname(os.path.abspath(__file__))
CLIMB = os.path.join(HERE, '..', 'lite3_climb', 'climb_test.py')
MANUAL = 0x21010C02
COAST_S = 2.5

class FakeRobot(Node):
    def __init__(self, pitch_after_stop, imu_dies_after_stop=False):
        super().__init__('fake_robot')
        self.pitch_after_stop = pitch_after_stop     # function(seconds since zero speed) -> deg
        self.imu_dies = imu_dies_after_stop
        self.vx = 0.0
        self.x = 0.0
        self.moving_since = None
        self.stopped_at = None
        self.manual = 0
        self.imu_pub = self.create_publisher(Imu, '/imu/data', 10)
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)
        self.create_subscription(Twist, '/cmd_vel', self.on_cmd, 10)
        self.create_subscription(MotionSimpleCMD, '/simple_cmd', self.on_simple, SIMPLE_QOS)   # like the bridge on 29 Oct
        self.last = time.monotonic()
        self.create_timer(0.01, self.tick)

    def on_cmd(self, msg):
        now = time.monotonic()
        if msg.linear.x > 0.01:
            self.vx = msg.linear.x
            self.moving_since = self.moving_since or now
            self.stopped_at = None
        elif self.vx > 0 and self.stopped_at is None:
            self.stopped_at = now

    def on_simple(self, msg):
        if msg.cmd_code == MANUAL:
            self.manual += 1

    def tick(self):
        now = time.monotonic()
        dt, self.last = now - self.last, now
        since_stop = None if self.stopped_at is None else now - self.stopped_at
        v = self.vx if since_stop is None else (self.vx * 0.3 if since_stop < COAST_S else 0.0)
        self.x += v * dt
        pitch = 0.0
        if self.moving_since is not None:
            pitch = 22.0 * min(1.0, (now - self.moving_since) / 2.0)
        if since_stop is not None:
            pitch = self.pitch_after_stop(since_stop)
        o = Odometry()
        o.pose.pose.position.x = self.x
        self.odom_pub.publish(o)
        if self.imu_dies and since_stop is not None and since_stop > 1.0:
            return
        m = Imu()
        half = math.radians(-pitch) / 2          # ROS pitch is nose down; climb_test flips it
        m.orientation.w, m.orientation.y = math.cos(half), math.sin(half)
        self.imu_pub.publish(m)


def run_case(name, robot_kw, args, expect):
    robot = FakeRobot(**robot_kw)
    ex = rclpy.executors.SingleThreadedExecutor()
    ex.add_node(robot)
    spin = threading.Thread(target=ex.spin, daemon=True)
    spin.start()
    home = tempfile.mkdtemp()
    env = dict(os.environ, HOME=home)   # the CSV lands in a throwaway ~/climb_tests
    # stdin stays open and empty: a closed stdin would look like the operator pressing Enter
    p = subprocess.Popen([sys.executable, CLIMB, '--yes', '--label', name, *args], env=env,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True)
    p.wait(timeout=60)
    out = p.stdout.read()
    p.stdin.close()
    time.sleep(0.3)
    ex.shutdown()
    robot.destroy_node()
    logs = glob.glob(os.path.join(home, 'climb_tests', '*.csv'))
    if not logs:
        print(f'{name}: FAIL (no log)\n   ' + out.replace('\n', '\n   '))
        return False
    rows = list(csv.DictReader(open(logs[0])))
    zero_rows = [r for r in rows if float(r['cmd_vx']) == 0.0]
    pitch_max = max(float(r['pitch_up_deg']) for r in rows)
    got = {'aborted while settling': 'ABORTED while settling' in out,
           'aborted while driving': 'ABORTED:' in out.split('ABORTED while settling')[0],
           'manual sent': robot.manual > 0,
           'coast logged (s)': round(float(rows[-1]['t_s']) - float(zero_rows[0]['t_s']), 1) if zero_rows else 0,
           'max pitch in log': round(pitch_max, 1)}
    ok = all(expect[k](got[k]) for k in expect)
    print(f'{name}: {"ok" if ok else "FAIL"}  {got}')
    if not ok:
        print('   ' + out.replace('\n', '\n   '))
    return ok


def main():
    rclpy.init()
    base = ['--speed', '0.15', '--distance', '0.3', '--settle', '3']
    cases = [
        ('normal_coast', {'pitch_after_stop': lambda s: 22 + 10 * min(1.0, s)}, base,
         {'aborted while settling': lambda v: not v, 'aborted while driving': lambda v: not v,
          'manual sent': lambda v: not v, 'coast logged (s)': lambda v: v >= 2.8,
          'max pitch in log': lambda v: 31 <= v <= 32.5}),
        ('tilt_in_coast', {'pitch_after_stop': lambda s: 22 + 40 * min(1.0, s)}, base,
         {'aborted while settling': lambda v: v, 'aborted while driving': lambda v: not v,
          'manual sent': lambda v: v, 'max pitch in log': lambda v: v > 55}),
        ('imu_lost_in_coast', {'pitch_after_stop': lambda s: 22, 'imu_dies_after_stop': True}, base,
         {'aborted while settling': lambda v: v, 'manual sent': lambda v: v}),
        ('tilt_while_driving', {'pitch_after_stop': lambda s: 22},
         base + ['--max-pitch', '15'],
         {'aborted while driving': lambda v: v, 'aborted while settling': lambda v: not v,
          'manual sent': lambda v: v, 'coast logged (s)': lambda v: v >= 2.8}),
    ]
    results = [run_case(*c) for c in cases]
    rclpy.shutdown()
    print('\nALL PASSED' if all(results) else '\nSOME FAILED')
    sys.exit(0 if all(results) else 1)


if __name__ == '__main__':
    main()
