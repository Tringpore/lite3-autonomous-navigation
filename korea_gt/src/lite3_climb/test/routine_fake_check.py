"""Run climb_routine against a pretend robot and stairs (ROS_DOMAIN_ID 99, never a real robot).

Usage: source ROS plus a workspace with transfer_interfaces (robot-pc: ~/lite3_ws; laptop: a copy built
from its two .msg files) and ~/korea_gt/install/setup.bash, then
  python3 routine_fake_check.py [case ...]

The pretend robot walks where /cmd_vel says (x forward, y left, turning), with a start-up lag like
the real one after it changes direction (1.3 s, seen on 27 Oct after backing off). It publishes /odom
and /imu/data, and a step detector message every 0.1 s ("up" at the
riser's distance, or HIDDEN closer than 0.7 m). Stairs as measured on 4 Nov: up 14/12/12 cm at 0, 0.20,
0.40 m past the first riser, an 18 cm flat top, down 12/12/14 cm at 0.58, 0.78, 0.98 m. The robot
(feet 0.17 m either side of base_link) never fits on the top, it straddles it. Pitch, as on the real
runs: +25 from the front feet on the first riser until level_at (0.49: back feet up on the 2nd step,
front feet on the 1st step down); level until the front feet reach the 2nd step down (0.61); then
-15 (full_pre6 -17) and, once the back feet leave the 2nd step up (0.71), -30 down to the floor
(full_pre4 -34; descents -28..-34). Cases:
  gait_late_link /simple_cmd messages lost until 0.8 s after the first one (one guess at why the
                 H-Step code never arrived on 27 Oct): the code must still arrive
  clean          climb from 1.0 m: snapshot, climb, hard stop ~0.50 m past the riser, no manual mode
  approach_far   stairs 1.8 m away: walks to ~1 m, snapshot again, climbs
  backup_close   stairs 0.72 m away (still seen clearly): backs up to ~1 m, snapshot again, climbs
  speed_profile  0.15 m/s, 0.25 from 0.35 m before the riser, 0.10 near the top (from the climb log)
  align_offcentre  12 cm off the stairs' centre, --align: sidesteps onto it, then climbs
  align_turned   turned 8 deg, --align: turns square, snapshot again, climbs
  align_small_turn  2.8 deg off (the detector's coarse turn stays 0, like bt_run_1 on 4 Nov) and 15 cm
                 off centre, --align: turns to the measured angle, sidesteps, checks, climbs square
  align_sluggish 9 deg and 18 cm off, the robot only does half of each turn / sidestep, detector noise
                 like the bags: slower, still ends square and centred
  align_odom_off 12 deg and 15 cm off, odom over-reports turns by 30 % (each turn falls short): the
                 re-check sees what is left and turns again until square, then centres
  align_cannot_centre  20 cm off and ignores sideways commands: gives up after 6 moves, on the floor
  turned_no_align  turned 8 deg without --align: refuses, never moves
  blocked_once   stuck at the riser the first time: backs off, centres, retry climbs (the 1.3 s
                 start-up lag after backing off must not count as hesitating)
  blocked        stuck every time: 2 back-offs, gives up on the floor
  slide_centre   slides sideways at the riser once: backs off, sidesteps back onto the line, climbs
  slide_no_vy    slides every time and ignores sideways commands: says so, gives up on the floor
  tip            tips over 55 deg on the stairs: stops at once and sends manual mode
  too_close      placed 0.45 m from the riser: refuses to climb, never moves forward
  stuck_last_step  only level 0.57 m past the riser (back legs still on the last step at the 0.50
                 hard stop, like full_pre1): stands 1.5 s, still tilted, creeps on until level (max 5 cm)
  tilted_to_edge never levels: stands, creeps 5 cm, stops still tilted (before the far edge)
  levels_in_stop tilted at the hard stop but coasts 6 cm onto the top while stopping (29 Oct, full_pre2,
                 full_pre4): stands, levels, no creeping (full_pre4 crept straight away and went over)
  odom_jump      one odom update 30 cm off while climbing: ignored, stops on top as normal
  odom_runaway   odom runs off on the stairs (27 Oct try 6): carries on by pitch, DONE level on top
  odom_runaway_bottom  odom runs off while still on the floor: stops and sends manual mode
Descent (the pretend stairs have a far side: top 0.35 m long, then 12/12/14 cm down; standing level on
top the detector reports a hidden drop at the feet read 10 cm short and lower ground from 0.75 m, like
29 Oct):
  descend_clean         from on top: settle, snapshot from the level views, walk down, DONE 0.25-0.45 m
                        past the bottom edge; no Pose mode or pitch stick sent
  descend_nose_down     starts with the front legs over the far edge (-30 deg, like full_pre4/6): goes
                        straight on down without the drop check, DONE
  descend_no_view       no drop seen while level: GAVE_UP, never moves
  descend_tip           tips to -60 deg going down: ABORTED + manual mode
  descend_odom_runaway  odom flies off on the steps down: ignored, DONE by pitch
  climb_then_descend    climb_routine --descend: climbs, then goes straight on down after only
                        --top-settle (0.5 s) of watching on top (clean, no --descend: the full 3 s)
"""
import csv
import glob
import json
import random
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time

os.environ['ROS_DOMAIN_ID'] = '99'   # never talk to a real robot

import rclpy
import rclpy.executors
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu
from std_msgs.msg import String
from transfer_interfaces.msg import MotionSimpleCMD
from lite3_climb.climb_test import SIMPLE_QOS

HERE = os.path.dirname(os.path.abspath(__file__))
NODE = os.path.join(HERE, '..', 'lite3_climb', 'climb_routine.py')
DESCEND_NODE = os.path.join(HERE, '..', 'lite3_climb', 'descend_routine.py')
MANUAL, AUTO, HSTEP = 0x21010C02, 0x21010C03, 0x21010407
POSE, STICK = 0x21010D05, 0x21010130     # must never be sent
TREAD, UP, DOWN = 0.20, (0.14, 0.12, 0.12), (0.12, 0.12, 0.14)   # the lab stairs, both sides


class FakeStairs(Node):
    def __init__(self, riser=1.0, blocked=0, slide=0, vy_ignored=False, tip=False,
                 odom_jump=False, odom_runaway=False, lag=1.3, late_link=0.0, start_x=0.0, top_len=0.18,
                 no_down_view=False, tip_down=False, odom_runaway_down=False,
                 runaway_from=0.2, start_y=0.0, start_yaw_deg=0.0, level_at=0.49, coast=0.0,
                 turn_gain=1.0, side_gain=1.0, noise=False, odom_yaw_scale=1.0, clear_from=0.7):
        super().__init__('fake_stairs')
        # far side: the top runs riser+0.40 .. far_edge (18 cm), then 3 steps down 0.20 apart (bottom edge last)
        self.far_edge = riser + 2 * TREAD + top_len
        self.bottom = self.far_edge + 2 * TREAD
        self.no_down_view, self.tip_down = no_down_view, tip_down
        self.odom_runaway_down = odom_runaway_down
        self.runaway_from = runaway_from   # m past the riser where odom_runaway starts
        self.level_at = level_at           # m past the riser where the body is level (back legs up), if < 0.61
        self.coast, self.coast_left = coast, 0.0   # m it carries on at 0.10 m/s after forward speed drops to 0
        self.turn_gain, self.side_gain = turn_gain, side_gain   # how much of a turn / sidestep it actually does
        self.rng = random.Random(7) if noise else None   # detector noise like the bags: ~1.2 deg, ~1.5 cm
        self.yaw0, self.odom_yaw_scale = math.radians(start_yaw_deg), odom_yaw_scale   # odom: turns this much too big
        self.hstep = False
        self.riser, self.blocked, self.slide = riser, blocked, slide   # attempts blocked / sliding
        self.clear_from = clear_from     # the riser reads HIDDEN closer than this (bags: ~0.3 m)
        self.vy_ignored, self.tip, self.lag = vy_ignored, tip, lag
        self.odom_jump, self.odom_runaway = odom_jump, odom_runaway
        self.x, self.y, self.yaw = start_x, start_y, math.radians(start_yaw_deg)   # stairs centre: y = 0
        self.cmd = (0.0, 0.0, 0.0)
        self.codes = []
        self.max_x = self.min_x = start_x
        self.attempt = 1                   # counts approaches to the riser
        self.at_riser = False
        self.dir = 0                       # sign of the last forward/backward command
        self.dir_since = 0.0
        self.jumped = False
        self.drift = 0.0
        self.imu_pub = self.create_publisher(Imu, '/imu/data', 10)
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)
        self.det_pub = self.create_publisher(String, '/step_detector/detection', 10)
        self.create_subscription(Twist, '/cmd_vel', self.on_cmd, 10)
        self.late_link = late_link         # one guess at the 27 Oct problem: the link to the robot
        self.link_from = None              # only comes up late_link s after the first message
        self.create_subscription(MotionSimpleCMD, '/simple_cmd', self.on_simple, SIMPLE_QOS)   # like the bridge on 29 Oct
        self.last = time.monotonic()
        self.create_timer(0.01, self.tick)
        self.create_timer(0.1, self.publish_odom)
        self.create_timer(0.1, self.detect)

    def on_simple(self, m):
        if self.late_link:
            if self.link_from is None:
                self.link_from = time.monotonic()     # the first message starts the link...
            if time.monotonic() - self.link_from < self.late_link:
                return                                # ...and is lost, like any until it's up
        self.codes.append(m.cmd_code)
        if m.cmd_code == HSTEP:
            self.hstep = True

    def on_cmd(self, m):
        d = (m.linear.x > 0.01) - (m.linear.x < -0.01)
        if d != 0 and d != self.dir:
            self.dir, self.dir_since = d, time.monotonic()
        if self.coast and abs(m.linear.x) < 0.01 and self.cmd[0] > 0.01:
            self.coast_left = self.coast              # stopped from walking forward: H-Step carries on a bit
        elif m.linear.x > 0.01:
            self.coast_left = 0.0
        self.cmd = (m.linear.x, m.linear.y, m.angular.z)

    def ground(self, x):
        """Height of the ground under x: floor 0, up 14/12/12 cm, top 0.38, down 12/12/14 cm."""
        h = sum(UP[i] for i in range(3) if x >= self.riser + i * TREAD)
        return h - sum(DOWN[i] for i in range(3) if x >= self.far_edge + i * TREAD)

    def pitch(self):
        p = self.x - self.riser
        if self.tip and p > 0.1 and self.x < self.far_edge - 0.2:
            return 60.0
        if self.far_edge + TREAD - 0.17 <= self.x < self.bottom + 0.19:   # front feet on the 2nd step down
            if self.tip_down and self.x > self.far_edge + 0.1:
                return -60.0
            return -15.0 if self.x < self.riser + 2 * TREAD + 0.31 else -30.0   # back feet still on the 2nd step up
        return 25.0 if -0.17 < p < self.level_at else 0.0

    def tick(self):
        now = time.monotonic()
        dt, self.last = now - self.last, now
        vx, vy, wz = self.cmd
        if abs(vx) > 0.01 and now - self.dir_since < self.lag:
            vx = 0.0                                  # still getting going after a direction change
        if abs(vx) < 0.01 and self.coast_left > 0:
            vx = 0.10
            self.coast_left -= 0.10 * dt
        if self.vy_ignored:
            vy = 0.0
        vy *= self.side_gain
        wz *= self.turn_gain
        near = self.x > self.riser - 0.2
        if self.x > self.riser - 0.19 and not self.at_riser:   # toes at the riser (blocked: -0.17)
            self.at_riser = True
        if self.at_riser and self.x < self.riser - 0.22:   # backed off: the next go is a new attempt
            self.at_riser = False
            self.attempt += 1
        if self.attempt <= self.blocked and vx > 0 and self.x + vx * dt > self.riser - 0.17:
            vx = 0.0                                  # toes against the riser, never gets up
        if self.attempt <= self.slide and near and vx > 0 and self.x < self.riser:
            vy += 0.15                                # feet slipping on the metal
        self.yaw += wz * dt
        self.x += (vx * math.cos(self.yaw) - vy * math.sin(self.yaw)) * dt
        self.y += (vx * math.sin(self.yaw) + vy * math.cos(self.yaw)) * dt
        self.max_x, self.min_x = max(self.max_x, self.x), min(self.min_x, self.x)
        m = Imu()
        half = math.radians(-self.pitch()) / 2       # ROS pitch is nose down
        m.orientation.w, m.orientation.y = math.cos(half), math.sin(half)
        self.imu_pub.publish(m)

    def publish_odom(self):
        ox = self.x
        p = self.x - self.riser
        if self.odom_jump and not self.jumped and p > 0.2:
            ox += 0.30                                # one bad update
            self.jumped = True
        if (self.odom_runaway and p > self.runaway_from and self.x < self.far_edge - 0.2) or \
                (self.odom_runaway_down and self.x > self.far_edge):
            self.drift += 0.3                         # FAST-LIO lost: odom flies off
            ox += self.drift
        o = Odometry()
        o.pose.pose.position.x, o.pose.pose.position.y = ox, self.y
        o.pose.pose.position.z = self.ground(self.x) + 0.345
        oyaw = self.yaw0 + (self.yaw - self.yaw0) * self.odom_yaw_scale
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = math.sin(oyaw / 2), math.cos(oyaw / 2)
        self.odom_pub.publish(o)

    def detect(self):
        d = self.riser - self.x
        on_top = self.riser + 2 * TREAD <= self.x < self.far_edge + TREAD - 0.17   # until it noses down
        if on_top and not self.no_down_view:       # level on top: hidden drop at the feet, read 10 cm short
            det = {'edges': [{'kind': 'drop', 'distance': 0.25, 'height': -(sum(DOWN) - 0.10), 'via_gap': True}],
                   'seen_from': 0.75, 'yaw_to_square_deg': None, 'corridor_turn_deg': 0.0}
        elif on_top:
            det = {'edges': [], 'seen_from': 0.75, 'yaw_to_square_deg': None, 'corridor_turn_deg': 0.0}
        elif d >= self.clear_from:
            # like the detector: distances square to the edges (the corridor turns to face them if
            # more than 3 deg off), the angle to square up, and the side frames read across the
            # steps along the robot's heading (centre = where the stairs' middle line is, across it)
            deg = math.degrees(self.yaw)
            turn = -deg if 3.0 <= abs(deg) <= 45.0 else 0.0
            dd = d if turn else d / math.cos(self.yaw)
            edges = [{'kind': 'up', 'distance': dd, 'height': 0.14, 'via_gap': False, 'level_before': 0.0,
                      'level_after': 0.14},
                     {'kind': 'up', 'distance': dd + 0.2, 'height': 0.12, 'via_gap': False, 'level_before': 0.14,
                      'level_after': 0.26}]
            r = d / math.cos(self.yaw) + 0.4
            centre = -(self.y + r * math.sin(self.yaw)) / math.cos(self.yaw)
            sq = -deg
            if self.rng:
                sq += self.rng.gauss(0.0, 1.2)
                centre += self.rng.gauss(0.0, 0.015)
            det = {'edges': edges, 'yaw_to_square_deg': sq, 'corridor_turn_deg': turn,
                   'stairs_centre': centre, 'stairs_width': 0.9}
        else:
            det = {'edges': [{'kind': 'up', 'distance': 0.25, 'height': 0.14, 'via_gap': True}],
                   'yaw_to_square_deg': None, 'corridor_turn_deg': 0.0}
        self.det_pub.publish(String(data=json.dumps(det)))


def speeds_by_position(logs):
    """Median commanded speed in the climb log: well before the riser / just before it / near the top."""
    rows = []
    for path in logs:
        for r in csv.DictReader(open(path)):
            if r.get('stage') == 'CLIMB' and r.get('past_riser_m') not in (None, '', 'nan'):
                rows.append((float(r['past_riser_m']), float(r['cmd_vx'])))
    def med(lo, hi):
        v = sorted(vx for p, vx in rows if lo <= p < hi and vx > 0.05)
        return round(v[len(v) // 2], 2) if v else None
    return (med(-0.9, -0.45), med(-0.25, -0.05), med(0.33, 0.6))


def live(pattern, out):
    return len(re.findall(r'^ +[\d.]+ s  ' + pattern, out, re.M))   # live lines only


def run_case(name, fake_kw, expect, args=('--speed', '0.25'), node=NODE):
    robot = FakeStairs(**fake_kw)
    ex = rclpy.executors.SingleThreadedExecutor()
    ex.add_node(robot)
    spinner = threading.Thread(target=ex.spin, daemon=True)
    spinner.start()
    home = tempfile.mkdtemp()
    p = subprocess.Popen([sys.executable, node, '--yes', '--label', name, *args], env=dict(os.environ, HOME=home),
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    p.wait(timeout=180)
    out = p.stdout.read()
    p.stdin.close()
    time.sleep(0.2)
    ex.shutdown()
    spinner.join(timeout=2.0)       # let the spin thread end before ROS shuts down (it aborted at exit once)
    robot.destroy_node()
    logs = glob.glob(os.path.join(home, 'climb_tests', '*.csv'))
    stages = [row['stage'] for row in csv.DictReader(open(logs[0]))] if logs else []
    modes = [c for c in robot.codes if c in (MANUAL, AUTO)]
    rlog = [l for l in logs if '_routine' in l]
    st_t = [float(row['t_s']) for row in csv.DictReader(open(rlog[0])) if row['stage'] == 'SETTLE'] if rlog else []
    got = {'result': next((l.split('Result: ')[1].split(' ')[0].rstrip('.') for l in out.splitlines()
                           if l.startswith('Result: ')), None),
           'descent': next((l.split('Descent result: ')[1].split(' ')[0].rstrip('.') for l in out.splitlines()
                            if l.startswith('Descent result: ')), None),
           'ends in manual': bool(modes) and modes[-1] == MANUAL,
           'Pose or stick sent': POSE in robot.codes or STICK in robot.codes,
           'past bottom edge (m)': round(robot.max_x - robot.bottom, 2),
           'end yaw (deg)': round(math.degrees(robot.yaw), 1),
           'speeds': speeds_by_position(logs),
           'moved (m)': round(robot.max_x - fake_kw.get('start_x', 0.0), 2),
           'backed (m)': round(fake_kw.get('start_x', 0.0) - robot.min_x, 2),
           'back offs': live('BACK_OFF:', out),
           'retries': live('CLIMB: retry from', out),
           'centred': live('RETRY: centred', out),
           'no vy': live('RETRY: sideways command had no effect', out),
           'odom jump ignored': live('odom jump', out),
           'stood': live('hard stop at .* still tilted', out),
           'crept': live('still tilted after', out),
           'align moves': live('[A-Z_]+: align [0-9]', out),
           'manual sent': MANUAL in robot.codes,
           'H-Step arrived': HSTEP in robot.codes,
           'past riser (m)': round(robot.max_x - robot.riser, 2),
           'end y (m)': round(robot.y, 2),
           'stages': sorted(set(stages)),
           'climb settle (s)': round(st_t[-1] - st_t[0], 1) if st_t else None}
    ok = all(f(got[k]) for k, f in expect.items())
    print(f'{name}: {"ok" if ok else "FAIL"}  {got}', flush=True)
    if not ok:
        print('   ' + out.replace('\n', '\n   '))
    return ok


TOP = {'start_x': 1.49}
PROFILE = ('--speed', '0.15', '--step-speed', '0.25', '--top-speed', '0.10')             # standing on top, as after a climb (far edge 0.25 m ahead)
DOWN_ARGS = ('--down-speed', '0.10')
WALL_BEHIND = ('--speed', '0.25', '--no-approach', '--standoff-min', '0.40', '--max-retries', '0')
CASES = {
    'approach_far': ({'start_x': -0.8}, {'result': lambda v: v == 'DONE', 'back offs': lambda v: v == 0},),
    'backup_close': ({'start_x': 0.28}, {'result': lambda v: v == 'DONE', 'backed (m)': lambda v: 0.2 <= v <= 0.35,
                                         'back offs': lambda v: v == 0}),
    'speed_profile': ({}, {'result': lambda v: v == 'DONE', 'speeds': lambda v: v == (0.15, 0.25, 0.1)}, PROFILE),
    'align_offcentre': ({'start_y': 0.12}, {'result': lambda v: v == 'DONE', 'end y (m)': lambda v: abs(v) <= 0.04},
                        ('--speed', '0.25', '--align')),
    'align_turned': ({'start_yaw_deg': 8.0}, {'result': lambda v: v == 'DONE', 'end yaw (deg)': lambda v: abs(v) <= 2.0},
                     ('--speed', '0.25', '--align')),
    'align_small_turn': ({'start_yaw_deg': 2.8, 'start_y': 0.15},
                         {'result': lambda v: v == 'DONE', 'end yaw (deg)': lambda v: abs(v) <= 2.0,
                          'end y (m)': lambda v: abs(v) <= 0.05}, ('--speed', '0.25', '--align')),
    'align_sluggish': ({'start_yaw_deg': 9.0, 'start_y': -0.18, 'turn_gain': 0.5, 'side_gain': 0.5, 'noise': True},
                       {'result': lambda v: v == 'DONE', 'end yaw (deg)': lambda v: abs(v) <= 2.5,
                        'end y (m)': lambda v: abs(v) <= 0.06, 'align moves': lambda v: v >= 2},
                       ('--speed', '0.25', '--align')),
    'align_odom_off': ({'start_yaw_deg': 12.0, 'start_y': 0.15, 'odom_yaw_scale': 1.3, 'noise': True},
                       {'result': lambda v: v == 'DONE', 'end yaw (deg)': lambda v: abs(v) <= 2.5,
                        'end y (m)': lambda v: abs(v) <= 0.06, 'align moves': lambda v: v >= 3},
                       ('--speed', '0.25', '--align')),
    'align_cannot_centre': ({'start_y': 0.20, 'vy_ignored': True},
                            {'result': lambda v: v == 'GAVE_UP', 'past riser (m)': lambda v: v < -0.5,
                             'align moves': lambda v: v == 6}, ('--speed', '0.25', '--align')),
    'turned_no_align': ({'start_yaw_deg': 8.0}, {'result': lambda v: v == 'GAVE_UP', 'moved (m)': lambda v: v < 0.03}),
    'descend_clean': (TOP, {'descent': lambda v: v == 'DONE', 'past bottom edge (m)': lambda v: 0.25 <= v <= 0.45,
                            'Pose or stick sent': lambda v: not v, 'ends in manual': lambda v: not v},
                      DOWN_ARGS, DESCEND_NODE),
    'descend_nose_down': ({'start_x': 1.62}, {'descent': lambda v: v == 'DONE', 'past bottom edge (m)': lambda v: 0.25 <= v <= 0.45,
                                              'Pose or stick sent': lambda v: not v, 'ends in manual': lambda v: not v},
                          DOWN_ARGS, DESCEND_NODE),
    'descend_no_view': (dict(TOP, no_down_view=True), {'descent': lambda v: v == 'GAVE_UP', 'moved (m)': lambda v: v < 0.03},
                        DOWN_ARGS, DESCEND_NODE),
    # -60 deg at once: the node's own stop (-55) or the logic's (-50) may fire first; both stop + manual
    'descend_tip': (dict(TOP, tip_down=True), {'descent': lambda v: v != 'DONE', 'ends in manual': lambda v: v},
                    DOWN_ARGS, DESCEND_NODE),
    'descend_odom_runaway': (dict(TOP, odom_runaway_down=True),
                             {'descent': lambda v: v == 'DONE', 'past bottom edge (m)': lambda v: v >= 0.25},
                             DOWN_ARGS, DESCEND_NODE),
    'climb_then_descend': ({}, {'result': lambda v: v == 'DONE', 'descent': lambda v: v == 'DONE',
                                'climb settle (s)': lambda v: v is not None and v <= 0.7,
                                'past bottom edge (m)': lambda v: 0.25 <= v <= 0.45, 'ends in manual': lambda v: not v},
                           ('--speed', '0.25', '--descend') + DOWN_ARGS, NODE),
    'gait_late_link': ({'late_link': 0.8}, {'H-Step arrived': lambda v: v, 'result': lambda v: v == 'DONE'}),
    'clean': ({}, {'result': lambda v: v == 'DONE', 'back offs': lambda v: v == 0, 'H-Step arrived': lambda v: v,
                   'manual sent': lambda v: not v, 'past riser (m)': lambda v: 0.45 <= v <= 0.57,
                   'climb settle (s)': lambda v: v is not None and v >= 2.8}),     # no --descend: full 3 s
    'stuck_last_step': ({'level_at': 0.57}, {'result': lambda v: v == 'DONE', 'stood': lambda v: v == 1,
                                              'crept': lambda v: v == 1, 'past riser (m)': lambda v: 0.56 <= v <= 0.63,
                                              'manual sent': lambda v: not v}),
    'tilted_to_edge': ({'level_at': 0.9}, {'result': lambda v: v == 'DONE', 'crept': lambda v: v == 1,
                                           'past riser (m)': lambda v: v <= 0.63}),
    'levels_in_stop': ({'level_at': 0.57, 'coast': 0.06}, {'result': lambda v: v == 'DONE', 'stood': lambda v: v == 1,
                                                           'crept': lambda v: v == 0, 'past riser (m)': lambda v: v <= 0.63}),
    # The tile executor with a wall right behind (13 Nov, course 2: stairs off a dead-end tile):
    # from the tile centre, 0.47 m before the riser, never backwards.
    'wall_behind': ({'start_x': 0.53, 'clear_from': 0.3},
                    {'result': lambda v: v == 'DONE', 'backed (m)': lambda v: v <= 0.02,
                     'back offs': lambda v: v == 0}, WALL_BEHIND),
    'wall_behind_blocked': ({'start_x': 0.53, 'clear_from': 0.3, 'blocked': 9},
                            {'result': lambda v: v == 'GAVE_UP', 'backed (m)': lambda v: v <= 0.02,
                             'back offs': lambda v: v == 0}, WALL_BEHIND),
    'blocked_once': ({'blocked': 1}, {'result': lambda v: v == 'DONE', 'back offs': lambda v: v == 1,
                                      'retries': lambda v: v == 1, 'manual sent': lambda v: not v}),
    'blocked': ({'blocked': 9}, {'result': lambda v: v == 'GAVE_UP', 'back offs': lambda v: v == 2,
                                 'retries': lambda v: v == 2, 'manual sent': lambda v: not v,
                                 'past riser (m)': lambda v: v < -0.15}),
    'slide_centre': ({'slide': 1}, {'result': lambda v: v == 'DONE', 'back offs': lambda v: v == 1,
                                    'centred': lambda v: v == 1, 'stages': lambda v: 'CENTRE' in v,
                                    'end y (m)': lambda v: abs(v) < 0.06}),
    'slide_no_vy': ({'slide': 9, 'vy_ignored': True},
                    {'result': lambda v: v == 'GAVE_UP', 'no vy': lambda v: v >= 1,
                     'manual sent': lambda v: not v}),
    'tip': ({'tip': True}, {'manual sent': lambda v: v, 'result': lambda v: v == 'CLIMB'}),
    'too_close': ({'riser': 0.45}, {'result': lambda v: v == 'GAVE_UP', 'past riser (m)': lambda v: v < -0.44}),
    'odom_jump': ({'odom_jump': True}, {'result': lambda v: v == 'DONE', 'odom jump ignored': lambda v: v >= 1,
                                        'past riser (m)': lambda v: v >= 0.45}),
    'odom_runaway': ({'odom_runaway': True}, {'result': lambda v: v == 'DONE', 'manual sent': lambda v: not v,
                                              'past riser (m)': lambda v: 0.44 <= v <= 0.62}),   # by pitch on the stairs
    'odom_runaway_bottom': ({'odom_runaway': True, 'runaway_from': -0.6},
                            {'result': lambda v: v == 'ABORTED', 'manual sent': lambda v: v,
                             'past riser (m)': lambda v: v < 0.0}),
}


def main():
    names = sys.argv[1:]
    if not names:                  # all cases, each in its own process (a fresh ROS context each)
        results = []
        for n in CASES:
            p = subprocess.run([sys.executable, __file__, n], capture_output=True, text=True, timeout=300)
            lines = [l for l in p.stdout.splitlines() if l.strip() and 'PASSED' not in l and 'FAILED' not in l]
            print('\n'.join(lines), flush=True)
            results.append(p.returncode == 0)
        print('\nALL PASSED' if all(results) else '\nSOME FAILED')
        sys.exit(0 if all(results) else 1)
    rclpy.init()
    results = [run_case(n, *CASES[n]) for n in names]
    rclpy.shutdown()
    print('\nALL PASSED' if all(results) else '\nSOME FAILED')
    sys.exit(0 if all(results) else 1)


if __name__ == '__main__':
    main()
