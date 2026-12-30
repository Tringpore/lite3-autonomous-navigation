#!/usr/bin/env python3
"""
Test planner for uneven_terrain_node: straight, a phased 90 deg turn at the wall, straight.

Stands in for Nav2 on /cmd_vel_nav (the node's planner input), like
`ros2 topic pub -r 10 /cmd_vel_nav ... {linear: {x: 0.15}}`, but:

  1. STRAIGHT   forward at --speed, until the node reports a wall ahead while
                crossing (its debug 'wall_ahead' under --wall m: it has stopped),
                and only once the robot has crossed: --min-travel m from where
                the script started, or the body --min-cross m into the module or
                past its middle (debug 'zone'). A wall before that (turn_ladder_1,
                10 Nov: a doorway post at the start) is not the end wall.
  2. PRESTEP    step sideways --pre-side-dist m first, the same way as SIDESTEP
                below: through the doorway the robot reaches the ladder corner
                off its middle, near the outside wall (ladder_6, 6 Nov), and the
                first turn phase would otherwise start from there.
  3. --phases times (2 or 3), each a share of --angle:
       TURN     turn on the spot towards --turn until the IMU heading has turned
                this phase's share (measured from where the sequence started)
       SETTLE   hold still until the IMU says the heading is fixed (yaw rate under
                --settle-dps for --settle-s) and the body is level again; if the
                heading is more than --tol deg off this phase's target (feet in a
                slot can swing the body), turn back towards it and settle again
       SIDESTEP step sideways --side-dist m, measured on /odom along the robot's
                left at the start of the step (up to --side-timeout s; a timed
                1 s step often moved only 1-2 cm on the slots, turn_ladder_11).
                --side-dir turn (default): towards
                the turn side (left for a left turn). That moves the body away from
                both walls the turn sweeps towards (the end wall ahead, and the wall
                on the outside of the turn, which ladder_6 hit), and the robot ends
                nearer the middle of the corner. Skipped if the node's debug
                'side_gap' on that side is under --side-min m. --side-dir auto:
                towards the side with more room by 'side_gap' (it also counts posts
                up to 0.3 m ahead of the body, so it can pick the wrong side)
  4. STRAIGHT   forward again for --exit-dist m (/odom), then DONE: stop and hold.
                At the end wall the node handed steering to this script, so it
                follows the stop (--exit-dist 0: walk on until Ctrl-C).

Slips: from the wall on, whenever the IMU shows a slip (body rates averaged over
0.2 s above --slip-yaw-dps yaw or --slip-rp-dps roll / pitch; ladder_6: the
rugged gait walks at up to 37 / 67 dps, the slip at the turn hit 200 / 143), it
stops stepping (STABILISE) for at least --slip-hold s and until the body has
stopped moving (heading fixed, roll and pitch rates calm), then carries on
where it was, tilted or not: a turn re-checks its
heading first, a sidestep finishes its distance. Before the wall, on the
terrain, the node walks on its own and ignores this script (it has its own
stuck and tip-over aborts).

Heading from /imu/data's orientation (ladder_6, 6 Nov: the body swung 27 deg
the wrong way as the feet dropped into the ladder's slots, and FAST-LIO's
odometry jumped; the IMU heading agreed with the integrated gyro). A tilted
body is not a reason to wait: only motion is (--max-tilt, off by default,
pauses the turn while roll or pitch is off by more than that).

Run it in place of the T4 `ros2 topic pub` command:

  python3 turn_test_planner.py --turn left --phases 3

It only sends Nav2-style speed requests; uneven_terrain_node decides what the
robot does (on the terrain it caps turning at 0.15 rad/s and sideways at
0.08 m/s). Ctrl-C stops this script, NOT the robot: on the terrain the node
walks on along its heading without a planner. The stop is Enter on the typed
`lite3_manual` (T3).
"""

import argparse
from collections import deque
import json
import math

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu
from std_msgs.msg import String


def rpy_of(q):
    roll = math.atan2(2.0 * (q.w * q.x + q.y * q.z), 1.0 - 2.0 * (q.x * q.x + q.y * q.y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (q.w * q.y - q.z * q.x))))
    yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
    return roll, pitch, yaw


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class TurnTestPlanner(Node):
    def __init__(self, a):
        super().__init__('turn_test_planner')
        self.a = a
        self.sign = 1.0 if a.turn == 'left' else -1.0      # + angular.z = left
        self.phase = 'STRAIGHT'
        self.k = 0                     # current turn phase, 1..phases
        self.phase_t = 0.0             # when the current phase started
        self.yaw = None                # IMU heading, rad
        self.tilt = 0.0                # max(|roll|, |pitch|) change from the first reading, deg
        self.rate_dps = 0.0            # |yaw rate|, deg/s
        self.level = None              # (roll, pitch) at start
        self.start_yaw = None          # heading when the turn sequence began
        self.still_since = None
        self.side_gap = None           # (left, right) from the node, m (inf: nothing)
        self.node_state = None
        self.now = 0.0
        self.rates = deque()           # (t, |roll|, |pitch|, |yaw| rate dps), last 0.2 s
        self.resume = None             # (phase, time already spent in it) after a slip
        self.slips = 0
        self.start_xy = None           # odom (x, y) from the node's first debug message
        self.moved = 0.0               # m from there
        self.odom_xy = None            # latest /odom (x, y)
        self.odom_yaw = 0.0            # and its heading, rad
        self.step_from = None          # ((x, y), heading) where the current sidestep began
        self.exit_from = None          # /odom (x, y) when the last turn phase ended
        self.create_subscription(Odometry, a.odom_topic, self.on_odom, 10)
        self.pub = self.create_publisher(Twist, a.cmd_topic, 10)
        self.create_subscription(Imu, a.imu_topic, self.on_imu, qos_profile_sensor_data)
        self.create_subscription(String, a.debug_topic, self.on_debug, 10)
        self.create_timer(1.0 / a.rate, self.tick)
        self.say(f'STRAIGHT at {a.speed} m/s on {a.cmd_topic}. At a wall (< {a.wall} m): turn '
                 f'{a.turn} {a.angle:.0f} deg in {a.phases} phases (turn, settle, sidestep), '
                 'then straight again. Stop the robot: Enter in T3.')

    def say(self, text):
        self.get_logger().info(text)

    # ------------------------------------------------------------- inputs
    def on_imu(self, msg):
        q = msg.orientation
        if q.w == 0.0 and q.x == 0.0 and q.y == 0.0 and q.z == 0.0:
            return
        roll, pitch, yaw = rpy_of(q)
        if self.level is None:
            self.level = (roll, pitch)
        self.tilt = math.degrees(max(abs(wrap(roll - self.level[0])),
                                     abs(wrap(pitch - self.level[1]))))
        w = msg.angular_velocity                                  # rad/s on Robot 3
        self.rate_dps = abs(math.degrees(w.z))
        self.yaw = yaw
        t = self.get_clock().now().nanoseconds * 1e-9
        self.rates.append((t, abs(math.degrees(w.x)), abs(math.degrees(w.y)), self.rate_dps))
        while self.rates and self.rates[0][0] < t - 0.2:
            self.rates.popleft()

    def on_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        self.odom_xy = (p.x, p.y)
        self.odom_yaw = rpy_of(q)[2]

    def start_step(self):
        """Remember where a sidestep starts (/odom), so it is measured, not timed."""
        self.step_from = (None if self.odom_xy is None
                          else (self.odom_xy, self.odom_yaw))

    def step_done(self, dist, vy):
        """
        Tell whether a sidestep is done: moved `dist` m sideways, or --side-timeout s passed.

        Sideways is /odom along the robot's left at the start, signed like vy. Timed at
        0.08 m/s for 1 s, the robot moved 1.3 / 1.7 cm in turn_ladder_11 (13.5 / 1.7 cm in
        turn_ladder_9): in the rugged gait, with the feet in the ladder's slots, it often
        barely starts within the second.
        """
        if self.now - self.phase_t >= self.a.side_timeout:
            if dist > 0.0:
                self.get_logger().warn(f'sidestep: not {dist:.2f} m after '
                                       f'{self.a.side_timeout:.0f} s: going on')
            return True
        if self.step_from is None or self.odom_xy is None:     # no odometry: timed, as before
            return self.now - self.phase_t >= dist / self.a.side_speed
        (x0, y0), h = self.step_from
        dx, dy = self.odom_xy[0] - x0, self.odom_xy[1] - y0
        left = -math.sin(h) * dx + math.cos(h) * dy
        return math.copysign(1.0, vy) * left >= dist

    def slipping(self):
        """Tell whether the 0.2 s mean body rates say the robot slipped: (bool, text)."""
        if len(self.rates) < 5:
            return False, ''
        n = len(self.rates)
        roll = sum(r[1] for r in self.rates) / n
        pitch = sum(r[2] for r in self.rates) / n
        yaw = sum(r[3] for r in self.rates) / n
        if yaw > self.a.slip_yaw_dps or max(roll, pitch) > self.a.slip_rp_dps:
            return True, f'yaw {yaw:.0f} dps, roll {roll:.0f}, pitch {pitch:.0f}'
        return False, ''

    def on_debug(self, msg):
        try:
            d = json.loads(msg.data)
        except ValueError:
            return
        self.node_state = d.get('state')
        gap = d.get('side_gap')
        if gap is not None and len(gap) == 2:
            self.side_gap = tuple(math.inf if g is None else float(g) for g in gap)
        pose = d.get('pose')
        if pose is not None and len(pose) >= 2:
            if self.start_xy is None:
                self.start_xy = (float(pose[0]), float(pose[1]))
            self.moved = math.hypot(pose[0] - self.start_xy[0], pose[1] - self.start_xy[1])
        wall = d.get('wall_ahead')
        if (self.phase == 'STRAIGHT' and self.node_state in ('CROSSING', 'EXIT_CONFIRM')
                and wall is not None and wall < self.a.wall):
            # The end wall only counts once the robot has crossed (10 Nov, turn_ladder_1: the
            # node turned the robot 25 deg into a doorway post at the start, reported a wall
            # 0.22 m ahead in CROSSING, and this script turned on the start tile). The distance
            # moved is the main test: in turn_ladder_5 the robot stopped at the end wall with
            # its body only 0.38 m into the 0.92 m ladder, and the node then re-measured the
            # zone from there (base_s back to 0), so the zone alone never said "crossed".
            zone = d.get('zone') or {}
            base_s = zone.get('base_s')
            crossed = (self.moved >= self.a.min_travel
                       or zone.get('past_mid') is True
                       or (base_s is not None and base_s >= self.a.min_cross))
            if not crossed:
                self.get_logger().warn(
                    f'wall {wall:.2f} m ahead but the robot has not crossed yet (into the '
                    f'module {base_s if base_s is not None else "?"} m, moved {self.moved:.2f} '
                    f'm): NOT turning. If it is stuck, Enter in T3', throttle_duration_sec=2.0)
                return
            if self.yaw is None:
                self.get_logger().warn('wall ahead but no IMU heading yet: cannot turn',
                                       throttle_duration_sec=2.0)
                return
            self.start_yaw = self.yaw
            self.say(f'wall {wall:.2f} m ahead ({self.node_state}): turning {self.a.turn} '
                     f'{self.a.angle:.0f} deg in {self.a.phases} phases')
            if self.a.pre_side_dist > 0.0:
                self.say(f'PRESTEP {self.a.pre_side_dist:.2f} m before the first turn')
                self.go('PRESTEP')
                self.start_step()
            else:
                self.begin_phase(1)

    # ------------------------------------------------------------- phases
    def turned_deg(self):
        """Degrees turned towards --turn since the sequence began (IMU)."""
        return math.degrees(self.sign * wrap(self.yaw - self.start_yaw))

    def target_deg(self):
        return self.a.angle * self.k / self.a.phases

    def go(self, phase):
        self.phase = phase
        self.phase_t = self.now
        self.still_since = None

    def begin_phase(self, k):
        self.k = k
        self.say(f'phase {k}/{self.a.phases}: TURN to {self.target_deg():.0f} deg')
        self.go('TURN')

    def settled(self):
        """IMU: the body has stopped moving (yaw, roll and pitch rates low) for settle_s."""
        n = len(self.rates)
        rp = max(sum(r[1] for r in self.rates), sum(r[2] for r in self.rates)) / n if n else 0.0
        calm = self.rate_dps <= self.a.settle_dps and rp <= self.a.calm_rp_dps
        if self.a.max_tilt > 0.0 and self.tilt > self.a.max_tilt:
            calm = False
        if not calm:
            self.still_since = None
            return False
        if self.still_since is None:
            self.still_since = self.now
        return self.now - self.still_since >= self.a.settle_s

    def tick(self):
        self.now = self.get_clock().now().nanoseconds * 1e-9
        a = self.a
        msg = Twist()
        if self.phase not in ('STRAIGHT', 'STABILISE'):
            slip, why = self.slipping()
            if slip:
                self.slips += 1
                self.resume = (self.phase, self.now - self.phase_t)
                self.get_logger().warn(f'SLIP ({why}) during {self.phase}: stopping to '
                                       f'stabilise (slip {self.slips})')
                self.go('STABILISE')
        if self.phase == 'STABILISE':
            if self.now - self.phase_t >= a.slip_hold and self.settled():
                phase, spent = self.resume
                if phase in ('TURN', 'SETTLE'):
                    phase, spent = 'SETTLE', 0.0     # re-check the heading before turning on
                self.say(f'stable again after {self.now - self.phase_t:.1f} s '
                         f'(tilt {self.tilt:.0f} deg): back to {phase}')
                self.go(phase)
                self.phase_t = self.now - spent      # a sidestep finishes its distance
            elif self.now - self.phase_t > a.slip_hold + a.settle_timeout:
                self.get_logger().warn('not stable yet (yaw rate {:.0f} dps, tilt {:.0f} deg): '
                                       'still holding; Enter in T3 to stop'.format(
                                           self.rate_dps, self.tilt), throttle_duration_sec=3.0)
        elif self.phase == 'STRAIGHT_AGAIN' and a.exit_dist > 0.0 and self.exit_from is not None \
                and self.odom_xy is not None and math.hypot(
                    self.odom_xy[0] - self.exit_from[0],
                    self.odom_xy[1] - self.exit_from[1]) >= a.exit_dist:
            self.say(f'{a.exit_dist:.2f} m past the corner: STOP (the rugged gait walks on '
                     '~10 cm). Done; Enter in T3, then Ctrl-C here')
            self.go('DONE')
        elif self.phase in ('STRAIGHT', 'STRAIGHT_AGAIN'):
            msg.linear.x = a.speed
        elif self.phase == 'TURN':
            err = self.target_deg() - self.turned_deg()
            if abs(err) <= a.tol / 2.0:
                self.go('SETTLE')
            elif a.max_tilt > 0.0 and self.tilt > a.max_tilt:
                self.get_logger().warn(f'body tilted {self.tilt:.0f} deg: pausing the turn',
                                       throttle_duration_sec=2.0)
            else:
                msg.angular.z = self.sign * math.copysign(a.turn_rate, err)
                self.get_logger().info(f'phase {self.k}: turned {self.turned_deg():.0f} / '
                                       f'{self.target_deg():.0f} deg (node {self.node_state})',
                                       throttle_duration_sec=2.0)
        elif self.phase == 'SETTLE':
            if self.settled():
                err = self.target_deg() - self.turned_deg()
                if abs(err) > a.tol:
                    self.say(f'phase {self.k}: heading settled {err:+.0f} deg off the '
                             f'{self.target_deg():.0f} deg target: correcting')
                    self.go('TURN')
                else:
                    self.say(f'phase {self.k}: heading fixed at {self.turned_deg():.0f} deg '
                             f'(target {self.target_deg():.0f}): SIDESTEP')
                    self.go('SIDESTEP')
                    self.start_step()
            elif self.now - self.phase_t > a.settle_timeout:
                self.get_logger().warn(f'phase {self.k}: not settled after {a.settle_timeout:.0f}'
                                       f' s (yaw rate {self.rate_dps:.0f} dps, tilt '
                                       f'{self.tilt:.0f} deg): still waiting; Enter in T3 '
                                       'to stop', throttle_duration_sec=3.0)
        elif self.phase == 'PRESTEP':
            vy = self.sidestep()
            if vy == 0.0 or self.step_done(a.pre_side_dist, vy):
                self.begin_phase(1)
            else:
                msg.linear.y = vy
        elif self.phase == 'SIDESTEP':
            vy = self.sidestep()
            if vy == 0.0 or self.step_done(a.side_dist, vy):
                if self.k < a.phases:
                    self.begin_phase(self.k + 1)
                else:
                    self.say(f'turned {self.turned_deg():.0f} deg in {a.phases} phases: '
                             'STRAIGHT again'
                             + (f' for {a.exit_dist:.2f} m' if a.exit_dist > 0.0 else ''))
                    self.exit_from = self.odom_xy
                    self.go('STRAIGHT_AGAIN')
            else:
                msg.linear.y = vy
        self.pub.publish(msg)

    def sidestep(self):
        """Sideways speed for SIDESTEP, + = left (0: no step this phase)."""
        a = self.a
        left, right = self.side_gap if self.side_gap is not None else (math.inf, math.inf)
        if a.side_dir == 'auto':
            if (math.isinf(left) and math.isinf(right)) or abs(left - right) <= a.side_balance:
                return 0.0
            return a.side_speed if left > right else -a.side_speed
        gap = left if self.sign > 0 else right
        if gap < a.side_min:
            self.get_logger().warn(f'phase {self.k}: only {gap:.2f} m on the {a.turn} side: '
                                   'no sidestep', throttle_duration_sec=5.0)
            return 0.0
        return self.sign * a.side_speed


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--turn', choices=['left', 'right'], required=True,
                    help='which way the course turns at the wall')
    ap.add_argument('--angle', type=float, default=90.0, help='degrees to turn in all')
    ap.add_argument('--phases', type=int, choices=[1, 2, 3], default=3,
                    help='turn in this many steps, each followed by settle + sidestep')
    ap.add_argument('--speed', type=float, default=0.15, help='forward m/s')
    ap.add_argument('--turn-rate', type=float, default=0.3,
                    help='rad/s requested (the node caps it at 0.15 on the terrain)')
    ap.add_argument('--tol', type=float, default=5.0,
                    help='deg: a settled heading further than this off the phase target '
                    'is corrected')
    ap.add_argument('--settle-dps', type=float, default=3.0,
                    help='heading counts as fixed below this yaw rate (deg/s)')
    ap.add_argument('--settle-s', type=float, default=0.8, help='... for this long')
    ap.add_argument('--settle-timeout', type=float, default=8.0,
                    help='warn when not settled after this long (s)')
    ap.add_argument('--calm-rp-dps', type=float, default=10.0,
                    help='settled: roll and pitch rates (0.2 s mean) under this too (deg/s)')
    ap.add_argument('--max-tilt', type=float, default=0.0,
                    help='if > 0: also wait while roll or pitch is off by more than this (deg)')
    ap.add_argument('--side-speed', type=float, default=0.08,
                    help='m/s sideways (the node caps it at 0.08 on the terrain)')
    ap.add_argument('--side-dist', type=float, default=0.08,
                    help='m sideways per phase, measured on /odom; 0 = no sidesteps')
    ap.add_argument('--side-timeout', type=float, default=4.0,
                    help='give a sidestep up after this long (s) if it has not moved that far')
    ap.add_argument('--pre-side-dist', type=float, default=0.08,
                    help='m sideways before the first turn phase; 0 = none')
    ap.add_argument('--side-dir', choices=['turn', 'auto'], default='turn',
                    help='turn: towards the turn side; auto: towards the larger side gap')
    ap.add_argument('--side-min', type=float, default=0.03,
                    help='turn: skip the sidestep when the gap on that side is under this (m)')
    ap.add_argument('--side-balance', type=float, default=0.04,
                    help='auto: no sidestep when the side gaps differ by less than this (m)')
    ap.add_argument('--wall', type=float, default=0.45,
                    help='start turning when the node sees a wall closer than this (m, front '
                    'feet to wall); keep it above crossing.wall_stop_distance (0.4)')
    ap.add_argument('--min-travel', type=float, default=0.6,
                    help='the wall only counts once the robot has moved this far since the '
                    'script started (m) ...')
    ap.add_argument('--min-cross', type=float, default=0.5,
                    help="... or its body is this far into the module (m, the node's zone "
                    'base_s) or past its middle')
    ap.add_argument('--slip-yaw-dps', type=float, default=80.0,
                    help='slip: yaw rate over this (deg/s, 0.2 s mean); walking reaches ~37')
    ap.add_argument('--slip-rp-dps', type=float, default=110.0,
                    help='slip: roll or pitch rate over this (deg/s, 0.2 s mean); walking ~67')
    ap.add_argument('--slip-hold', type=float, default=2.0,
                    help='after a slip, stand still at least this long (s)')
    ap.add_argument('--rate', type=float, default=10.0, help='Hz')
    ap.add_argument('--exit-dist', type=float, default=0.9,
                    help='after the turn, walk this far (m, /odom) and stop: about the next '
                    "tile's centre with the rugged gait's ~10 cm walk-on (turn_ladder_7, 10 Nov: "
                    'without it the robot walked 1.9 m on to the far wall). 0 = until Ctrl-C')
    ap.add_argument('--odom-topic', default='/odom')
    ap.add_argument('--cmd-topic', default='/cmd_vel_nav')
    ap.add_argument('--imu-topic', default='/imu/data')
    ap.add_argument('--debug-topic', default='/uneven_terrain_node/debug')
    a, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    node = TurnTestPlanner(a)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
