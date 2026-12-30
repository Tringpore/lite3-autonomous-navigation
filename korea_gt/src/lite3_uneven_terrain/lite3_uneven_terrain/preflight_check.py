r"""
Pre-flight check for the uneven terrain node. Sends nothing to the robot.

    P=$(ros2 pkg prefix lite3_uneven_terrain)/share/lite3_uneven_terrain/config
    ros2 run lite3_uneven_terrain preflight_check --ros-args --params-file $P/uneven_terrain.yaml

First it runs lite3_climb's own preflight (ROS_DOMAIN_ID, transfer_interfaces,
the course bridge's IMU rates, /odom, the depth image, the step detector,
robot level, /cmd_vel and /simple_cmd listeners): -p climb_preflight:=false
skips it. Then it adds what only this node needs:
    parameters valid
    /odom is base_link in odom (lite3_launcher's odom_relay)
    the elevation map arrives, in the same frame, and covers the ground nearby
    what the classifier makes of the ground ahead right now
    the units of /imu/data angular_velocity (needs the dog marching in place)
Exit code 1 if anything failed.
"""

import math
import subprocess
import sys
import time

from geometry_msgs.msg import Twist
from grid_map_msgs.msg import GridMap
from lite3_climb.climb_test import tilt_from_imu
from lite3_step_detector.node import msg_to_grid
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile
from sensor_msgs.msg import Imu

from .common import Cmd
from .geometry import make_transform, quat_to_rot
from .map_input import snapshot_from_gridmap
from .params import validate_params
from .pipeline import UnevenTerrainPipeline
from .ros_params import declare_and_load

PASS, WARN, FAIL = 'PASS', 'WARN', 'FAIL'


class Rate:

    def __init__(self):
        self.count, self.first, self.last, self.frame = 0, None, None, None

    def hit(self, now, frame=None):
        self.count += 1
        self.first = self.first if self.first is not None else now
        self.last = now
        if frame is not None:
            self.frame = frame

    def hz(self):
        if self.count < 2 or self.last == self.first:
            return 0.0
        return (self.count - 1) / (self.last - self.first)


class Preflight(Node):

    def __init__(self):
        super().__init__('uneven_terrain_preflight')
        self.declare_parameter('duration', 5.0)
        self.declare_parameter('climb_preflight', True)
        self.p = declare_and_load(self)
        self.p.node.dry_run = True
        t = self.p.topics
        self.rates = {k: Rate() for k in ('odom', 'map', 'imu', 'cmd_in')}
        self.child_frame = None
        self.pose_xy = None
        self.imu_rows = []          # (t, roll, pitch, wx, wy) rad
        self.pipe = UnevenTerrainPipeline(self.p)
        self.map_frame = None
        self.create_subscription(Odometry, t.odom, self._odom, qos_profile_sensor_data)
        self.create_subscription(GridMap, t.elevation_map, self._map, 1)
        self.create_subscription(Imu, t.imu, self._imu, qos_profile_sensor_data)
        self.create_subscription(Twist, t.cmd_in, self._cmd, QoSProfile(depth=10))
        self.results = []

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _odom(self, msg):
        self.rates['odom'].hit(self._now(), msg.header.frame_id)
        self.child_frame = msg.child_frame_id
        q, pos = msg.pose.pose.orientation, msg.pose.pose.position
        try:
            self.pipe.update_base_pose(self._now(), make_transform(
                quat_to_rot(q.x, q.y, q.z, q.w), [pos.x, pos.y, pos.z]))
            self.pose_xy = (pos.x, pos.y)
        except ValueError:
            pass

    def _map(self, msg):
        self.rates['map'].hit(self._now(), msg.header.frame_id)
        self.pipe.set_map(self._now(), snapshot_from_gridmap(msg, msg_to_grid))

    def _imu(self, msg):
        now = self._now()
        self.rates['imu'].hit(now)
        pitch_up, roll, _ = tilt_from_imu(msg)
        r, pch = math.radians(roll), math.radians(-pitch_up)
        w = msg.angular_velocity
        self.pipe.add_imu(now, r, pch, w.x, w.y, w.z)
        self.imu_rows.append((now, r, pch, w.x, w.y))

    def _cmd(self, msg):
        self.rates['cmd_in'].hit(self._now())

    def add(self, level, name, detail):
        self.results.append((level, name, detail))

    def evaluate(self):
        p = self.p
        errors, warnings = validate_params(p)
        for e in errors:
            self.add(FAIL, 'parameters', e)
        for w in warnings:
            self.add(WARN, 'parameters', w)
        if not errors:
            self.add(PASS, 'parameters', 'all parameters valid')

        o = self.rates['odom']
        if o.count == 0:
            self.add(FAIL, f'topic {p.topics.odom}', 'no messages: start korea_gt_bringup '
                     'stack.launch.py (or lite3_launcher lite3_bringup.launch.py)')
        else:
            ok = o.hz() >= 5.0 and self.child_frame in ('base_link', '')
            self.add(PASS if ok else FAIL, f'topic {p.topics.odom}',
                     f'{o.hz():.1f} Hz, "{o.frame}" -> "{self.child_frame}"'
                     + ('' if ok else ' (expected about 10 Hz, odom -> base_link)'))

        m = self.rates['map']
        if m.count == 0:
            self.add(FAIL, f'topic {p.topics.elevation_map}', 'no messages: is '
                     'lite3_elevation_mapper running (stack.launch.py starts it after 5 s)?')
        else:
            same = o.frame is None or m.frame == o.frame
            self.add(PASS if m.hz() >= 5.0 and same else FAIL, f'topic {p.topics.elevation_map}',
                     f'{m.hz():.1f} Hz, frame "{m.frame}"'
                     + ('' if same else f' but odometry is in "{o.frame}"'))
            if self.pipe.map is not None and self.pose_xy is not None:
                frac = self.pipe.map.known_fraction_near(self.pose_xy, 1.5,
                                                         p.height_map.max_std)
                self.add(PASS if frac >= 0.3 else WARN, 'map coverage within 1.5 m',
                         f'{100 * frac:.0f}% of cells known (the camera and lidar see the '
                         'floor from about 0.45 m ahead; behind the robot stays unknown)')

        if self.rates['cmd_in'].count == 0:
            self.add(WARN, f'topic {p.topics.cmd_in}', 'no planner commands: this node stays '
                     'idle and publishes nothing until one arrives')
        else:
            self.add(PASS, f'topic {p.topics.cmd_in}', f'{self.rates["cmd_in"].hz():.1f} Hz')

        self._ground_ahead()
        self._check_imu_units()
        self.add(WARN if not self.p.node.dry_run else PASS, 'mode',
                 'checks only; nothing was sent to the robot')

    def _ground_ahead(self):
        """Report what the classifier makes of the map right now, looking straight ahead."""
        if self.pipe.map is None or self.pipe.t_odom_base is None:
            return
        now = self._now()
        self.pipe.set_planner_cmd(now, Cmd(0.2, 0.0, 0.0))     # pretend to walk forward
        res = self.pipe.tick(now)
        mp = res.debug.get('map', {})
        hit = res.debug.get('hit')
        text = (f"ground {mp.get('ground_ref', float('nan')):+.3f} m, {mp.get('uneven', 0)} "
                f"uneven cells, regions: {len(mp.get('eligible_regions', []))} eligible, "
                f"{len(mp.get('stairs_regions', []))} stairs, "
                f"{len(mp.get('too_high_regions', []))} too high in total")
        if hit:
            text += (f"; uneven terrain {hit['distance']:.2f} m ahead of the front feet "
                     f"(region up to {100 * hit['region_max_h']:.0f} cm)")
        elif 'stairs_ahead' in res.debug:
            text += f"; stairs {res.debug['stairs_ahead']:.2f} m ahead (left to lite3_climb)"
        else:
            text += '; nothing to cross within trigger.lookahead straight ahead'
        z = self.pipe.t_odom_base[2, 3]
        base_h = z - mp.get('ground_ref', z)
        ok = 0.30 <= base_h <= 0.40
        self.add(PASS if ok else WARN, 'terrain ahead', text + f'; base height {base_h:.3f} m'
                 + ('' if ok else ' (expected about 0.345 m: was FAST-LIO started standing '
                    'still on level floor?)'))

    def _check_imu_units(self):
        """rad/s or deg/s? Compare the reported rates with the change of roll and pitch."""
        rows = np.array(self.imu_rows)
        if len(rows) < 20:
            self.add(WARN, 'IMU rate units', 'too few IMU messages to check')
            return
        dt = np.diff(rows[:, 0])
        ok = dt > 1e-4
        if ok.sum() < 10:
            return
        d_att = np.hypot(np.diff(rows[:, 1])[ok] / dt[ok], np.diff(rows[:, 2])[ok] / dt[ok])
        rate = np.hypot(rows[1:, 3][ok], rows[1:, 4][ok])
        moving = float(np.sqrt(np.mean(d_att ** 2)))       # rad/s, from the attitude
        if math.degrees(moving) < 3.0:
            self.add(WARN, 'IMU rate units',
                     'not checked: the body barely moved. Re-run while the dog marches in '
                     f'place (configured: node.imu_rate_units = {self.p.node.imu_rate_units})')
            return
        ratio = float(np.sqrt(np.mean(rate ** 2))) / moving
        found = 'deg' if ratio > 15.0 else 'rad' if 0.4 < ratio < 4.0 else None
        if found is None:
            self.add(WARN, 'IMU rate units', f'unclear (reported / measured = {ratio:.1f})')
        elif found == self.p.node.imu_rate_units:
            self.add(PASS, 'IMU rate units', f'{found}/s, matches node.imu_rate_units '
                     f'(ratio {ratio:.1f})')
        else:
            self.add(FAIL, 'IMU rate units', f'/imu/data angular_velocity looks like {found}/s '
                     f'(ratio {ratio:.1f}) but node.imu_rate_units = '
                     f'{self.p.node.imu_rate_units}. Set it to "{found}".')

    def report(self) -> int:
        width = max(len(r[1]) for r in self.results)
        print('\n=========== lite3_uneven_terrain preflight ===========')
        for level, name, detail in self.results:
            print(f'[{level}] {name.ljust(width)}  {detail}')
        n_fail = sum(1 for r in self.results if r[0] == FAIL)
        n_warn = sum(1 for r in self.results if r[0] == WARN)
        print(f'======== {n_fail} FAIL, {n_warn} WARN, '
              f'{len(self.results) - n_fail - n_warn} PASS ========\n', flush=True)
        return 1 if n_fail else 0


def run_climb_preflight(secs: float) -> int:
    """lite3_climb's preflight, in its own process (it owns rclpy init/shutdown)."""
    print('=========== lite3_climb preflight ===========', flush=True)
    try:
        return subprocess.run([sys.executable, '-m', 'lite3_climb.preflight',
                               '--secs', f'{secs:g}'], timeout=secs + 30).returncode
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f'could not run lite3_climb preflight: {e}', flush=True)
        return 1


def main(args=None):
    rclpy.init(args=args)
    node = Preflight()
    duration = float(node.get_parameter('duration').value)
    climb = bool(node.get_parameter('climb_preflight').value)
    climb_code = 0
    if climb:
        node.destroy_node()
        rclpy.shutdown()
        climb_code = run_climb_preflight(duration)
        rclpy.init(args=args)
        node = Preflight()
    node.get_logger().info(f'listening for {duration:.1f} s; keep the robot standing still '
                           '(or marching in place, to check the IMU units)...')
    end = time.monotonic() + duration
    while rclpy.ok() and time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    node.evaluate()
    if climb:
        node.add(PASS if climb_code == 0 else FAIL, 'lite3_climb preflight',
                 'ALL OK' if climb_code == 0 else 'problems above (fix them first)')
    code = node.report()
    node.destroy_node()
    rclpy.shutdown()
    sys.exit(code)


if __name__ == '__main__':
    main()
