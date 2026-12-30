"""
tiles_preflight: check everything the tile run needs is up (5 s, sends nothing).

  ros2 run lite3_tiles tiles_preflight [--seconds 5]

Checks, each 'ok' or 'FAIL' with a hint:
  /imu/data_full, /livox/imu_full   >= 120 Hz each (the IMU relay, 23 Nov: read straight from the
                                    robot's domain 63); without the relay running, /imu/data and
                                    /livox/imu through the course bridge (which throttles them
                                    when overloaded)
  /odom                             >= 8 Hz (FAST-LIO via odom_relay)
  /uneven_terrain_node/class_map    >= 0.5 Hz (the terrain node's map)
  /uneven_terrain_node/state        arriving; not ABORTED
  /tile_executor/status             arriving; the tile grid set (tile (0, 0) = the start pose)
  /cmd_vel_nav                      the terrain node listens to it (the executor's output)
  rugged gait code                  what the terrain node's config sends (RUG general expected)
Exit code 0 when all pass.
"""

import argparse
import glob
import json
import os
import sys
import time

from nav_msgs.msg import OccupancyGrid, Odometry
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Imu
from std_msgs.msg import String


class Counter(Node):
    def __init__(self):
        super().__init__('tiles_preflight')
        self.n = {'imu': 0, 'limu': 0, 'odom': 0, 'class_map': 0, 'state': 0, 'status': 0,
                  'depth': 0}
        self.state = None
        self.status = None
        self.imu_names = None
        self.create_subscription(Odometry, '/odom', lambda m: self._hit('odom'),
                                 qos_profile_sensor_data)
        self.create_subscription(OccupancyGrid, '/uneven_terrain_node/class_map',
                                 lambda m: self._hit('class_map'), 1)
        self.create_subscription(String, '/uneven_terrain_node/state', self._on_state, 10)
        self.create_subscription(CameraInfo, '/camera/depth_relay/camera_info',
                                 lambda m: self._hit('depth'), qos_profile_sensor_data)
        self.create_subscription(String, '/tile_executor/status', self._on_status, 10)

    def subscribe_imus(self, relay: bool):
        """Subscribe to the relayed IMUs if the relay runs, else the bridge's (never both)."""
        self.imu_names = (('/imu/data_full', '/livox/imu_full') if relay
                          else ('/imu/data', '/livox/imu'))
        self.create_subscription(Imu, self.imu_names[0], lambda m: self._hit('imu'),
                                 qos_profile_sensor_data)
        self.create_subscription(Imu, self.imu_names[1], lambda m: self._hit('limu'),
                                 qos_profile_sensor_data)
        for k in ('imu', 'limu'):
            self.n[k] = 0

    def _hit(self, k):
        self.n[k] += 1

    def _on_state(self, m):
        self._hit('state')
        self.state = m.data

    def _on_status(self, m):
        self._hit('status')
        try:
            self.status = json.loads(m.data)
        except ValueError:
            pass


def rugged_code() -> str:
    """
    Read gait.rugged_code from the installed terrain config, if any.

    The one tiles.launch.py loads first: the package on the sourced path (~/ws_tiles on the
    robot, sourced after ~/korea_gt), then the older fixed places.
    """
    pats = []
    try:
        from ament_index_python.packages import get_package_share_directory
        pats.append(os.path.join(get_package_share_directory('lite3_uneven_terrain'),
                                 'config', 'uneven_terrain.yaml'))
    except Exception:  # noqa: B902 - not installed / not sourced: the fixed places below
        pass
    pats += [os.path.expanduser('~/korea_gt/install/lite3_uneven_terrain/share/'
                                'lite3_uneven_terrain/config/uneven_terrain.yaml')]
    pats += glob.glob('/opt/**/uneven_terrain.yaml', recursive=False)
    for p in pats:
        if os.path.exists(p):
            for line in open(p):
                if 'rugged_code' in line:
                    return line.split(':', 1)[1].split('#')[0].strip().strip('"')
    return ''


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', type=float, default=5.0)
    a, ros_args = ap.parse_known_args(argv)
    rclpy.init(args=ros_args)
    node = Counter()
    # 23 Nov F43: with 1 s of discovery a second preflight missed the relay's publisher, took
    # the course bridge's /imu/data and /livox/imu (73 Hz, under load) and failed a stack that
    # ran on the relay at 200 Hz. Now: the relayed IMUs first, measured; the bridge's copies
    # only when nothing came from the relay in the whole window.
    node.subscribe_imus(True)
    t0 = time.monotonic()
    while time.monotonic() - t0 < a.seconds:
        rclpy.spin_once(node, timeout_sec=0.05)
    dt = time.monotonic() - t0
    hz = {k: v / dt for k, v in node.n.items()}
    relay = node.n['imu'] > 0 or node.n['limu'] > 0 or node.count_publishers('/imu/data_full') > 0
    if not relay:
        node.subscribe_imus(False)
        t1 = time.monotonic()
        while time.monotonic() - t1 < a.seconds:
            rclpy.spin_once(node, timeout_sec=0.05)
        d1 = time.monotonic() - t1
        hz['imu'], hz['limu'] = node.n['imu'] / d1, node.n['limu'] / d1
    listeners = node.count_subscribers('/cmd_vel_nav')
    rows = []

    def row(ok, name, value, hint):
        rows.append(ok)
        tail = '' if ok else '  <- ' + hint
        print(f"  {'ok  ' if ok else 'FAIL'}  {name:34s} {value:18s}{tail}")
    print('=========== tile run preflight ===========')
    body, lidar = node.imu_names
    hint = ('IMU relay: is the System Computer at 200 Hz? (domain 63: ros2 topic hz /imu/data); '
            'power cycle if 0' if relay else
            'course bridge overloaded (no IMU relay running: imu_relay:=true)? power cycle if 0')
    row(hz['imu'] >= 120.0, body, f"{hz['imu']:.0f} Hz", hint)
    row(hz['limu'] >= 120.0, lidar, f"{hz['limu']:.0f} Hz", hint + ' (FAST-LIO reads it)')
    row(hz['odom'] >= 8.0, '/odom', f"{hz['odom']:.1f} Hz",
        'FAST-LIO not running or no lidar (/livox/lidar)')
    # 21 Nov V42: the depth relay read nothing all run; the ladder ahead stayed unseen and the
    # first step walked onto it in the flat gait (tile_executor now refuses to start without it).
    row(hz['depth'] >= 3.0, '/camera/depth_relay/camera_info', f"{hz['depth']:.1f} Hz",
        'depth camera silent: T1 depth_relay "in 0.0 Hz"; restart the run (stop_run, start_run)')
    row(hz['class_map'] >= 0.5, '/uneven_terrain_node/class_map', f"{hz['class_map']:.1f} Hz",
        'terrain node not running, or no elevation map yet')
    row(node.state is not None and node.state != 'ABORTED', 'terrain node state',
        str(node.state), 'not running, or ABORTED: ~/reset then lite3_auto')
    st = node.status or {}
    row(bool(st), '/tile_executor/status', st.get('status', 'none'),
        'tile_executor not running (ros2 launch lite3_tiles tiles.launch.py)')
    row(listeners >= 1, '/cmd_vel_nav listeners', str(listeners),
        'nobody listens: the terrain node is not running')
    code = rugged_code()
    row(code.lower() in ('0x21010401', '0x21010407'), 'rugged gait code', code or 'not found',
        'expected 0x21010401 (RUG general) or 0x21010407 (H-Step)')
    bad = rows.count(False)
    print(f'\n{bad} problem(s)' if bad else '\nall ok')
    node.destroy_node()
    rclpy.shutdown()
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
