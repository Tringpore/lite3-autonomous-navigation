"""Before a run: is everything the climbing routine needs actually working? Sends nothing that
moves the robot (it creates /cmd_vel and /simple_cmd publishers only to see whether the course
bridge connects them, and never publishes on them).

  ros2 run lite3_climb preflight            # listens 5 s, prints one line per check
  ros2 run lite3_climb preflight --secs 8

Checks: ROS_DOMAIN_ID; transfer_interfaces sourced; /imu/data (the bridge: on 27 Oct it delivered
undecodable messages until a power cycle) and /livox/imu rates; /odom (FAST-LIO); /joint_states;
the depth image; step detector messages and what it sees; robot level; someone listening on
/cmd_vel and /simple_cmd. Exit code 0 = all OK.
"""
import argparse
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
from sensor_msgs.msg import Image, Imu, JointState
from std_msgs.msg import String

from lite3_climb.climb_test import SIMPLE_QOS, tilt_from_imu

TOPICS = [  # (topic, type, qos, lowest Hz that counts as ok, what it means if below)
    # IMUs: 120 Hz (was 70). The good runs had 126-200 Hz; FAST-LIO lost track at 23-27 Hz (29 Oct) and
    # 68-79 Hz passed the old check on 3 Nov while the course bridge was overloaded.
    ('/imu/data', Imu, qos_profile_sensor_data, 120.0,
     'robot IMU through the course bridge: overloaded? (stack.launch.py depth_relay on? power cycle)'),
    ('/livox/imu', Imu, qos_profile_sensor_data, 120.0, 'lidar IMU through the bridge (FAST-LIO needs it)'),
    ('/odom', Odometry, qos_profile_sensor_data, 3.5, 'FAST-LIO: start the stack (korea_gt_bringup stack.launch.py)'),
    ('/joint_states', JointState, qos_profile_sensor_data, 35.0, 'leg angles (only needed for foot analysis)'),
    ('/camera/depth/image_raw', Image, qos_profile_sensor_data, 7.0, 'depth camera (the mapper needs it)'),
    ('/step_detector/detection', String, 10, 1.4, 'step detector: start the stack'),
]


RELAY = ('/camera/depth_relay/image_raw', Image, qos_profile_sensor_data, 7.0,
         'depth relay (stack.launch.py depth_relay:=true): is it running?')


def topics_to_check():
    """TOPICS, but with the depth relay's image instead of the raw one when the relay is publishing:
    subscribing to the raw image in domain 6 would load the course bridge again."""
    rclpy.init()
    n = Node('preflight_probe')
    t0 = time.monotonic()
    while time.monotonic() - t0 < 1.0:
        rclpy.spin_once(n, timeout_sec=0.1)
    relay = n.count_publishers(RELAY[0]) > 0
    n.destroy_node()
    rclpy.try_shutdown()
    return [RELAY if t[0] == '/camera/depth/image_raw' else t for t in TOPICS] if relay else TOPICS


class Preflight(Node):
    def __init__(self, topics):
        super().__init__('preflight')
        self.topics = topics
        self.count = {t[0]: 0 for t in topics}
        self.first = {}
        self.imu = None
        self.det = None
        for topic, typ, qos, _, _ in topics:
            self.create_subscription(typ, topic, lambda m, t=topic: self.on_msg(t, m), qos)
        # Publishers only so the course bridge links these topics on demand; nothing is published.
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.simple_ok = True
        try:
            from transfer_interfaces.msg import MotionSimpleCMD
            self.simple_pub = self.create_publisher(MotionSimpleCMD, '/simple_cmd', SIMPLE_QOS)
        except ImportError:
            self.simple_ok = False

    def on_msg(self, topic, m):
        self.count[topic] += 1
        self.first.setdefault(topic, time.monotonic())
        if topic == '/imu/data':
            self.imu = tilt_from_imu(m)
        elif topic == '/step_detector/detection':
            self.det = json.loads(m.data)


def describe(det):
    if not det:
        return 'nothing'
    edges = det.get('edges') or []
    if not edges:
        return 'flat ahead'
    parts = []
    for e in edges[:3]:
        if e.get('height') is None:
            parts.append(f"{e.get('kind')} from {e.get('distance', 0):.2f} m")
        else:
            parts.append(f"{e.get('kind')} {100 * e['height']:+.1f} cm at {e['distance']:.2f} m"
                         + (' (HIDDEN)' if e.get('via_gap') else ''))
    out = '; '.join(parts)
    sq = det.get('yaw_to_square_deg')
    if sq is not None:
        out += f' | turn {sq:+.1f} deg to square'
    if det.get('stairs_centre') is not None and det.get('stairs_width') is not None:
        trust = '' if sq is not None and abs(sq) <= 3.0 else ' (not square: unreliable)'
        out += (f" | stairs centre {100 * det['stairs_centre']:+.0f} cm (+ = left), "
                f"width {100 * det['stairs_width']:.0f} cm{trust}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--secs', type=float, default=5.0)
    a = ap.parse_args([x for x in sys.argv[1:] if not x.startswith('--ros-args')])
    topics = topics_to_check()
    rclpy.init()
    node = Preflight(topics)
    t0 = time.monotonic()
    print(f'Listening for {a.secs:.0f} s (nothing is sent to the robot)...', flush=True)
    while time.monotonic() - t0 < a.secs:
        rclpy.spin_once(node, timeout_sec=0.05)
    dur = time.monotonic() - t0
    problems = 0

    def line(ok, name, detail):
        nonlocal problems
        problems += 0 if ok else 1
        print(f'  {"ok  " if ok else "FAIL"}  {name:28s} {detail}', flush=True)

    dom = os.environ.get('ROS_DOMAIN_ID', '(unset = 0)')
    line(dom == '6', 'ROS_DOMAIN_ID', f'{dom} (robot-pc uses 6)')
    line(node.simple_ok, 'transfer_interfaces', 'ok' if node.simple_ok else
         'not found: source ~/lite3_ws/install/setup.bash (needed for gait codes / manual mode)')
    for topic, _, _, hz_min, meaning in topics:
        n = node.count[topic]
        hz = n / max(1e-3, dur - (node.first.get(topic, t0) - t0)) if n else 0.0
        ok = hz >= hz_min
        line(ok, topic, f'{hz:6.1f} Hz' + ('' if ok else f'  <- {meaning}'))
    if node.imu:
        pitch, roll, src = node.imu
        line(abs(pitch) < 5 and abs(roll) < 5, 'robot level', f'pitch {pitch:+.1f}, roll {roll:+.1f} deg')
    else:
        line(False, 'robot level', 'no IMU data')
    line(node.det is not None, 'step detector sees', describe(node.det))
    cmd_l = node.count_subscribers('/cmd_vel')
    line(cmd_l > 0, '/cmd_vel listeners', f'{cmd_l}' + ('' if cmd_l else '  <- the robot would not hear speed commands'))
    if node.simple_ok:
        s_l = node.count_subscribers('/simple_cmd')
        line(s_l > 0, '/simple_cmd listeners', f'{s_l}' + ('' if s_l else '  <- gait / mode codes would not arrive'))
    print(f'\n{"ALL OK" if problems == 0 else f"{problems} problem(s)"}', flush=True)
    node.destroy_node()
    rclpy.try_shutdown()
    sys.exit(0 if problems == 0 else 1)


if __name__ == '__main__':
    main()
