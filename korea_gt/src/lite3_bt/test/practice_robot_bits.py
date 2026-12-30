"""The robot parts the course tree needs that the Nav2 practice sim (nav_practice.launch.py) doesn't
have: /imu/data at 200 Hz, /stairs_status (stairs ahead once the pretend robot is within 1.5 m of
--stairs X Y), a pretend /climb_stairs (CROSSED after 3 s), and a log of /simple_cmd codes and
/scene/trigger looks. LAPTOP ONLY, on the practice sim's domain, never with the robot.

  export ROS_DOMAIN_ID=94     # same as the practice sim
  python3 practice_robot_bits.py --stairs 1.0 -1.0
  python3 fake_teammates.py --terrain --cells --scene --cell 1.0 1.0 45     # teammates' parts
  ros2 run lite3_bt bt_runner --ros-args -p tree:=<course_v1.xml> -p route:="2,2,0; 3,5.5,90; 1,-1,-90"
"""
import argparse
import math
import time

import rclpy
from lite3_interfaces.action import ClimbStairs
from lite3_interfaces.msg import StairsStatus
from rclpy.action import ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from transfer_interfaces.msg import MotionSimpleCMD


class Bits(Node):
    def __init__(self, stairs):
        super().__init__('practice_robot_bits')
        self.stairs = stairs
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.imu = self.create_publisher(Imu, '/imu/data', 50)
        self.status = self.create_publisher(StairsStatus, '/stairs_status', 10)
        q = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(MotionSimpleCMD, '/simple_cmd',
                                 lambda m: self.get_logger().info(f'gait / mode code {m.cmd_code:#x}'), q)
        self.create_subscription(String, '/scene/trigger', lambda m: self.get_logger().info(f'look: {m.data}'), 10)
        ActionServer(self, ClimbStairs, 'climb_stairs', self.climb, callback_group=ReentrantCallbackGroup(),
                     cancel_callback=lambda _: CancelResponse.ACCEPT)
        self.create_timer(0.005, lambda: self.imu.publish(Imu()))
        self.create_timer(0.1, self.publish_status)

    def publish_status(self):
        near, d = False, float('nan')
        try:
            t = self.tf.lookup_transform('map', 'base_link', rclpy.time.Time()).transform.translation
            d = math.hypot(self.stairs[0] - t.x, self.stairs[1] - t.y)
            near = d < 1.5
        except Exception:
            pass
        m = StairsStatus(stairs_ahead=near, distance=d if near else float('nan'), step_height=0.14,
                         turn_deg=0.0, why='' if near else 'no riser')
        m.stamp = self.get_clock().now().to_msg()
        self.status.publish(m)

    def climb(self, gh):
        self.get_logger().info(f'climb goal (dry_run={gh.request.dry_run}): pretending for 3 s')
        for _ in range(60):
            if gh.is_cancel_requested:
                gh.canceled()
                return ClimbStairs.Result(outcome='CANCELED')
            time.sleep(0.05)
        gh.succeed()
        return ClimbStairs.Result(outcome='CROSSED', climb='DONE', descent='DONE', reason='practice')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stairs', type=float, nargs=2, default=[1.0, -1.0], metavar=('X', 'Y'))
    a = ap.parse_args()
    rclpy.init()
    n = Bits(a.stairs)
    ex = MultiThreadedExecutor()
    ex.add_node(n)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
