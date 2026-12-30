#!/usr/bin/env python3
"""
A random tile course behind the robot's own sensor topics, for the one-process robot setup.

  python3 sim_sensor_bridge.py --seed 7 [--report out.json] [--terrain-pkg PATH]

Unlike sim_ros_bridge.py (which runs the terrain logic itself and publishes its outputs), this
publishes only what the robot and the korea_gt stack publish:
  /odom                             nav_msgs/Odometry    odom -> base_link, with z, roll, pitch
  /imu/data                         sensor_msgs/Imu      orientation + body rates (rad/s)
  /elevation_mapper/elevation_map   grid_map_msgs/GridMap  lite3_elevation_mapper's own fusion
                                                         (sim_helpers.SimMapper) and encoder
and moves the simulated robot with what the terrain node commands. So the real
uneven_terrain_node (its ROS wrapper: GridMap decoding, odometry and IMU readers, timers, gait
queue) runs unchanged, inside tile_executor (in_process:=true), in dry run: its velocity comes
on /uneven_terrain_node/cmd_vel_preview, the gait codes are only logged. Also records the
terrain node's states (/uneven_terrain_node/state) and wall contact into --report (JSON) every
5 s and at exit.

--no-fake-detector (21 Nov): no /curtain_detector/check here, so the real curtain detector
answers the executor instead; see run_ros_random.py --real-detector.
"""

import argparse
import json
import math
import os
import sys

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Imu
from std_msgs.msg import String

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
from sim_l_course import add_paths, DEFAULT_PKG  # noqa: E402,I100
from sim_random import make_course  # noqa: E402


def rot_to_quat(r):
    """3x3 rotation -> (x, y, z, w)."""
    tr = r[0, 0] + r[1, 1] + r[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        return ((r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s,
                0.25 * s)
    i = max(range(3), key=lambda k: r[k, k])
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1.0 + r[i, i] - r[j, j] - r[k, k]) * 2.0
    q = [0.0, 0.0, 0.0, (r[k, j] - r[j, k]) / s]
    q[i] = 0.25 * s
    q[j] = (r[j, i] + r[i, j]) / s
    q[k] = (r[k, i] + r[i, k]) / s
    return tuple(q)


class SensorBridge(Node):
    def __init__(self, seed, pkg, report, cmd_topic, curtains=0.0, fake_detector=True):
        super().__init__('sim_sensor_bridge')
        add_paths(pkg)
        from lite3_elevation_mapper.node import grid_to_msg
        from lite3_uneven_terrain.common import Cmd as NodeCmd
        from lite3_uneven_terrain.geometry import rpy_to_rot
        from lite3_uneven_terrain.params import Params
        from sim_helpers import body_hits_wall, SimMapper, SimRobot
        self.grid_to_msg, self.NodeCmd, self.rpy_to_rot = grid_to_msg, NodeCmd, rpy_to_rot
        self.body_hits_wall = body_hits_wall
        self.world, self.truth = make_course(seed, pkg=pkg, p_curtain=curtains)
        self.robot = SimRobot(0.0, 0.0, 0.0, Params(), seed=seed)
        self.mapper = SimMapper(seed=seed)
        self.cmd = NodeCmd(0.0, 0.0, 0.0)
        self.cmd_t = -1.0
        self.report = report
        self.t, self.k, self.contact = 0.0, 0, 0
        self.touches, self.touching = [], False   # [t, x, y, yaw] at the start of each
        self.states, self.last_wz = [], 0.0
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)
        self.imu_pub = self.create_publisher(Imu, '/imu/data', 10)
        from grid_map_msgs.msg import GridMap
        self.map_pub = self.create_publisher(GridMap, '/elevation_mapper/elevation_map', 1)
        self.create_subscription(Twist, cmd_topic, self.on_cmd, 10)
        self.create_subscription(String, '/uneven_terrain_node/state', self.on_state, 10)
        from std_srvs.srv import Trigger
        from geometry_msgs.msg import PointStamped
        if fake_detector:
            self.create_service(Trigger, '/curtain_detector/check', self.on_curtain)
        else:
            self.get_logger().info('no fake curtain detector: the real one must answer '
                                   '/curtain_detector/check in this domain')
        self.create_subscription(PointStamped, '/elevation_mapper/clear',     # as the mapper
                                 lambda m: self.mapper.grid.clear_disc(m.point.x, m.point.y,
                                                                       m.point.z), 10)
        self.create_timer(0.05, self.tick)
        # The depth camera's camera_info, as the robot's depth_relay (tile_executor's
        # require_depth refuses a mission without it, 21 Nov V42).
        self.depth_info_pub = self.create_publisher(CameraInfo, '/camera/depth_relay/camera_info',
                                                    10)
        self.create_timer(0.1, lambda: self.depth_info_pub.publish(CameraInfo()))
        self.create_timer(5.0, self.write_report)

    def on_cmd(self, m: Twist):
        self.cmd = self.NodeCmd(m.linear.x, m.linear.y, m.angular.z)
        self.cmd_t = self.t

    def on_curtain(self, req, res):
        """Answer as the real curtain detector does (fake: sim_random.add_occlusion)."""
        r = self.robot
        dets = self.world.curtain_detect(r.x, r.y, r.yaw)
        res.success = True
        res.message = json.dumps({'detections': [
            {'bearing_deg': math.degrees(b), 'confidence': c} for b, c in dets]})
        return res

    def on_state(self, m: String):
        if not self.states or self.states[-1] != m.data:
            self.states.append(m.data)

    def tick(self):
        r, w = self.robot, self.world
        stamp = self.get_clock().now().to_msg()
        tf = r.t_odom_base(w)
        roll, pitch, wx, wy, wz = r.imu(w, walking=self.t > 1.0)
        o = Odometry()
        o.header.stamp, o.header.frame_id, o.child_frame_id = stamp, 'odom', 'base_link'
        o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = (
            float(tf[0, 3]), float(tf[1, 3]), float(tf[2, 3]))
        q = rot_to_quat(tf[:3, :3])
        (o.pose.pose.orientation.x, o.pose.pose.orientation.y, o.pose.pose.orientation.z,
         o.pose.pose.orientation.w) = (float(v) for v in q)
        self.odom_pub.publish(o)
        i = Imu()
        i.header.stamp, i.header.frame_id = stamp, 'base_link'
        q = rot_to_quat(self.rpy_to_rot(roll, pitch, r.yaw))
        i.orientation.x, i.orientation.y, i.orientation.z, i.orientation.w = (float(v)
                                                                              for v in q)
        i.angular_velocity.x, i.angular_velocity.y = float(wx), float(wy)
        i.angular_velocity.z = float(self.last_wz + wz)
        self.imu_pub.publish(i)
        if self.k % 2 == 0:                          # the mapper publishes at 10 Hz
            self.mapper.fuse(w.scan(r.x, r.y, r.yaw), tf)
            g = self.mapper.grid
            if g.origin is not None:
                g.add_process_noise()
                self.map_pub.publish(self.grid_to_msg(g, 'odom', stamp))
        hit = self.body_hits_wall(w, r)
        if hit:
            self.contact += 1
            if not self.touching:
                self.touches.append([round(self.t, 1), round(r.x, 2), round(r.y, 2),
                                     round(r.yaw, 2)])
                self.get_logger().warn(f'wall contact at t={self.t:.1f} s, ({r.x:.2f}, '
                                       f'{r.y:.2f}), yaw {r.yaw:.2f}')
        self.touching = bool(hit)
        cmd = self.cmd if self.t - self.cmd_t < 0.5 else self.NodeCmd(0.0, 0.0, 0.0)
        r.step(cmd, 0.05)
        self.last_wz = cmd.wz
        self.t += 0.05
        self.k += 1

    def write_report(self):
        if self.report:
            with open(self.report, 'w') as f:
                json.dump({'t': round(self.t, 1), 'contact': self.contact, 'touches': self.touches,
                           'states': self.states, 'pose': [self.robot.x, self.robot.y],
                           'reachable': len(self.truth['dist'])}, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--terrain-pkg', default=DEFAULT_PKG)
    ap.add_argument('--report', default='')
    ap.add_argument('--curtains', type=float, default=0.0)
    ap.add_argument('--cmd-topic', default='/uneven_terrain_node/cmd_vel_preview',
                    help='the terrain node output (dry run: its preview topic)')
    ap.add_argument('--no-fake-detector', action='store_true',
                    help='do not serve /curtain_detector/check (the real detector answers)')
    a, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    node = SensorBridge(a.seed, a.terrain_pkg, a.report, a.cmd_topic, a.curtains,
                        fake_detector=not a.no_fake_detector)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.write_report()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
