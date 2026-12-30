#!/usr/bin/env python3
"""
Run a random tile course behind real ROS topics.

The tile_executor node and bt_runner run unchanged against it (laptop, real time).

  python3 sim_ros_bridge.py --seed 7 [--terrain-pkg PATH]

Runs the terrain teammate's simulator (their pipeline = the terrain node's logic, the
simulated robot, the elevation mapper) on sim_random.make_course(seed), and publishes what the
robot and the terrain node would:
  /odom (odom -> base_link), /imu/data (orientation + body rates, rad/s),
  /uneven_terrain_node/class_map, /uneven_terrain_node/state, /uneven_terrain_node/debug
and serves /uneven_terrain_node/enable and ~/keep_rugged (SetBool) like the terrain node, and
/curtain_detector/check (Trigger, a fake detector). It takes /cmd_vel_nav (the tile executor's
output) as the terrain node's planner input, and moves the simulated
robot with the pipeline's command. Writes a JSON line with the wall-contact ticks and node
states to --report every 5 s, and at exit.

--no-fake-detector (21 Nov): no /curtain_detector/check here, so the real curtain detector
(survivor_live.py, fed camera topics from a bag) answers the executor instead; see
run_ros_random.py --real-detector.
"""

import argparse
import json
import math
import os
import sys

from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid, Odometry
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Imu
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
from sim_l_course import add_paths, DEFAULT_PKG  # noqa: E402,I100
from sim_random import make_course  # noqa: E402


class Bridge(Node):
    def __init__(self, seed, pkg, report, curtains=0.0, fake_detector=True):
        super().__init__('sim_bridge')
        add_paths(pkg)
        import numpy as np
        from lite3_uneven_terrain.common import Cmd as NodeCmd, TerrainClass
        from lite3_uneven_terrain.params import Params
        from sim_helpers import body_hits_wall, Episode, SimRobot
        self.np, self.NodeCmd, self.body_hits_wall = np, NodeCmd, body_hits_wall
        self.value = {TerrainClass.UNKNOWN: -1, TerrainClass.FLAT: 0,
                      TerrainClass.UNEVEN: 60, TerrainClass.OBSTACLE: 100}
        self.world, self.truth = make_course(seed, pkg=pkg, p_curtain=curtains)
        p = Params()
        p.ground.max_below_feet = 0.05             # as uneven_terrain.yaml
        self.robot = SimRobot(0.0, 0.0, 0.0, p, seed=seed)
        self.ep = Episode(self.world, self.robot, (0.0, 0.0), p, planner_on=False)
        self.ep.prime()
        self.pipe = self.ep.pipe
        self.report = report
        self.t = 0.0
        self.k = 0
        self.contact = 0
        self.states = []
        self.last_wz = 0.0
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)
        self.imu_pub = self.create_publisher(Imu, '/imu/data', 10)
        self.map_pub = self.create_publisher(OccupancyGrid, '/uneven_terrain_node/class_map', 1)
        self.state_pub = self.create_publisher(String, '/uneven_terrain_node/state', 10)
        self.debug_pub = self.create_publisher(String, '/uneven_terrain_node/debug', 10)
        self.create_subscription(Twist, '/cmd_vel_nav', self.on_cmd, 10)
        self.create_service(SetBool, '/uneven_terrain_node/enable', self.on_enable)
        self.create_service(SetBool, '/uneven_terrain_node/keep_rugged', self.on_keep)
        if fake_detector:
            self.create_service(Trigger, '/curtain_detector/check', self.on_curtain)
        else:
            self.get_logger().info('no fake curtain detector: the real one must answer '
                                   '/curtain_detector/check in this domain')
        self.create_timer(0.05, self.tick)
        # The depth camera's camera_info, as the robot's depth_relay (tile_executor's
        # require_depth refuses a mission without it, 21 Nov V42).
        self.depth_info_pub = self.create_publisher(CameraInfo, '/camera/depth_relay/camera_info',
                                                    10)
        self.create_timer(0.1, lambda: self.depth_info_pub.publish(CameraInfo()))
        self.create_timer(5.0, self.write_report)

    def on_enable(self, req, res):
        self.pipe.enabled = bool(req.data)          # as the terrain node's ~/enable
        res.success, res.message = True, f'enabled={self.pipe.enabled}'
        return res

    def on_curtain(self, req, res):
        """Answer as the real curtain detector does (fake: sim_random.add_occlusion)."""
        r = self.robot
        dets = self.world.curtain_detect(r.x, r.y, r.yaw)
        res.success = True
        res.message = json.dumps({'detections': [
            {'bearing_deg': math.degrees(b), 'confidence': c} for b, c in dets]})
        return res

    def on_keep(self, req, res):
        self.pipe.sm.keep_rugged = bool(req.data)   # as the terrain node's ~/keep_rugged
        res.success, res.message = True, f'keep_rugged={self.pipe.sm.keep_rugged}'
        return res

    def on_cmd(self, m: Twist):
        self.pipe.set_planner_cmd(self.t, self.NodeCmd(m.linear.x, m.linear.y, m.angular.z))

    def tick(self):
        r, w, pipe = self.robot, self.world, self.pipe
        pipe.update_base_pose(self.t, self.ep.pose())
        roll, pitch, wx, wy, wz = r.imu(w)
        pipe.add_imu(self.t, roll, pitch, wx, wy, wz)
        if self.k % 2 == 0:
            self.ep._map_tick(self.t)
        res = pipe.tick(self.t)
        st = res.state.value
        if not self.states or self.states[-1] != st:
            self.states.append(st)
        stamp = self.get_clock().now().to_msg()
        o = Odometry()
        o.header.stamp, o.header.frame_id, o.child_frame_id = stamp, 'odom', 'base_link'
        o.pose.pose.position.x, o.pose.pose.position.y = r.x, r.y
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = (math.sin(r.yaw / 2),
                                                                math.cos(r.yaw / 2))
        self.odom_pub.publish(o)
        i = Imu()
        i.header.stamp, i.header.frame_id = stamp, 'base_link'
        i.orientation.z, i.orientation.w = math.sin(r.yaw / 2), math.cos(r.yaw / 2)
        i.angular_velocity.x, i.angular_velocity.y = wx, wy
        i.angular_velocity.z = self.last_wz + wz
        self.imu_pub.publish(i)
        self.state_pub.publish(String(data=st))
        if self.k % 10 == 0:
            dbg = dict(res.debug) if isinstance(res.debug, dict) else {}
            dbg.setdefault('sm', {})['planner_steering'] = bool(pipe.sm.handed_to_planner)
            self.debug_pub.publish(String(data=json.dumps(dbg, default=str)))
            self.publish_map(stamp)
        if self.body_hits_wall(w, r):
            self.contact += 1
        r.step(res.cmd, 0.05)
        self.last_wz = res.cmd.wz
        self.t += 0.05
        self.k += 1

    def publish_map(self, stamp):
        a, m = self.pipe.analysis, self.pipe.map
        if a is None or m is None:
            return
        g = m.geometry
        vals = self.np.full(a.classes.shape, -1, dtype=self.np.int8)
        for c, v in self.value.items():
            vals[a.classes == c] = v
        msg = OccupancyGrid()
        msg.header.stamp, msg.header.frame_id = stamp, 'odom'
        msg.info.resolution = float(g.resolution)
        msg.info.width = msg.info.height = int(g.n)
        msg.info.origin.position.x, msg.info.origin.position.y = float(g.origin_x), float(
            g.origin_y)
        msg.info.origin.orientation.w = 1.0
        msg.data = vals.T.ravel().tolist()
        self.map_pub.publish(msg)

    def write_report(self):
        if self.report:
            with open(self.report, 'w') as f:
                json.dump({'t': round(self.t, 1), 'contact': self.contact,
                           'states': self.states, 'pose': [self.robot.x, self.robot.y],
                           'reachable': len(self.truth['dist'])}, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--terrain-pkg', default=DEFAULT_PKG)
    ap.add_argument('--report', default='')
    ap.add_argument('--curtains', type=float, default=0.0)
    ap.add_argument('--no-fake-detector', action='store_true',
                    help='do not serve /curtain_detector/check (the real detector answers)')
    a, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    node = Bridge(a.seed, a.terrain_pkg, a.report, a.curtains,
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
