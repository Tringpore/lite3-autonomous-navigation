"""ROS 2 node: turns the elevation map into walk / step / blocked / unknown, for the course runner and
(optionally) Nav2.

Inputs
  * grid_map_msgs/GridMap on `map_topic` (default /elevation_mapper/elevation_map), layers
    'elevation' and 'variance'
  * TF: the map's frame (odom) -> base_frame (base_link), for the corridor
Outputs
  * nav_msgs/OccupancyGrid `~/grid`: 0 free, 100 step/blocked, -1 unknown (RViz: Map display)
  * sensor_msgs/PointCloud2 `~/obstacles`: one point per step/blocked cell at z = obstacle_z.
    Point a Nav2 ObstacleLayer at it (config/nav2_overrides.yaml) so Nav2 never plans across a
    step or wall; the course runner hands steps to the climbing routine instead.
  * std_msgs/String `~/corridor`: JSON {"left": m or null, "right": m or null, "stamp": s}: the
    nearest blocked column either side of the robot's path (lane keeping, room to sidestep)
"""
import json
import time
from dataclasses import fields

import numpy as np
import rclpy
from grid_map_msgs.msg import GridMap
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header, String
from tf2_ros import Buffer, TransformException, TransformListener

from lite3_step_detector.node import msg_to_grid, yaw_of

from .traversability import Config, classify, corridor, cost_grid, obstacle_points


class TraversabilityNode(Node):
    def __init__(self):
        super().__init__('traversability')
        p = self.declare_parameter
        map_topic = p('map_topic', '/elevation_mapper/elevation_map').value
        self.base_frame = p('base_frame', 'base_link').value
        self.obstacle_z = p('obstacle_z', 0.3).value
        self.steps_block = p('steps_block', True).value
        self.corridor_ahead = tuple(p('corridor_ahead', [0.4, 1.6]).value)
        self.corridor_half_search = p('corridor_half_search', 1.5).value
        self.cfg = Config(**{f.name: p(f.name, f.default).value for f in fields(Config)})
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(GridMap, map_topic, self.on_map, 1)
        self.grid_pub = self.create_publisher(OccupancyGrid, '~/grid', 1)
        self.cloud_pub = self.create_publisher(PointCloud2, '~/obstacles', 1)
        self.corr_pub = self.create_publisher(String, '~/corridor', 10)
        self.get_logger().info(f'Watching {map_topic}; steps up to {100 * self.cfg.climb_max:.1f} cm, '
                               f'slopes up to {self.cfg.max_slope_deg:.0f} deg')

    def on_map(self, msg):
        t0 = time.monotonic()
        height, origin, res = msg_to_grid(msg)
        std = np.sqrt(msg_to_grid(msg, 'variance')[0]) if 'variance' in msg.layers else None
        cls, _ = classify(height, res, self.cfg, std)

        grid = OccupancyGrid()
        grid.header = msg.header
        grid.info.resolution = res
        grid.info.width, grid.info.height = cls.shape[0], cls.shape[1]   # x cells, y cells
        grid.info.origin.position.x = origin[0] * res
        grid.info.origin.position.y = origin[1] * res
        grid.info.origin.orientation.w = 1.0
        # OccupancyGrid is row-major with x fastest: data[iy * width + ix]
        grid.data = cost_grid(cls, self.steps_block).T.ravel().tolist()
        self.grid_pub.publish(grid)

        pts = obstacle_points(cls, origin, res, self.obstacle_z)
        self.cloud_pub.publish(point_cloud2.create_cloud_xyz32(Header(frame_id=msg.header.frame_id,
                                                                      stamp=msg.header.stamp), pts))
        try:
            tf = self.tf_buffer.lookup_transform(msg.header.frame_id, self.base_frame, Time())
        except TransformException as e:
            self.get_logger().warn(f'TF not ready: {e}', throttle_duration_sec=2.0)
            return
        t = tf.transform.translation
        pose = (t.x, t.y, yaw_of(tf.transform.rotation))
        left, right = corridor(cls, origin, res, pose, self.corridor_ahead, self.corridor_half_search)
        stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        self.corr_pub.publish(String(data=json.dumps({'left': left, 'right': right, 'stamp': stamp})))
        took = time.monotonic() - t0
        if took > 0.08:
            self.get_logger().warn(f'traversability took {1000 * took:.0f} ms (map at 10 Hz)',
                                   throttle_duration_sec=5.0)


def main():
    rclpy.init()
    node = TraversabilityNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
