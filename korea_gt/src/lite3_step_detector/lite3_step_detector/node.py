"""ROS 2 node: reads the elevation map and reports steps/drops/walls ahead of the robot.

Inputs
  * grid_map_msgs/GridMap on `map_topic` (default /elevation_mapper/elevation_map); uses layers
    'elevation' and, if present, 'variance' (uncertain or stale cells count as unknown)
  * TF: map frame (the GridMap's frame, e.g. odom) -> base_frame (base_link)
Outputs
  * std_msgs/String on `~/detection`: JSON of detector.Detection (edges nearest first, distances
    in m ahead of base_link, heights in m, yaw_to_square_deg)
  * visualization_msgs/MarkerArray on `~/markers`: a line across the corridor at each edge plus a
    label (green = up, orange = down, red = wall/drop, grey = unknown)
"""
import json
import math
from dataclasses import fields

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from grid_map_msgs.msg import GridMap
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import ColorRGBA, String
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from .detector import DOWN, DROP, UNKNOWN, UP, WALL, Config, describe, detect

COLOURS = {UP: (0.1, 0.9, 0.1), DOWN: (1.0, 0.6, 0.0), WALL: (0.9, 0.1, 0.1),
           DROP: (0.6, 0.0, 0.0), UNKNOWN: (0.6, 0.6, 0.6)}


def msg_to_grid(msg, layer='elevation'):
    """grid_map_msgs/GridMap -> (height[ix, iy] with ix along +x, iy along +y, origin cell, res)."""
    data = msg.data[list(msg.layers).index(layer)]
    cols, rows = data.layout.dim[0].size, data.layout.dim[1].size
    m = np.asarray(data.data, np.float32).reshape((rows, cols), order='F')
    m = np.roll(m, (-msg.outer_start_index, -msg.inner_start_index), axis=(0, 1))
    height = m[::-1, ::-1]   # grid_map's cell (0, 0) is the +x/+y corner
    res = msg.info.resolution
    corner = (msg.info.pose.position.x - msg.info.length_x / 2,
              msg.info.pose.position.y - msg.info.length_y / 2)
    origin = (int(round(corner[0] / res)), int(round(corner[1] / res)))
    return height, origin, res


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class StepDetector(Node):
    def __init__(self, **kwargs):
        super().__init__('step_detector', **kwargs)
        p = self.declare_parameter
        self.base_frame = p('base_frame', 'base_link').value
        map_topic = p('map_topic', '/elevation_mapper/elevation_map').value
        self.cfg = Config(**{f.name: p(f.name, f.default).value for f in fields(Config)})
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(GridMap, map_topic, self.on_map, 1)
        self.pub = self.create_publisher(String, '~/detection', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '~/markers', 1)
        self.last_text = None
        self.get_logger().info(f'Watching {map_topic}, corridor {self.cfg.x_min}-{self.cfg.x_max} m '
                               f'ahead, +/-{self.cfg.half_width} m wide')

    def on_map(self, msg):
        try:
            tf = self.tf_buffer.lookup_transform(msg.header.frame_id, self.base_frame,
                                                 Time.from_msg(msg.header.stamp))
        except TransformException:
            try:   # the map's stamp can be just outside the TF buffer; the latest pose will do
                tf = self.tf_buffer.lookup_transform(msg.header.frame_id, self.base_frame, Time())
            except TransformException as e:
                self.get_logger().warn(f'TF not ready: {e}', throttle_duration_sec=2.0)
                return
        t = tf.transform.translation
        q = tf.transform.rotation
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x)))))
        pose = (t.x, t.y, yaw_of(q), t.z, pitch)
        height, origin, res = msg_to_grid(msg)
        std = np.sqrt(msg_to_grid(msg, 'variance')[0]) if 'variance' in msg.layers else None
        det = detect(height, origin, res, pose, self.cfg, std)

        self.pub.publish(String(data=json.dumps(det.to_dict())))
        self.marker_pub.publish(self.markers(det, pose, msg.header))
        text = describe(det)
        if text != self.last_text:
            self.get_logger().info(text, throttle_duration_sec=1.0)
            self.last_text = text

    def markers(self, det, pose, header):
        out = MarkerArray()
        clear = Marker(action=Marker.DELETEALL)
        clear.header = header
        out.markers.append(clear)
        x0, y0, yaw = pose[:3]
        yaw += math.radians(det.corridor_turn_deg)   # distances run along the (turned) corridor
        c, s = math.cos(yaw), math.sin(yaw)
        w = self.cfg.half_width + 0.05
        for i, e in enumerate(det.edges):
            z = e.level_after if math.isfinite(e.level_after) else e.level_before
            z = z if math.isfinite(z) else 0.0
            colour = ColorRGBA(r=COLOURS[e.kind][0], g=COLOURS[e.kind][1], b=COLOURS[e.kind][2], a=1.0)
            line = Marker(type=Marker.LINE_STRIP, action=Marker.ADD, ns='edges', id=i)
            line.header = header
            line.pose.orientation.w = 1.0
            line.scale.x = 0.02
            line.color = colour
            for side in (-w, w):
                line.points.append(Point(x=x0 + c * e.distance - s * side,
                                         y=y0 + s * e.distance + c * side, z=z + 0.01))
            label = Marker(type=Marker.TEXT_VIEW_FACING, action=Marker.ADD, ns='labels', id=i)
            label.header = header
            label.pose.position = Point(x=x0 + c * e.distance, y=y0 + s * e.distance, z=z + 0.12)
            label.pose.orientation.w = 1.0
            label.scale.z = 0.06
            label.color = colour
            label.text = (e.kind if e.kind == UNKNOWN else f'{e.kind} {100 * e.height:+.0f} cm') + \
                f' @ {e.distance:.2f} m'
            out.markers += [line, label]
        return out


def main():
    rclpy.init()
    node = StepDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
