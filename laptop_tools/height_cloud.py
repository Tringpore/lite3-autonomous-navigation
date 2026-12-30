"""Turn our elevation map (grid_map_msgs/GridMap from lite3_elevation_mapper) into a PointCloud2 with one
point per mapped cell at its height, so RViz can draw it as a height map (boxes coloured by z)
with the standard PointCloud2 display. Used by replay_bag.sh --map.

  python3 height_cloud.py [in_topic] [out_topic]
  defaults: /elevation_mapper/elevation_map -> /elevation_mapper/height_map
"""
import sys

import numpy as np
import rclpy
from grid_map_msgs.msg import GridMap
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2, PointField


def grid_heights(msg, layer='elevation'):
    """GridMap -> (x, y, z) arrays of the cells with a height. Inverse of the mapper's grid_to_msg:
    data column-major, cell (0, 0) at the +x/+y corner; internally [ix, iy] from the -x/-y corner."""
    i = list(msg.layers).index(layer)
    n = msg.data[i].layout.dim[0].size
    m = np.asarray(msg.data[i].data, np.float32).reshape((n, n), order='F')
    z = m[::-1, ::-1]                                       # back to [ix, iy]
    res = msg.info.resolution
    ox = msg.info.pose.position.x / res - n / 2.0            # world cell index of element [0, 0]
    oy = msg.info.pose.position.y / res - n / 2.0
    ix, iy = np.nonzero(np.isfinite(z))
    return (ox + ix + 0.5) * res, (oy + iy + 0.5) * res, z[ix, iy]


class HeightCloud(Node):
    def __init__(self, src, dst):
        super().__init__('height_cloud')
        self.pub = self.create_publisher(PointCloud2, dst, 1)
        self.create_subscription(GridMap, src, self.on_map, 1)

    def on_map(self, msg):
        if 'elevation' not in msg.layers:
            return
        x, y, z = grid_heights(msg)
        pts = np.stack([x, y, z], axis=1).astype(np.float32)
        out = PointCloud2(header=msg.header, height=1, width=len(pts), is_bigendian=False,
                          is_dense=True, point_step=12, row_step=12 * len(pts))
        out.fields = [PointField(name=c, offset=4 * k, datatype=PointField.FLOAT32, count=1)
                      for k, c in enumerate('xyz')]
        out.data = pts.tobytes()
        self.pub.publish(out)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    src = args[0] if len(args) > 0 else '/elevation_mapper/elevation_map'
    dst = args[1] if len(args) > 1 else '/elevation_mapper/height_map'
    rclpy.init()
    node = HeightCloud(src, dst)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
