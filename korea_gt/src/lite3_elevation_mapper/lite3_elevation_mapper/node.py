"""ROS 2 node: fuses LiDAR + depth-camera data into a robot-centric 2.5D elevation map.

Inputs
  * sensor_msgs/PointCloud2 on each topic in `cloud_topics` (the Mid-360's /livox/points)
  * sensor_msgs/Image on `depth_image_topic` + CameraInfo on `depth_info_topic` (the Gemini 335's
    depth image, turned into points here). The camera's own /camera/depth/points would carry the
    same data, but it's so heavy that the course's domain bridge falls behind and the IMU in the
    group domain drops from 200 to ~15-40 Hz (measured 2026-10-27), which breaks FAST-LIO.
  * TF: map_frame -> base_frame (odom -> base_link from lite3_launcher's FAST-LIO + odom_relay),
    base_frame -> each sensor frame (static TFs from the System Computer)
Output
  * grid_map_msgs/GridMap on `~/elevation_map` with layers: elevation, variance, step
"""

import array
from collections import deque

from geometry_msgs.msg import PointStamped
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from std_msgs.msg import Float32MultiArray, MultiArrayDimension
from grid_map_msgs.msg import GridMap
from tf2_ros import Buffer, TransformException, TransformListener

from .grid import ElevationGrid


def transform_to_matrix(tf):
    """geometry_msgs/TransformStamped -> 4x4 homogeneous matrix."""
    t, q = tf.transform.translation, tf.transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    m = np.eye(4)
    m[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    m[:3, 3] = [t.x, t.y, t.z]
    return m


def read_xyz(msg):
    """PointCloud2 -> (N, 3) float64 array of finite x, y, z.

    Humble's point_cloud2.read_points_numpy refuses clouds whose fields have mixed types (the
    Livox cloud has float32 x/y/z next to uint8 tag/line and float64 timestamp), so read the
    three float32 fields straight from the byte buffer instead.
    """
    fields = {f.name: f for f in msg.fields}
    if any(fields[c].datatype != PointField.FLOAT32 for c in 'xyz'):
        raise ValueError('x, y, z must be float32')
    f4 = '>f4' if msg.is_bigendian else '<f4'
    dtype = np.dtype({'names': ['x', 'y', 'z'], 'formats': [f4] * 3,
                      'offsets': [fields[c].offset for c in 'xyz'],
                      'itemsize': msg.point_step})
    # Rows can be padded (row_step > width * point_step), so cut each row to its points first.
    raw = np.frombuffer(msg.data, np.uint8, count=msg.height * msg.row_step)
    raw = raw.reshape(msg.height, msg.row_step)[:, :msg.width * msg.point_step]
    cloud = np.ascontiguousarray(raw).view(dtype).reshape(-1)
    xyz = np.stack([cloud['x'], cloud['y'], cloud['z']], axis=1).astype(np.float64)
    return xyz[np.isfinite(xyz).all(axis=1)]


def depth_image_to_xyz(msg, fx, fy, cx, cy, stride=1, scale=0.001):
    """Depth image -> (N, 3) float64 points in the camera's optical frame (x right, y down, z ahead).

    Pinhole model: a pixel (u, v) with depth z is at ((u - cx) z / fx, (v - cy) z / fy, z). Lens
    distortion is ignored (small for this camera, well under the 4 cm map cells). Only every
    `stride`-th pixel in each direction is used. 16UC1 depths are scaled by `scale` (mm -> m);
    32FC1 depths are already metres. Pixels with no reading (0 or NaN) are dropped.
    """
    if msg.encoding in ('16UC1', 'mono16'):
        dtype, s = ('>u2' if msg.is_bigendian else '<u2'), scale
    elif msg.encoding == '32FC1':
        dtype, s = ('>f4' if msg.is_bigendian else '<f4'), 1.0
    else:
        raise ValueError(f'unsupported depth encoding {msg.encoding}')
    width_bytes = msg.width * np.dtype(dtype).itemsize
    raw = np.frombuffer(msg.data, np.uint8, count=msg.height * msg.step)
    raw = raw.reshape(msg.height, msg.step)[:, :width_bytes]   # rows can be padded
    depth = np.ascontiguousarray(raw).view(dtype).reshape(msg.height, msg.width)
    depth = depth[::stride, ::stride].astype(np.float64) * s
    v, u = np.mgrid[0:msg.height:stride, 0:msg.width:stride]
    ok = np.isfinite(depth) & (depth > 0)
    z = depth[ok]
    return np.stack([(u[ok] - cx) * z / fx, (v[ok] - cy) * z / fy, z], axis=1)


class ElevationMapper(Node):
    def __init__(self, **kwargs):
        super().__init__('elevation_mapper', **kwargs)
        p = self.declare_parameter
        self.map_frame = p('map_frame', 'odom').value      # gravity-aligned world frame
        self.base_frame = p('base_frame', 'base_link').value
        cloud_topics = list(p('cloud_topics', ['/livox/points']).value)
        # The depth camera as an image ('' = off). Treated as one more sensor, after cloud_topics.
        depth_image_topic = p('depth_image_topic', '/camera/depth/image_raw').value
        depth_info_topic = p('depth_info_topic', '/camera/depth/camera_info').value
        self.depth_stride = p('depth_stride', 3).value   # use every n-th pixel in each direction
        self.depth_scale = p('depth_scale', 0.001).value  # 16UC1 depth units -> m (mm)
        self.depth_K = None                               # (fx, fy, cx, cy) once camera_info came
        sensors = cloud_topics + ([depth_image_topic] if depth_image_topic else [])
        size = p('map_size_m', 6.0).value
        res = p('resolution', 0.04).value
        rate = p('publish_rate_hz', 10.0).value
        self.max_points = p('max_points_per_cloud', 30000).value
        self.min_range = p('min_range', 0.15).value
        self.max_range = p('max_range', 4.0).value
        # Box around the robot body (in base_frame) whose points are ignored: legs, sensors.
        self.self_box_min = np.array(p('self_filter_min', [-0.40, -0.22, -0.50]).value)
        self.self_box_max = np.array(p('self_filter_max', [0.40, 0.22, 0.35]).value)
        # Ignore anything higher than this above the base (ceilings, people, overhangs).
        self.max_height_above_base = p('max_height_above_base', 0.30).value
        # Height noise model per point: sigma = noise_base + noise_per_m * range. One value per
        # sensor (cloud_topics, then the depth image if on), or a single value for all.
        noise_base = list(p('noise_base', [0.01]).value)
        noise_per_m = list(p('noise_per_m', [0.01]).value)
        for name, vals in (('noise_base', noise_base), ('noise_per_m', noise_per_m)):
            if len(vals) == 1:
                vals *= len(sensors)
            elif len(vals) != len(sensors):
                raise ValueError(f'{name} needs 1 or {len(sensors)} values (one per sensor: '
                                 f'{sensors}), got {len(vals)}')
        self.noise = list(zip(noise_base, noise_per_m))
        # How long a cloud may wait for odom -> base_link to catch up before it is dropped.
        self.max_tf_wait = p('max_tf_wait_s', 1.0).value

        self.grid = ElevationGrid(
            size, res, p('process_noise', 1e-5).value,
            height_quantile=p('height_quantile', 0.9).value,
            max_effective_points=p('max_effective_points', 1).value)
        self.tf_buffer = Buffer()
        # No TF lookup here ever waits (clouds queue in self.pending instead), so the listener
        # can share the node's executor.
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.pending = deque(maxlen=20)  # (header, points, ranges, sensor index, receive time)

        for i, topic in enumerate(cloud_topics):
            self.create_subscription(PointCloud2, topic, lambda msg, i=i: self.on_cloud(msg, i),
                                     qos_profile_sensor_data)
        if depth_image_topic:
            i = len(cloud_topics)
            self.create_subscription(Image, depth_image_topic, lambda msg, i=i: self.on_cloud(msg, i),
                                     qos_profile_sensor_data)
            self.create_subscription(CameraInfo, depth_info_topic, self.set_camera_info,
                                     qos_profile_sensor_data)
        self.pub = self.create_publisher(GridMap, '~/elevation_map', 1)
        # Forget a disc of the map: point = centre (map frame), point.z = radius (lite3_tiles,
        # after a curtain; see ElevationGrid.clear_disc).
        self.create_subscription(PointStamped, '~/clear', self.on_clear, 10)
        self.create_timer(1.0 / rate, self.publish)
        self.create_timer(0.02, self.process_pending)
        self.last_stamp = None
        self.get_logger().info(
            f'Elevation map {self.grid.n}x{self.grid.n} cells @ {res} m, sensors: {sensors}'
            + (f' (depth image every {self.depth_stride}th pixel)' if depth_image_topic else ''))

    # ------------------------------------------------------------------ input
    def on_clear(self, msg):
        n = self.grid.clear_disc(msg.point.x, msg.point.y, msg.point.z)
        self.get_logger().info(f'cleared {n} cells within {msg.point.z:.2f} m of '
                               f'({msg.point.x:+.2f}, {msg.point.y:+.2f})')

    def on_cloud(self, msg, sensor):
        prepared = self.prepare(msg)
        if prepared is None:
            return
        # FAST-LIO's odom -> base_link arrives later than the data (the depth camera's by
        # ~0.5 s), so park each cloud until TF reaches its timestamp. A full deque drops the oldest.
        self.pending.append((msg.header, *prepared, sensor, self.get_clock().now()))
        self.process_pending()

    def set_camera_info(self, msg):
        if self.depth_K is None:
            self.get_logger().info(f'Depth camera: {msg.width}x{msg.height}, fx {msg.k[0]:.1f}')
        self.depth_K = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])

    def prepare(self, msg):
        """Cloud or depth image -> (points, ranges) in the sensor frame, subsampled and
        range-filtered. None if nothing usable (or no camera_info yet for an image)."""
        if isinstance(msg, Image):
            if self.depth_K is None:
                self.get_logger().warn('Depth image but no camera_info yet', throttle_duration_sec=2.0)
                return None
            pts = depth_image_to_xyz(msg, *self.depth_K, self.depth_stride, self.depth_scale)
        else:
            pts = read_xyz(msg)
        if len(pts) > self.max_points:  # random subsample keeps CPU load bounded
            pts = pts[np.random.choice(len(pts), self.max_points, replace=False)]

        # Range filter in the sensor frame (too close = robot itself, too far = too noisy).
        rng = np.linalg.norm(pts, axis=1)
        keep = (rng > self.min_range) & (rng < self.max_range)
        if not keep.any():
            return None
        return pts[keep], rng[keep]

    def process_pending(self):
        now = self.get_clock().now()
        waiting = deque(maxlen=self.pending.maxlen)
        while self.pending:
            header, pts, rng, sensor, received = self.pending.popleft()
            stamp = Time.from_msg(header.stamp)
            if (self.tf_buffer.can_transform(self.base_frame, header.frame_id, stamp)
                    and self.tf_buffer.can_transform(self.map_frame, self.base_frame, stamp)):
                try:
                    T_base_sensor = transform_to_matrix(self.tf_buffer.lookup_transform(
                        self.base_frame, header.frame_id, stamp))
                    T_map_base = transform_to_matrix(self.tf_buffer.lookup_transform(
                        self.map_frame, self.base_frame, stamp))
                except TransformException as e:
                    self.get_logger().warn(f'TF lookup failed: {e}', throttle_duration_sec=2.0)
                    continue
                self.fuse(header, pts, rng, sensor, T_base_sensor, T_map_base)
            elif (now - received).nanoseconds * 1e-9 < self.max_tf_wait:
                waiting.append((header, pts, rng, sensor, received))
            else:
                self.get_logger().warn(
                    f'Dropped a {header.frame_id} cloud: no {self.map_frame} -> {self.base_frame} '
                    f'TF at its time after {self.max_tf_wait} s (is lite3_bringup running?)',
                    throttle_duration_sec=2.0)
        self.pending = waiting

    def fuse(self, header, pts, rng, sensor, T_base_sensor, T_map_base):
        # Into the robot body frame: drop points on the robot and points too high up.
        pts_base = pts @ T_base_sensor[:3, :3].T + T_base_sensor[:3, 3]
        on_robot = np.all((pts_base > self.self_box_min) & (pts_base < self.self_box_max), axis=1)
        too_high = pts_base[:, 2] > self.max_height_above_base
        keep = ~on_robot & ~too_high
        pts_base, rng = pts_base[keep], rng[keep]

        # Into the world frame and fuse.
        pts_map = pts_base @ T_map_base[:3, :3].T + T_map_base[:3, 3]
        noise_base, noise_per_m = self.noise[sensor]
        point_var = (noise_base + noise_per_m * rng) ** 2
        self.grid.recenter(T_map_base[0, 3], T_map_base[1, 3])
        self.grid.integrate(pts_map, point_var)
        if self.last_stamp is None or Time.from_msg(header.stamp) > Time.from_msg(self.last_stamp):
            self.last_stamp = header.stamp

    # ------------------------------------------------------------------ output
    def publish(self):
        if self.grid.origin is None:
            return
        self.grid.add_process_noise()
        stamp = self.last_stamp or self.get_clock().now().to_msg()
        self.pub.publish(grid_to_msg(self.grid, self.map_frame, stamp))


def grid_to_msg(g, frame_id, stamp):
    """ElevationGrid -> grid_map_msgs/GridMap (layers: elevation, variance, step)."""
    msg = GridMap()
    msg.header.frame_id = frame_id
    msg.header.stamp = stamp
    msg.info.resolution = g.res
    msg.info.length_x = msg.info.length_y = g.n * g.res
    cx, cy = g.center_xy()
    msg.info.pose.position.x, msg.info.pose.position.y = float(cx), float(cy)
    msg.info.pose.orientation.w = 1.0

    for name, layer in g.layers().items():
        # grid_map stores cell (0, 0) at the +x/+y corner, column-major.
        m = layer[::-1, ::-1]
        data = Float32MultiArray()
        data.layout.dim = [
            MultiArrayDimension(label='column_index', size=g.n, stride=g.n * g.n),
            MultiArrayDimension(label='row_index', size=g.n, stride=g.n),
        ]
        data.data = array.array('f', np.asarray(m, np.float32).ravel(order='F').tobytes())
        msg.layers.append(name)
        msg.data.append(data)
    msg.basic_layers = ['elevation']
    return msg


def main():
    rclpy.init()
    node = ElevationMapper()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
