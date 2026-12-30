"""Replay a recorded bag through the elevation mapper offline and score the stairs in front of it.

Usage (laptop, after `source ~/korea_gt/install/setup.bash`):
  python3 bag_eval.py <bag folder> --edges 0.63,0.84,1.04 --end 1.22 [--strip 0.05,0.30]
                      [--png out.png] [--sensors lidar,camera]

Meant for a bag where the robot stands still squarely in front of the stairs (e.g. still_01).
Runs the real ElevationMapper code (prepare + fuse) on every cloud in the bag, with TF from the
bag, once per height_quantile / max_effective_points setting, as fast as it can.

Reference ("truth"): --edges are the riser positions, in metres ahead of base_link, read off a
side view of the raw points, and --end is where the top tread stops. Each level's height is the median height of the raw camera points
on that tread (inside the --strip of base_link y), away from the edges. Each setting's map is then
scored on the cells of that strip:
  tread err : mean |map - true level| on cells more than 3 cm from an edge (flatness + accuracy)
  edge err  : the same on the cells within 3 cm of an edge (how much the steps are smeared)
  ramp      : % of strip cells whose step layer is 3..10 cm, neither flat nor a real edge
"""
import argparse
import os

os.environ.setdefault('ROS_DOMAIN_ID', '99')  # the throwaway node must not talk to anything

import numpy as np
import rclpy
import rosbag2_py
from rclpy.duration import Duration
from rclpy.parameter import Parameter
from rclpy.serialization import deserialize_message
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer

from lite3_elevation_mapper.node import (ElevationMapper, depth_image_to_xyz, read_xyz,
                                         transform_to_matrix)

# Sensor index of each topic, in the order of the mapper's noise lists: lidar, then depth camera.
# The depth camera may be in a bag as a cloud (older bags) or as an image (+ camera_info).
SENSORS = {'/livox/points': 0, '/camera/depth/points': 1, '/camera/depth/image_raw': 1}
CLOUD_TOPICS = ['/livox/points', '/camera/depth/points']  # index = sensor (kept for old callers)
SETTINGS = [('mean (old)', -1.0, 1), ('quantile 0.5', 0.5, 1), ('quantile 0.75', 0.75, 1),
            ('quantile 0.9 (default)', 0.9, 1)]
EDGE_ZONE = 0.03  # m either side of an edge


def read_bag(path):
    storage = 'mcap' if any(f.endswith('.mcap') for f in os.listdir(path)) else 'sqlite3'
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id=storage),
                rosbag2_py.ConverterOptions('', ''))
    while reader.has_next():
        yield reader.read_next()


def load(path):
    """Every transform into one tf2 buffer, plus the clouds/depth images in bag order as
    (sensor index, msg), plus the depth camera's (fx, fy, cx, cy) if the bag has camera_info."""
    tf = Buffer(cache_time=Duration(seconds=3600))
    clouds = []
    for topic, data, _ in read_bag(path):
        if topic in ('/tf', '/tf_static'):
            for t in deserialize_message(data, TFMessage).transforms:
                if topic == '/tf_static':
                    tf.set_transform_static(t, 'bag')
                else:
                    tf.set_transform(t, 'bag')
        elif topic == '/camera/depth/camera_info' and load.K is None:
            k = deserialize_message(data, CameraInfo).k
            load.K = (k[0], k[4], k[2], k[5])
        elif topic in SENSORS:
            msg_type = Image if topic.endswith('image_raw') else PointCloud2
            clouds.append((SENSORS[topic], deserialize_message(data, msg_type)))
    return tf, clouds


load.K = None   # depth camera intrinsics from the last bag that had camera_info


def xyz_of(msg, stride=1):
    """Points of a cloud, or of a depth image (needs camera_info in the bag)."""
    if isinstance(msg, Image):
        return depth_image_to_xyz(msg, *load.K, stride)
    return read_xyz(msg)


def transforms(tf, msg, map_frame='odom', base_frame='base_link'):
    stamp = Time.from_msg(msg.header.stamp)
    T_bs = transform_to_matrix(tf.lookup_transform(base_frame, msg.header.frame_id, stamp))
    T_mb = transform_to_matrix(tf.lookup_transform(map_frame, base_frame, stamp))
    return T_bs, T_mb


def reference_levels(tf, clouds, edges, end, strip):
    """Median raw camera-point height on each level between the edges, in the strip."""
    bounds = [-np.inf] + list(edges) + [end]
    zs = [[] for _ in range(len(bounds) - 1)]
    for sensor, msg in clouds:
        if sensor != 1 or (isinstance(msg, Image) and load.K is None):
            continue
        try:
            T_bs, T_mb = transforms(tf, msg)
        except Exception:
            continue
        p = xyz_of(msg) @ T_bs[:3, :3].T + T_bs[:3, 3]             # base_link
        z = (p @ T_mb[:3, :3].T + T_mb[:3, 3])[:, 2]                # height in odom
        in_strip = (p[:, 1] > strip[0]) & (p[:, 1] < strip[1]) & (p[:, 0] > 0.3)
        for i in range(len(zs)):
            lo, hi = bounds[i] + 0.04, bounds[i + 1] - 0.04          # stay clear of the risers
            zs[i].append(z[in_strip & (p[:, 0] > lo) & (p[:, 0] < hi)])
    return [float(np.median(np.concatenate(z))) for z in zs]


def build_map(tf, clouds, quantile, max_eff, sensors):
    node = ElevationMapper(parameter_overrides=[
        Parameter('height_quantile', value=float(quantile)),
        Parameter('max_effective_points', value=int(max_eff))])
    np.random.seed(0)
    if load.K is not None:
        node.depth_K = load.K
    next_noise = None
    T_mb = None
    for sensor, msg in clouds:
        if sensor not in sensors:
            continue
        try:
            T_bs, T_mb_now = transforms(tf, msg, node.map_frame, node.base_frame)
        except Exception:
            continue   # before the first odom message, or after the last
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        while next_noise is not None and t >= next_noise:   # the node adds it at every publish
            node.grid.add_process_noise()
            next_noise += 0.1
        if next_noise is None:
            next_noise = t + 0.1
        prepared = node.prepare(msg)
        if prepared is not None:
            node.fuse(msg.header, *prepared, sensor, T_bs, T_mb_now)
        T_mb = T_mb_now
    grid = node.grid
    node.destroy_node()
    return grid, T_mb


def strip_cells(grid, T_mb, strip, end):
    """(x ahead, height, step) of every known map cell inside the strip, in base_link x."""
    L = grid.layers()
    ix, iy = np.meshgrid(np.arange(grid.n), np.arange(grid.n), indexing='ij')
    xy = np.stack([(ix + grid.origin[0] + 0.5) * grid.res,
                   (iy + grid.origin[1] + 0.5) * grid.res], axis=-1)
    local = (xy - T_mb[:2, 3]) @ T_mb[:2, :2]          # odom is level: yaw + translation only
    sel = ((local[..., 1] > strip[0]) & (local[..., 1] < strip[1]) & (local[..., 0] > 0.3)
           & (local[..., 0] < end) & np.isfinite(L['elevation']))
    return local[..., 0][sel], L['elevation'][sel], L['step'][sel]


def score(x, h, step, edges, levels):
    true = np.array(levels)[np.searchsorted(edges, x)]
    near = np.min(np.abs(x[:, None] - np.array(edges)[None, :]), axis=1) < EDGE_ZONE
    err = np.abs(h - true)
    s = step[np.isfinite(step)]
    return {'tread_err': 100 * err[~near].mean(), 'edge_err': 100 * err[near].mean(),
            'ramp': 100 * np.mean((s > 0.03) & (s < 0.10)), 'cells': len(x)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bag')
    ap.add_argument('--edges', required=True, help='riser x positions ahead of base_link, m')
    ap.add_argument('--end', type=float, required=True, help='x where the top tread ends, m')
    ap.add_argument('--strip', default='0.05,0.30', help='base_link y range to score, m')
    ap.add_argument('--png', help='save a side view of each setting here')
    ap.add_argument('--sensors', default='lidar,camera')
    ap.add_argument('--reference-bag', help='take the reference levels and the robot pose that '
                    '--edges/--strip refer to from this standing-still bag instead (it must share '
                    'the same odom, i.e. the same FAST-LIO run). For scoring a walking bag.')
    ap.add_argument('--params', default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                     '..', 'config', 'params.yaml'))
    a = ap.parse_args()
    edges = sorted(float(e) for e in a.edges.split(','))
    strip = [float(v) for v in a.strip.split(',')]
    sensors = {i for i, s in enumerate(['lidar', 'camera']) if s in a.sensors.split(',')}

    tf, clouds = load(a.bag)
    ref_tf, ref_clouds = load(a.reference_bag) if a.reference_bag else (tf, clouds)
    levels = reference_levels(ref_tf, ref_clouds, edges, a.end, strip)
    T_frame = None   # pose the edges/strip are measured from; None = this bag's last pose
    if a.reference_bag:
        T_frame = next(transforms(ref_tf, m)[1] for _, m in reversed(ref_clouds)
                       if ref_tf.can_transform('odom', 'base_link', Time.from_msg(m.header.stamp)))
        print(f'reference levels and robot pose from {a.reference_bag}')
    print(f'{a.bag}: {len(clouds)} clouds, sensors: {a.sensors}, strip y {strip} m')
    print('reference levels (m):', [round(l, 3) for l in levels],
          ' step heights (cm):', [round(100 * (b - a), 1) for a, b in zip(levels, levels[1:])])
    print(f"{'setting':26s} {'cells':>5s} {'tread err':>10s} {'edge err':>9s} {'ramp':>6s}")

    rclpy.init(args=['--ros-args', '--params-file', a.params])
    results = []
    for name, q, eff in SETTINGS:
        grid, T_mb = build_map(tf, clouds, q, eff, sensors)
        x, h, step = strip_cells(grid, T_mb if T_frame is None else T_frame, strip, a.end)
        r = score(x, h, step, edges, levels)
        results.append((name, x, h, r))
        print(f"{name:26s} {r['cells']:5d} {r['tread_err']:8.2f}cm {r['edge_err']:7.2f}cm"
              f" {r['ramp']:5.1f}%")
    rclpy.shutdown()

    if a.png:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(results), figsize=(3.6 * len(results), 3.8), sharey=True)
        xs = np.linspace(0.3, a.end, 500)
        for ax, (name, x, h, r) in zip(axes, results):
            ax.plot(xs, np.array(levels)[np.searchsorted(edges, xs)], 'k-', lw=1, label='raw points')
            ax.plot(x, h, '.', ms=3, alpha=0.5, label='map cells')
            ax.set_title(f"{name}\ntread {r['tread_err']:.1f} cm, edge {r['edge_err']:.1f} cm",
                         fontsize=9)
            ax.set_xlabel('x ahead of robot (m)')
            ax.grid(True)
        axes[0].set_ylabel('height in odom (m)')
        axes[0].legend(fontsize=8)
        fig.savefig(a.png, dpi=110, bbox_inches='tight')
        print('saved', a.png)


if __name__ == '__main__':
    main()
