"""Check the depth-image -> points conversion (lite3_elevation_mapper.node.depth_image_to_xyz).

Usage (laptop, after `source ~/korea_gt/install/setup.bash`):
  python3 depth_image_check.py                      # synthetic checks only
  python3 depth_image_check.py ~/bags/depth_compare # + compare with the camera's own point cloud

Synthetic: builds depth images with known geometry (padded rows, 16UC1 and big-endian 32FC1,
holes) and checks that every point re-projects onto its pixel at the right depth.

With a bag that has /camera/depth/image_raw, /camera/depth/camera_info AND /camera/depth/points
(+ /tf, /tf_static, /odom), it also:
  1. compares the points made from each image with the camera's own cloud of the same moment
     (distance from each of our points to the nearest camera point), and
  2. builds the elevation map twice, once from the images and once from the clouds (lidar
     included both times), and compares the heights cell by cell.
"""
import os
import sys

os.environ.setdefault('ROS_DOMAIN_ID', '99')

import numpy as np
from sensor_msgs.msg import Image

from lite3_elevation_mapper.node import depth_image_to_xyz

failures = []
K = (370.37, 370.37, 319.5, 239.5)   # roughly the Gemini 335's depth intrinsics


def make_image(depth_m, encoding='16UC1', big_endian=False, pad=0):
    h, w = depth_m.shape
    msg = Image(height=h, width=w, encoding=encoding, is_bigendian=int(big_endian))
    if encoding == '16UC1':
        arr = np.round(np.nan_to_num(depth_m) * 1000).astype('>u2' if big_endian else '<u2')
    else:
        arr = depth_m.astype('>f4' if big_endian else '<f4')
    row = arr.view(np.uint8).reshape(h, -1)
    msg.step = row.shape[1] + pad
    msg.data = np.hstack([row, np.zeros((h, pad), np.uint8)]).tobytes()
    return msg


def synthetic():
    rng = np.random.default_rng(0)
    h, w = 480, 640
    depth = rng.uniform(0.3, 3.0, (h, w))
    depth[rng.random((h, w)) < 0.1] = 0.0                       # holes = no reading
    for enc, be, pad, stride in [('16UC1', False, 0, 1), ('16UC1', False, 6, 3), ('32FC1', True, 4, 2)]:
        msg = make_image(depth, enc, be, pad)
        pts = depth_image_to_xyz(msg, *K, stride=stride)
        fx, fy, cx, cy = K
        u = pts[:, 0] * fx / pts[:, 2] + cx
        v = pts[:, 1] * fy / pts[:, 2] + cy
        sub = depth[::stride, ::stride]
        expect_n = int((sub > 0).sum())
        ui, vi = np.round(u).astype(int), np.round(v).astype(int)
        on_grid = np.all(ui % stride == 0) and np.all(vi % stride == 0)
        dz = np.abs(pts[:, 2] - depth[vi, ui]).max()
        ok = len(pts) == expect_n and on_grid and np.abs(u - ui).max() < 1e-6 and dz < 6e-4
        print(f'  {enc:6s} big-endian={be!s:5s} row pad={pad} stride={stride}: {len(pts)} points '
              f'(expected {expect_n}), max depth error {1000 * dz:.2f} mm  {"ok" if ok else "FAIL"}')
        if not ok:
            failures.append(f'synthetic {enc} stride {stride}')

    # A flat floor 0.5 m below a camera looking straight ahead: every point must have y = +0.5 m
    # (optical frame: y points down).
    v, u = np.mgrid[0:h, 0:w]
    ray_y = (v - K[3]) / K[1]
    depth = np.where(ray_y > 0.05, 0.5 / np.maximum(ray_y, 1e-9), 0.0)
    depth[depth > 6] = 0
    pts = depth_image_to_xyz(make_image(depth, '32FC1'), *K, stride=2)
    err = np.abs(pts[:, 1] - 0.5).max()
    print(f'  floor 0.5 m below the camera: {len(pts)} points, max height error {1000 * err:.2f} mm  '
          f'{"ok" if err < 1e-3 else "FAIL"}')
    if err >= 1e-3:
        failures.append('synthetic floor')


def compare_bag(path):
    from scipy.spatial import cKDTree
    import rclpy
    from sensor_msgs.msg import PointCloud2
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import bag_eval as be

    tf, clouds = be.load(path)
    if be.load.K is None:
        sys.exit('no /camera/depth/camera_info in the bag')
    print(f'camera_info: fx {be.load.K[0]:.1f} fy {be.load.K[1]:.1f} cx {be.load.K[2]:.1f} cy {be.load.K[3]:.1f}')
    images = {(m.header.stamp.sec, m.header.stamp.nanosec): m for s, m in clouds if isinstance(m, Image)}
    camclouds = {(m.header.stamp.sec, m.header.stamp.nanosec): m for s, m in clouds
                 if isinstance(m, PointCloud2) and s == 1}
    both = sorted(set(images) & set(camclouds))
    print(f'{len(images)} depth images, {len(camclouds)} camera clouds, {len(both)} with the same stamp')
    if not both:
        print('  (no matching stamps: comparing each image with the nearest cloud in time)')
        cs = sorted(camclouds)
        both = [(k, min(cs, key=lambda c: abs((c[0] - k[0]) * 1e9 + c[1] - k[1]))) for k in sorted(images)][:20]
    else:
        both = [(k, k) for k in both][:20]
    d_all = []
    for ki, kc in both:
        ours = depth_image_to_xyz(images[ki], *be.load.K, stride=1)
        cam = be.read_xyz(camclouds[kc])
        cam = cam[np.linalg.norm(cam, axis=1) < 4.0]
        ours = ours[np.linalg.norm(ours, axis=1) < 4.0]
        d, _ = cKDTree(cam).query(ours[np.random.default_rng(0).choice(len(ours), min(20000, len(ours)), replace=False)])
        d_all.append(d)
    d = np.concatenate(d_all)
    print(f'  our points -> nearest camera point: median {1000 * np.median(d):.1f} mm, '
          f'95% within {1000 * np.percentile(d, 95):.1f} mm  (over {len(both)} frames)')
    if np.median(d) > 0.01:
        failures.append('bag: points from the image do not match the camera cloud (median > 1 cm)')

    # Elevation maps from images vs from clouds (lidar in both).
    rclpy.init(args=['--ros-args', '--params-file',
                     os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'config', 'params.yaml')])
    from_img = [(s, m) for s, m in clouds if s == 0 or isinstance(m, Image)]
    from_cloud = [(s, m) for s, m in clouds if s == 0 or (s == 1 and isinstance(m, PointCloud2))]
    g_img, _ = be.build_map(tf, from_img, 0.9, 1, {0, 1})
    g_cld, _ = be.build_map(tf, from_cloud, 0.9, 1, {0, 1})
    rclpy.shutdown()
    both_known = np.isfinite(g_img.height) & np.isfinite(g_cld.height)
    diff = np.abs(g_img.height - g_cld.height)[both_known]
    print(f'  maps: {np.isfinite(g_img.height).sum()} cells from images, {np.isfinite(g_cld.height).sum()} '
          f'from clouds; on the {both_known.sum()} cells both know, height difference median '
          f'{100 * np.median(diff):.2f} cm, 95% within {100 * np.percentile(diff, 95):.2f} cm')
    if np.median(diff) > 0.01:
        failures.append('bag: maps from images and from clouds differ (median > 1 cm)')


if __name__ == '__main__':
    print('Synthetic depth images:')
    synthetic()
    if len(sys.argv) > 1:
        print(f'\nBag {sys.argv[1]}:')
        compare_bag(os.path.expanduser(sys.argv[1]))
    print('\nALL PASSED' if not failures else '\nFAILED:\n  ' + '\n  '.join(failures))
    sys.exit(1 if failures else 0)
