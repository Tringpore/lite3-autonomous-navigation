"""Replay a bag through the real elevation mapper and the terrain mask, offline (laptop).

  python3 terrain_mask_bag.py ~/bags/course_teleop_2 --end 127 --png /tmp/mask.png \
      [--map maps/course_teleop_2_clean.yaml] [--up 0.06 --down 0.06 --step 0.06] [--sensors lidar,camera]

The bag needs /livox/points and/or the depth image (/camera/depth_relay/image_raw or
/camera/depth/image_raw, with camera_info) and /tf (odom -> base_link). The map frame is taken as
odom (bags without slam_toolbox); give --map to draw the mask over a slam_toolbox map of the same
run (bag_to_map.sh). Prints how many keep-out cells lie on the path the robot walked while on the
floor (should be ~0: it walked there) and saves a picture: grey/black = slam map, red = keep-out,
orange = path.
Needs this workspace sourced (lite3_elevation_mapper, korea_gt_bringup) and grid_map_msgs.
"""
import argparse
import math
import os

os.environ.setdefault('ROS_DOMAIN_ID', '99')

import numpy as np
import rclpy
import rosbag2_py
import yaml
from PIL import Image as PILImage, ImageDraw
from rclpy.duration import Duration
from rclpy.serialization import deserialize_message
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer

from korea_gt_bringup.terrain_mask import MaskCore, gridmap_layers
from lite3_elevation_mapper.node import ElevationMapper, grid_to_msg, transform_to_matrix

LIDAR = '/livox/points'
DEPTH = ('/camera/depth_relay/image_raw', '/camera/depth/image_raw')
INFO = ('/camera/depth_relay/camera_info', '/camera/depth/camera_info')


def load(path, t_end):
    tf = Buffer(cache_time=Duration(seconds=7200))
    clouds, K, t0 = [], None, None
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path), rosbag2_py.ConverterOptions('', ''))
    while reader.has_next():
        topic, data, ts = reader.read_next()
        t0 = t0 or ts
        if (ts - t0) / 1e9 > t_end:
            break
        if topic in ('/tf', '/tf_static'):
            for t in deserialize_message(data, TFMessage).transforms:
                (tf.set_transform_static if topic == '/tf_static' else tf.set_transform)(t, 'bag')
        elif topic in INFO and K is None:
            k = deserialize_message(data, CameraInfo).k
            K = (k[0], k[4], k[2], k[5])
        elif topic == LIDAR:
            clouds.append((0, deserialize_message(data, PointCloud2)))
        elif topic in DEPTH:
            clouds.append((1, deserialize_message(data, Image)))
    return tf, clouds, K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bag')
    ap.add_argument('--end', type=float, default=1e9, help='s of bag to use')
    ap.add_argument('--png', default='/tmp/terrain_mask.png')
    ap.add_argument('--map', help='slam_toolbox map yaml (same run) to draw under the mask')
    ap.add_argument('--sensors', default='lidar,camera')
    ap.add_argument('--up', type=float, default=0.06)
    ap.add_argument('--down', type=float, default=0.06)
    ap.add_argument('--step', type=float, default=0.06)
    ap.add_argument('--save-mask', help='also save the keep-out mask as a map_server map: <this>.pgm/.yaml')
    ap.add_argument('--every', type=float, default=1.0, help='s between mask updates')
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument('--params', default=os.path.join(here, '..', '..', 'lite3_elevation_mapper', 'config', 'params.yaml'))
    a = ap.parse_args()
    sensors = {i for i, s in enumerate(['lidar', 'camera']) if s in a.sensors.split(',')}

    tf, clouds, K = load(a.bag, a.end)
    print(f'{len(clouds)} clouds / depth images, camera K {"yes" if K else "no"}')
    rclpy.init(args=['--ros-args', '--params-file', a.params, '-p', 'depth_stride:=1'])
    mapper = ElevationMapper()
    if K:
        mapper.depth_K = K
    core = MaskCore(up=a.up, down=a.down, step=a.step)
    path, next_mask, next_noise, statuses = [], None, None, {}
    for sensor, msg in clouds:
        if sensor not in sensors or (sensor == 1 and not K):
            continue
        stamp = Time.from_msg(msg.header.stamp)
        try:
            T_bs = transform_to_matrix(tf.lookup_transform('base_link', msg.header.frame_id, stamp))
            T_mb = transform_to_matrix(tf.lookup_transform('odom', 'base_link', stamp))
        except Exception:
            continue
        t = stamp.nanoseconds * 1e-9
        while next_noise is not None and t >= next_noise:
            mapper.grid.add_process_noise()
            next_noise += 0.1
        next_noise = next_noise or t + 0.1
        prepared = mapper.prepare(msg)
        if prepared is not None:
            mapper.fuse(msg.header, *prepared, sensor, T_bs, T_mb)
        base = T_mb[:3, 3]
        path.append((t, base[0], base[1], base[2]))
        if next_mask is None:
            next_mask = t + a.every
        if t >= next_mask and mapper.grid.origin is not None:
            next_mask += a.every
            # through the real message, so the GridMap packing / unpacking is tested too
            layers, origin, res = gridmap_layers(grid_to_msg(mapper.grid, 'odom', msg.header.stamp))
            s = core.update(layers, origin, res, (0.0, 0.0, 0.0), tuple(base))
            key = s.split(':')[0].split(' (')[0] if 'terrain' not in s else 'updated'
            statuses[key] = statuses.get(key, 0) + 1
    mapper.destroy_node()
    rclpy.shutdown()
    print('mask updates:', statuses, ' floor at', core.floor, ' base above floor', core.base_above_floor)
    keep = core.keepout(None)
    if keep is None:
        print('no mask')
        return
    print(f'keep-out cells: {int(keep.sum())} ({keep.sum() * core.res ** 2:.1f} m2)')

    if a.save_mask:
        out = os.path.abspath(a.save_mask)
        pgm = np.where(keep, 0, 205).astype(np.uint8).T[::-1]          # black = keep out, grey = no opinion
        PILImage.fromarray(pgm).save(out + '.pgm')
        with open(out + '.yaml', 'w') as f:
            f.write(f'image: {os.path.basename(out)}.pgm\nmode: trinary\nresolution: {core.res}\n'
                    f'origin: [{core.origin[0]:.3f}, {core.origin[1]:.3f}, 0]\nnegate: 0\n'
                    'occupied_thresh: 0.65\nfree_thresh: 0.196\n')
        print('mask saved:', out + '.pgm / .yaml')

    # keep-out on the path walked while on the floor (should be none: it walked there)
    on_floor = [(x, y) for _, x, y, z in path if abs(z - core.base_above_floor - core.floor) < 0.06]
    hit = set()
    for x, y in on_floor:
        i = int((x - core.origin[0]) / core.res)
        j = int((y - core.origin[1]) / core.res)
        if 0 <= i < keep.shape[0] and 0 <= j < keep.shape[1] and keep[i, j]:
            hit.add((i, j))
    print(f'path on the floor: {len(on_floor)} poses, keep-out cells under it: {len(hit)}')

    # picture in map coordinates
    if a.map:
        meta = yaml.safe_load(open(a.map))
        img = np.array(PILImage.open(os.path.join(os.path.dirname(a.map), meta['image'])).convert('L'))
        res, (ox, oy) = meta['resolution'], meta['origin'][:2]
    else:
        img = np.full((keep.shape[1], keep.shape[0]), 205, np.uint8)
        res, (ox, oy) = core.res, core.origin
    H, W = img.shape
    rgb = np.stack([img] * 3, -1)
    ii, jj = np.nonzero(keep)
    mx = core.origin[0] + (ii + 0.5) * core.res
    my = core.origin[1] + (jj + 0.5) * core.res
    u = ((mx - ox) / res).astype(int)
    v = (H - 1 - (my - oy) / res).astype(int)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    rgb[v[ok], u[ok]] = (230, 0, 0)
    k = 4
    im = PILImage.fromarray(rgb.astype(np.uint8)).resize((W * k, H * k), PILImage.NEAREST)
    d = ImageDraw.Draw(im)
    pts = [((x - ox) / res * k, (H - (y - oy) / res) * k) for _, x, y, _ in path[::5]]
    d.line(pts, fill=(255, 140, 0), width=2)
    for gx in range(math.ceil(ox), math.floor(ox + W * res) + 1):
        for gy in range(math.ceil(oy), math.floor(oy + H * res) + 1):
            px, py = (gx - ox) / res * k, (H - (gy - oy) / res) * k
            d.ellipse([px - 2, py - 2, px + 2, py + 2], fill=(120, 120, 255))
    im.save(a.png)
    print('picture:', a.png)


if __name__ == '__main__':
    main()
