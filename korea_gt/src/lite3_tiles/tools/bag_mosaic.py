#!/usr/bin/env python3
"""
Top-down height mosaic of a bag's elevation maps, with the tile grid, for labelling modules.

  python3 bag_mosaic.py OUT_DIR BAG [BAG ...]      -> OUT_DIR/<bag>.npz and OUT_DIR/<bag>.png

Reads /elevation_mapper/elevation_map (4 cm cells, odom frame), /odom and /tiles/markers.
Per cell of a global 4 cm grid (odom frame): the last confident height, the lowest and highest
confident height seen, and how often it was seen. Heights are relative to the floor (the most
common height within 3 m of the start and 8 cm of the feet). The tile grid comes from the
executor's /tiles/markers when the bag has them (size 1 m, its yaw and offset), otherwise from the
start pose (tile (0, 0) centred on the robot, axes along its heading): about +-15 cm.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(SRC, 'lite3_step_detector'))

from rclpy.serialization import deserialize_message  # noqa: E402
import rosbag2_py  # noqa: E402
from rosidl_runtime_py.utilities import get_message  # noqa: E402

RES = 0.04
MAX_STD = 0.05
TOPICS = ['/elevation_mapper/elevation_map', '/odom', '/tiles/markers']


def decode(msg, layer):
    data = msg.data[list(msg.layers).index(layer)]
    cols, rows = data.layout.dim[0].size, data.layout.dim[1].size
    m = np.asarray(data.data, np.float32).reshape((rows, cols), order='F')
    m = np.roll(m, (-msg.outer_start_index, -msg.inner_start_index), axis=(0, 1))
    return m[::-1, ::-1]


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def grid_from_markers(ma):
    """(yaw, offset xy of tile (0, 0) centre's lattice, size) from a tiles MarkerArray."""
    cs, yaw = [], None
    for m in ma.markers:
        if m.ns == 'tiles' and m.action == 0:
            cs.append((m.pose.position.x, m.pose.position.y))
            yaw = 2 * math.atan2(m.pose.orientation.z, m.pose.orientation.w)
    if not cs:
        return None
    return yaw, np.array(cs)


def read(bag):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag, storage_id='sqlite3'),
           rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    r.set_filter(rosbag2_py.StorageFilter(topics=[t for t in TOPICS if t in types]))
    cls = {t: get_message(types[t]) for t in TOPICS if t in types}
    while r.has_next():
        topic, raw, t = r.read_next()
        yield topic, deserialize_message(raw, cls[topic]), t * 1e-9


def run(bag, out_dir):
    name = bag.rstrip('/').split('/')[-1]
    N = 1000                                  # 40 x 40 m around the first map
    last = np.full((N, N), np.nan, np.float32)
    lo = np.full((N, N), np.inf, np.float32)
    hi = np.full((N, N), -np.inf, np.float32)
    cnt = np.zeros((N, N), np.int32)
    base = None
    path, start, marks, t0 = [], None, None, None
    maps = 0
    for topic, msg, t in read(bag):
        t0 = t if t0 is None else t0
        if topic == '/odom':
            p = msg.pose.pose
            path.append((t - t0, p.position.x, p.position.y, p.position.z, yaw_of(p.orientation)))
            if start is None:
                start = path[-1]
        elif topic == '/tiles/markers':
            g = grid_from_markers(msg)
            if g is not None:
                marks = g
        else:
            h = decode(msg, 'elevation')
            var = decode(msg, 'variance') if 'variance' in msg.layers else None
            ok = np.isfinite(h)
            if var is not None and MAX_STD > 0:
                ok &= np.isfinite(var) & (var <= MAX_STD ** 2)
            res = msg.info.resolution
            cx = msg.info.pose.position.x - msg.info.length_x / 2
            cy = msg.info.pose.position.y - msg.info.length_y / 2
            o = (int(round(cx / res)), int(round(cy / res)))
            if base is None:
                base = (o[0] - N // 2, o[1] - N // 2)
            ii, jj = np.nonzero(ok)
            gi, gj = ii + o[0] - base[0], jj + o[1] - base[1]
            keep = (gi >= 0) & (gi < N) & (gj >= 0) & (gj < N)
            gi, gj, z = gi[keep], gj[keep], h[ii[keep], jj[keep]]
            last[gi, gj] = z
            lo[gi, gj] = np.minimum(lo[gi, gj], z)
            hi[gi, gj] = np.maximum(hi[gi, gj], z)
            cnt[gi, gj] += 1
            maps += 1
    if base is None or start is None:
        return {'bag': name, 'error': 'no elevation map / odom'}
    seen = np.nonzero(cnt)
    a0, a1 = seen[0].min(), seen[0].max() + 1
    b0, b1 = seen[1].min(), seen[1].max() + 1
    last, lo, hi, cnt = (x[a0:a1, b0:b1] for x in (last, lo, hi, cnt))
    lo[~np.isfinite(lo)] = np.nan
    hi[~np.isfinite(hi)] = np.nan
    i0, j0 = base[0] + a0, base[1] + b0
    n = last.shape
    # floor: the most common height within 3 m of the start, among heights within 8 cm of the
    # feet at the start (base z - 0.345 m, the terrain node's nominal standing height): the
    # course floor, not a module top or the slot bottoms
    xs = (np.arange(n[0]) + i0 + 0.5) * RES
    ys = (np.arange(n[1]) + j0 + 0.5) * RES
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    feet = start[3] - 0.345
    near = np.hypot(X - start[1], Y - start[2]) < 3.0
    hs = last[near & np.isfinite(last)]
    hs = hs[np.abs(hs - feet) < 0.08]
    if len(hs) > 50:
        hist, edges = np.histogram(hs, bins=np.arange(feet - 0.08, feet + 0.09, 0.01))
        floor = float(edges[hist.argmax()] + 0.005)
    else:
        floor = float(feet)
    if marks is not None:
        yaw, cs = marks
        src = 'markers'
    else:
        yaw, cs = start[4], np.array([[start[1], start[2]]])
        src = 'start pose'
    # lattice offset: tile (0, 0) = the marker tile nearest the start position
    c0 = cs[np.argmin(np.hypot(cs[:, 0] - start[1], cs[:, 1] - start[2]))]
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, name + '.npz'), last=last, lo=lo, hi=hi, cnt=cnt,
                        i0=i0, j0=j0, res=RES, floor=floor, yaw=yaw, c0=c0, grid_src=src,
                        path=np.array(path, np.float32))
    plot(os.path.join(out_dir, name + '.png'), name, last - floor, xs, ys, yaw, c0, path, src)
    return {'bag': name, 'maps': maps, 'cells': int((cnt > 0).sum()), 'floor': round(floor, 3),
            'grid': src, 'yaw_deg': round(math.degrees(yaw), 1)}


def plot(fn, name, rel, xs, ys, yaw, c0, path, src):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 9), dpi=90)
    ext = (xs[0] - RES / 2, xs[-1] + RES / 2, ys[0] - RES / 2, ys[-1] + RES / 2)
    im = ax.imshow(rel.T, origin='lower', extent=ext, cmap='RdBu_r', vmin=-0.15, vmax=0.15,
                   interpolation='nearest')
    fig.colorbar(im, ax=ax, shrink=0.7, label='height vs floor (m)')
    p = np.array(path)
    if len(p):
        ax.plot(p[:, 1], p[:, 2], 'k-', lw=0.8)
        ax.plot(p[0, 1], p[0, 2], 'go')
    c, s = math.cos(yaw), math.sin(yaw)
    for a in range(-4, 6):
        for b in range(-4, 6):
            x = c0[0] + a * c - b * s
            y = c0[1] + a * s + b * c
            if ext[0] - 0.5 < x < ext[1] + 0.5 and ext[2] - 0.5 < y < ext[3] + 0.5:
                corners = [(-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5), (-.5, -.5)]
                ax.plot([x + u * c - w * s for u, w in corners],
                        [y + u * s + w * c for u, w in corners], color='0.5', lw=0.4)
                ax.text(x, y, f'{a},{b}', fontsize=6, ha='center', va='center', color='0.3')
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_aspect('equal')
    ax.set_title(f'{name} (grid: {src})')
    fig.savefig(fn, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    import json
    out = sys.argv[1]
    for b in sys.argv[2:]:
        try:
            print(json.dumps(run(b, out)), flush=True)
        except Exception as e:  # noqa: BLE001
            print(json.dumps({'bag': b, 'error': f'{type(e).__name__}: {e}'}), flush=True)
