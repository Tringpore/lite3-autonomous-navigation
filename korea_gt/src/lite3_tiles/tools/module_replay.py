#!/usr/bin/env python3
"""
Replay bags' live height maps through lite3_tiles.module_kind, tile by tile, as the robot would.

  python3 module_replay.py OUT.jsonl BAG [BAG ...] [--every 2] [--patches DIR]

For every `every`-th /elevation_mapper/elevation_map: the robot's tile (executor grid from
/tiles/markers, else the start pose), and for each tile within 2 tiles of it (not its own): the
tile's inner patch from that map (walls and holes masked against the feet height; for the
stairs' shape against the patch's own lowest level), classified as ModuleMap does.
One JSON line per (map, tile) with coverage >= 0.2: t, robot tile/heading/pose, tile, distance,
bearing, the features and the kind. --patches DIR also saves the patches (npz per bag) to look at.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)

from bag_mosaic import decode, grid_from_markers, read, yaw_of  # noqa: E402, I100
from lite3_tiles.module_kind import (classify, KindParams, mask_patch, stairs_mask,  # noqa: E402
                                     tile_patch)

STAND = 0.345


def views(bag, every=2, inner=KindParams().inner, min_seen=0.2):
    """
    Yield the tile patches the robot would classify, map by map, unmasked.

    Yields (rec, patch, feet) for every `every`-th elevation map and each tile within 2 tiles of
    the robot's (not its own) with at least `min_seen` of the patch seen: rec holds the bag's
    name, t, the robot's tile / heading, the tile, its distance and bearing, and `toward`, the
    robot from the tile's centre in tiles (u, v).
    """
    name = bag.rstrip('/').split('/')[-1]
    pose, start, marks, k = None, None, None, 0
    for topic, msg, t in read(bag):
        if topic == '/odom':
            q = msg.pose.pose
            pose = (t, q.position.x, q.position.y, q.position.z, yaw_of(q.orientation))
            if start is None:
                start = pose
            continue
        if topic == '/tiles/markers':
            g = grid_from_markers(msg)
            if g is not None:
                marks = g
            continue
        if pose is None:
            continue
        k += 1
        if k % every:
            continue
        if marks is not None:
            yaw, cs = marks
            c0 = cs[np.argmin(np.hypot(cs[:, 0] - start[1], cs[:, 1] - start[2]))]
            src = 'markers'
        else:
            yaw, c0, src = start[4], np.array(start[1:3]), 'start'
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = pose[1] - c0[0], pose[2] - c0[1]
        ru, rv = dx * c + dy * s, -dx * s + dy * c
        tile = (int(round(ru)), int(round(rv)))
        rel_h = (pose[4] - yaw + math.pi) % (2 * math.pi) - math.pi
        heading = int(round(rel_h / (math.pi / 2))) % 4      # 0 +u, 1 +v, 2 -u, 3 -v
        h = decode(msg, 'elevation')
        var = decode(msg, 'variance') if 'variance' in msg.layers else None
        if var is not None:
            h = np.where(np.isfinite(var) & (var <= 0.05 ** 2), h, np.nan)
        res = msg.info.resolution
        origin = (int(round((msg.info.pose.position.x - msg.info.length_x / 2) / res)),
                  int(round((msg.info.pose.position.y - msg.info.length_y / 2) / res)))
        feet = pose[3] - STAND
        for a in range(tile[0] - 2, tile[0] + 3):
            for b in range(tile[1] - 2, tile[1] + 3):
                if (a, b) == tile or abs(a - tile[0]) + abs(b - tile[1]) > 2:
                    continue
                ctr = (c0[0] + a * c - b * s, c0[1] + a * s + b * c)
                pt = tile_patch(h, origin, res, ctr, yaw, inner=inner)
                if np.isfinite(pt).mean() < min_seen:
                    continue
                du, dv = a - ru, b - rv
                bearing = math.degrees((math.atan2(dv, du) - rel_h + math.pi) % (2 * math.pi)
                                       - math.pi)
                rec = {'bag': name, 't': round(t - start[0], 2), 'grid': src, 'robot': list(tile),
                       'heading': heading, 'tile': [a, b], 'dist': round(math.hypot(du, dv), 2),
                       'bearing': round(bearing), 'toward': [round(-du, 2), round(-dv, 2)]}
                yield rec, pt, feet


def run(bag, out, every=2, patch_dir=None, p=KindParams()):
    name = bag.rstrip('/').split('/')[-1]
    lines, saved = 0, {}
    for rec, raw, feet in views(bag, every, p.inner):
        pt = mask_patch(raw, feet, p)
        r = classify(pt, p, stairs=stairs_mask(raw, feet, p), toward=rec['toward'])
        if r.cover < 0.2:
            continue
        rec.update({'kind': r.kind, 'slots': r.slots, 'cover': round(r.cover, 2),
                    'f': {kk: (round(v, 4) if isinstance(v, float) else v)
                          for kk, v in r.extra.items()},
                    'why': r.why})
        out.write(json.dumps(rec) + '\n')
        lines += 1
        if patch_dir is not None and r.cover >= 0.5:
            key = '%d_%d' % tuple(rec['tile'])
            best = saved.get(key)
            if best is None or r.cover > best[0] + 0.05 or (
                    rec['dist'] < best[1] and r.cover >= best[0] - 0.1):
                saved[key] = (r.cover, rec['dist'], pt, rec['t'])
    if patch_dir is not None and saved:
        os.makedirs(patch_dir, exist_ok=True)
        np.savez_compressed(os.path.join(patch_dir, name + '.npz'),
                            **{key: v[2] for key, v in saved.items()},
                            meta=json.dumps({key: [v[0], v[1], v[3]] for key, v in saved.items()}))
    return lines


if __name__ == '__main__':
    args = sys.argv[1:]
    every, patch_dir = 2, None
    if '--every' in args:
        i = args.index('--every')
        every = int(args[i + 1])
        del args[i:i + 2]
    if '--patches' in args:
        i = args.index('--patches')
        patch_dir = args[i + 1]
        del args[i:i + 2]
    out_fn, bags = args[0], args[1:]
    with open(out_fn, 'a') as out:
        for b in bags:
            try:
                n = run(b, out, every, patch_dir)
                print(f'{b}: {n} lines', file=sys.stderr, flush=True)
            except Exception as e:  # noqa: BLE001
                print(f'{b}: ERROR {type(e).__name__}: {e}', file=sys.stderr, flush=True)
