#!/usr/bin/env python3
"""
Replay a bag through the tile map and draw it (laptop, no robot).

  python3 tiles_from_bag.py ~/bags/ladder_6 --png /tmp/ladder_6_tiles.png [--at 20 40] [--end 45] \
      [--goal 1 2]

Needs /odom and /uneven_terrain_node/class_map in the bag (the ladder_* bags of 6 Nov have
both). The tile grid starts at the first /odom pose: the robot should have stood at a tile
centre, facing along the tiles. The odom frame stands in for map (no slam_toolbox in these
bags). Prints the tile kinds and walls, the changes over time, and saves a picture per --at
time and one at the end, and the tile plan from the start (tile (0, 0), facing ahead) to
--goal and to the nearest unseen tile (the exploration frontier) on the final map: class map
underneath (grey unknown, white flat, orange uneven,
black obstacle), tiles tinted by kind (green flat, orange uneven, red blocked), edges as
thick lines (red wall, green open), the robot's path in blue.
"""

import argparse
import math
import os
import sys

from nav_msgs.msg import OccupancyGrid, Odometry
import numpy as np
from PIL import Image, ImageDraw
from rclpy.serialization import deserialize_message
import rosbag2_py

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from lite3_tiles.planner import from_tile_map, frontier_goal, plan  # noqa: E402,I100
from lite3_tiles.tiles import (ClassGrid, DIRS, OBSTACLE, TileGrid, TileMap,  # noqa: E402
                               TileParams, UNEVEN, UNKNOWN)

CLASS_RGB = {UNKNOWN: (150, 150, 150), 0: (255, 255, 255), UNEVEN: (255, 170, 60),
             OBSTACLE: (0, 0, 0)}
KIND_RGB = {'flat': (60, 200, 60), 'uneven': (255, 140, 0), 'blocked': (220, 30, 30)}
EDGE_RGB = {'wall': (220, 0, 0), 'open': (0, 170, 0)}


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def to_class_grid(msg: OccupancyGrid) -> ClassGrid:
    info = msg.info
    data = np.asarray(msg.data, dtype=int).reshape(info.height, info.width)
    return ClassGrid(data, (info.origin.position.x, info.origin.position.y), info.resolution)


def draw(tm: TileMap, cls: ClassGrid, path, png: str, scale: int = 6, pad: float = 1.0):
    pts = np.array([p[:2] for p in path])
    tiles = list(tm.tiles) or [tm.grid.tile_of(pts[0])]
    corners = np.concatenate([tm.grid.corners(t) for t in tiles] + [pts])
    x0, y0 = corners.min(axis=0) - pad
    x1, y1 = corners.max(axis=0) + pad
    res = cls.res
    w, h = int((x1 - x0) / res), int((y1 - y0) / res)
    xs = x0 + (np.arange(w) + 0.5) * res
    ys = y1 - (np.arange(h) + 0.5) * res
    xx, yy = np.meshgrid(xs, ys)
    vals = cls.lookup(np.stack([xx, yy], axis=-1))
    rgb = np.zeros((h, w, 3), np.uint8)
    for v, c in CLASS_RGB.items():
        rgb[vals == v] = c
    im = Image.fromarray(rgb).resize((w * scale, h * scale), Image.NEAREST).convert('RGBA')
    over = Image.new('RGBA', im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)

    def px(p):
        return ((p[0] - x0) / res * scale, (y1 - p[1]) / res * scale)
    for t, info in tm.tiles.items():
        poly = [px(c) for c in tm.grid.corners(t)]
        if info.kind in KIND_RGB:
            d.polygon(poly, fill=KIND_RGB[info.kind] + (70,))
        d.polygon(poly, outline=(80, 80, 255, 160))
        c = px(tm.grid.centre(t))
        d.text((c[0] - 14, c[1] - 6), f'{t[0]},{t[1]}', fill=(0, 0, 160, 255))
    for (a, b), e in tm.edges.items():
        if e.state not in EDGE_RGB:
            continue
        for k, (du, dv, _) in enumerate(DIRS):
            if (a[0] + du, a[1] + dv) == b:
                line = tm.grid.edge_line(a, k)
                d.line([px(line[0]), px(line[1])], fill=EDGE_RGB[e.state] + (255,), width=5)
    d.line([px(p) for p in pts], fill=(0, 80, 255, 255), width=3)
    s = px(pts[0])
    d.ellipse([s[0] - 6, s[1] - 6, s[0] + 6, s[1] + 6], outline=(0, 0, 255, 255), width=3)
    Image.alpha_composite(im, over).convert('RGB').save(png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bag')
    ap.add_argument('--png', default='/tmp/tiles.png')
    ap.add_argument('--at', type=float, nargs='*', default=[], help='also draw at these times (s)')
    ap.add_argument('--end', type=float, default=1e9)
    ap.add_argument('--goal', type=int, nargs=2, metavar=('I', 'J'),
                    help='also print the tile plan from (0, 0) facing ahead to this tile')
    ap.add_argument('--open-behind', action='store_true',
                    help="don't close the edge behind the start tile (closed by default)")
    ap.add_argument('--start', type=float, default=0.0,
                    help='grid origin: the robot pose at this time (s), not the first one')
    a = ap.parse_args()

    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=a.bag), rosbag2_py.ConverterOptions('', ''))
    t0 = None
    pose = None
    path = []
    tm = None
    cls = None
    at = sorted(a.at)
    while r.has_next():
        topic, data, ts = r.read_next()
        t0 = t0 or ts
        t = (ts - t0) / 1e9
        if t > a.end:
            break
        if topic == '/odom':
            m = deserialize_message(data, Odometry)
            pose = (m.pose.pose.position.x, m.pose.pose.position.y,
                    yaw_of(m.pose.pose.orientation))
            path.append(pose)
            if tm is None and t >= a.start:
                tm = TileMap(TileGrid(pose[0], pose[1], pose[2]), TileParams())
                if not a.open_behind:
                    tm.close_edge((0, 0), (-1, 0))
                print(f'grid origin ({pose[0]:+.3f}, {pose[1]:+.3f}), yaw '
                      f'{math.degrees(pose[2]):+.1f} deg at {t:.1f} s')
        elif topic == '/uneven_terrain_node/class_map' and tm is not None and pose is not None:
            cls = to_class_grid(deserialize_message(data, OccupancyGrid))
            here = tm.grid.tile_of(pose[:2])
            for n in tm.update(cls, t, pose[:2]):
                print(f'{t:6.1f} s  (robot on {here}) {n}')
            while at and t >= at[0]:
                stem, ext = os.path.splitext(a.png)
                draw(tm, cls, path, f'{stem}_{at[0]:.0f}s{ext}')
                print(f'picture at {at[0]:.0f} s: {stem}_{at[0]:.0f}s{ext}')
                at.pop(0)
    if tm is None or cls is None:
        sys.exit('no /odom or class map in the bag')
    print('\ntiles (i ahead, j left of the start pose):')
    for s in tm.summary():
        walls = ' '.join(f'{k}={v}' for k, v in s['walls'].items() if v != 'unknown')
        print(f"  ({s['i']:+d},{s['j']:+d}) {s['kind']:8s} known {s['known']:.2f} uneven "
              f"{s['uneven']:.2f} obstacle {s['obstacle']:.2f}"
              f"{' visited' if s['visited'] else ''}  {walls}")
    kind, edge = from_tile_map(tm)
    known = list(tm.tiles)
    if a.goal:
        pl = plan(kind, edge, (0, 0), 0, tuple(a.goal), known=known)
        print(f'\nplan (0, 0) facing ahead -> {tuple(a.goal)}:',
              'no way' if pl is None else f'cost {pl.cost:.1f}, {pl.turns()} turn(s)')
        for st in (pl.steps if pl else []):
            print('  ', st)
    fr = frontier_goal(kind, edge, (0, 0), 0, known=known)
    print('\nexploration from (0, 0) facing ahead:',
          'nothing left' if fr is None else f'nearest unseen tile {fr[0]}, cost {fr[1].cost:.1f}')
    for st in (fr[1].steps if fr else []):
        print('  ', st)
    draw(tm, cls, path, a.png)
    print('picture:', a.png)


if __name__ == '__main__':
    main()
