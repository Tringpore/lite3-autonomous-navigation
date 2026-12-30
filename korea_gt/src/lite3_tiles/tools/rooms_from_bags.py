#!/usr/bin/env python3
"""
Replay recorded runs through the room finder and list every room it calls (21 Nov).

  python3 rooms_from_bags.py ~/bags/tiles_V58 [~/bags/tiles_V59 ...] [--json OUT]

For each bag: the tile grid the run used (/tiles/markers, the first one after `grid_after` s),
the class maps (/uneven_terrain_node/class_map) into a TileMap as the robot built it, the tiles
stood on from /odom, the module kinds the run identified (its t1_<RUN>.log [KIND] lines, at
their times), the start room's virtual walls, the run's exit curtain and arena, then
RoomFinder.update after every map: the rooms it confirms, the candidates it sees, and (with the
current code) the tiles it puts off-limits. Each room is marked against the course's real
room: course 3 (a ladder at (1, 0)) has its room at (0, 1), course 2 (the slopes at (1, 0)) at
(0, 2). Runs the lite3_tiles found on sys.path first: point PYTHONPATH at another checkout to
replay older code. Stops at a FAST-LIO re-anchor (the odom frame changes; the replay does not
follow it).
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if not any(p.endswith('lite3_tiles') and os.path.isdir(os.path.join(p, 'lite3_tiles'))
           for p in sys.path):
    sys.path.insert(0, os.path.join(HERE, '..'))
from lite3_tiles.rooms import RoomFinder, RoomParams  # noqa: E402,I100
from lite3_tiles.tiles import ClassGrid, TileGrid, TileMap, TileParams  # noqa: E402

COURSES = {'ladder': ('course 3', {(0, 1)}, None),
           'ramps': ('course 2', {(0, 2)}, ((0, 1), (-1, 1)))}


def kinds_from_log(log_path):
    """[(t, tile, (kind, slots))] from a run's t1 log [KIND] lines; t in ROS seconds."""
    out = []
    if not os.path.exists(log_path):
        return out
    pat = re.compile(r'\[(\d{10}\.\d+)\].*\[KIND\] tile \((-?\d+), (-?\d+)\): (?:stepped on as )?'
                     r'([a-z]+)(?:, (?:slots along|axis) ([uv]))?')     # (roller: axis u)
    with open(log_path, errors='ignore') as f:
        for line in f:
            m = pat.search(re.sub(r'\x1b\[[0-9;]*m', '', line))
            if m and m.group(4) in ('ladder', 'ramps', 'blocks', 'stairs', 'flat', 'roller'):
                out.append((float(m.group(1)), (int(m.group(2)), int(m.group(3))),
                            (m.group(4), m.group(5))))
    return out


def arena_from_log(log_path):
    if not os.path.exists(log_path):
        return (0, 0)
    t = re.sub(r'\x1b\[[0-9;]*m', '', open(log_path, errors='ignore').read())
    m = re.search(r'\(arena (\d+)x(\d+)\)', t)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def grid_from(ma, start_xy):
    cs, yaw, size = [], None, None
    for m in ma.markers:
        if m.ns == 'tiles' and m.action == 0:
            cs.append((m.pose.position.x, m.pose.position.y))
            yaw = 2 * math.atan2(m.pose.orientation.z, m.pose.orientation.w)
            size = size or m.scale.x
    if not cs:
        return None
    cs = np.array(cs)
    c0 = cs[np.argmin(np.hypot(*(cs - start_xy).T))]
    if len(cs) > 1:
        d = np.hypot(*(cs - c0).T)
        d = d[d > 0.2]
        if len(d):
            size = float(d.min())
    return TileGrid(float(c0[0]), float(c0[1]), float(yaw), float(size))


def replay(bag, grid_after=8.0):
    from nav_msgs.msg import OccupancyGrid, Odometry
    from rclpy.serialization import deserialize_message
    import rosbag2_py
    from visualization_msgs.msg import MarkerArray
    run = os.path.basename(bag.rstrip('/')).replace('tiles_', '')
    log = os.path.join(os.path.dirname(bag.rstrip('/')), f't1_{run}.log')
    kinds = kinds_from_log(log)
    arena = arena_from_log(log)
    first = next((k for _, t, k in kinds if t == (1, 0)), None)
    course, truth, curtain = COURSES.get(first[0] if first else '', ('?', set(), None))
    if course == 'course 2' and run in ('V14', 'V15', 'V16', 'V17', 'V18', 'V19'):
        curtain = ((1, 0), (1, -1))           # the 20 Nov course-2 layout (--curtain 1,0:1,-1)
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag, storage_id='sqlite3'),
           rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    need = ['/odom', '/uneven_terrain_node/class_map', '/tiles/markers']
    if any(t not in types for t in need):
        return {'run': run, 'skipped': 'missing ' + ', '.join(t for t in need if t not in types)}
    r.set_filter(rosbag2_py.StorageFilter(topics=need))
    rf = RoomFinder(RoomParams(arena=arena))
    tm, pose, t0, start, last_xy = None, None, None, None, None
    rooms, cands, off, notes = {}, set(), set(), []
    k_i = 0
    while r.has_next():
        topic, raw, ts = r.read_next()
        t = ts * 1e-9
        t0 = t0 or t
        if topic == '/odom':
            m = deserialize_message(raw, Odometry)
            p = m.pose.pose.position
            if last_xy is not None and math.hypot(p.x - last_xy[0], p.y - last_xy[1]) > 0.8 \
                    and math.hypot(p.x, p.y) < 0.1:
                notes.append(f'{t - t0:.0f} s: odom frame reset (FAST-LIO restart): stop')
                break
            pose = (p.x, p.y)
            last_xy = pose
            start = start or pose
        elif topic == '/tiles/markers' and tm is None and t - t0 >= grid_after and start:
            g = grid_from(deserialize_message(raw, MarkerArray), np.array(start))
            if g is None:
                continue
            tm = TileMap(g, TileParams())
            try:
                tm.close_start(True, True)
            except TypeError:
                tm.close_start()
            if curtain is not None:
                try:
                    tm.close_edge(*curtain, virtual='curtain')
                except TypeError:
                    tm.close_edge(*curtain)
        elif topic == '/uneven_terrain_node/class_map' and tm is not None and pose is not None:
            msg = deserialize_message(raw, OccupancyGrid)
            info = msg.info
            data = np.asarray(msg.data, dtype=int).reshape(info.height, info.width)
            cls = ClassGrid(data, (info.origin.position.x, info.origin.position.y),
                            info.resolution)
            while k_i < len(kinds) and kinds[k_i][0] <= t:
                tm.modules[kinds[k_i][1]] = kinds[k_i][2]
                k_i += 1
            tm.update(cls, t, pose)
            for n in rf.update(tm, t):
                notes.append(f'{t - t0:.0f} s: {n}')
            for room in tm.rooms:
                rooms.setdefault(room, round(t - t0, 1))
            cands |= set(getattr(tm, 'room_candidates', {}))
            off |= set(getattr(tm, 'room_off_limits', ()))
    if tm is None:
        return {'run': run, 'skipped': 'no tile grid'}
    final = set(tm.rooms)
    return {'run': run, 'course': course, 'arena': arena,
            'rooms_ever': {str(k): v for k, v in sorted(rooms.items())},
            'rooms_at_end': sorted(str(x) for x in final),
            'false_ever': sorted(str(x) for x in set(rooms) - truth),
            'missed': sorted(str(x) for x in truth - set(rooms)) if truth else [],
            'candidates': sorted(str(x) for x in cands),
            'off_limits': sorted(str(x) for x in off),
            'visited': sorted(str(t) for t, i in tm.tiles.items() if i.visited),
            'notes': notes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bags', nargs='+')
    ap.add_argument('--json')
    a = ap.parse_args()
    out = []
    for bag in a.bags:
        try:
            res = replay(bag)
        except Exception as e:                # a broken bag never stops the sweep
            res = {'run': os.path.basename(bag), 'skipped': f'{type(e).__name__}: {e}'}
        out.append(res)
        print(json.dumps(res), flush=True)
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()
