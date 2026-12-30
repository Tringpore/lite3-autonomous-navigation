#!/usr/bin/env python3
"""
Replay a recorded run into RViz with the decision view and the tile cost map (21 Nov, laptop).

  ROS_DOMAIN_ID=42 python3 decision_replay.py ~/bags/tiles_V61 [--rate 1.0] [--start 0]
  ROS_DOMAIN_ID=42 bash laptop_tools/run/rviz.sh          # in another terminal

Use a domain of your own (not the robot's 6): this publishes /odom, /tf and the tile topics.
Plays the bag in time (rate x real time): /odom, /tf, /tf_static, the terrain class map, the
run's own /tiles/markers and /findings/markers, all restamped to now so RViz keeps them. On top,
from the bag and the run's T1 log (~/bags/t1_<RUN>.log, found next to the bag):
  /tiles/decision  what the robot decided, from the log's [MISSION] / [EXEC] lines (the goal and
                   why, the step now) and the plan to that goal on the tile map rebuilt from the
                   bag (an estimate of the robot's own plan), the rooms' states
  /tiles/cost      the planner's cost to every tile from the robot's tile (decision_viz)
Older bags have no /tiles/decision of their own; runs from now on record it, and this tool then
plays the recorded one instead (--rebuild to rebuild anyway).
"""
import argparse
import math
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
from lite3_tiles import decision_viz as dv  # noqa: E402,I100
from lite3_tiles.rooms import RoomFinder, RoomParams  # noqa: E402
from lite3_tiles.tiles import ClassGrid, TileMap, TileParams  # noqa: E402
from rooms_from_bags import arena_from_log, grid_from, kinds_from_log  # noqa: E402

STAMP = re.compile(r'\[(\d{10}\.\d+)\]')
TILE = r'\((-?\d+), (-?\d+)\)'


def decisions_from_log(path):
    """[(t, kind, data)] from a run's T1 log: goals and why, steps, photos done, node states."""
    out = []
    if not os.path.exists(path):
        return out
    rules = [
        (re.compile(r'\[MISSION\] explore: next unseen tile ' + TILE), 'goal', 'explore'),
        (re.compile(r'\[MISSION\] stairs look: ' + TILE + r'.* from ' + TILE), 'look', None),
        (re.compile(r'\[MISSION\] room ' + TILE + r': photos from ' + TILE), 'photo', None),
        (re.compile(r'\[MISSION\] room ' + TILE + r': photos done'), 'done', None),
        (re.compile(r'through the exit curtain .* to ' + TILE + r', slowly'), 'goal',
         'exit curtain'),
        (re.compile(r'\[MISSION\] junction at ' + TILE), 'goal', 'junction look'),
        (re.compile(r'\[EXEC\] (from .*?\(plan cost|at .*?\(.*?\)|arrived at .*)'), 'step', None),
        (re.compile(r'\[(?:ARC|CROSS|TURN|WALK|SIDE\w*|CLIMB)\] (.{0,60})'), 'detail', None),
        (re.compile(r'\[(\w+) -> (\w+)\]'), 'node', None),
    ]
    with open(path, errors='ignore') as f:
        for line in f:
            line = re.sub(r'\x1b\[[0-9;]*m', '', line)
            m = STAMP.search(line)
            if not m:
                continue
            t = float(m.group(1))
            for rx, kind, why in rules:
                g = rx.search(line)
                if not g:
                    continue
                if kind == 'goal':
                    out.append((t, 'goal', ((int(g.group(1)), int(g.group(2))), why)))
                elif kind == 'look':
                    out.append((t, 'goal', ((int(g.group(3)), int(g.group(4))),
                                            f'stairs look at ({g.group(1)}, {g.group(2)})')))
                elif kind == 'photo':
                    out.append((t, 'goal', ((int(g.group(3)), int(g.group(4))),
                                            f'room photos of ({g.group(1)}, {g.group(2)})')))
                elif kind == 'done':
                    out.append((t, 'done', (int(g.group(1)), int(g.group(2)))))
                elif kind == 'step':
                    out.append((t, 'step', g.group(1).replace('(plan cost', '').strip()))
                elif kind == 'detail':
                    out.append((t, 'detail', g.group(1).strip()))
                else:
                    out.append((t, 'node', g.group(2)))
                break
    return out


def restamp(msg, stamp):
    if hasattr(msg, 'header'):
        msg.header.stamp = stamp
    for m in getattr(msg, 'markers', ()):
        m.header.stamp = stamp
    for tr in getattr(msg, 'transforms', ()):
        tr.header.stamp = stamp
    return msg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bag')
    ap.add_argument('--log', help="the run's T1 log (default: t1_<RUN>.log next to the bag)")
    ap.add_argument('--rate', type=float, default=1.0)
    ap.add_argument('--start', type=float, default=0.0, help='skip the first S seconds')
    ap.add_argument('--rebuild', action='store_true',
                    help='rebuild the decision view even if the bag recorded one')
    a = ap.parse_args()

    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from rclpy.serialization import deserialize_message
    import rosbag2_py
    from rosidl_runtime_py.utilities import get_message

    bag = a.bag.rstrip('/')
    run = os.path.basename(bag).replace('tiles_', '')
    log = a.log or os.path.join(os.path.dirname(bag), f't1_{run}.log')
    events = decisions_from_log(log)
    kinds = kinds_from_log(log)
    arena = arena_from_log(log)
    print(f'{run}: {len(events)} decisions and {len(kinds)} module kinds from {log}; '
          f'arena {arena[0]}x{arena[1]}')

    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag, storage_id='sqlite3'),
           rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    play = ['/odom', '/tf', '/tf_static', '/uneven_terrain_node/class_map', '/tiles/markers',
            '/findings/markers', '/tiles/decision', '/tiles/cost']
    play = [t for t in play if t in types]
    recorded = '/tiles/decision' in types and not a.rebuild
    r.set_filter(rosbag2_py.StorageFilter(topics=play))
    cls_of = {t: get_message(types[t]) for t in play}

    rclpy.init()
    node = rclpy.create_node('decision_replay')
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    pubs = {t: node.create_publisher(cls_of[t], t, latched if t == '/tf_static' else 10)
            for t in play}
    from nav_msgs.msg import OccupancyGrid
    from visualization_msgs.msg import MarkerArray
    dec_pub = pubs.get('/tiles/decision') or node.create_publisher(MarkerArray,
                                                                   '/tiles/decision', 1)
    cost_pub = pubs.get('/tiles/cost') or node.create_publisher(OccupancyGrid, '/tiles/cost', 1)

    rf = RoomFinder(RoomParams(arena=arena))
    tm, pose, yaw, start, t0, wall0 = None, None, 0.0, None, None, None
    s = dv.DecisionState(arena=arena)
    e_i = k_i = 0
    next_draw = 0.0
    print('playing (Ctrl+C to stop); RViz: Fixed Frame odom, the "Decision" and "Tile cost" '
          'displays')
    try:
        while r.has_next() and rclpy.ok():
            topic, raw, ts = r.read_next()
            t = ts * 1e-9
            t0 = t0 or t
            if t - t0 < a.start:
                continue
            if wall0 is None:
                wall0 = (time.monotonic(), t)
            lag = (t - wall0[1]) / a.rate - (time.monotonic() - wall0[0])
            if lag > 0:
                time.sleep(lag)
            msg = deserialize_message(raw, cls_of[topic])
            stamp = node.get_clock().now().to_msg()
            if topic == '/odom':
                p = msg.pose.pose.position
                q = msg.pose.pose.orientation
                pose = (p.x, p.y)
                yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
                start = start or pose
            elif topic == '/tiles/markers' and tm is None and start is not None \
                    and t - t0 >= 8.0:
                g = grid_from(msg, np.array(start))
                if g is not None:
                    tm = TileMap(g, TileParams())
                    tm.close_start(True, True)
            elif topic == '/uneven_terrain_node/class_map' and tm is not None and pose:
                info = msg.info
                data = np.asarray(msg.data, dtype=int).reshape(info.height, info.width)
                while k_i < len(kinds) and kinds[k_i][0] <= t:
                    tm.modules[kinds[k_i][1]] = kinds[k_i][2]
                    k_i += 1
                tm.update(ClassGrid(data, (info.origin.position.x, info.origin.position.y),
                                    info.resolution), t, pose)
                rf.update(tm, t)
            if topic in pubs and not (recorded is False and topic in ('/tiles/decision',
                                                                      '/tiles/cost')):
                pubs[topic].publish(restamp(msg, stamp))
            while e_i < len(events) and events[e_i][0] <= t:
                _, kind, data = events[e_i]
                if kind == 'goal':
                    s.goal, s.why = data
                elif kind == 'done':
                    s.photographed.add(data)
                elif kind == 'step':
                    s.now = data
                elif kind == 'detail':
                    s.now = (s.now.split(' | ')[0] + ' | ' + data)[:110]
                elif kind == 'node':
                    s.node = data
                e_i += 1
            if not recorded and tm is not None and pose is not None and t >= next_draw:
                next_draw = t + 0.5
                s.robot_xy = pose
                s.robot_tile = tm.grid.tile_of(pose)
                s.heading = int(round((yaw - tm.grid.yaw) / (math.pi / 2))) % 4
                s.steps = []
                if s.goal is not None and s.goal != s.robot_tile:
                    from lite3_tiles.planner import from_tile_map, plan
                    kind_f, edge_f = from_tile_map(tm)
                    pl = plan(kind_f, edge_f, s.robot_tile, s.heading, s.goal,
                              known=list(tm.tiles))
                    if pl is not None:
                        s.steps = [(st.action, st.tile) for st in pl.steps]
                text = dv.short(s.now, 26)           # (RViz: a few words, see dv.short)
                shown = dv.DecisionState(**{**s.__dict__, 'now': f'{t - t0:.0f}s {text}'})
                ma, og = dv.to_ros(dv.markers(tm, shown, t), 'odom', stamp,
                                   dv.cost_grid(tm, shown))
                dec_pub.publish(ma)
                if og is not None:
                    cost_pub.publish(og)
            rclpy.spin_once(node, timeout_sec=0.0)
    except KeyboardInterrupt:
        pass
    print('done')
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
