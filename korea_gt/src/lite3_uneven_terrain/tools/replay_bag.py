#!/usr/bin/env python3
"""
Replay a tiles bag's maps and odometry through the terrain pipeline's map side (no ROS node).

18 Nov (D1): the terrain node read a wall at the front feet and both flanks on the ladder, and
the floor tile before the curtain as uneven. This feeds the bag's /elevation_mapper/elevation_map
and /odom into a Pipeline, keeps the state machine in the state the bag recorded
(/uneven_terrain_node/state), and prints per map: the floor height, the base height above it,
the obstacle distance ahead (wall_ahead) and the side gaps, as the node computes them.

  source /opt/ros/jazzy/setup.bash
  PYTHONPATH=<src>/lite3_uneven_terrain:<src>/lite3_step_detector python3 replay_bag.py \
      ~/bags/tiles_D1 --from 568 --to 592 [--every 2]

--from / --to: seconds after the bag's first message. Launch overrides as tiles.launch.py.
"""

import argparse
import bisect
import glob
import json
import math
import os
import sqlite3
import sys

from grid_map_msgs.msg import GridMap
from lite3_step_detector.node import msg_to_grid
from lite3_uneven_terrain.map_input import snapshot_from_gridmap
from lite3_uneven_terrain.params import flatten_params, Params, params_from_flat
from lite3_uneven_terrain.pipeline import UnevenTerrainPipeline
from lite3_uneven_terrain.state_machine import State
from nav_msgs.msg import Odometry
import numpy as np
from rclpy.serialization import deserialize_message
from std_msgs.msg import String

# tiles.launch.py's in-process overrides of the terrain node's defaults.
LAUNCH = {'ground.max_above_feet': 0.10, 'ground.max_below_feet': 0.10,
          'ground.wide_min_cells': 200}


def load_params(yaml_path: str) -> Params:
    import yaml
    flat = flatten_params(Params())
    with open(yaml_path) as f:
        y = yaml.safe_load(f)
    rp = next(iter(y.values()))['ros__parameters']

    def walk(d, pre=''):
        for k, v in d.items():
            key = f'{pre}{k}'
            if isinstance(v, dict):
                walk(v, key + '.')
            elif key in flat:
                flat[key] = v
    walk(rp)
    flat.update(LAUNCH)
    return params_from_flat(flat)


def pose_matrix(m: Odometry) -> np.ndarray:
    p, q = m.pose.pose.position, m.pose.pose.orientation
    x, y, z, w = q.x, q.y, q.z, q.w
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = r, (p.x, p.y, p.z)
    return t


def rows(c, tid, name, lo, hi):
    return c.execute('select timestamp, data from messages where topic_id=? and timestamp '
                     'between ? and ? order by timestamp', (tid[name], lo, hi)).fetchall()


def main(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument('bag')
    ap.add_argument('--from', dest='t0', type=float, default=0.0)
    ap.add_argument('--to', dest='t1', type=float, default=1e9)
    ap.add_argument('--every', type=int, default=1, help='print every n-th map')
    ap.add_argument('--params', default=os.path.join(here, '..', 'config',
                                                     'uneven_terrain.yaml'))
    ap.add_argument('--json', action='store_true')
    a = ap.parse_args(argv)
    db = glob.glob(os.path.join(os.path.expanduser(a.bag), '*.db3'))[0]
    c = sqlite3.connect(db)
    tid = dict(c.execute('select name, id from topics'))
    start = c.execute('select min(timestamp) from messages').fetchone()[0]
    lo, hi = start, start + int(a.t1 * 1e9)
    odom = [(t, deserialize_message(d, Odometry))
            for t, d in rows(c, tid, '/odom', lo, hi)]
    states = [(t, deserialize_message(d, String).data)
              for t, d in rows(c, tid, '/uneven_terrain_node/state', lo, hi)]
    st_t = [t for t, _ in states]
    maps = rows(c, tid, '/elevation_mapper/elevation_map', lo, hi)
    pipe = UnevenTerrainPipeline(load_params(a.params))
    oi = 0
    out = []
    for k, (t, d) in enumerate(maps):
        while oi < len(odom) and odom[oi][0] <= t:
            pipe.update_base_pose(odom[oi][0] / 1e9, pose_matrix(odom[oi][1]))
            oi += 1
        if pipe.t_odom_base is None:
            continue
        j = bisect.bisect_right(st_t, t) - 1
        if j >= 0:
            name = states[j][1]
            try:
                name = json.loads(name).get('state', name)
            except (ValueError, AttributeError):
                pass
            try:
                pipe.sm.state = State(str(name).split()[0].strip('[]'))
            except ValueError:
                pass
        pipe.set_map(t / 1e9, snapshot_from_gridmap(deserialize_message(d, GridMap),
                                                    msg_to_grid))
        pose = pipe.t_odom_base
        x, y, z = float(pose[0, 3]), float(pose[1, 3]), float(pose[2, 3])
        yaw = math.atan2(pose[1, 0], pose[0, 0])
        ev = []
        pipe._classify(t / 1e9, x, y, z, ev)
        rel = (t - start) / 1e9
        if rel < a.t0 or k % a.every:
            continue
        an, geom = pipe.analysis, pipe.map.geometry
        wall = pipe._wall_ahead(an, geom, x, y, yaw)
        side = pipe._side_gap(an, geom, x, y, yaw)
        rec = {'t': round(rel, 1), 'state': pipe.sm.state.value, 'xy': [round(x, 2), round(y, 2)],
               'yaw': round(math.degrees(yaw)), 'ground': round(pipe.ground_ref, 3),
               'base_above': round(z - pipe.ground_ref, 3),
               'wall_ahead': None if wall is None else round(wall, 3),
               'side_gap': (None if side is None else
                            [round(v, 3) if math.isfinite(v) else None for v in side]),
               'events': [e for e in ev if 'GROUND' in e]}
        out.append(rec)
        if a.json:
            print(json.dumps(rec))
        else:
            print(f"{rec['t']:7.1f} {rec['state']:12s} ({x:+.2f},{y:+.2f}) yaw {rec['yaw']:4d} "
                  f"ground {rec['ground']:+.3f} base {rec['base_above']:.3f} "
                  f"wall {rec['wall_ahead']} side {rec['side_gap']} "
                  + ' | '.join(rec['events']))
    return out


if __name__ == '__main__':
    sys.exit(0 if main() is not None else 1)
