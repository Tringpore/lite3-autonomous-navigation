"""Run the elevation mapper and the step detector on a recorded bag, offline, and show what the
detector would have said along the way.

Usage (after `source ~/korea_gt/install/setup.bash`):
  python3 step_eval.py <bag folder> [--every 0.5] [--png out.png]

Builds the map exactly like the robot would (lite3_elevation_mapper's real code, settings from its
params.yaml, TF from the bag) and every `--every` seconds of bag time runs the detector at the
robot's pose then. Prints one line per check:
  t (s), robot x/y/yaw in odom, then the detection ("up +12.3 cm at 0.63 m; ...").
Edge positions are also given in odom ("@ odom x,y"): on a staircase they should stay put while
the robot walks, even though the distance shrinks.
"""
import argparse
import math
import os
import sys

os.environ.setdefault('ROS_DOMAIN_ID', '99')  # the throwaway node must not talk to anything

import numpy as np
import rclpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'lite3_elevation_mapper', 'test'))
from bag_eval import load, transforms  # noqa: E402
from lite3_elevation_mapper.node import ElevationMapper  # noqa: E402
from lite3_step_detector.detector import UNKNOWN, Config, describe, detect  # noqa: E402


def pose_of(T):
    return (T[0, 3], T[1, 3], math.atan2(T[1, 0], T[0, 0]), T[2, 3],
            math.degrees(math.asin(max(-1.0, min(1.0, -T[2, 0])))))


def run(bag, every, cfg):
    tf, clouds = load(bag)
    params = os.path.join(HERE, '..', '..', 'lite3_elevation_mapper', 'config', 'params.yaml')
    rclpy.init(args=['--ros-args', '--params-file', params])
    node = ElevationMapper()
    np.random.seed(0)
    if load.K is not None:      # depth camera recorded as an image
        node.depth_K = load.K
    rows, next_noise, next_check, t0 = [], None, None, None
    for sensor, msg in clouds:
        try:
            T_bs, T_mb = transforms(tf, msg, node.map_frame, node.base_frame)
        except Exception:
            continue
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if t0 is None:
            t0, next_noise, next_check = t, t + 0.1, t + every
        while t >= next_noise:
            node.grid.add_process_noise()
            next_noise += 0.1
        prepared = node.prepare(msg)
        if prepared is not None:
            node.fuse(msg.header, *prepared, sensor, T_bs, T_mb)
        if t >= next_check:
            next_check += every
            pose = pose_of(T_mb)
            std = np.sqrt(node.grid.var) if cfg.max_std > 0 else None
            det = detect(node.grid.height, node.grid.origin, node.grid.res, pose, cfg, std)
            rows.append((t - t0, pose, det))
    node.destroy_node()
    rclpy.shutdown()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bag')
    ap.add_argument('--every', type=float, default=0.5, help='seconds of bag time between checks')
    ap.add_argument('--png', help='save a plot of the first edges over time here')
    ap.add_argument('--max-std', type=float, default=Config.max_std,
                    help='ignore cells less sure than this (m); 0 = use every known cell')
    a = ap.parse_args()
    rows = run(a.bag, a.every, Config(max_std=a.max_std))
    print(f'{a.bag}: detector every {a.every} s of bag time')
    for t, (x, y, yaw, _, _), det in rows:
        yaw_robot, yaw = yaw, yaw + math.radians(det.corridor_turn_deg)
        where = []
        for e in det.edges:
            if e.kind != UNKNOWN:
                where.append(f'{x + math.cos(yaw) * e.distance:+.2f},{y + math.sin(yaw) * e.distance:+.2f}')
        print(f'{t:5.1f}s  robot {x:+.2f},{y:+.2f} {math.degrees(yaw_robot):+6.1f} deg | {describe(det)}'
              + (f'  @ odom {" / ".join(where)}' if where else ''))

    if a.png:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
        for k in range(3):
            ts = [t for t, _, d in rows if len(d.edges) > k and d.edges[k].kind != UNKNOWN]
            ds = [d.edges[k].distance for _, _, d in rows if len(d.edges) > k and d.edges[k].kind != UNKNOWN]
            hs = [100 * d.edges[k].height for _, _, d in rows if len(d.edges) > k and d.edges[k].kind != UNKNOWN]
            ax1.plot(ts, ds, 'o-', ms=3, label=f'edge {k + 1}')
            ax2.plot(ts, hs, 'o-', ms=3, label=f'edge {k + 1}')
        ax1.set_ylabel('distance ahead (m)')
        ax2.set_ylabel('step height (cm)')
        ax2.set_xlabel('bag time (s)')
        for ax in (ax1, ax2):
            ax.grid(True)
            ax.legend(fontsize=8)
        ax1.set_title(os.path.basename(os.path.normpath(a.bag)))
        fig.savefig(a.png, dpi=100, bbox_inches='tight')
        print('saved', a.png)


if __name__ == '__main__':
    main()
