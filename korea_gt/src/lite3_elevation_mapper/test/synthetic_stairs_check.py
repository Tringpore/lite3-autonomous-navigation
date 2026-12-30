"""Synthetic staircase test of grid.py (NumPy only, no ROS).

Usage: python3 synthetic_stairs_check.py <path to src/lite3_elevation_mapper>

3 steps of 15 cm, 30 cm deep, first riser at x = 1.0 m. Points fall on the treads, and (like a
camera looking at the stairs from the front) also on the vertical risers, plus 2% wild outliers.
Compares ways of turning one scan's points in a cell into one height.
"""
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
from lite3_elevation_mapper.grid import ElevationGrid

EDGES = np.array([1.0, 1.3, 1.6])
STEP = 0.15


def stairs(x):
    return np.clip(np.floor((x - 1.0) / 0.3) + 1, 0, 3) * STEP


def scan(rng, robot_x, n_tread=20000, riser_share=0.25):
    xy = rng.uniform([-1, -1], [3, 1], size=(n_tread, 2)) + [robot_x, 0]
    z = stairs(xy[:, 0])
    # Riser points: on the vertical face at each edge, anywhere between the two tread heights.
    n_riser = int(n_tread * riser_share)
    k = rng.integers(0, len(EDGES), n_riser)
    riser = np.c_[EDGES[k], rng.uniform(-1, 1, n_riser), (k + rng.random(n_riser)) * STEP]
    pts = np.r_[np.c_[xy, z], riser]
    pts[:, :2] += rng.normal(0, 0.005, (len(pts), 2))   # 5 mm horizontal noise
    pts[:, 2] += rng.normal(0, 0.01, len(pts))           # 1 cm height noise
    bad = rng.random(len(pts)) < 0.02                    # 2% wild outliers (reflections)
    pts[bad, 2] += rng.uniform(-0.5, 0.5, bad.sum())
    return pts


def run(quantile, max_eff):
    rng = np.random.default_rng(0)
    g = ElevationGrid(size_m=6.0, resolution=0.04, height_quantile=quantile,
                      max_effective_points=max_eff)
    for robot_x in np.linspace(0, 1.0, 20):
        g.recenter(robot_x, 0.0)
        pts = scan(rng, robot_x)
        g.integrate(pts, np.full(len(pts), 0.02 ** 2))
        g.add_process_noise()
    return g


def evaluate(g):
    L = g.layers()
    xc = (np.arange(g.n) + g.origin[0] + 0.5) * g.res   # cell centre x
    yc = (np.arange(g.n) + g.origin[1] + 0.5) * g.res
    band = np.abs(yc) < 0.8                               # rows away from the y edges of the data
    stair_zone = (xc > 0.6) & (xc < 2.4)
    err = np.abs(L['elevation'] - stairs(xc)[:, None])[stair_zone][:, band]
    d_edge = np.min(np.abs(xc[:, None] - EDGES[None, :]), axis=1)[stair_zone]
    near = d_edge < 0.06                                  # cells touching a riser
    step = L['step'][stair_zone][:, band]
    tread_step = step[~near]
    return {
        'tread_err_cm': 100 * np.nanmean(err[~near]),
        'edge_err_cm': 100 * np.nanmean(err[near]),
        'false_edges_pct': 100 * np.nanmean(tread_step > 0.03),
        'step_levels': [round(float(np.nanmedian(L['elevation'][(xc > a + 0.08) & (xc < a + 0.22)][:, band])), 3)
                        for a in [0.7, 1.0, 1.3, 1.6]],
    }


if __name__ == '__main__':
    print('true levels [0.0, 0.15, 0.3, 0.45] m; riser points = 25% of tread points')
    print(f"{'setting':28s} {'tread err':>10s} {'edge err':>9s} {'false edges':>12s}  levels (m)")
    for name, q, eff in [('mean, ignore count (old)', -1, 1), ('mean, count-aware', -1, 10),
                         ('quantile 0.5', 0.5, 10), ('quantile 0.75', 0.75, 10),
                         ('quantile 0.9', 0.9, 10), ('quantile 1.0 (max)', 1.0, 10)]:
        r = evaluate(run(q, eff))
        print(f"{name:28s} {r['tread_err_cm']:8.2f}cm {r['edge_err_cm']:7.2f}cm {r['false_edges_pct']:10.1f}%  {r['step_levels']}")
