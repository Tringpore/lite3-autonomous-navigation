#!/usr/bin/env python3
"""
The D1 lab course (18 Nov) in the simulator: a low ladder bed and a low floor before the curtain.

  python3 sim_lowfloor.py [--seed 1] [--drop 0.075] [--rim 0.075] [--quiet]

     (-1, 1) beyond <-curtain- (0, 1) low floor <- (1, 1) ladder, bed `drop` low, rim
                                                      ^
     (0, 0) start, facing +x  ->                    (1, 0) slope (wedges)

The start tile is a 3-walled room (start_room), the way out ahead onto the slope. The course
turns left on the slope onto the ladder, left again on the ladder and off it onto the floor
tile, which is `drop` below the start tile, as the ladder's bed; the ladder box's rim stands
`rim` above the bed. D1's bag: the floor tile 7.5 cm low (the robot's base 0.274 m above it in
the rugged gait), the ladder's bed about as low, the rim about flush with the start tile.
Here the bed stays at the start tile's level by default (--bed-drop): from the slope into a low
slotted bed the simulated body pitches over 35 deg and the node aborts; the robot did not.
The curtain is named by hand (curtain_last '0,1:-1,1'): the mission explores, then walks
through it; done once on (-1, 1) (EXITED).

LITE3_SIM_ZCHECK=1 is set: odometry z and the steps ahead go to MapFreeze's height-jump check,
as on the robot (the step downs must not clear the height map).
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
from sim_l_course import add_paths, DEFAULT_PKG, simulate  # noqa: E402

WALL_H = 0.6
OPEN = (((0, 0), (1, 0)), ((1, 0), (1, 1)), ((1, 1), (0, 1)), ((0, 1), (-1, 1)))
CURTAIN = ((-1, 1), (0, 1))
TILES = ((0, 0), (1, 0), (1, 1), (0, 1), (-1, 1))


def ekey(a, b):
    return (a, b) if a <= b else (b, a)


def make_lowfloor(pkg=DEFAULT_PKG, drop=0.075, rim=0.075, seed=0, occlusion=True,
                  bed_drop=0.0):
    """Return (world, truth) as sim_course2.make_course2 does."""
    add_paths(pkg)
    import numpy as np
    from sim_helpers import FnWorld, slot_ladder, wedge_field
    from sim_random import add_near_zone, add_occlusion
    opened = {ekey(a, b) for a, b in OPEN}
    edges, segs, curtains = {}, [], []
    for t in TILES:
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (t[0] + di, t[1] + dj)
            k = ekey(t, n)
            if k in edges:
                continue
            if di:
                x = t[0] + di * 0.5
                a, b = (x, t[1] - 0.5), (x, t[1] + 0.5)
            else:
                y = t[1] + dj * 0.5
                a, b = (t[0] - 0.5, y), (t[0] + 0.5, y)
            if k in opened:
                edges[k] = 'curtain' if k == ekey(*CURTAIN) else 'open'
                if k == ekey(*CURTAIN):
                    curtains.append((k, (a[0], a[1], b[0], b[1])))
            else:
                edges[k] = 'wall'
                segs.append((a[0], a[1], b[0], b[1], WALL_H))
    sw, sx0, sx1 = wedge_field(0.0, walls=False)
    lw, lx0, lx1 = slot_ladder(0.0, walls=False)
    mods = [((1, 0), 0, sw, (sx0 + sx1) / 2.0), ((1, 1), 1, lw, (lx0 + lx1) / 2.0)]

    def local(x, y, t, rot, xc):
        u, v = x - t[0], y - t[1]
        for _ in range(rot):
            u, v = v, -u
        return u + xc, v

    def fn(x, y):
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        h = np.zeros(x.shape)
        for t, rot, w, xc in mods:
            near = (np.abs(x - t[0]) < 0.5) & (np.abs(y - t[1]) < 0.5)
            if near.any():
                u, v = local(x, y, t, rot, xc)
                h = np.where(near, w.fn(u, v), h)
        lad = (np.abs(x - 1) < 0.5) & (np.abs(y - 1) < 0.5)
        h = np.where(lad, h - bed_drop, h)                   # the ladder's bed, low
        edge = lad & ((np.abs(x - 1) > 0.46) | (np.abs(y - 1) > 0.46))
        h = np.where(edge, rim - bed_drop, h) if bed_drop > 0 else h   # the box's rim
        low = ((np.abs(x - 0) < 0.5) | (np.abs(x + 1) < 0.5)) & (np.abs(y - 1) < 0.5)
        return np.where(low, -drop, h)                       # the floor before / after

    def footprint(x, y):
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        on = np.zeros(x.shape, dtype=bool)
        for t, rot, w, xc in mods:
            near = (np.abs(x - t[0]) < 0.5) & (np.abs(y - t[1]) < 0.5)
            if near.any():
                u, v = local(x, y, t, rot, xc)
                on |= near & w.footprint(u, v)
        return on | ((np.abs(x - 1) < 0.5) & (np.abs(y - 1) < 0.5))
    world = FnWorld(fn, footprint, segs, seed=seed, extent=((-2.6, 2.6), (-1.6, 2.6)))
    world.curtains = curtains
    world.stairs = []
    world.edges = edges
    add_near_zone(world)
    if occlusion:
        add_occlusion(world)
    kinds = {t: 'flat' for t in TILES}
    kinds[(1, 0)] = kinds[(1, 1)] = 'uneven'
    truth = {'tiles': kinds, 'edges': edges,
             'dist': {(0, 0): 0, (1, 0): 1, (1, 1): 2, (0, 1): 3, (-1, 1): 4},
             'modules': {'(1, 0)': ('ramps', 0), '(1, 1)': ('ladder', 1)},
             'curtains': [ekey(*CURTAIN)], 'stairs': []}
    return world, truth


def run(seed=1, drop=0.075, rim=0.075, pkg=DEFAULT_PKG, duration=600.0, bed_drop=0.0):
    """Explore, then through the curtain (curtain_last), as D1 ran."""
    from lite3_tiles.executor import ExecParams
    os.environ['LITE3_SIM_ZCHECK'] = '1'
    world, truth = make_lowfloor(pkg, drop=drop, rim=rim, seed=seed, bed_drop=bed_drop)
    params = ExecParams(curtain_checks=True, stairs_looks=True, curtain_last=(CURTAIN,))
    if os.environ.get('LITE3_SIDE_CROSS', '0') == '1':
        params.side_cross = True
        if os.environ.get('LITE3_LADDER_DETECT', '0') == '1':
            params.side.cases = os.environ.get('LITE3_SIDE_CASES', 'C').upper()
    out = simulate(world, (0.0, 0.0, 0.0), None, seed=seed, pkg=pkg, params=params,
                   duration=duration)
    out['truth'] = truth
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--drop', type=float, default=0.075)
    ap.add_argument('--rim', type=float, default=0.075)
    ap.add_argument('--bed-drop', type=float, default=0.0,
                    help='the ladder bed this low, with the rim (the simulated body '
                         'pitches over 35 deg into a low slotted bed; the robot did not)')
    ap.add_argument('--terrain-pkg', default=DEFAULT_PKG)
    ap.add_argument('--quiet', action='store_true', help='leave out the node and map lines')
    a = ap.parse_args()
    out = run(a.seed, a.drop, a.rim, a.terrain_pkg, bed_drop=a.bed_drop)
    for line in out['ex'].log:
        if a.quiet and ('[NODE]' in line or '[MAP]' in line) and 'height' not in line \
                and 'step' not in line and 'cleared' not in line:
            continue
        print(line)
    x, y, yaw = out['robot']
    print(f"\n{out['status']} after {out['t']:.0f} s at ({x:.2f}, {y:.2f}), {yaw:.0f} deg; "
          f"wall contact ticks {out['contact']}; node states {' > '.join(out['states'])}")
    print('steps:', ', '.join(out['ex'].done_steps))
    print('height-map clears:', sum(1 for x in out['ex'].log if 'cleared' in x))


if __name__ == '__main__':
    main()
