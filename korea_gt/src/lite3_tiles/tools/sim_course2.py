#!/usr/bin/env python3
"""
Course 2 replica in the terrain teammate's simulator: the ladder corner, then stairs.

  python3 sim_course2.py [--mode goal|explore] [--seed 1] [--module blocks|wedges|roller]

--module roller: the roller (22 Nov, docs/PLAN_roller.md; sim_helpers.roller_field) on (1, 1),
the pipe across the way over it (+y); --roller-top / --roller-pos its top (m) and place (0-1
of the way in). With LITE3_ROLLER_DETECT=1 (LITE3_ROLLER_STRATEGY=...) the identifier's roller.

As set up in the lab (LAB_tiles.md L1-L4i, 12-13 Nov), 1 x 1 m tiles, 0.6 m walls:

     (-1, 2) landing <- (0, 2) stairs <- (1, 2) dead end
                                           ^
                                         (1, 1) module (block field)
                                           ^
     (0, 0) start, facing +x  ->         (1, 0) slotted ladder, slots across +x

The robot starts on (0, 0) facing the ladder (sim_helpers.slot_ladder, the slots across the
way in); the course turns left on the ladder (the end wall ahead), over module (1, 1) onto the
dead-end tile (1, 2), and the stairs go off it to the left, onto (-1, 2). The stairs are
played as in sim_random (a 0.30 m block; /climb_stairs carries the robot over).
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
from sim_l_course import add_paths, DEFAULT_PKG, simulate  # noqa: E402

WALL_H = 0.6
OPEN = (((0, 0), (1, 0)), ((1, 0), (1, 1)), ((1, 1), (1, 2)), ((1, 2), (0, 2)),
        ((0, 2), (-1, 2)))
TILES = ((0, 0), (1, 0), (1, 1), (1, 2), (0, 2), (-1, 2))


def ekey(a, b):
    return (a, b) if a <= b else (b, a)


DOOR = 0.56          # sim_random's doorways (the robot is 0.61 m long)


def make_course2(pkg=DEFAULT_PKG, module='blocks', occlusion=True, seed=0, door_in=False,
                 room01=False, roller=None):
    """
    Return (world, truth) as sim_random.make_course does (door_in: doorway onto the ladder).

    room01 (course 3, 20 Nov V31): (0, 1) a flat room beside the start, behind the start room's
    left wall, its only opening onto (1, 1), the tile the arc over the ladder ends on.
    module 'roller': sim_helpers.roller_field on (1, 1), `roller` its keywords (top, pos, ...).
    """
    add_paths(pkg)
    import numpy as np
    import sim_helpers
    from sim_helpers import cube_field, FnWorld, slot_ladder, wedge_field
    from sim_random import add_near_zone, add_occlusion
    tiles = TILES + (((0, 1),) if room01 else ())
    opens = OPEN + ((((0, 1), (1, 1)),) if room01 else ())
    opened = {ekey(a, b) for a, b in opens}
    edges, segs = {}, []
    for t in tiles:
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
                edges[k] = 'open'
                if door_in and k == ekey((0, 0), (1, 0)):     # x = 0.5, the gap round y = 0
                    segs += [(0.5, -0.5, 0.5, -DOOR / 2, WALL_H),
                             (0.5, DOOR / 2, 0.5, 0.5, WALL_H)]
            else:
                edges[k] = 'wall'
                segs.append((a[0], a[1], b[0], b[1], WALL_H))
    lw, lx0, lx1 = slot_ladder(0.0, walls=False)                 # slots across +x
    if module == 'wedges':
        mw, mx0, mx1 = wedge_field(0.0, walls=False)
    elif module == 'roller':
        mw, mx0, mx1 = sim_helpers.roller_field(0.0, walls=False, **(roller or {}))
    else:
        mw, mx0, mx1 = cube_field(0.0, seed=seed, walls=False)
    mods = [((1, 0), 0, lw, (lx0 + lx1) / 2.0, 'ladder'),
            ((1, 1), 1, mw, (mx0 + mx1) / 2.0, module)]          # crossed along +y
    stairs = [((0, 2), (1, 0))]

    def local(x, y, t, rot, xc):
        u, v = x - t[0], y - t[1]
        for _ in range(rot):
            u, v = v, -u
        return u + xc, v

    def fn(x, y):
        h = np.zeros(np.broadcast(x, y).shape)
        for t, rot, w, xc, _ in mods:
            near = (np.abs(x - t[0]) < 0.5) & (np.abs(y - t[1]) < 0.5)
            if near.any():
                u, v = local(x, y, t, rot, xc)
                h = np.where(near, w.fn(u, v), h)
        for t, _ in stairs:
            h = np.where((np.abs(x - t[0]) < 0.45) & (np.abs(y - t[1]) < 0.45), 0.30, h)
        return h

    def footprint(x, y):
        on = np.zeros(np.broadcast(x, y).shape, dtype=bool)
        for t, rot, w, xc, _ in mods:
            near = (np.abs(x - t[0]) < 0.5) & (np.abs(y - t[1]) < 0.5)
            if near.any():
                u, v = local(x, y, t, rot, xc)
                on |= near & w.footprint(u, v)
        return on
    world = FnWorld(fn, footprint, segs, seed=seed, extent=((-2.6, 2.6), (-1.6, 3.6)))
    world.curtains = []
    world.stairs = stairs
    world.edges = edges
    add_near_zone(world)
    if occlusion:
        add_occlusion(world)
    kinds = {t: 'flat' for t in tiles}
    kinds[(1, 0)] = kinds[(1, 1)] = 'uneven'
    kinds[(0, 2)] = 'stairs'
    truth = {'tiles': kinds, 'edges': edges,
             'dist': {(0, 0): 0, (1, 0): 1, (1, 1): 2, (1, 2): 3, (0, 2): 4, (-1, 2): 5},
             'modules': {'(1, 0)': ('ladder', 0), '(1, 1)': (module, 1)},
             'curtains': [], 'stairs': [[0, 2]]}
    if room01:
        truth['dist'][(0, 1)] = 3
        truth['rooms'] = [[0, 1]]
    return world, truth


def run(mode='goal', seed=1, pkg=DEFAULT_PKG, module='blocks', duration=None, door_in=False,
        room01=False, roller=None):
    """Run course 2 (goal: the landing (-1, 2); explore: the whole course)."""
    from lite3_tiles.executor import ExecParams
    world, truth = make_course2(pkg, module=module, seed=seed, door_in=door_in, room01=room01,
                                roller=roller)
    params = ExecParams(curtain_checks=True, stairs_looks=True)
    if os.environ.get('LITE3_SIDE_CROSS', '0') == '1':      # SideCross, as side_cross:=true
        params.side_cross = True
        params.side.min_gap = float(os.environ.get('LITE3_SIDE_MIN_GAP', '0') or 0)
        if os.environ.get('LITE3_LADDER_DETECT', '0') == '1':     # as ladder_detect:=true
            params.side.cases = os.environ.get('LITE3_SIDE_CASES', 'C').upper()
    goal = (-1, 2) if mode == 'goal' else None
    out = simulate(world, (0.0, 0.0, 0.0), goal, seed=seed, pkg=pkg, params=params,
                   duration=duration or (400.0 if mode == 'goal' else 900.0))
    out['truth'] = truth
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='goal', choices=('goal', 'explore'))
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--module', default='blocks', choices=('blocks', 'wedges', 'roller'))
    ap.add_argument('--roller-top', type=float, default=0.20, help='--module roller: top (m)')
    ap.add_argument('--roller-pos', type=float, default=0.33,
                    help='--module roller: the pipe this far (0-1) into (1, 1)')
    ap.add_argument('--door-in', action='store_true', help='a 0.56 m doorway onto the ladder')
    ap.add_argument('--room01', action='store_true',
                    help='course 3 (V31): a room (0, 1) opening onto (1, 1)')
    ap.add_argument('--terrain-pkg', default=DEFAULT_PKG)
    ap.add_argument('--quiet', action='store_true', help='leave out the node and map lines')
    a = ap.parse_args()
    out = run(a.mode, a.seed, a.terrain_pkg, a.module, door_in=a.door_in, room01=a.room01,
              roller={'top': a.roller_top, 'pos': a.roller_pos})
    for line in out['ex'].log:
        if a.quiet and ('[NODE]' in line or '[MAP]' in line):
            continue
        print(line)
    x, y, yaw = out['robot']
    print(f"\n{out['status']} after {out['t']:.0f} s at ({x:.2f}, {y:.2f}), {yaw:.0f} deg; "
          f"wall contact ticks {out['contact']}; node states {' > '.join(out['states'])}")
    print('steps:', ', '.join(out['ex'].done_steps))
    print('turns on the ladder:', sum(1 for s in out['ex'].done_steps if s == 'TURN->(1, 0)'))
    if a.module == 'roller':
        print('turns on the roller:',
              sum(1 for s in out['ex'].done_steps if s == 'TURN->(1, 1)'))
    if 'max_tilt' in out:
        print('max |roll| / |pitch| (deg): %.1f / %.1f' % out['max_tilt'])


if __name__ == '__main__':
    main()
