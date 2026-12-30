#!/usr/bin/env python3
"""
Courses on the low floor in the terrain teammate's simulator.

21 Nov, the TAs: most of the floor today is the lowest floor type, ~13 cm below the start floor
(course 3's (1, 2) in V24 / V31).

  python3 sim_lowcourse.py [--layouts course3 side corridor] [--starts high low] [--seeds 1 2]
                           [--drop 0.13] [--jobs 6]
  python3 sim_lowcourse.py --one course3 high [--seed 1]        # one run, full log

Every flat tile is `drop` below the start floor; modules (ladder, blocks, wedges) and the stairs
stand on their tile's floor (their heights relative to it as usual). --starts: 'high', the start
tile at the old floor level (the rest low: a step down off it); 'low', the start tile low too (all
one level: as before, a reference run); 'flat', no low floor at all (drop 0, the reference).

Layouts (start (0, 0) facing +x; +i ahead, +j left):
  course3   course 3 as mapped in V24 / V31: ladder (1, 0) across, blocks (1, 1), low tile
            (1, 2) before the stairs (0, 2) (climbed towards (-1, 2), the landing), a room (0, 1)
            beside the start (its way in from (1, 1)).
  side      start, flat (1, 0), ladder (2, 0) across with the way on to its left (2, 1), flat
            (2, 2), a room (3, 1) off (2, 1): the ladder taken from a low flat tile (the arc /
            SideCross).
  ramps     start, the ramps (1, 0) straight on, flat (2, 0), left over the blocks (2, 1),
            flat (2, 2), a room (1, 2) off it.
  corridor  start, five flat tiles in an L ((1, 0) (2, 0) (2, 1) (2, 2) (1, 2)), blocks (0, 2) at
            its end, then a flat dead end (0, 3) with a room (-1, 3): explore through many low
            tiles (WALK in the flat gait or rugged CROSS?).

Per run: status, time, wall contact, the CROSS / WALK steps on flat tiles, the terrain node's
'new level' and 'rejected floor estimate' events, rugged zones, stairs climbed, room photos.
LITE3_RELEVEL_SHARE_HINT, LITE3_LEVEL_HINT=0, LITE3_STOP_ON_LOW_GOAL=0: see sim_l_course.py.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
from sim_l_course import add_paths, DEFAULT_PKG, simulate  # noqa: E402

WALL_H = 0.6
NBR = ((1, 0), (-1, 0), (0, 1), (0, -1))

LAYOUTS = {
    'course3': {
        'tiles': {(0, 0): 'flat', (1, 0): 'ladder', (1, 1): 'blocks', (1, 2): 'flat',
                  (0, 2): 'stairs', (-1, 2): 'flat', (0, 1): 'flat'},
        'open': (((0, 0), (1, 0)), ((1, 0), (1, 1)), ((1, 1), (1, 2)), ((1, 2), (0, 2)),
                 ((0, 2), (-1, 2)), ((1, 1), (0, 1))),
        'stairs': (((0, 2), (1, 0)),),       # climbed along -x (from (1, 2) to (-1, 2))
        'rot': {(1, 1): 1},
        'rooms': ((0, 1),),
        'goal': (-1, 2),
    },
    'side': {
        'tiles': {(0, 0): 'flat', (1, 0): 'flat', (2, 0): 'ladder', (2, 1): 'flat',
                  (2, 2): 'flat', (3, 1): 'flat'},
        'open': (((0, 0), (1, 0)), ((1, 0), (2, 0)), ((2, 0), (2, 1)), ((2, 1), (2, 2)),
                 ((2, 1), (3, 1))),
        'stairs': (),
        'rot': {},
        'rooms': ((3, 1),),
        'goal': (2, 2),
    },
    'corridor': {
        'tiles': {(0, 0): 'flat', (1, 0): 'flat', (2, 0): 'flat', (2, 1): 'flat',
                  (2, 2): 'flat', (1, 2): 'flat', (0, 2): 'blocks', (0, 3): 'flat',
                  (-1, 3): 'flat'},
        'open': (((0, 0), (1, 0)), ((1, 0), (2, 0)), ((2, 0), (2, 1)), ((2, 1), (2, 2)),
                 ((2, 2), (1, 2)), ((1, 2), (0, 2)), ((0, 2), (0, 3)), ((0, 3), (-1, 3))),
        'stairs': (),
        'rot': {(0, 2): 1},
        'rooms': ((-1, 3),),
        'goal': (0, 3),
    },
    'ramps': {
        'tiles': {(0, 0): 'flat', (1, 0): 'wedges', (2, 0): 'flat', (2, 1): 'blocks',
                  (2, 2): 'flat', (1, 2): 'flat'},
        'open': (((0, 0), (1, 0)), ((1, 0), (2, 0)), ((2, 0), (2, 1)), ((2, 1), (2, 2)),
                 ((2, 2), (1, 2))),
        'stairs': (),
        'rot': {(2, 1): 1},
        'rooms': ((1, 2),),
        'goal': (1, 2),
    },
}


def ekey(a, b):
    return (a, b) if a <= b else (b, a)


def make_world(layout, start='high', drop=0.13, pkg=DEFAULT_PKG, seed=0, occlusion=True):
    """Return the simulator world: every tile `drop` low except the start tile when 'high'."""
    add_paths(pkg)
    import numpy as np
    from sim_helpers import cube_field, FnWorld, slot_ladder, wedge_field
    from sim_random import add_near_zone, add_occlusion
    L = LAYOUTS[layout]
    tiles = L['tiles']
    if start == 'flat':
        drop = 0.0
    base = {t: (0.0 if (t == (0, 0) and start == 'high') else -drop) for t in tiles}
    opened = {ekey(a, b) for a, b in L['open']}
    edges, segs = {}, []
    for t in tiles:
        for di, dj in NBR:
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
            else:
                edges[k] = 'wall'
                segs.append((a[0], a[1], b[0], b[1], WALL_H))
    mods = []
    for t, kind in tiles.items():
        if kind == 'ladder':
            w, x0, x1 = slot_ladder(0.0, walls=False)
        elif kind == 'blocks':
            w, x0, x1 = cube_field(0.0, seed=seed, walls=False)
        elif kind == 'wedges':
            w, x0, x1 = wedge_field(0.0, walls=False)
        else:
            continue
        mods.append((t, L['rot'].get(t, 0), w, (x0 + x1) / 2.0))
    stairs = list(L['stairs'])

    def local(x, y, t, rot, xc):
        u, v = x - t[0], y - t[1]
        for _ in range(rot):
            u, v = v, -u
        return u + xc, v

    def fn(x, y):
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        h = np.zeros(x.shape)
        for t, b in base.items():
            on = (np.abs(x - t[0]) < 0.5) & (np.abs(y - t[1]) < 0.5)
            h = np.where(on, b, h)
        for t, rot, w, xc in mods:
            near = (np.abs(x - t[0]) < 0.5) & (np.abs(y - t[1]) < 0.5)
            if near.any():
                u, v = local(x, y, t, rot, xc)
                h = np.where(near, base[t] + w.fn(u, v), h)
        for t, _ in stairs:
            h = np.where((np.abs(x - t[0]) < 0.45) & (np.abs(y - t[1]) < 0.45),
                         base[t] + 0.30, h)
        return h

    def footprint(x, y):
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        on = np.zeros(x.shape, dtype=bool)
        for t, rot, w, xc in mods:
            near = (np.abs(x - t[0]) < 0.5) & (np.abs(y - t[1]) < 0.5)
            if near.any():
                u, v = local(x, y, t, rot, xc)
                on |= near & w.footprint(u, v)
        return on
    ii = [t[0] for t in tiles]
    jj = [t[1] for t in tiles]
    world = FnWorld(fn, footprint, segs, seed=seed,
                    extent=((min(ii) - 1.6, max(ii) + 1.6), (min(jj) - 1.6, max(jj) + 1.6)))
    world.curtains, world.stairs, world.edges = [], stairs, edges
    add_near_zone(world)
    if occlusion:
        add_occlusion(world)
    return world


def run_one(layout, start, seed=1, mode='explore', drop=0.13, pkg=DEFAULT_PKG,
            duration=500.0, keep_log=False):
    for k, v in (('LITE3_LADDER_DETECT', '1'), ('LITE3_LADDER_ARC', '1'),
                 ('LITE3_STAIRS_AI', '1'), ('LITE3_SIM_ZCHECK', '1')):
        os.environ.setdefault(k, v)
    from lite3_tiles.executor import ExecParams
    world = make_world(layout, start, drop, pkg, seed=seed)
    params = ExecParams(curtain_checks=True, stairs_looks=True, side_cross=True)
    params.side.cases = 'CD'
    goal = None if mode == 'explore' else LAYOUTS[layout]['goal']
    out = simulate(world, (0.0, 0.0, 0.0), goal, seed=seed, pkg=pkg, params=params,
                   duration=duration)
    log = out['ex'].log
    tiles = LAYOUTS[layout]['tiles']
    steps = list(out['ex'].done_steps)
    flat = {t for t, k in tiles.items() if k == 'flat'}
    cross_flat = sum(1 for s in steps if s.startswith('CROSS->')
                     and eval(s.split('->')[1]) in flat)
    walk_flat = sum(1 for s in steps if s.startswith('WALK->'))
    rooms = LAYOUTS[layout]['rooms']
    r = {'layout': layout, 'start': start, 'seed': seed, 'mode': mode,
         'status': out['status'], 't': round(out['t'], 1), 'contact': out['contact'],
         'cross_flat': cross_flat, 'walk': walk_flat,
         'new_level': sum('new level' in ln for ln in log),
         'rejected': sum('rejected floor estimate' in ln for ln in log),
         'rugged_30s': sum('still on uneven terrain after 30 s' in ln for ln in log),
         'climbed': sum('stairs crossed' in ln for ln in log),
         'rooms_photographed': sum(any(f'room {rm}: photos done' in ln for ln in log)
                                   for rm in rooms),
         'side': sum('SIDE over' in ln for ln in log), 'arc': sum('ARC over' in ln for ln in log),
         'sideoff': sum('SIDEOFF sideways' in ln for ln in log),
         'aborted': sum('ABORTED' in ln for ln in log),
         'steps': steps}
    if keep_log:
        r['log'] = log
    return r


def _job(a):
    try:
        return run_one(*a)
    except Exception as e:  # noqa: BLE001
        return {'layout': a[0], 'start': a[1], 'seed': a[2], 'mode': a[3],
                'status': f'{type(e).__name__}: {e}'}


KEYS = ('layout', 'start', 'seed', 'mode', 'status', 't', 'contact', 'cross_flat', 'walk',
        'new_level', 'rejected', 'rugged_30s', 'climbed', 'rooms_photographed', 'arc', 'side',
        'sideoff', 'aborted')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--one', nargs=2, metavar=('LAYOUT', 'START'))
    ap.add_argument('--mode', default='explore', choices=('explore', 'goal'))
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seeds', type=int, nargs='+', default=[1, 2])
    ap.add_argument('--layouts', nargs='+', default=list(LAYOUTS))
    ap.add_argument('--starts', nargs='+', default=['high', 'low', 'flat'])
    ap.add_argument('--modes', nargs='+', default=['explore'])
    ap.add_argument('--drop', type=float, default=0.13)
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    if a.one:
        r = run_one(a.one[0], a.one[1], a.seed, a.mode, a.drop, keep_log=True)
        for ln in r.pop('log'):
            if '[MAP]' not in ln:
                print(ln)
        print(json.dumps({k: r.get(k) for k in KEYS}))
        print('steps:', ', '.join(r['steps']))
        return
    jobs = [(lay, st, s, m, a.drop) for lay in a.layouts for st in a.starts for m in a.modes
            for s in a.seeds]
    rows = []
    with ProcessPoolExecutor(a.jobs) as pool:
        for r in pool.map(_job, jobs):
            rows.append(r)
            print(json.dumps({k: r.get(k) for k in KEYS}), flush=True)
    if a.out:
        with open(a.out, 'w') as f:
            for r in rows:
                f.write(json.dumps(r) + '\n')


if __name__ == '__main__':
    main()
