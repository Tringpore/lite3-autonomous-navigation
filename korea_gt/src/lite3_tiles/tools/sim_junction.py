#!/usr/bin/env python3
"""
Junction courses in the terrain teammate's simulator, junction_look / finish_inside on and off.

'explore exit' (20 Nov, the user: the courses so far were one way only).

  python3 sim_junction.py [--layouts all] [--seeds 1 2 3 4] [--jobs 8] [--out FILE.md]
  python3 sim_junction.py --one T_straight on [--seed 1]          # one run, full log

Every course fills its box (the arena, as the competition's 3 x 5): tiles off the way are a
walled-off block. Start (0, 0) facing +i (ahead), a start room (walls left, right, behind);
+j is left. The exit is an opening in the box's wall onto open lab floor.

  T_straight   junction (2, 0): the exit straight on, a room three tiles to the left (2, 3)
  T_left       junction (2, 0): the exit to the left, a room to the right (2, -2)
  T_right      junction (2, 0): the exit to the right, a room to the left (2, 2)
  cross_<m>    + junction (1, 0): a room ahead (2, 0), the exit to the right, to the left
               module m on (1, 1) then a turn onto (2, 1) and a room (2, 2) beyond
               (m: blocks, ramps, ladderC = slots across the way in, ladderD = along them)
  stairs       junction (1, 0): stairs (1, 1) to the left, the landing (1, 2) and the exit
               beyond; a room to the right (1, -2); a room of props ahead (2, 0)
  after_ladder the ladder (1, 0), then left onto the junction (1, 1) (the arc's end): a room
               behind it (0, 1), a dead end ahead (2, 1), the exit on to the left (1, 3)
  corridor     a 5-tile corridor, a side room halfway (2, 1), the exit at its end
  loop         two ways round from (1, 0) to (2, 0), the exit beyond (2, 0); a room (0, -1)

Per run: EXITED / EXPLORED / ..., time, wall contact, rooms photographed / present, tiles of the
course explored (seen) / reachable, stairs crossed, turns on a ladder (must be 0), wasted turn
pairs (a turn on a tile undone by the next turn there within 10 s), revisits (tiles stood on
again), junction looks per tile (more than one: repeated), the most repeated explore goal.
"""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
from sim_l_course import add_paths, DEFAULT_PKG, simulate  # noqa: E402

WALL_H = 0.6
NBR = ((1, 0), (-1, 0), (0, 1), (0, -1))


def ekey(a, b):
    return (a, b) if a <= b else (b, a)


def _spec(**kw):
    return kw


def _path(*tiles):
    return [(tiles[k], tiles[k + 1]) for k in range(len(tiles) - 1)]


def layouts():
    """Name -> spec: box (i0, i1, j0, j1), open edges, exit edge, modules, stairs, rooms."""
    L = {}
    L['T_straight'] = _spec(
        box=(0, 2, 0, 3), open=_path((0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (2, 3)),
        exit=((2, 0), (3, 0)), rooms=[(2, 3)])
    L['T_left'] = _spec(
        box=(0, 2, -2, 2),
        open=_path((0, 0), (1, 0), (2, 0), (2, 1), (2, 2)) + _path((2, 0), (2, -1), (2, -2)),
        exit=((2, 2), (2, 3)), rooms=[(2, -2)])
    L['T_right'] = _spec(
        box=(0, 2, -2, 2),
        open=_path((0, 0), (1, 0), (2, 0), (2, -1), (2, -2)) + _path((2, 0), (2, 1), (2, 2)),
        exit=((2, -2), (2, -3)), rooms=[(2, 2)])
    for m in ('blocks', 'ramps', 'ladderC', 'ladderD'):
        L[f'cross_{m}'] = _spec(
            box=(0, 2, -2, 2),
            open=(_path((0, 0), (1, 0), (2, 0)) + _path((1, 0), (1, 1), (2, 1), (2, 2))
                  + _path((1, 0), (1, -1), (1, -2))),
            exit=((1, -2), (1, -3)), rooms=[(2, 0), (2, 2)],
            modules={(1, 1): {'blocks': 'blocks', 'ramps': 'wedges', 'ladderC': 'ladder_along',
                              'ladderD': 'ladder'}[m]},
            ladders=[(1, 1)] if m.startswith('ladder') else [])
    L['stairs'] = _spec(
        box=(0, 2, -2, 2),
        open=(_path((0, 0), (1, 0), (1, 1), (1, 2)) + _path((1, 0), (1, -1), (1, -2))
              + _path((1, 0), (2, 0))),
        exit=((1, 2), (1, 3)), rooms=[(1, -2), (2, 0)],
        modules={(2, 0): 'props'}, stairs=[((1, 1), (0, 1))])
    L['after_ladder'] = _spec(
        box=(0, 2, 0, 3),
        open=_path((0, 0), (1, 0), (1, 1), (1, 2), (1, 3)) + _path((1, 1), (0, 1))
        + _path((1, 1), (2, 1)),
        exit=((1, 3), (1, 4)), rooms=[(0, 1)], modules={(1, 0): 'ladder'},
        ladders=[(1, 0)])
    L['corridor'] = _spec(
        box=(0, 4, 0, 1), open=_path((0, 0), (1, 0), (2, 0), (3, 0), (4, 0))
        + _path((2, 0), (2, 1)),
        exit=((4, 0), (5, 0)), rooms=[(2, 1)])
    L['loop'] = _spec(
        box=(0, 2, -1, 1),
        open=(_path((0, 0), (1, 0), (1, 1), (2, 1), (2, 0))
              + _path((1, 0), (1, -1), (2, -1), (2, 0)) + _path((1, -1), (0, -1))),
        exit=((2, 0), (3, 0)), rooms=[(0, -1)])
    for s in L.values():
        i0, i1, j0, j1 = s['box']
        s['arena'] = (i1 - i0 + 1, j1 - j0 + 1)
        s.setdefault('modules', {})
        s.setdefault('stairs', [])
        s.setdefault('ladders', [])
    return L


def make_world(spec, pkg=DEFAULT_PKG, seed=0, occlusion=True):
    add_paths(pkg)
    import numpy as np
    from sim_helpers import cube_field, FnWorld, random_module, slot_ladder, wedge_field
    from sim_random import add_near_zone, add_occlusion
    i0, i1, j0, j1 = spec['box']
    tiles = [(i, j) for i in range(i0, i1 + 1) for j in range(j0, j1 + 1)]
    opened = {ekey(a, b) for a, b in spec['open']} | {ekey(*spec['exit'])}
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
    for t, kind in spec['modules'].items():
        if kind == 'blocks':
            w, x0, x1 = cube_field(0.0, seed=seed, walls=False)
        elif kind == 'wedges':
            w, x0, x1 = wedge_field(0.0, walls=False)
        elif kind == 'ladder':
            w, x0, x1 = slot_ladder(0.0, walls=False)                   # slots across +x
        elif kind == 'ladder_along':
            w, x0, x1 = slot_ladder(0.0, along=True, length=0.9, walls=False)
        else:                                                           # props
            w, x0, x1 = random_module(seed + 7, x0=0.0, length=0.9, walls=False)
        mods.append((t, w, (x0 + x1) / 2.0))
    stairs = spec['stairs']

    def fn(x, y):
        h = np.zeros(np.broadcast(x, y).shape)
        for t, w, xc in mods:
            near = (np.abs(x - t[0]) < 0.5) & (np.abs(y - t[1]) < 0.5)
            if near.any():
                h = np.where(near, w.fn(x - t[0] + xc, y - t[1]), h)
        for t, _ in stairs:
            h = np.where((np.abs(x - t[0]) < 0.45) & (np.abs(y - t[1]) < 0.45), 0.30, h)
        return h

    def footprint(x, y):
        on = np.zeros(np.broadcast(x, y).shape, dtype=bool)
        for t, w, xc in mods:
            near = (np.abs(x - t[0]) < 0.5) & (np.abs(y - t[1]) < 0.5)
            if near.any():
                on |= near & w.footprint(x - t[0] + xc, y - t[1])
        return on
    # open floor round the box: room for the 1.5 m 'out of the maze' test past the exit
    world = FnWorld(fn, footprint, segs, seed=seed,
                    extent=((i0 - 1.6, i1 + 4.6), (j0 - 4.6, j1 + 4.6)))
    world.curtains, world.stairs, world.edges = [], stairs, edges
    add_near_zone(world)
    if occlusion:
        add_occlusion(world)
    # the course: tiles reachable from the start through open edges (not the exit's far side)
    inner = {ekey(a, b) for a, b in spec['open']}
    reach, q = {(0, 0)}, deque([(0, 0)])
    while q:
        c = q.popleft()
        for di, dj in NBR:
            n = (c[0] + di, c[1] + dj)
            if n not in reach and ekey(c, n) in inner:
                reach.add(n)
                q.append(n)
    return world, reach


def run_one(layout, config, seed=1, pkg=DEFAULT_PKG, duration=600.0, keep_log=False):
    spec = layouts()[layout]
    for k in ('LITE3_EXIT', 'LITE3_JUNCTION_LOOK', 'LITE3_FINISH_INSIDE', 'LITE3_ARENA'):
        os.environ.pop(k, None)
    os.environ.update({'LITE3_EXIT': '1', 'LITE3_LADDER_DETECT': '1', 'LITE3_LADDER_ARC': '1',
                       'LITE3_STAIRS_AI': '1'})
    if config == 'on':
        os.environ.update({'LITE3_JUNCTION_LOOK': '1', 'LITE3_FINISH_INSIDE': '1',
                           'LITE3_ARENA': f"{spec['arena'][0]}x{spec['arena'][1]}"})
    from lite3_tiles.executor import ExecParams
    world, reach = make_world(spec, pkg, seed=seed)
    params = ExecParams(curtain_checks=True, stairs_looks=True, side_cross=True)
    params.side.cases = 'CD'
    out = simulate(world, (0.0, 0.0, 0.0), None, seed=seed, pkg=pkg, params=params,
                   duration=duration)
    ex, tm = out['ex'], out['tm']
    log = ex.log
    rooms_done = [r for r in spec['rooms']
                  if any(re.search(rf'room \({r[0]}, {r[1]}\): photos from', ln) for ln in log)]
    seen = [t for t in reach
            if t in tm.tiles and (tm.tiles[t].kind != 'unknown' or tm.tiles[t].visited)]
    steps = list(ex.done_steps)
    turns_on_ladder = sum(1 for s in steps for lad in spec['ladders'] if s == f'TURN->{lad}')
    # wasted turns: '[EXEC] from T: TURN left' then '... from T: TURN right' within 10 s
    turns = []
    for ln in log:
        m = re.match(r'\s*([\d.]+) \[EXEC\] from \((-?\d+), (-?\d+)\): TURN (left|right)', ln)
        if m:
            turns.append((float(m.group(1)), (int(m.group(2)), int(m.group(3))), m.group(4)))
    wasted = sum(1 for a, b in zip(turns, turns[1:])
                 if a[1] == b[1] and a[2] != b[2] and b[0] - a[0] <= 10.0)
    jl = Counter(re.search(r'junction at (\(-?\d+, -?\d+\))', ln).group(1)
                 for ln in log if '[MISSION] junction at' in ln)
    goals = Counter(re.search(r'next unseen tile (\(-?\d+, -?\d+\))', ln).group(1)
                    for ln in log if 'explore: next unseen tile' in ln)
    path = getattr(ex, 'tile_path', [])
    r = {'layout': layout, 'config': config, 'seed': seed, 'status': out['status'],
         't': round(out['t'], 1), 'contact': out['contact'],
         'rooms': f'{len(rooms_done)}/{len(spec["rooms"])}',
         'inside': f'{len(seen)}/{len(reach)}',
         'stairs': sum('stairs crossed' in ln for ln in log),
         'ladder_turns': turns_on_ladder, 'wasted_turns': wasted,
         'revisits': len(path) - len(set(path)),
         'junction_looks': sum(jl.values()), 'junction_repeat': max(jl.values(), default=0) > 1,
         'goal_max': max(goals.values(), default=0),
         'back_in': any('back in first' in ln or 'inside first' in ln for ln in log)}
    hits = [(tr[0], tr[4]) for tr in out.get('trace', []) if tr[6]]
    if hits:                                    # when and in what routine the walls were hit
        r['contact_at'] = f'{hits[0][0]:.1f}-{hits[-1][0]:.1f} s ' + '/'.join(
            sorted({h[1] or '-' for h in hits}))
    r['ok'] = (r['status'] == 'EXITED' and len(rooms_done) == len(spec['rooms'])
               and len(seen) == len(reach) and not r['contact'] and not turns_on_ladder
               and (r['stairs'] > 0 or not spec['stairs']))
    if keep_log:
        r['log'] = log
    return r


def _job(args):
    try:
        return run_one(*args)
    except Exception as e:  # noqa: BLE001
        return {'layout': args[0], 'config': args[1], 'seed': args[2], 'ok': False,
                'status': f'{type(e).__name__}: {e}'}


COLS = ('status', 't', 'contact', 'rooms', 'inside', 'stairs', 'ladder_turns', 'wasted_turns',
        'revisits', 'junction_looks', 'junction_repeat', 'goal_max', 'back_in')


def table(rows):
    lines = ['| layout | flags | seed | ok | ' + ' | '.join(COLS) + ' |',
             '|' + '---|' * (4 + len(COLS))]
    for r in sorted(rows, key=lambda r: (r['layout'], r['config'], r['seed'])):
        lines.append(f"| {r['layout']} | {r['config']} | {r['seed']} | "
                     f"{'ok' if r.get('ok') else 'NO'} | "
                     + ' | '.join(str(r.get(c, '')) for c in COLS) + ' |')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--one', nargs=2, metavar=('LAYOUT', 'FLAGS'))
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4])
    ap.add_argument('--layouts', nargs='+', default=['all'])
    ap.add_argument('--configs', nargs='+', default=['off', 'on'], choices=('off', 'on'))
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--out', default=None, help='write the table (markdown) here')
    ap.add_argument('--jsonl', default=None, help='and the rows here')
    a = ap.parse_args()
    if a.one:
        r = run_one(a.one[0], a.one[1], seed=a.seed, keep_log=True)
        for ln in r.pop('log'):
            if '[NODE]' not in ln and '[MAP]' not in ln:
                print(ln)
        print(json.dumps(r))
        return
    names = list(layouts()) if a.layouts == ['all'] else a.layouts
    jobs = [(n, c, s) for n in names for c in a.configs for s in a.seeds]
    rows = []
    with ProcessPoolExecutor(a.jobs) as pool:
        for r in pool.map(_job, jobs):
            rows.append(r)
            print(('ok   ' if r.get('ok') else 'FAIL ') + json.dumps(
                {k: r.get(k) for k in ('layout', 'config', 'seed') + COLS}), flush=True)
    print()
    print(table(rows))
    for c in a.configs:
        rs = [r for r in rows if r.get('config') == c]
        print(f"== {c}: {sum(bool(r.get('ok')) for r in rs)}/{len(rs)} ok")
    if a.out:
        with open(a.out, 'w') as f:
            f.write(table(rows) + '\n')
    if a.jsonl:
        with open(a.jsonl, 'w') as f:
            for r in rows:
                f.write(json.dumps(r) + '\n')


if __name__ == '__main__':
    main()
