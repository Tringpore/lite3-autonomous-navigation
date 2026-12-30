#!/usr/bin/env python3
"""
The ladder crossing cases (docs/PLAN_ladder.md section 4) in the terrain teammate's simulator.

  python3 sim_ladder_cases.py [--jobs 6] [--seeds 1 2] [--out DIR] [--start-error 0.15 8]
  python3 sim_ladder_cases.py --one MODULE ROUTE CONFIG [--seed 1]        # one run, full log

A small course: start (0, 0) facing +x, one module on (1, 0), then the goal tile straight on
(2, 0), left (1, 1) or right (1, -1); walls everywhere else, 1 x 1 m tiles, 0.6 m walls.
MODULE: ladder_across (slots across the way in, course 2), ladder_along (slots along it, the
11-12 Nov course), blocks, wedges (the ramps tile); also roller (22 Nov, sim_helpers.roller_field,
the pipe across the way in; not in the bench, test_roller.py). CONFIG: off (side_cross off), side
(side_cross on, any module: unified's default with side_cross), detect_c (ladder_detect, cases
C), detect_cd (cases C and D).

Per run: arrived, wall contact, whether SideCross ran (and its case), turns on the module, and
the module kind ladder_detect gave (1, 0). Each row is checked against the case table:
  straight on: never sideways, no turn on the module;
  a turn, side off / a non-ladder with ladder_detect / case D with cases C only: no SideCross
    (the turn on the module, case E);
  a turn on a ladder met as an allowed case (or any module with plain side): SideCross;
  ladder_detect: (1, 0) identified as what it is, slots right.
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
MODULES = ('ladder_across', 'ladder_along', 'blocks', 'wedges')
ROUTES = {'straight': (2, 0), 'left': (1, 1), 'right': (1, -1)}
CONFIGS = {'off': {}, 'side': {'LITE3_SIDE_CROSS': '1'},
           'detect_c': {'LITE3_SIDE_CROSS': '1', 'LITE3_LADDER_DETECT': '1',
                        'LITE3_SIDE_CASES': 'C'},
           'detect_cd': {'LITE3_SIDE_CROSS': '1', 'LITE3_LADDER_DETECT': '1',
                         'LITE3_SIDE_CASES': 'CD'},
           'side_always': {'LITE3_SIDE_CROSS': '1', 'LITE3_LADDER_DETECT': '1',
                           'LITE3_SIDE_CASES': 'CD', 'LITE3_LADDER_SIDE_ALWAYS': '1'}}
TRUTH = {'ladder_across': ('ladder', 'v'), 'ladder_along': ('ladder', 'u'),
         'blocks': ('blocks', None), 'wedges': ('ramps', None)}


def ekey(a, b):
    return (a, b) if a <= b else (b, a)


def make_course(module, route, pkg=DEFAULT_PKG, seed=0, occlusion=True):
    add_paths(pkg)
    import numpy as np
    from sim_helpers import cube_field, FnWorld, slot_ladder, wedge_field
    from sim_random import add_near_zone, add_occlusion
    goal = ROUTES[route]
    tiles = ((0, 0), (1, 0), goal)
    opened = {ekey((0, 0), (1, 0)), ekey((1, 0), goal)}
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
            else:
                edges[k] = 'wall'
                segs.append((a[0], a[1], b[0], b[1], WALL_H))
    if module == 'ladder_across':
        w, x0, x1 = slot_ladder(0.0, walls=False)
    elif module == 'ladder_along':
        w, x0, x1 = slot_ladder(0.0, along=True, length=0.9, walls=False)
    elif module == 'wedges':
        w, x0, x1 = wedge_field(0.0, walls=False)
    elif module == 'roller':      # (22 Nov, not in MODULES: test_roller.py's strategy runs)
        from sim_helpers import roller_field
        w, x0, x1 = roller_field(0.0, walls=False)
    else:
        w, x0, x1 = cube_field(0.0, seed=seed, walls=False)
    xc = (x0 + x1) / 2.0

    def fn(x, y):
        h = np.zeros(np.broadcast(x, y).shape)
        near = (np.abs(x - 1.0) < 0.5) & (np.abs(y) < 0.5)
        if near.any():
            h = np.where(near, w.fn(x - 1.0 + xc, y), h)
        return h

    def footprint(x, y):
        near = (np.abs(x - 1.0) < 0.5) & (np.abs(y) < 0.5)
        return near & w.footprint(x - 1.0 + xc, y)
    world = FnWorld(fn, footprint, segs, seed=seed, extent=((-1.6, 3.6), (-2.1, 2.1)))
    world.curtains = []
    world.stairs = []
    world.edges = edges
    add_near_zone(world)
    if occlusion:
        add_occlusion(world)
    return world, goal


def run_one(module, route, config, seed=1, pkg=DEFAULT_PKG, duration=240.0, keep_log=False,
            start_error=None):
    for k in ('LITE3_SIDE_CROSS', 'LITE3_LADDER_DETECT', 'LITE3_SIDE_CASES',
              'LITE3_LADDER_SIDE_ALWAYS'):
        os.environ.pop(k, None)
    os.environ.update(CONFIGS[config])
    from lite3_tiles.executor import ExecParams
    world, goal = make_course(module, route, pkg, seed=seed)
    params = ExecParams(curtain_checks=True, stairs_looks=True)
    if CONFIGS[config].get('LITE3_SIDE_CROSS') == '1':
        params.side_cross = True
        if CONFIGS[config].get('LITE3_LADDER_DETECT') == '1':
            params.side.cases = CONFIGS[config]['LITE3_SIDE_CASES']
    if CONFIGS[config].get('LITE3_LADDER_SIDE_ALWAYS') == '1':
        params.ladder_side_always = True
    start = (0.0, 0.0, 0.0)
    if start_error:                     # placed by hand: off centre and off square
        import math
        import numpy as np
        rng = np.random.default_rng(seed + 500)
        a = rng.uniform(0, 2 * math.pi)
        d = rng.uniform(0, start_error[0])
        start = (d * math.cos(a), d * math.sin(a),
                 math.radians(rng.uniform(-start_error[1], start_error[1])))
    out = simulate(world, start, goal, seed=seed, pkg=pkg, params=params, duration=duration)
    log = out['ex'].log
    side = [ln for ln in log if 'SIDE over' in ln]
    case = None
    for ln in side:
        if 'ladder case' in ln:
            case = ln.split('ladder case ')[1][0]
    kinds = [ln for ln in log if '[KIND] tile (1, 0):' in ln]
    kind = None
    if kinds:
        last = kinds[-1].split('[KIND] tile (1, 0): ')[1]
        if last.startswith('stepped on as '):
            last = last[len('stepped on as '):]
        last = last.split(' (')[0]
        kind = (('ladder', last.split('slots along ')[1][0]) if last.startswith('ladder')
                else (None if last.startswith('module kind unknown') else (last, None)))
    turns = sum(1 for s in out['ex'].done_steps if s == 'TURN->(1, 0)')
    r = {'module': module, 'route': route, 'config': config, 'seed': seed,
         'status': out['status'], 't': round(out['t'], 1), 'contact': out['contact'],
         'side': bool(side), 'case': case, 'turns_on_module': turns,
         'sideoff': any('[SIDEOFF]' in ln for ln in log),
         'kind': list(kind) if kind else None, 'kind_lines': len(kinds),
         'steps': out['ex'].done_steps}
    r['expect'], r['ok'], r['why'] = check(r)
    if keep_log:
        r['log'] = log
    return r


def check(r):
    """Check one run against the case table: (expected, ok, why)."""
    m, route, cfg = r['module'], r['route'], r['config']
    ladder = m.startswith('ladder')
    detect = cfg.startswith('detect')
    case = ('D' if m == 'ladder_along' else 'C') if ladder else None
    if cfg == 'side_always':
        # 23 Nov, the user: slots across (C): SIDE (turn here, sideways on; straight over:
        # sideways off too); slots along (D, case 1): straight on, a turn: SideOff off it
        why = []
        if r['status'] != 'ARRIVED':
            why.append(f"status {r['status']}")
        want_side = ladder and case == 'C'
        if r['side'] != want_side:
            why.append(f"side {r['side']} (want {want_side})")
        if m == 'ladder_along' and route != 'straight' and not r.get('sideoff'):
            why.append('no SideOff off the ladder (case 1, a turn past it)')
        if ladder and r['turns_on_module']:
            why.append(f"{r['turns_on_module']} turn(s) on the ladder")
        if ladder and r['kind'] != list(TRUTH[m]):
            why.append(f"kind {r['kind']} (want {list(TRUTH[m])})")
        return ('SIDE' if want_side else 'no SIDE'), not why, '; '.join(why)
    if route == 'straight' or cfg == 'off':
        want_side = False
    elif cfg == 'side':
        want_side = True
    else:
        want_side = ladder and case in cfg.split('_')[1].upper()
    why = []
    if r['status'] != 'ARRIVED':
        why.append(f"status {r['status']}")
    if r['side'] != want_side:
        why.append(f"side {r['side']} (want {want_side})")
    if want_side and detect and r['case'] != case:
        why.append(f"case {r['case']} (want {case})")
    if route == 'straight' and r['turns_on_module']:
        why.append(f"{r['turns_on_module']} turn(s) on the module going straight")
    if detect and r['kind'] != list(TRUTH[m]):
        why.append(f"kind {r['kind']} (want {list(TRUTH[m])})")
    exp = 'SIDE' + (f' {case}' if detect and want_side else '') if want_side else 'no SIDE'
    return exp, not why, '; '.join(why)


def _job(args):
    try:
        return run_one(*args[:4], start_error=args[4])
    except Exception as e:  # noqa: BLE001
        return {'module': args[0], 'route': args[1], 'config': args[2], 'seed': args[3],
                'ok': False, 'why': f'{type(e).__name__}: {e}'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--one', nargs=3, metavar=('MODULE', 'ROUTE', 'CONFIG'))
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seeds', type=int, nargs='+', default=[1, 2])
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--out', default=None)
    ap.add_argument('--modules', nargs='+', default=list(MODULES))
    ap.add_argument('--routes', nargs='+', default=list(ROUTES))
    ap.add_argument('--configs', nargs='+', default=list(CONFIGS))
    ap.add_argument('--start-error', type=float, nargs=2, default=None, metavar=('M', 'DEG'))
    a = ap.parse_args()
    if a.one:
        r = run_one(*a.one, seed=a.seed, keep_log=True)
        for ln in r.pop('log'):
            if '[NODE]' not in ln:
                print(ln)
        print(json.dumps(r))
        return
    jobs = [(m, rt, c, s, a.start_error) for m in a.modules for rt in a.routes
            for c in a.configs for s in a.seeds]
    rows = []
    with ProcessPoolExecutor(a.jobs) as pool:
        for r in pool.map(_job, jobs):
            rows.append(r)
            print(('ok   ' if r['ok'] else 'FAIL ') + json.dumps({k: r.get(k) for k in (
                'module', 'route', 'config', 'seed', 'status', 't', 'contact', 'side', 'case',
                'turns_on_module', 'kind', 'expect', 'why')}), flush=True)
    n_ok = sum(r['ok'] for r in rows)
    print(f'\n== {n_ok}/{len(rows)} runs as the case table says')
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, 'ladder_cases.jsonl'), 'w') as f:
            for r in rows:
                f.write(json.dumps(r) + '\n')


if __name__ == '__main__':
    main()
