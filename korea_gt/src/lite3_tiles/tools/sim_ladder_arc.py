#!/usr/bin/env python3
"""
ArcCross (ladder_arc) against SideCross in the terrain teammate's simulator (19 Nov).

  python3 sim_ladder_arc.py [--jobs 6] [--seeds 1 2 3 4] [--out DIR]
  python3 sim_ladder_arc.py --one COURSE TURN CONFIG [--seed 1]       # one run, full log

COURSE:
  lcourse   the manual_1 L course (sim_helpers.l_course): the ladder with its slots across
            the way in (case C) in the corner, then the turn onto the crossed wedges and the
            block field (a module right after the turn, as in the user's lab photo); goal
            (1, 3). TURN right: the same course mirrored.
  across    sim_ladder_cases' small course: the ladder with its slots across (case C) on
  along     (1, 0), slots along the way in (case D); then the goal tile (1, +-1), flat.
TURN: left / right. CONFIG: turn (side_cross off: CROSS onto the ladder, the turn on it),
side (side_cross, ladder_detect, cases CD: the robot's defaults), arc (side + ladder_arc).

Per run: arrived, the routine that took the ladder (SIDE / ARC / CROSS), the time from the
first routine on the flat tile's centre (the robot standing there) until the body's centre
first comes within NEAR (0.10 m) of the next tile's centre line along the way out, the least
clearance of a 0.61 x 0.37 m body (the real Lite3; the simulator's own is 0.548 m long) to
any wall in that time, and wall-contact ticks (the simulator's body) over the whole run.

What the simulator cannot show: its robot follows the commands exactly (no gait, no walk-on,
no slip): feet catching in the slots, slipping on the rim, the rugged gait's 8-16 cm walk-on,
and the time a real gait switch takes are not in it. Its slots only tilt the body by the
feet's heights.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
from sim_l_course import add_paths, DEFAULT_PKG, simulate  # noqa: E402

COURSES = ('lcourse', 'across', 'along')
TURNS = ('left', 'right')
CONFIGS = {'turn': {},
           'side': {'LITE3_LADDER_DETECT': '1'},
           'arc': {'LITE3_LADDER_DETECT': '1', 'LITE3_LADDER_ARC': '1'}}
BODY = (0.61, 0.37)
NEAR = 0.10          # m: 'at the next tile's centre' once this close to its centre line


def mirror(world, pkg):
    """Return the same world mirrored left-right (y -> -y)."""
    add_paths(pkg)
    from sim_helpers import FnWorld
    segs = [(x0, -y0, x1, -y1, h) for x0, y0, x1, y1, h in world.wall_segs]
    (ex0, ex1), (ey0, ey1) = getattr(world, 'extent', ((-1.5, 3.0), (-1.5, 4.5)))
    m = FnWorld(lambda x, y: world.fn(x, -y), lambda x, y: world.footprint(x, -y), segs,
                extent=((ex0, ex1), (-ey1, -ey0)))
    for k in ('curtains', 'stairs'):
        setattr(m, k, [])
    m.edges = {}
    return m


def make(course, turn, pkg, seed):
    """Return (world, start pose, goal tile, side +1 / -1)."""
    add_paths(pkg)
    side = 1 if turn == 'left' else -1
    if course == 'lcourse':
        from sim_helpers import l_course
        world, _, _ = l_course()
        world.extent = ((-1.5, 3.0), (-1.5, 4.5))
        world.curtains, world.stairs, world.edges = [], [], {}
        if side < 0:
            world = mirror(world, pkg)
        return world, (-0.035, 0.0, 0.0), (1, 3 * side), side
    from sim_ladder_cases import make_course
    world, goal = make_course('ladder_across' if course == 'across' else 'ladder_along', turn,
                              pkg, seed=seed)
    return world, (0.0, 0.0, 0.0), goal, side


def clearance(world, x, y, yaw, body=BODY):
    """Least distance (m) from a body rectangle at (x, y, yaw) to the world's walls."""
    import numpy as np
    hl, hw = body[0] / 2.0, body[1] / 2.0
    c, s = math.cos(yaw), math.sin(yaw)
    best = math.inf
    for x0, y0, x1, y1, _ in world.wall_segs:
        n = max(2, int(math.hypot(x1 - x0, y1 - y0) / 0.01))
        px, py = np.linspace(x0, x1, n) - x, np.linspace(y0, y1, n) - y
        u, v = np.abs(c * px + s * py) - hl, np.abs(-s * px + c * py) - hw
        best = min(best, float(np.hypot(np.maximum(u, 0), np.maximum(v, 0)).min()))
    return best


def run_one(course, turn, config, seed=1, pkg=DEFAULT_PKG, duration=240.0, keep_log=False,
            start_error=None):
    for k in ('LITE3_LADDER_DETECT', 'LITE3_LADDER_ARC'):
        os.environ.pop(k, None)
    os.environ.update(CONFIGS[config])
    from lite3_tiles.executor import ExecParams
    world, start, goal, side = make(course, turn, pkg, seed)
    params = ExecParams(curtain_checks=True, stairs_looks=True)
    if config != 'turn':
        params.side_cross = True
        params.side.cases = 'CD'
    placed = start
    if start_error:                     # placed by hand: off centre and off square
        import numpy as np
        rng = np.random.default_rng(seed + 500)
        a, d = rng.uniform(0, 2 * math.pi), rng.uniform(0, start_error[0])
        placed = (start[0] + d * math.cos(a), start[1] + d * math.sin(a),
                  math.radians(rng.uniform(-start_error[1], start_error[1])))
    out = simulate(world, placed, goal, seed=seed, pkg=pkg, params=params, duration=duration)
    log = out['ex'].log
    trace = out['trace']
    sx, sy = start[0], start[1]
    nx, ny = sx + 1.0, sy + side * 1.0                       # the next tile's centre (world)
    t0 = next((tr[0] for tr in trace if tr[4] in ('SIDE', 'ARC', 'CROSS')), None)
    first = next((tr[4] for tr in trace if tr[4] in ('SIDE', 'ARC', 'CROSS')), None)
    t1 = next((tr[0] for tr in trace if t0 is not None and tr[0] >= t0
               and side * (tr[2] - ny) >= -NEAR and abs(tr[1] - nx) < 0.5), None)
    clear = None
    if t0 is not None:
        end = t1 if t1 is not None else trace[-1][0]
        clear = min(clearance(world, tr[1], tr[2], tr[3]) for tr in trace
                    if t0 <= tr[0] <= end)
    stops = [ln for ln in log if '[ARC]' in ln and ': stop' in ln]
    refused = [ln.split('[EXEC] ')[1] for ln in log if 'no ARC over' in ln]
    r = {'course': course, 'turn': turn, 'config': config, 'seed': seed,
         'status': out['status'], 'routine': first,
         't_next': round(t1 - t0, 1) if t0 is not None and t1 is not None else None,
         'clear_cm': round(100 * clear, 1) if clear is not None else None,
         'contact': out['contact'], 't_total': round(out['t'], 1),
         'arc_stop': stops[0].split('] ')[1] if stops else None,
         'arc_refused': refused[0] if refused else None,
         'steps': out['ex'].done_steps}
    if keep_log:
        r['log'] = log
    return r


def _job(args):
    try:
        return run_one(*args[:4], start_error=args[4])
    except Exception as e:  # noqa: BLE001
        return {'course': args[0], 'turn': args[1], 'config': args[2], 'seed': args[3],
                'status': f'{type(e).__name__}: {e}'}


def summary(rows):
    """Print a table per course / turn / config: arrived, routine, times, clearance, contact."""
    keys = sorted({(r['course'], r['turn'], r['config']) for r in rows})
    print(f"\n{'course':8s} {'turn':5s} {'config':6s} {'arrived':8s} {'routine':10s} "
          f"{'t_next s (mean, range)':24s} {'clear cm min':12s} {'contact':7s}")
    for k in keys:
        rs = [r for r in rows if (r['course'], r['turn'], r['config']) == k]
        ok = sum(r.get('status') == 'ARRIVED' for r in rs)
        ts = [r['t_next'] for r in rs if r.get('t_next') is not None]
        cl = [r['clear_cm'] for r in rs if r.get('clear_cm') is not None]
        routines = sorted({str(r.get('routine')) for r in rs})
        tt = (f'{sum(ts) / len(ts):5.1f} ({min(ts):.1f}-{max(ts):.1f})' if ts else '-')
        print(f'{k[0]:8s} {k[1]:5s} {k[2]:6s} {ok}/{len(rs):<6d} {"/".join(routines):10s} '
              f'{tt:24s} {min(cl) if cl else "-"!s:12s} '
              f'{sum(r.get("contact", 0) or 0 for r in rs):<7d}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--one', nargs=3, metavar=('COURSE', 'TURN', 'CONFIG'))
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4])
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--out', default=None)
    ap.add_argument('--courses', nargs='+', default=list(COURSES))
    ap.add_argument('--turns', nargs='+', default=list(TURNS))
    ap.add_argument('--configs', nargs='+', default=list(CONFIGS))
    ap.add_argument('--start-error', type=float, nargs=2, default=None, metavar=('M', 'DEG'),
                    help='placed by hand: up to M off the tile centre, DEG off square')
    a = ap.parse_args()
    if a.one:
        r = run_one(*a.one, seed=a.seed, keep_log=True)
        for ln in r.pop('log'):
            if '[NODE]' not in ln and '[MAP]' not in ln:
                print(ln)
        print(json.dumps(r))
        return
    jobs = [(c, t, cf, s, a.start_error) for c in a.courses for t in a.turns
            for cf in a.configs for s in a.seeds]
    rows = []
    with ProcessPoolExecutor(a.jobs) as pool:
        for r in pool.map(_job, jobs):
            rows.append(r)
            print(json.dumps({k: r.get(k) for k in (
                'course', 'turn', 'config', 'seed', 'status', 'routine', 't_next', 'clear_cm',
                'contact', 't_total', 'arc_stop', 'arc_refused')}), flush=True)
    summary(rows)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, 'ladder_arc.jsonl'), 'w') as f:
            for r in rows:
                f.write(json.dumps(r) + '\n')


if __name__ == '__main__':
    main()
