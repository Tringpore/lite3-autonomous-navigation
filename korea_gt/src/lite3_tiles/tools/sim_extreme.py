#!/usr/bin/env python3
"""
Extreme 3 x 5 layouts in the terrain teammate's simulator (the 21 Nov reviews' xsim layouts).

  python3 sim_extreme.py [--layouts all] [--seeds 1 2 3] [--jobs 8] [--out DIR]
  python3 sim_extreme.py --one ladder_first [--seed 1]           # one run, full log

sim_junction's courses (its world, flags 'on': junction_look, finish_inside, the arena) with
the layouts the reviewers used to break the stack: modules right at the start's exit, the
exit beside the start, dead ends behind a ladder or the stairs, two ladders in a row ...

  ladder_first         the ladder (1, 0) right at the start's exit, rooms (3, 1), (2, -1)
  two_ladders_L        a ladder, a second one (along) beyond it, then the corridor on
  ladder_to_room       a ladder (along) on the way into the room (2, 2)
  blocks_to_room       the blocks on the way into the room (2, 2)
  stairs_at_start      the stairs (1, 0) right at the start's exit, rooms both sides after
  modules_corridor     blocks, ramps, ladder in a row, then left
  exit_beside_start    the exit (1, 0)-(1, -1) next to the start, rooms far away
  loop_ladder          a loop with a ladder (along) on one side
  blocks_first         ladder_first with blocks
  ramps_first          ladder_first with ramps
  ladder_props_deadend a ladder (along) into a dead end of props (2, 2): a room, the robot on
                       the ladder turns round (BackOff, never a turn on the slats)
  x_stairs_deadend     the stairs (1, 1) to the left, a room (2, 2) past them: back over the
                       stairs the other way to the exit (1, -2)
  x_stairs_back        the stairs (1, 1) on the way back to an exit beside the start
  x_stairs_start       the stairs (1, 0) at the start's exit
  x_ladder_stairs      the ladder (1, 0), then the stairs (1, 2) along the corridor
  x_two_ladders        two ladders (1, 0), (2, 0) in a row, then left
  x_ladder_corr_D      a ladder along its slats at a corridor's corner
  x_ladder_exit        the ladder (2, 0) is the last tile before the exit

Per run, besides sim_junction's columns: slat_warn (log lines turning on the slats: must be 0),
side_from_ladder (SideCross started on a ladder tile, also a turn there), no_way_off ('ladder:
no safe way off' stops), sideoff / backoff / arc counts. ok: sim_junction's ok, and no slat
turn lines, no SideCross from a ladder.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
import sim_junction as sj  # noqa: E402

P = sj._path
S = sj._spec


def extreme():
    """Name -> spec, as sim_junction.layouts()."""
    L = {}
    L['ladder_first'] = S(
        box=(0, 4, -1, 1),
        open=(P((0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (4, 1)) + P((2, 0), (2, 1), (3, 1))
              + P((2, 0), (2, -1))),
        exit=((4, 1), (4, 2)), rooms=[(3, 1), (2, -1)], modules={(1, 0): 'ladder'},
        ladders=[(1, 0)])
    L['two_ladders_L'] = S(
        box=(0, 2, 0, 4),
        open=P((0, 0), (1, 0), (1, 1), (1, 2), (1, 3), (1, 4)) + P((1, 2), (2, 2)),
        exit=((1, 4), (1, 5)), rooms=[(2, 2)],
        modules={(1, 0): 'ladder', (1, 1): 'ladder_along'}, ladders=[(1, 0), (1, 1)])
    L['ladder_to_room'] = S(
        box=(0, 4, 0, 2),
        open=P((0, 0), (1, 0), (2, 0), (3, 0), (4, 0)) + P((2, 0), (2, 1), (2, 2)),
        exit=((4, 0), (5, 0)), rooms=[(2, 2)], modules={(2, 1): 'ladder_along'},
        ladders=[(2, 1)])
    L['blocks_to_room'] = S(
        box=(0, 4, 0, 2),
        open=P((0, 0), (1, 0), (2, 0), (3, 0), (4, 0)) + P((2, 0), (2, 1), (2, 2)),
        exit=((4, 0), (5, 0)), rooms=[(2, 2)], modules={(2, 1): 'blocks'})
    L['stairs_at_start'] = S(
        box=(0, 4, -1, 1),
        open=P((0, 0), (1, 0), (2, 0), (3, 0), (4, 0)) + P((2, 0), (2, -1)) + P((3, 0), (3, 1)),
        exit=((4, 0), (5, 0)), rooms=[(2, -1), (3, 1)], stairs=[((1, 0), (1, 0))])
    L['modules_corridor'] = S(
        box=(0, 4, 0, 2),
        open=P((0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (4, 1), (4, 2)) + P((4, 1), (3, 1)),
        exit=((4, 2), (5, 2)), rooms=[(3, 1)],
        modules={(1, 0): 'blocks', (2, 0): 'wedges', (3, 0): 'ladder'}, ladders=[(3, 0)])
    L['exit_beside_start'] = S(
        box=(0, 2, 0, 4),
        open=(P((0, 0), (1, 0), (1, 1), (1, 2), (1, 3), (1, 4)) + P((1, 0), (2, 0))
              + P((1, 2), (0, 2)) + P((1, 3), (2, 3), (2, 4))),
        exit=((1, 0), (1, -1)), rooms=[(2, 0), (0, 2), (2, 4)])
    L['loop_ladder'] = S(
        box=(0, 2, -1, 1),
        open=(P((0, 0), (1, 0), (1, 1), (2, 1), (2, 0)) + P((1, 0), (1, -1), (2, -1), (2, 0))
              + P((1, -1), (0, -1))),
        exit=((2, 0), (3, 0)), rooms=[(0, -1)], modules={(1, 1): 'ladder_along'},
        ladders=[(1, 1)])
    L['blocks_first'] = S(**{**L['ladder_first'], 'modules': {(1, 0): 'blocks'}, 'ladders': []})
    L['ramps_first'] = S(**{**L['ladder_first'], 'modules': {(1, 0): 'wedges'}, 'ladders': []})
    L['ladder_props_deadend'] = S(
        box=(0, 4, 0, 2),
        open=P((0, 0), (1, 0), (2, 0), (3, 0), (4, 0)) + P((2, 0), (2, 1), (2, 2)),
        exit=((4, 0), (5, 0)), rooms=[(2, 2)],
        modules={(2, 1): 'ladder_along', (2, 2): 'props'}, ladders=[(2, 1)])
    L['x_stairs_deadend'] = S(
        box=(0, 2, -2, 2),
        open=(P((0, 0), (1, 0), (1, 1), (1, 2), (2, 2)) + P((1, 0), (1, -1), (1, -2))),
        exit=((1, -2), (1, -3)), rooms=[(2, 2)], stairs=[((1, 1), (0, 1))])
    L['x_stairs_back'] = S(
        box=(0, 2, 0, 1), open=P((0, 0), (1, 0), (2, 0), (2, 1), (1, 1), (0, 1)),
        exit=((0, 1), (-1, 1)), rooms=[], stairs=[((1, 1), (-1, 0))])
    L['x_stairs_start'] = S(
        box=(0, 2, 0, 1), open=P((0, 0), (1, 0), (2, 0), (2, 1)),
        exit=((2, 1), (2, 2)), rooms=[], stairs=[((1, 0), (1, 0))])
    L['x_ladder_stairs'] = S(
        box=(0, 1, 0, 3), open=P((0, 0), (1, 0), (1, 1), (1, 2), (1, 3)),
        exit=((1, 3), (1, 4)), rooms=[], modules={(1, 0): 'ladder'}, ladders=[(1, 0)],
        stairs=[((1, 2), (0, 1))])
    L['x_two_ladders'] = S(
        box=(0, 2, 0, 1), open=P((0, 0), (1, 0), (2, 0), (2, 1)),
        exit=((2, 1), (2, 2)), rooms=[], modules={(1, 0): 'ladder', (2, 0): 'ladder'},
        ladders=[(1, 0), (2, 0)])
    L['x_ladder_corr_D'] = S(
        box=(0, 2, -1, 0), open=P((0, 0), (1, 0), (2, 0), (2, -1)),
        exit=((2, -1), (2, -2)), rooms=[], modules={(2, 0): 'ladder_along'}, ladders=[(2, 0)])
    L['x_ladder_exit'] = S(
        box=(0, 2, 0, 0), open=P((0, 0), (1, 0), (2, 0)),
        exit=((2, 0), (3, 0)), rooms=[], modules={(2, 0): 'ladder'}, ladders=[(2, 0)])
    for s in L.values():
        i0, i1, j0, j1 = s['box']
        s['arena'] = (i1 - i0 + 1, j1 - j0 + 1)
        s.setdefault('modules', {})
        s.setdefault('stairs', [])
        s.setdefault('ladders', [])
    return L


_junction_layouts = sj.layouts


def _all_layouts():
    d = _junction_layouts()
    d.update(extreme())
    return d


sj.layouts = _all_layouts          # sim_junction.run_one looks the layout up there


def run_one(name, seed=1, duration=900.0, keep_log=False):
    r = sj.run_one(name, 'on', seed=seed, keep_log=True, duration=duration)
    log = r['log'] if keep_log else r.pop('log')
    spec = extreme()[name]
    r['slat_warn'] = sum(('turning on the slats' in ln) or ('turns round on the slats' in ln)
                         for ln in log)
    r['side_from_ladder'] = sum(1 for ln in log for lad in spec['ladders']
                                if f'from {lad}' in ln and ': SIDE ' in ln)
    r['no_way_off'] = sum('ladder: no safe way off' in ln for ln in log)
    r['sideoff'] = sum('SIDEOFF' in ln for ln in log)
    r['backoff'] = sum('BACKOFF' in ln for ln in log)
    r['arc'] = sum('ARC over' in ln for ln in log)
    r['ok'] = bool(r['ok'] and not r['slat_warn'] and not r['side_from_ladder'])
    return r


def _job(args):
    name, seed, out = args
    try:
        r = run_one(name, seed, keep_log=bool(out))
    except Exception as e:  # noqa: BLE001
        return {'layout': name, 'seed': seed, 'ok': False, 'status': f'{type(e).__name__}: {e}'}
    if out:
        with open(os.path.join(out, f'{name}_{seed}.log'), 'w') as f:
            f.write('\n'.join(r.pop('log')))
    return r


COLS = ('status', 't', 'contact', 'rooms', 'inside', 'stairs', 'ladder_turns', 'slat_warn',
        'side_from_ladder', 'no_way_off', 'sideoff', 'backoff', 'arc')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--one', metavar='LAYOUT')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3])
    ap.add_argument('--layouts', nargs='+', default=['all'])
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--out', default=None, help="write each run's log into this folder")
    a = ap.parse_args()
    if a.one:
        r = run_one(a.one, seed=a.seed, keep_log=True)
        for ln in r.pop('log'):
            if '[NODE]' not in ln and '[MAP]' not in ln:
                print(ln)
        print(json.dumps(r))
        return
    names = list(extreme()) if a.layouts == ['all'] else a.layouts
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(a.jobs) as pool:
        for r in pool.map(_job, [(n, s, a.out) for n in names for s in a.seeds]):
            rows.append(r)
            print(('ok   ' if r.get('ok') else 'FAIL ') + json.dumps(
                {k: r.get(k) for k in ('layout', 'seed') + COLS}), flush=True)
    print(f"\n== {sum(bool(r.get('ok')) for r in rows)}/{len(rows)} ok")


if __name__ == '__main__':
    main()
