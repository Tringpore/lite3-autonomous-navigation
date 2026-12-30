#!/usr/bin/env python3
r"""
Stop, drive by hand, resume (22 Nov): the competition's teleop at a penalty, on sim courses.

Each run stops the mission at a time, drives the robot by hand along the course (through open
edges only, never into a room, over a curtain or onto the stairs or the ladder unless the case
says so), stands it still, then sends the command again on the same map, as tile_executor
does after Ctrl-C in the TREE pane and the tree run again (Mission(resume=...)). The same
course without a stop is the baseline: a resume must do as well (the same 'ok', no wall
contact the baseline did not have, no room photographed twice).

  python3 tools/sim_resume.py --jobs 18                      # random 3 x 5 courses, all cases
  python3 tools/sim_resume.py --seeds 1 3 --cases hand1 --at 40
  python3 tools/sim_resume.py --course3 --jobs 8             # the lab's course 3 copy

Cases: pause (stop, no move), hand1 / hand2 (one / two tiles to a floor tile, over modules
on the way), mod (onto a module tile next to it), skew (hand1, then 18 cm off the centre and
30 deg off square), back (hand1, then turned to face where it came from), twice (hand1 at
--at, again 60 s later).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NBR = ((1, 0), (0, 1), (-1, 0), (0, -1))
CASES = ('pause', 'hand1', 'hand2', 'mod', 'skew', 'back', 'twice')
MODULES = ('blocks', 'random', 'wedges', 'ramps', 'low')


def ekey(a, b):
    return tuple(sorted((tuple(a), tuple(b))))


def hand_path(truth, start, hops, end_kind='floor', no=(), visited=()):
    """
    Tiles to drive through from start (its centre first): hops tiles on, by open edges.

    truth: {'opened': edges, 'kinds': tile -> kind, 'rooms', 'avoid': edges}. Never a room,
    the stairs or the ladder; the last tile floor (end_kind 'floor') or a module ('module').
    Breadth first; as a person would drive it past a problem, a last tile the mission has
    not stood on (visited) first, else any. None: no such path.
    """
    kinds, rooms = truth['kinds'], set(truth['rooms'])
    ok_on = {t for t, k in kinds.items() if k not in ('stairs', 'ladder')} - rooms

    def end_ok(t):
        k = kinds.get(t, 'flat')
        return k == 'flat' if end_kind == 'floor' else k in MODULES

    best, fresh = None, None
    paths = [[start]]
    seen = {start}
    for _ in range(hops):
        nxt = []
        for p in paths:
            for di, dj in NBR:
                n = (p[-1][0] + di, p[-1][1] + dj)
                if n in seen or n not in ok_on or n in no:
                    continue
                k = ekey(p[-1], n)
                if k not in truth['opened'] or k in truth['avoid']:
                    continue
                seen.add(n)
                q = p + [n]
                nxt.append(q)
                if end_ok(n):
                    best = q
                    if n not in visited:
                        fresh = q
        paths = nxt
    return fresh or best


def events(case, truth, at):
    """Return the simulate(teleop=...) events for a case."""
    def one(hops, end_kind='floor', turn=None, skew=False):
        def path(mission, tm, here):
            seen = set(mission.tile_path) | {t for t, i in tm.tiles.items() if i.visited}
            p = hand_path(truth, here, hops, end_kind, visited=seen)
            if p is None:
                return [here], {'note': 'no hand path'}
            extra = {}
            last, prev = p[-1], p[-2] if len(p) > 1 else here
            d = (last[0] - prev[0], last[1] - prev[1])
            travel = {(1, 0): 0.0, (0, 1): 90.0, (-1, 0): 180.0, (0, -1): -90.0}.get(d, 0.0)
            if turn is not None:
                extra['yaw'] = travel + turn
            if skew:                          # off the centre across the way, and turned
                extra['yaw'] = travel + 30.0
                extra['off'] = (0.18 if d[0] == 0 else 0.0, 0.18 if d[0] != 0 else 0.0)
            return p, extra
        return path
    if case == 'pause':
        return [{'at': at, 'path': []}]
    if case == 'hand1':
        return [{'at': at, 'path': one(1)}]
    if case == 'hand2':
        return [{'at': at, 'path': one(2)}]
    if case == 'mod':
        return [{'at': at, 'path': one(1, 'module')}]
    if case == 'skew':
        return [{'at': at, 'path': one(1, skew=True)}]
    if case == 'back':
        return [{'at': at, 'path': one(1, turn=180.0)}]
    if case == 'twice':
        return [{'at': at, 'path': one(1)}, {'at': at + 60.0, 'path': one(1)}]
    raise ValueError(case)


def photo_counts(log):
    """
    Return room -> how many times its photo set was finished ('[MISSION] room R: photos done').

    A set stopped part-way and taken again whole after the resume counts once (as it should
    be: Mission._undo_under_way).
    """
    out = {}
    for ln in log:
        m = re.search(r'\[MISSION\] room \((-?\d+), (-?\d+)\): photos done', ln)
        if m:
            r = (int(m.group(1)), int(m.group(2)))
            out[r] = out.get(r, 0) + 1
    return out


def run_r35(args):
    """One random 3 x 5 course (sim_random35's), with a case's stops (None: the baseline)."""
    seed, case, at, out_dir = args
    sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.join(HERE, '..'))
    os.environ.update({'LITE3_EXIT': '1', 'LITE3_FINISH_INSIDE': '1', 'LITE3_JUNCTION_LOOK': '1',
                       'LITE3_ARENA': '3x5', 'LITE3_LADDER_DETECT': '1', 'LITE3_LADDER_ARC': '1',
                       'LITE3_STAIRS_AI': '1', 'LITE3_TERRAIN_SPEED': '1.6',
                       'LITE3_ROOM_ARENA': '1', 'LITE3_SIDE_CROSS': '1'})
    try:
        from sim_random35 import layout, make_world
        from sim_l_course import DEFAULT_PKG, simulate
        from lite3_tiles.executor import ExecParams
        L = layout(seed, '')
        world = make_world(L, DEFAULT_PKG)
        truth = {'opened': {ekey(*k) for k in L['opened']},
                 'kinds': {tuple(t): k for t, k in L['kinds'].items()},
                 'rooms': [tuple(r) for r in L['rooms']],
                 'avoid': {ekey(*L['curtain']), ekey(*L['exit'])}}
        params = ExecParams(curtain_checks=True, stairs_looks=True, side_cross=True,
                            room_door_look_s=3.0)
        params.side.cases = 'CD'
        tele = events(case, truth, at) if case else None
        out = simulate(world, (0.0, 0.0, 0.0), None, seed=seed, pkg=DEFAULT_PKG,
                       params=params, duration=900.0, teleop=tele)
    except Exception as e:  # noqa: BLE001
        import traceback
        return {'seed': seed, 'case': case, 'at': at, 'status': f'ERR {e}',
                'tb': traceback.format_exc()[-900:]}
    return score(out, L, seed, case, at, out_dir)


def score(out, L, seed, case, at, out_dir):
    ex, tm = out['ex'], out['tm']
    log = ex.log
    rooms = [tuple(r) for r in L['rooms']]
    course = set(map(tuple, L['tiles'])) - set(rooms)
    hand = {t for e in out['teleops'] for t in e['idle']}
    visited = (set(ex.tile_path) | {t for t, i in tm.tiles.items() if i.visited})
    seen = visited | {t for t, i in tm.tiles.items() if i.kind != 'unknown'}
    vis_c = len(course & seen) / max(1, len(course))
    photos = photo_counts(log)
    entered = [r for r in rooms if r in visited - hand]
    r = {'seed': seed, 'case': case, 'at': at, 'status': out['status'], 't': round(out['t'], 1),
         'contact': out['contact'], 'hand_contact': out['hand_contact'],
         'visited_share': round(vis_c, 2), 'rooms': len(rooms),
         'room_photos': sum(1 for x in rooms if photos.get(x)),
         'rephotos': sum(max(0, n - 1) for n in photos.values()),
         'entered_rooms': len(entered), 'teleops': out['teleops'],
         'stopped': len(out['teleops']), 'not_reached': out['teleop_left'],
         'last': [ln for ln in log if '[MISSION]' in ln][-2:]}
    r['ok'] = (r['status'] == 'EXITED' and vis_c >= 0.99 and r['room_photos'] == len(rooms)
               and not entered and out['contact'] == 0)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f'{case or "base"}_{at:g}_{seed}.log'), 'w') as f:
            f.write(json.dumps(out['teleops'], default=str) + '\n')
            f.write('\n'.join(ln for ln in log if '[MAP]' not in ln))
    return r


def run_c3(args):
    """Run the lab's course 3 copy (sim_course2 --room01: ladder, blocks, stairs, room (0, 1))."""
    seed, case, at, out_dir = args
    sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.join(HERE, '..'))
    os.environ.update({'LITE3_LADDER_DETECT': '1', 'LITE3_LADDER_ARC': '1',
                       'LITE3_STAIRS_AI': '1'})
    try:
        import sim_course2
        from sim_l_course import DEFAULT_PKG, simulate
        from lite3_tiles.executor import ExecParams
        world, truth0 = sim_course2.make_course2(DEFAULT_PKG, seed=seed, room01=True)
        kinds = {tuple(t): k for t, k in truth0['tiles'].items()}
        kinds[(1, 0)], kinds[(1, 1)] = 'ladder', 'blocks'
        rooms = [tuple(r) for r in truth0.get('rooms', [])]
        truth = {'opened': {ekey(*k) for k, v in truth0['edges'].items() if v == 'open'},
                 'kinds': kinds, 'rooms': rooms, 'avoid': set()}
        L = {'rooms': rooms, 'tiles': sorted(kinds)}
        params = ExecParams(curtain_checks=True, stairs_looks=True)
        tele = events(case, truth, at) if case else None
        out = simulate(world, (0.0, 0.0, 0.0), None, seed=seed, pkg=DEFAULT_PKG,
                       params=params, duration=900.0, teleop=tele)
    except Exception as e:  # noqa: BLE001
        import traceback
        return {'seed': seed, 'case': case, 'at': at, 'status': f'ERR {e}',
                'tb': traceback.format_exc()[-900:]}
    r = score(out, L, seed, case, at, out_dir)
    r['ok'] = (r['status'] in ('EXPLORED', 'EXITED') and r['visited_share'] >= 0.99
               and r['room_photos'] == len(rooms) and not r['entered_rooms']
               and r['contact'] == 0)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=list(range(1, 13)))
    ap.add_argument('--cases', nargs='+', default=list(CASES))
    ap.add_argument('--at', type=float, nargs='+', default=[25.0, 50.0, 80.0, 110.0])
    ap.add_argument('--jobs', type=int, default=12)
    ap.add_argument('--out', default=None)
    ap.add_argument('--course3', action='store_true')
    a = ap.parse_args()
    fn = run_c3 if a.course3 else run_r35
    jobs = [(s, None, 0.0, a.out) for s in a.seeds]
    jobs += [(s, c, t, a.out) for s in a.seeds for c in a.cases for t in a.at]
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(fn, jobs))
    base = {r['seed']: r for r in rows if r['case'] is None}
    bad = 0
    for r in rows:
        b = base.get(r['seed'], {})
        if r['case'] is None:
            tag = 'BASE'
        elif str(r['status']).startswith('ERR'):
            tag, bad = 'ERR ', bad + 1
        elif not r.get('stopped'):
            tag = 'n/a '                      # ended before the stop
        else:
            worse = ((b.get('ok') and not r['ok']) or r['contact'] > b.get('contact', 0)
                     or r['rephotos'] > b.get('rephotos', 0)
                     or r['entered_rooms'] > b.get('entered_rooms', 0))
            tag = 'WORSE' if worse else ('ok   ' if r['ok'] else 'same ')
            bad += bool(worse)
        keep = {k: v for k, v in r.items() if k not in ('teleops',)}
        keep['tele'] = [(e['from'], e['to'], e['node'], e['gait']) for e in r.get('teleops', [])]
        print(tag, json.dumps(keep, default=str), flush=True)
    n = sum(1 for r in rows if r['case'] is not None and r.get('stopped'))
    print(f'== {n} runs stopped and resumed, {bad} worse than their baseline (or errors)')


if __name__ == '__main__':
    main()
