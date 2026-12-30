#!/usr/bin/env python3
"""
Random competition-like 3 x 5 courses (the 21 Nov review's sim_rand35), the lab's flags.

  python3 sim_random35.py [--seeds 1 2 ... 12] [--jobs 8] [--out DIR] [--det perfect|noisy]
  python3 sim_random35.py --layout --seeds 1 2                   # the layouts only

A 3 x 5 box (either way round), the start (0, 0) facing +i with (1, 0) ahead, 1-2 rooms (one
way in each), a random maze between with some loops, at most one stairs tile (straight
through, flat floor both ends, rails along it), one each of ladder / blocks / wedges / props /
a low tile (13 cm down), an interior curtain and the exit on the boundary (a curtain half the
time). --force: edge / interior / only_way / start_front / exit_open / exit_curtain /
curtain_terrain (a module on one side of the interior curtain at least, 22 Nov).

ok: EXITED, the course (not the rooms) seen, every room photographed and none entered, no
wall contact. Failures print their last mission lines; --out writes each run's log.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

NBR = ((1, 0), (-1, 0), (0, 1), (0, -1))
WALL_H = 0.6


def ekey(a, b):
    return (a, b) if a <= b else (b, a)


def seg(t, di, dj):
    if di:
        x = t[0] + di * 0.5
        return (x, t[1] - 0.5), (x, t[1] + 0.5)
    y = t[1] + dj * 0.5
    return (t[0] - 0.5, y), (t[0] + 0.5, y)


def layout(seed, force=''):
    import numpy as np
    for attempt in range(200):
        rng = np.random.default_rng(seed * 1000 + attempt)
        a, b = (3, 5) if rng.random() < 0.5 else (5, 3)
        i0 = 0 if (rng.random() < 0.8 or force == 'edge') else -1
        if force == 'interior':
            i0 = -1
        j0 = -int(rng.integers(0, b))
        tiles = {(i, j) for i in range(i0, i0 + a) for j in range(j0, j0 + b)}
        if (1, 0) not in tiles:
            continue
        cand = [t for t in tiles if t not in ((0, 0), (1, 0))]
        nrooms = int(rng.integers(1, 3))
        rooms = [cand[k] for k in rng.choice(len(cand), nrooms, replace=False)]
        maze = tiles - {(0, 0)} - set(rooms)
        opened, seen, stack = {ekey((0, 0), (1, 0))}, {(1, 0)}, [(1, 0)]
        while stack:
            cur = stack[-1]
            nb = [(cur[0] + di, cur[1] + dj) for di, dj in NBR]
            nb = [n for n in nb if n in maze and n not in seen]
            if not nb:
                stack.pop()
                continue
            nxt = nb[int(rng.integers(len(nb)))]
            opened.add(ekey(cur, nxt))
            seen.add(nxt)
            stack.append(nxt)
        if seen != maze:
            continue
        tree = set(opened)
        for t in maze:
            for di, dj in ((1, 0), (0, 1)):
                n = (t[0] + di, t[1] + dj)
                if n in maze and ekey(t, n) not in opened and rng.random() < 0.2:
                    opened.add(ekey(t, n))
        ok = True
        for r in rooms:          # one way in from the maze (not the start)
            nb = [(r[0] + di, r[1] + dj) for di, dj in NBR]
            nb = [n for n in nb if n in maze]
            if not nb:
                ok = False
                break
            opened.add(ekey(r, nb[int(rng.integers(len(nb)))]))
        if not ok:
            continue
        kinds = {t: 'flat' for t in tiles}
        free = [t for t in maze if t != (1, 0)] + [(1, 0)]
        rng.shuffle(free)
        # stairs: straight through, flat ends, walled sides
        stairs = []
        for t in free:
            for di, dj in ((1, 0), (0, 1)):
                e1, e2 = (t[0] - di, t[1] - dj), (t[0] + di, t[1] + dj)
                sides = [(t[0] + dj, t[1] + di), (t[0] - dj, t[1] - di)]
                if all(n in maze and ekey(t, n) in opened and n != (0, 0) for n in (e1, e2)) \
                        and all(ekey(t, n) not in opened for n in sides):
                    stairs.append((t, (di, dj)))
                    break
            if stairs:
                break
        if stairs:
            kinds[stairs[0][0]] = 'stairs'
        mods = {}
        for kind in ('ladder', 'blocks', 'wedges', 'random', 'low'):
            c = [t for t in free if kinds[t] == 'flat' and not any(
                kinds.get((t[0] + di, t[1] + dj)) == 'stairs' for di, dj in NBR)]
            if not c:
                continue
            t = c[int(rng.integers(len(c)))]
            kinds[t] = kind
            mods[t] = (kind, int(rng.integers(4)))
        # interior curtain: an open edge between two flat tiles, not the start's, not a room's
        flat = {t for t in tiles if kinds[t] == 'flat' and t not in rooms}
        ce = [k for k in opened if all(t in flat for t in k) and (0, 0) not in k]
        if force == 'curtain_terrain':
            # 22 Nov, the user: the terrain each side of a curtain is not always flat ground:
            # a module (not the ladder, not the stairs) on one side at least, the other side
            # flat or a module, neither a room nor the start
            okk = {t for t in tiles if t not in rooms and t != (0, 0)
                   and (kinds[t] == 'flat' or kinds[t] in ('blocks', 'wedges', 'random', 'low'))}
            ce = [k for k in opened if all(t in okk for t in k)
                  and any(kinds[t] != 'flat' for t in k)]
        if force == 'only_way':
            ce = [k for k in ce if k in tree]
        if force == 'start_front':
            ce = [ekey((0, 0), (1, 0))] if kinds[(1, 0)] == 'flat' else []
        # 23 Nov, the user: curtains anywhere except next to the stairs (the floor tiles before
        # and after them); seed 12 curtain_terrain had it on the tile before them
        near_stairs = {(s[0] + k * d[0], s[1] + k * d[1]) for s, d in stairs for k in (1, -1)}
        ce = [k for k in ce if not any(t in near_stairs for t in k)]
        if not ce:
            continue
        curtain = sorted(ce)[int(rng.integers(len(ce)))]
        # exit on the boundary: a flat (non-room, non-start) tile, 50% curtain
        bd = []
        for t in flat:
            if t == (0, 0):
                continue
            for di, dj in NBR:
                n = (t[0] + di, t[1] + dj)
                if n not in tiles:
                    bd.append((t, n))
        if not bd:
            continue
        ex = bd[int(rng.integers(len(bd)))]
        exit_curtain = bool(rng.random() < 0.5) if force not in ('exit_open',) else False
        if force == 'exit_curtain':
            exit_curtain = True
        return {'seed': seed, 'arena': (a, b), 'i0': i0, 'j0': j0, 'tiles': sorted(tiles),
                'rooms': rooms, 'opened': sorted(opened), 'tree': sorted(tree), 'kinds': kinds,
                'mods': mods, 'stairs': stairs, 'curtain': curtain, 'exit': ex,
                'exit_curtain': exit_curtain, 'curtain_only_way': curtain in tree}
    raise RuntimeError('no layout')


def make_world(L, pkg):
    from sim_l_course import add_paths
    add_paths(pkg)
    import numpy as np
    from sim_helpers import cube_field, FnWorld, random_module, slot_ladder, wedge_field
    from sim_random import add_near_zone, add_occlusion
    tiles = set(map(tuple, L['tiles']))
    opened = {ekey(*map(tuple, k)) for k in L['opened']}
    exk = ekey(*map(tuple, L['exit']))
    opened.add(exk)
    edges, segs, curtains = {}, [], []
    ck = ekey(*map(tuple, L['curtain']))
    for t in tiles:
        for di, dj in NBR:
            n = (t[0] + di, t[1] + dj)
            k = ekey(t, n)
            if k in edges:
                continue
            p0, p1 = seg(t, di, dj)
            if k in opened:
                edges[k] = 'open'
                if k == ck or (k == exk and L['exit_curtain']):
                    curtains.append((k, (p0[0], p0[1], p1[0], p1[1])))
            else:
                edges[k] = 'wall'
                segs.append((p0[0], p0[1], p1[0], p1[1], WALL_H))
    mods = []
    for t, (kind, rot) in L['mods'].items():
        if kind == 'ladder':
            w, x0, x1 = slot_ladder(0.0, walls=False, along=bool(rot % 2))
        elif kind == 'blocks':
            w, x0, x1 = cube_field(0.0, seed=L['seed'], walls=False)
        elif kind == 'wedges':
            w, x0, x1 = wedge_field(0.0, walls=False)
        elif kind == 'random':
            w, x0, x1 = random_module(L['seed'], x0=0.0, length=0.9, walls=False)
        else:
            continue
        mods.append((t, rot, w, (x0 + x1) / 2.0))
    low = [t for t, (k, _) in L['mods'].items() if k == 'low']

    def local(x, y, t, rot, xc):
        u, v = x - t[0], y - t[1]
        for _ in range(rot):
            u, v = v, -u
        return u + xc, v

    def fn(x, y):
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        h = np.zeros(x.shape)
        for t in low:
            h = np.where((np.abs(x - t[0]) < 0.5) & (np.abs(y - t[1]) < 0.5), -0.13, h)
        for t, rot, w, xc in mods:
            near = (np.abs(x - t[0]) < 0.5) & (np.abs(y - t[1]) < 0.5)
            if near.any():
                u, v = local(x, y, t, rot, xc)
                h = np.where(near, w.fn(u, v), h)
        for t, _ in L['stairs']:
            h = np.where((np.abs(x - t[0]) < 0.45) & (np.abs(y - t[1]) < 0.45), 0.30, h)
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
    i = [t[0] for t in tiles]
    j = [t[1] for t in tiles]
    world = FnWorld(fn, footprint, segs, seed=L['seed'],
                    extent=((min(i) - 2.6, max(i) + 2.6), (min(j) - 2.6, max(j) + 2.6)))
    world.curtains, world.stairs, world.edges = curtains, [tuple(s) for s in L['stairs']], edges
    add_near_zone(world)
    add_occlusion(world)
    return world


def noisy(world, p_miss, p_false, seed):
    import numpy as np
    rng = np.random.default_rng(seed + 55)
    real = world.curtain_detect

    def det(x, y, yaw, **kw):
        out = [] if rng.random() < p_miss else list(real(x, y, yaw))
        if rng.random() < p_false:
            out.append((float(rng.uniform(-0.5, 0.5)), 0.8))
        return out
    world.curtain_detect = det


def run_one(args):
    seed, out_dir, det, force, dur = args
    sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.join(HERE, '..'))
    os.environ.update({'LITE3_EXIT': '1', 'LITE3_FINISH_INSIDE': '1', 'LITE3_JUNCTION_LOOK': '1',
                       'LITE3_ARENA': '3x5', 'LITE3_LADDER_DETECT': '1', 'LITE3_LADDER_ARC': '1',
                       'LITE3_STAIRS_AI': '1', 'LITE3_TERRAIN_SPEED': '1.6',
                       'LITE3_ROOM_ARENA': '1', 'LITE3_SIDE_CROSS': '1'})
    try:
        from sim_l_course import DEFAULT_PKG, simulate
        L = layout(seed, force)
        world = make_world(L, DEFAULT_PKG)
        if det == 'noisy':
            noisy(world, 0.3, 0.1, seed)
        from lite3_tiles.executor import ExecParams
        params = ExecParams(curtain_checks=True, stairs_looks=True, side_cross=True,
                            room_door_look_s=3.0)
        params.side.cases = 'CD'
        out = simulate(world, (0.0, 0.0, 0.0), None, seed=seed, pkg=DEFAULT_PKG, params=params,
                       duration=dur)
    except Exception as e:  # noqa: BLE001
        import traceback
        return {'seed': seed, 'det': det, 'force': force, 'status': f'ERR {e}',
                'tb': traceback.format_exc()[-600:]}
    ex, tm = out['ex'], out['tm']
    log = ex.log
    rooms = [tuple(r) for r in L['rooms']]
    tiles = set(map(tuple, L['tiles']))
    course = tiles - set(rooms)
    visited = set(ex.tile_path) | {t for t, i in tm.tiles.items() if i.visited}
    seen = visited | {t for t, i in tm.tiles.items() if i.kind != 'unknown'}
    vis_c = len(course & seen) / len(course)
    opened = {ekey(*map(tuple, k)) for k in L['opened']}
    leaves = [t for t in course if t != (0, 0) and sum(
        1 for di, dj in NBR if ekey(t, (t[0] + di, t[1] + dj)) in opened) == 1]
    photos = sum(any(re.search(rf'room \({r[0]}, {r[1]}\)', ln) and 'photo' in ln
                     for ln in log) for r in rooms)
    ck = ekey(*map(tuple, L['curtain']))
    exk = ekey(*map(tuple, L['exit']))
    false_c = [k for k, e in tm.edges.items() if e.state == 'curtain' and k not in (ck, exk)]
    entered_rooms = [r for r in rooms if r in visited]
    r = {'seed': seed, 'det': det, 'force': force, 'arena': L['arena'], 'i0': L['i0'],
         'status': out['status'], 't': round(out['t'], 1), 'contact': out['contact'],
         'visited_share': round(vis_c, 2), 'missed': sorted(map(str, course - seen)),
         'unvisited': sorted(map(str, course - visited)), 'leaves': [str(t) for t in leaves],
         'leaves_unvisited': [str(t) for t in leaves if t not in visited],
         'rooms': len(rooms), 'room_photos': photos, 'entered_rooms': len(entered_rooms),
         'curtain': str(ck), 'only_way': L['curtain_only_way'],
         'curtain_state': tm.edge(*ck).state, 'exit_curtain': L['exit_curtain'],
         'exit_state': tm.edge(*exk).state, 'false_curtains': len(false_c),
         'stairs': bool(L['stairs']), 'climbed': any('stairs crossed' in ln or 'CLIMB' in ln
                                                     for ln in ex.done_steps + log[-0:]),
         'checks': sum('[EXEC] CHECK' in ln for ln in log),
         'slat_warn': sum(('turning on the slats' in ln) or ('turns round on the slats' in ln)
                          for ln in log),
         'last': [ln for ln in log if '[MISSION]' in ln][-3:]}
    r['ok'] = (r['status'] == 'EXITED' and vis_c >= 0.99 and photos == len(rooms)
               and not entered_rooms and out['contact'] == 0)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f'{det}_{force}_{seed}.log'), 'w') as f:
            f.write(json.dumps({k: (v if not isinstance(v, dict) else str(v))
                                for k, v in L.items()}, default=str) + '\n')
            keep_map = os.environ.get('LITE3_LOG_MAP') == '1'     # (--map-log)
            f.write('\n'.join(ln for ln in log if keep_map or '[MAP]' not in ln))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None, help="write each run's log into this folder")
    ap.add_argument('--seeds', type=int, nargs='+', default=list(range(1, 9)))
    ap.add_argument('--det', default='perfect')
    ap.add_argument('--force', default='')
    ap.add_argument('--jobs', type=int, default=12)
    ap.add_argument('--dur', type=float, default=900.0)
    ap.add_argument('--layout', action='store_true')
    ap.add_argument('--map-log', action='store_true', help='--out logs keep the [MAP] lines')
    a = ap.parse_args()
    if a.map_log:
        os.environ['LITE3_LOG_MAP'] = '1'
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    if a.layout:
        for s in a.seeds:
            L = layout(s, a.force)
            keys = ('seed', 'arena', 'i0', 'rooms', 'curtain', 'curtain_only_way', 'exit',
                    'exit_curtain', 'stairs')
            print(json.dumps({k: L[k] for k in keys}, default=str),
                  {str(t): k for t, k in L['kinds'].items() if k != 'flat'})
        return
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(run_one, [(s, a.out, a.det, a.force, a.dur) for s in a.seeds]))
    for r in rows:
        print(('ok   ' if r.get('ok') else 'FAIL ') + json.dumps(r, default=str), flush=True)
    print(f"== {sum(bool(r.get('ok')) for r in rows)}/{len(rows)} ok")


if __name__ == '__main__':
    main()
