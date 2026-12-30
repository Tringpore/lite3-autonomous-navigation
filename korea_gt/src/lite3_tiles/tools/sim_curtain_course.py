#!/usr/bin/env python3
"""
A 3 x 5 competition-like course with a curtain INSIDE it, found by the camera (21 Nov).

  python3 sim_curtain_course.py [--seeds 1 2 3 4] [--cases free miss_free false_wall]
  python3 sim_curtain_course.py --one free [--seed 1]                 # one run, full log

The layout from the user's discussion (start (0, 0) bottom right facing +i; +i ahead, +j left),
1 x 1 m tiles, 0.6 m walls:

    j=4  (0, 4) floor <- (1, 4) STAIRS <- (2, 4) floor      the stairs climbed from (2, 4)
         exit to (-1, 4)                     ^              facing -i, down onto (0, 4)
    j=3  (0, 3) ROOM B -- (1, 3) blocks -- (2, 3) floor
                                             | CURTAIN (2, 2)-(2, 3)
    j=2  (0, 2) low floor - (1, 2) floor -- (2, 2) floor
    j=1  (0, 1) ROOM A -- (1, 1) floor --- (2, 1) slopes
    j=0  (0, 0) START ---- (1, 0) ladder -- (2, 0) floor

  walls: (1, 2)-(1, 3), (0, 2)-(0, 3), the rooms' walls (A: way in from (1, 1); B: from
  (1, 3)), the stairs' side walls, (1, 0)-(1, 1), the outer boundary; the exit (0, 4)-(-1, 4)
  an open doorway onto the lab floor. (0, 2) is 13 cm low (it reads 'uneven' on the map).

The curtain is hanging fabric (sim_random.add_occlusion: the lidar reads it as a wall and it
hides what is behind it, pushed aside within 0.3 m). No curtain_last: the robot has to find it
with the (fake) YOLO detector, as in the competition (arena 3 x 5, 'explore exit',
finish_inside, junction looks, ladder_detect, the arc, AI stairs, terrain_speed 1.6).
The fake detector answers with the bearing of each curtain in the camera's field (35 deg each
side, 3 m, not hidden by a wall), confidence 0.9. CASES:
  free        it sees what is in view: the curtain is found by a free check (a stop anyway)
  miss_free   it misses every free check (answers only while the mission faces a wall it went
              to, Mission.looking): the curtain is found by the targeted check
  false_wall  as free, plus a false detection on the real wall (1, 2)-(1, 3) whenever that wall
              is in view; the walls are solid (a push into one does not go through): the
              crossing's proof backs off, the edge is a wall again, the run goes on
Pass: EXITED, the curtain found and crossed, both rooms photographed, the stairs climbed, no
turn on the ladder, no wall contact (false_wall: the wall bumps only in the failed push).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
from sim_l_course import add_paths, DEFAULT_PKG, simulate  # noqa: E402

WALL_H = 0.6
NBR = ((1, 0), (-1, 0), (0, 1), (0, -1))
TILES = {(0, 0): 'flat', (1, 0): 'ladder', (2, 0): 'flat', (2, 1): 'wedges', (2, 2): 'flat',
         (2, 3): 'flat', (2, 4): 'flat', (1, 1): 'flat', (1, 2): 'flat', (0, 1): 'flat',
         (0, 2): 'flat', (1, 3): 'blocks', (0, 3): 'flat', (1, 4): 'stairs', (0, 4): 'flat'}
LOW = {(0, 2): 0.13}
OPEN = (((0, 0), (1, 0)), ((1, 0), (2, 0)), ((2, 0), (2, 1)), ((2, 1), (2, 2)),
        ((2, 1), (1, 1)), ((1, 1), (1, 2)), ((1, 1), (0, 1)), ((2, 2), (1, 2)),
        ((1, 2), (0, 2)), ((2, 2), (2, 3)), ((2, 3), (2, 4)), ((2, 3), (1, 3)),
        ((1, 3), (0, 3)), ((2, 4), (1, 4)), ((1, 4), (0, 4)), ((0, 4), (-1, 4)))
CURTAIN = ((2, 2), (2, 3))
FALSE_WALL = ((1, 2), (1, 3))
ROT = {(2, 1): 1}                       # the slopes crossed along +j
STAIRS = (((1, 4), (1, 0)),)            # climbed along -i, from (2, 4) to (0, 4)
ROOMS = ((0, 1), (0, 3))
LADDER = (1, 0)
CASES = ('free', 'miss_free', 'false_wall')


def ekey(a, b):
    return (a, b) if a <= b else (b, a)


def _seg(t, di, dj):
    if di:
        x = t[0] + di * 0.5
        return (x, t[1] - 0.5), (x, t[1] + 0.5)
    y = t[1] + dj * 0.5
    return (t[0] - 0.5, y), (t[0] + 0.5, y)


def make_world(case='free', pkg=DEFAULT_PKG, seed=0):
    add_paths(pkg)
    import numpy as np
    from sim_helpers import cube_field, FnWorld, slot_ladder, wedge_field
    from sim_random import add_near_zone, add_occlusion
    opened = {ekey(a, b) for a, b in OPEN}
    edges, segs, curtains = {}, [], []
    for t in TILES:
        for di, dj in NBR:
            n = (t[0] + di, t[1] + dj)
            k = ekey(t, n)
            if k in edges:
                continue
            a, b = _seg(t, di, dj)
            if k in opened:
                edges[k] = 'open'
                if k == ekey(*CURTAIN):
                    curtains.append((k, (a[0], a[1], b[0], b[1])))
            else:
                edges[k] = 'wall'
                segs.append((a[0], a[1], b[0], b[1], WALL_H))
    mods = []
    for t, kind in TILES.items():
        if kind == 'ladder':
            w, x0, x1 = slot_ladder(0.0, walls=False)              # slots across +i
        elif kind == 'blocks':
            w, x0, x1 = cube_field(0.0, seed=seed, walls=False)
        elif kind == 'wedges':
            w, x0, x1 = wedge_field(0.0, walls=False)
        else:
            continue
        mods.append((t, ROT.get(t, 0), w, (x0 + x1) / 2.0))

    def local(x, y, t, rot, xc):
        u, v = x - t[0], y - t[1]
        for _ in range(rot):
            u, v = v, -u
        return u + xc, v

    def fn(x, y):
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        h = np.zeros(x.shape)
        for t, d in LOW.items():
            h = np.where((np.abs(x - t[0]) < 0.5) & (np.abs(y - t[1]) < 0.5), -d, h)
        for t, rot, w, xc in mods:
            near = (np.abs(x - t[0]) < 0.5) & (np.abs(y - t[1]) < 0.5)
            if near.any():
                u, v = local(x, y, t, rot, xc)
                h = np.where(near, w.fn(u, v), h)
        for t, _ in STAIRS:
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
    world = FnWorld(fn, footprint, segs, seed=seed, extent=((-2.6, 3.6), (-1.6, 5.6)))
    world.curtains, world.stairs, world.edges = curtains, list(STAIRS), edges
    add_near_zone(world)
    add_occlusion(world)
    fake_detector(world, case)
    return world


def fake_detector(world, case, fov_deg=35.0, range_m=3.0):
    """Wrap the simulator's curtain detector for the CASES (see the module doc)."""
    real = world.curtain_detect
    world.asks = {'free': 0, 'targeted': 0, 'false': 0}
    (fx0, fy0), (fx1, fy1) = _seg(FALSE_WALL[0], FALSE_WALL[1][0] - FALSE_WALL[0][0],
                                  FALSE_WALL[1][1] - FALSE_WALL[0][1])

    def detect(x, y, yaw):
        m = getattr(world, 'mission', None)
        ex = getattr(m, 'ex', None)
        targeted = bool(m is not None and m.looking and ex is not None
                        and ex.curtain_target in getattr(ex.routine, 'targeted', ()))
        world.asks['targeted' if targeted else 'free'] += 1
        if case == 'miss_free' and not targeted:
            return []
        out = list(real(x, y, yaw, fov_deg=fov_deg, range_m=range_m))
        if case == 'false_wall':
            cx, cy = x + 0.25 * math.cos(yaw), y + 0.25 * math.sin(yaw)   # the camera
            depth = world.wall_depth(cx, cy)
            bins = len(depth)
            mx, my = (fx0 + fx1) / 2.0, (fy0 + fy1) / 2.0
            d = math.hypot(mx - cx, my - cy)
            rel = math.atan2(my - cy, mx - cx)
            b = math.atan2(math.sin(rel - yaw), math.cos(rel - yaw))
            k = int((rel + math.pi) / (2.0 * math.pi) * bins) % bins
            if d <= range_m and abs(b) <= math.radians(fov_deg) and depth[k] >= d - 0.05:
                rb = math.atan2(my - y, mx - x)         # from the body, as the detector
                out.append((math.atan2(math.sin(rb - yaw), math.cos(rb - yaw)), 0.9,
                            math.hypot(mx - x, my - y)))
                world.asks['false'] += 1
        return out
    world.curtain_detect = detect
    if case == 'false_wall':
        world.solid_walls = True


ENV = {'LITE3_EXIT': '1', 'LITE3_FINISH_INSIDE': '1', 'LITE3_JUNCTION_LOOK': '1',
       'LITE3_ARENA': '3x5', 'LITE3_LADDER_DETECT': '1', 'LITE3_LADDER_ARC': '1',
       'LITE3_STAIRS_AI': '1', 'LITE3_TERRAIN_SPEED': '1.6', 'LITE3_ROOM_ARENA': '1'}


def _how_found(log, key):
    """Return 'free' / 'targeted' / None: which check found the curtain on `key`."""
    last = None
    for ln in log:
        if 'CHECK:' in ln:
            last = 'targeted' if '(targeted)' in ln else 'free'
        if f'edge {key}: CURTAIN' in ln:
            return last
    return None


def run_one(case='free', seed=1, pkg=DEFAULT_PKG, duration=900.0, keep_log=False):
    for k, v in ENV.items():
        os.environ.setdefault(k, v)
    from lite3_tiles.executor import ExecParams
    world = make_world(case, pkg, seed=seed)
    params = ExecParams(curtain_checks=True, stairs_looks=True, side_cross=True,
                        room_door_look_s=3.0)
    params.side.cases = 'CD'
    out = simulate(world, (0.0, 0.0, 0.0), None, seed=seed, pkg=pkg, params=params,
                   duration=duration)
    ex, tm = out['ex'], out['tm']
    log = ex.log
    steps = list(ex.done_steps)
    key = ekey(*CURTAIN)
    checks = [ln for ln in log if '[EXEC] CHECK:' in ln]
    # time the checks stood: from each 'CHECK:' to the routine's end (the next EXEC line)
    t_check = 0.0
    for i, ln in enumerate(log):
        if '[EXEC] CHECK:' not in ln:
            continue
        t0 = float(ln.split()[0])
        for ln2 in log[i + 1:]:
            if '[EXEC]' in ln2 and 'CHECK' not in ln2 and 'photo for' not in ln2 \
                    and 'frame ' not in ln2:
                t_check += float(ln2.split()[0]) - t0
                break
    r = {'case': case, 'seed': seed, 'status': out['status'], 't': round(out['t'], 1),
         'contact': out['contact'], 'bumps': getattr(world, 'bumps', 0),
         'ladder_turns': sum(1 for s in steps if s == f'TURN->{LADDER}'),
         'curtain': tm.edge(*CURTAIN).state, 'found_by': _how_found(log, key),
         'crossed': (2, 3) in ex.tile_path,
         'rooms': sum(any(re.search(rf'room \({rm[0]}, {rm[1]}\): photos done', ln)
                          for ln in log) for rm in ROOMS),
         'stairs': sum('stairs crossed' in ln for ln in log),
         'checks': len(checks), 'check_s': round(t_check, 1), 'asks': dict(world.asks),
         'not_curtain': sum('is NOT a curtain' in ln for ln in log),
         'false_wall': tm.edge(*FALSE_WALL).state}
    r['ok'] = (r['status'] == 'EXITED' and r['curtain'] == 'curtain' and r['crossed']
               and r['rooms'] == len(ROOMS) and r['stairs'] > 0 and not r['ladder_turns']
               and not r['contact'])
    if case == 'miss_free':
        r['ok'] = r['ok'] and r['found_by'] == 'targeted'
    if case == 'false_wall':
        r['ok'] = r['ok'] and r['not_curtain'] >= 1 and r['false_wall'] == 'wall'
    if keep_log:
        r['log'] = log
    return r


def _job(a):
    try:
        return run_one(*a)
    except Exception as e:  # noqa: BLE001
        import traceback
        return {'case': a[0], 'seed': a[1], 'status': f'{type(e).__name__}: {e}',
                'tb': traceback.format_exc()[-800:]}


KEYS = ('case', 'seed', 'status', 't', 'contact', 'bumps', 'ladder_turns', 'curtain',
        'found_by', 'crossed', 'rooms', 'stairs', 'checks', 'check_s', 'asks', 'not_curtain',
        'false_wall', 'ok')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--one', metavar='CASE', choices=CASES)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4])
    ap.add_argument('--cases', nargs='+', default=list(CASES), choices=CASES)
    ap.add_argument('--jobs', type=int, default=12)
    a = ap.parse_args()
    if a.one:
        r = run_one(a.one, a.seed, keep_log=True)
        for ln in r.pop('log'):
            if '[MAP]' not in ln and '[NODE]' not in ln:
                print(ln)
        print(json.dumps({k: r.get(k) for k in KEYS}))
        return
    rows = []
    with ProcessPoolExecutor(a.jobs) as pool:
        for r in pool.map(_job, [(c, s) for c in a.cases for s in a.seeds]):
            rows.append(r)
            print(('ok   ' if r.get('ok') else 'FAIL ')
                  + json.dumps({k: r.get(k) for k in KEYS + ('tb',) if k in r}), flush=True)
    print(f"\n== {sum(bool(r.get('ok')) for r in rows)}/{len(rows)} ok")


if __name__ == '__main__':
    main()
