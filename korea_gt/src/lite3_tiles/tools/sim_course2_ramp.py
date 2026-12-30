#!/usr/bin/env python3
"""
Course 2 as on 20 Nov (V14-V17, M8) in the terrain teammate's simulator: a ladder after a ramp.

  python3 sim_course2_ramp.py [--seeds 1 2 3 4] [--jobs 4] [--modes explore goal]
  python3 sim_course2_ramp.py --one explore [--seed 1]            # one run, full log

The layout the robot mapped in V14-V17 (start-tile coordinates, +i ahead, +j left):

    (-1, 2) flat   (0, 2) blocks
                   (0, 1) flat        (1, 1) LADDER, slots along i
                   (0, 0) START       (1, 0) ramps (crossed wedges)

  open: (0,0)-(1,0), (1,0)-(1,1), (1,1)-(0,1), (0,1)-(0,2), (0,2)-(-1,2); walls elsewhere.

--props-room (M8): (0, 2) is a scene room full of props (they read as blocks), its only way in
from (0, 1); the course goes on from (0, 1) to (-1, 1) instead (a flat tile). Pass also: the room
photographed from (0, 1), never entered.

The robot crosses the ramp tile, turns left on it, and meets the ladder across its slots
(case C) with a left turn after it onto (0, 1). On the robot (V14, V15, V17) it walked onto
the ladder and turned on the slats: FAST-LIO lost, a roll of -55 deg in V14. The settings are
V17's: side_cross, ladder_detect (cases CD), ladder_arc, terrain_speed 1.6, module turns in
one phase. Pass: EXPLORED / ARRIVED, no turn on the ladder tile, no goal ending on it
(stop_on_ladder), no wall contact.

--curtain (21 Nov V58, with --props-room): the way on (0, 1)-(-1, 1) is the exit curtain, read
as a wall by the lidar (no curtain detector on the robot, so no curtain checks), named by hand
(curtain_last): explore ends EXITED through it, once nothing is left. Pass also: no photos of
(0, 1) (the start room's wall, the curtain and a wall read for a moment made it a 'room' in V58).
--find-curtain (21 Nov, with --props-room): the same exit curtain, but NOT named by hand (the
competition: no curtain_last): the fake YOLO detector (sim_random) answers, arena 2 x 3; the
mission finds it (a free check, else the end-of-run exit search on the boundary), crosses it
with the push check and stops on the far side. Pass also: EXITED, the curtain found.
--miss-free (with --find-curtain): the fake detector misses every free check (answers only
while the robot faces a wall it went to check): found by the exit search itself.
--late-ladder (V58): the ladder is identified only once the robot stands on the ramp tile (1, 0)
and turns there (LITE3_SIM_LATE_KIND), the explore goal already set.
--low-floor (V57 / V61): (0, 1) beside the ladder is a low tile (13 cm down), the map reads it
'uneven', the identifier flat; --no-arc: the ladder without the arc (the CROSS onto it, then
the step off it: SideOff onto the low tile, never a turn on the slats). Pass also: no 'turning
on the slats' line (slat_warn).

MODE: explore (as the course run), goal (to (-1, 2)).
CONFIG: before (20 Nov as run: neither below), side (SideCross from the ramp tile + the step
off the ladder), stepoff (only the step off the ladder: forward onto it, sideways off).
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
LADDER = (1, 1)
TILES = ((0, 0), (1, 0), (1, 1), (0, 1), (0, 2), (-1, 2))
OPEN = (((0, 0), (1, 0)), ((1, 0), (1, 1)), ((1, 1), (0, 1)), ((0, 1), (0, 2)),
        ((0, 2), (-1, 2)))
# M8: (0, 2) a room of props, (-1, 1) the way on
TILES_ROOM = ((0, 0), (1, 0), (1, 1), (0, 1), (0, 2), (-1, 1))
OPEN_ROOM = (((0, 0), (1, 0)), ((1, 0), (1, 1)), ((1, 1), (0, 1)), ((0, 1), (0, 2)),
             ((0, 1), (-1, 1)))
NBR = ((1, 0), (-1, 0), (0, 1), (0, -1))
ENV = {'LITE3_LADDER_DETECT': '1', 'LITE3_LADDER_ARC': '1', 'LITE3_TERRAIN_SPEED': '1.6'}


def ekey(a, b):
    return (a, b) if a <= b else (b, a)


CURTAIN = ((0, 1), (-1, 1))         # --curtain: the exit curtain (V58), x = -0.5


def make_world(pkg=DEFAULT_PKG, seed=0, occlusion=True, props_room=False, curtain=False,
               low_floor=False):
    add_paths(pkg)
    import numpy as np
    from sim_helpers import cube_field, FnWorld, slot_ladder, wedge_field
    from sim_random import add_near_zone, add_occlusion
    tiles, opens = (TILES_ROOM, OPEN_ROOM) if props_room else (TILES, OPEN)
    opened = {ekey(a, b) for a, b in opens}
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
    w, x0, x1 = wedge_field(0.0, walls=False)
    mods.append(((1, 0), w, (x0 + x1) / 2.0))
    w, x0, x1 = slot_ladder(0.0, along=True, length=0.9, walls=False)    # slots along +x (i)
    mods.append((LADDER, w, (x0 + x1) / 2.0))
    w, x0, x1 = cube_field(0.0, seed=seed, walls=False)
    mods.append(((0, 2), w, (x0 + x1) / 2.0))

    def fn(x, y):
        h = np.zeros(np.broadcast(x, y).shape)
        if low_floor:                                   # (0, 1) 13 cm down (V57 / V61)
            h = np.where((np.abs(x) < 0.5) & (np.abs(y - 1.0) < 0.5), -0.13, h)
        for t, w, xc in mods:
            near = (np.abs(x - t[0]) < 0.5) & (np.abs(y - t[1]) < 0.5)
            if near.any():
                h = np.where(near, w.fn(x - t[0] + xc, y - t[1]), h)
        return h

    def footprint(x, y):
        on = np.zeros(np.broadcast(x, y).shape, dtype=bool)
        for t, w, xc in mods:
            near = (np.abs(x - t[0]) < 0.5) & (np.abs(y - t[1]) < 0.5)
            if near.any():
                on |= near & w.footprint(x - t[0] + xc, y - t[1])
        return on
    world = FnWorld(fn, footprint, segs, seed=seed, extent=((-2.1, 2.6), (-1.1, 3.1)))
    world.curtains, world.stairs, world.edges = [], [], edges
    if curtain:
        world.curtains = [(ekey(*CURTAIN), (-0.5, 0.5, -0.5, 1.5))]
    add_near_zone(world)
    if occlusion:
        add_occlusion(world)
    return world


CONFIGS = {'before': (False, False), 'side': (True, True), 'stepoff': (False, True)}


def run_one(mode, seed=1, pkg=DEFAULT_PKG, duration=300.0, keep_log=False, config='stepoff',
            props_room=False, door_look=3.0, curtain=False, late_ladder=False,
            low_floor=False, no_arc=False, find_curtain=False, miss_free=False):
    os.environ.update(ENV)
    find_curtain = find_curtain and props_room and mode == 'explore'
    if find_curtain:
        os.environ['LITE3_ARENA'] = '2x3'
    else:
        os.environ.pop('LITE3_ARENA', None)
    if no_arc:
        os.environ['LITE3_LADDER_ARC'] = '0'
    if late_ladder:
        os.environ['LITE3_SIM_LATE_KIND'] = '1,1@1,0'
    else:
        os.environ.pop('LITE3_SIM_LATE_KIND', None)
    from dataclasses import replace
    from lite3_tiles.executor import ExecParams
    curtain = curtain and props_room and mode == 'explore'   # (goal mode: the goal beyond it)
    world = make_world(pkg, seed=seed, props_room=props_room, curtain=curtain or find_curtain,
                       low_floor=low_floor)
    if find_curtain and miss_free:
        from sim_curtain_course import fake_detector
        fake_detector(world, 'miss_free')
    from_module, step_off = CONFIGS[config]
    params = ExecParams(curtain_checks=not curtain, stairs_looks=True, side_cross=True,
                        side_from_module=from_module, ladder_step_off=step_off,
                        room_door_look_s=door_look,
                        curtain_last=(CURTAIN,) if curtain else ())
    params.side.cases = 'CD'
    params = replace(params, steps=replace(params.steps, turn_uneven=replace(
        params.steps.turn_uneven, phases=1)))
    goal = None if mode == 'explore' else ((-1, 1) if props_room else (-1, 2))
    out = simulate(world, (0.0, 0.0, 0.0), goal, seed=seed, pkg=pkg, params=params,
                   duration=duration)
    log = out['ex'].log
    steps = list(out['ex'].done_steps)
    turns = sum(1 for s in steps if s == f'TURN->{LADDER}')
    routine = '+'.join(k.split()[0] for k in ('SIDE over', 'ARC over', 'SIDEOFF sideways')
                       if any(k in ln for ln in log)) or None
    tilt_stops = sum('deg on the module: stop' in ln for ln in log)     # SideCross's stop
    slat_warn = sum('turning on the slats' in ln or 'turns round on the slats' in ln
                    for ln in log)
    r = {'mode': mode, 'config': config, 'seed': seed, 'status': out['status'],
         't': round(out['t'], 1),
         'contact': out['contact'], 'ladder_turns': turns, 'routine': routine,
         'tilt_stops': tilt_stops, 'slat_warn': slat_warn,
         'steps': steps}
    ok = (out['status'] in ('EXPLORED', 'ARRIVED', 'EXITED') and turns == 0
          and not out['contact'] and not tilt_stops and not slat_warn)
    if curtain or find_curtain:
        ok = ok and out['status'] == 'EXITED'
    if find_curtain:
        r['found'] = out['tm'].edge(*CURTAIN).state == 'curtain' and any(
            'CURTAIN (camera' in ln for ln in log)
        r['exit_search'] = sum('exit search' in ln for ln in log)
        ok = ok and r['found'] and (r['exit_search'] > 0 or not miss_free)
    # goals reached on the ladder (V58: the explore goal was the ladder, no arc, a stop on it)
    r['stop_on_ladder'] = sum(1 for g, st in out['ex'].goals if g == LADDER)
    ok = ok and not r['stop_on_ladder']
    if props_room:
        r['room_photos'] = any('room (0, 2): photos from (0, 1)' in ln for ln in log)
        r['entered_room'] = any(st.endswith('->(0, 2)') for st in steps)
        r['photos_01'] = any('room (0, 1): photos from' in ln for ln in log)
        if mode == 'explore':
            ok = ok and r['room_photos'] and not r['entered_room'] and not r['photos_01']
    r['ok'] = ok
    if keep_log:
        r['log'] = log
    return r


def _job(args):
    try:
        return run_one(args[0], seed=args[1], config=args[2], props_room=args[3],
                       door_look=args[4], curtain=args[5], late_ladder=args[6],
                       low_floor=args[7], no_arc=args[8], find_curtain=args[9],
                       miss_free=args[10])
    except Exception as e:  # noqa: BLE001
        return {'mode': args[0], 'seed': args[1], 'config': args[2], 'ok': False,
                'status': f'{type(e).__name__}: {e}'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--one', metavar='MODE')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4])
    ap.add_argument('--modes', nargs='+', default=['explore', 'goal'])
    ap.add_argument('--configs', nargs='+', default=['stepoff'], choices=list(CONFIGS))
    ap.add_argument('--config', default='stepoff', choices=list(CONFIGS))
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--props-room', action='store_true', help='M8: (0, 2) a room of props')
    ap.add_argument('--door-look', type=float, default=3.0, help='room_door_look_s (0: off)')
    ap.add_argument('--curtain', action='store_true',
                    help='V58: (0, 1)-(-1, 1) the exit curtain (curtain_last, read as a wall)')
    ap.add_argument('--late-ladder', action='store_true',
                    help='V58: the ladder identified only during the turn on (1, 0)')
    ap.add_argument('--low-floor', action='store_true',
                    help='V57 / V61: (0, 1) a low tile (13 cm down), read uneven')
    ap.add_argument('--no-arc', action='store_true', help='no arc over the ladder')
    ap.add_argument('--find-curtain', action='store_true',
                    help='21 Nov: the exit curtain not named, found by the camera (arena 2x3)')
    ap.add_argument('--miss-free', action='store_true',
                    help='with --find-curtain: the fake detector misses the free checks')
    a = ap.parse_args()
    if a.one:
        r = run_one(a.one, seed=a.seed, keep_log=True, config=a.config,
                    props_room=a.props_room, door_look=a.door_look, curtain=a.curtain,
                    late_ladder=a.late_ladder, low_floor=a.low_floor, no_arc=a.no_arc,
                    find_curtain=a.find_curtain, miss_free=a.miss_free)
        for ln in r.pop('log'):
            if '[NODE]' not in ln and '[MAP]' not in ln:
                print(ln)
        print(json.dumps(r))
        return
    rows = []
    with ProcessPoolExecutor(a.jobs) as pool:
        for r in pool.map(_job, [(m, s, c, a.props_room, a.door_look, a.curtain,
                                  a.late_ladder, a.low_floor, a.no_arc, a.find_curtain,
                                  a.miss_free) for c in a.configs
                                 for m in a.modes for s in a.seeds]):
            rows.append(r)
            print(('ok   ' if r.get('ok') else 'FAIL ') + json.dumps(
                {k: r.get(k) for k in ('config', 'mode', 'seed', 'status', 't', 'contact',
                                       'ladder_turns', 'routine', 'tilt_stops', 'slat_warn',
                                       'room_photos', 'entered_room', 'photos_01',
                                       'stop_on_ladder', 'found', 'exit_search')
                 if k in r or k not in ('found', 'exit_search')}), flush=True)
    print(f"\n== {sum(bool(r.get('ok')) for r in rows)}/{len(rows)} ok")


if __name__ == '__main__':
    main()
