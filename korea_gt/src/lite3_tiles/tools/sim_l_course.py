#!/usr/bin/env python3
"""
The tile executor driving the terrain teammate's node in their simulator (laptop, no ROS).

  python3 sim_l_course.py [--terrain-pkg PATH] [--goal 1 3] [--seed 1] [--png out.png]

Uses lite3_uneven_terrain's test simulator (test/sim_helpers.py, branch mark_terrain): the
L-shaped course of the manual_1 bag (approach corridor along +x, the slotted ladder in the
corner with the end wall ahead, the course turning left over the crossed wedges and the block
field). Per 50 ms tick, as on the robot:
  sim robot -> pose, IMU, lidar scan -> elevation map -> terrain node (pipeline) -> class map
  -> tile map (every 0.5 s) -> executor -> /cmd_vel_nav -> terrain node -> sim robot.
The robot starts square on a tile centre 0.5 m before the ladder, so the ladder corner is tile
(1, 0). Pass: ARRIVED at the goal tile, no wall contact, one rugged zone.

--terrain-pkg: the lite3_uneven_terrain package directory (default: the one next to this
package, korea_gt/src/lite3_uneven_terrain).
"""

import argparse
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_SRC = os.path.abspath(os.path.join(HERE, '..', '..'))
DEFAULT_PKG = os.path.join(REPO_SRC, 'lite3_uneven_terrain')     # same branch (mark_terrain)


def add_paths(pkg: str):
    src = os.path.dirname(pkg)
    for p in (pkg, os.path.join(pkg, 'test'), os.path.join(src, 'lite3_elevation_mapper'),
              os.path.join(src, 'lite3_step_detector'), os.path.join(src, 'lite3_climb'),
              os.path.join(HERE, '..')):
        if p not in sys.path:
            sys.path.insert(0, p)


def run(goal=(1, 3), seed=1, pkg=DEFAULT_PKG, duration=300.0, start_x=-0.035):
    add_paths(pkg)
    from sim_helpers import l_course
    world, _, modules = l_course()
    out = simulate(world, (start_x, 0.0, 0.0), goal, seed=seed, pkg=pkg, duration=duration)
    out['modules'] = modules
    return out


def simulate(world, start, goal, seed=1, pkg=DEFAULT_PKG, duration=300.0, params=None,
             snap=True, start_room=True, teleop=None):
    """
    Run the tile mission (goal tile, or exploration if goal is None) on any sim world.

    start: (x, y, yaw) of the robot = tile (0, 0) of the grid. Returns a dict: status, t,
    node states, wall-contact ticks, the mission ('ex'), the tile map, the trace.
    start_room: the start tile's left, right and back edges are virtual walls, as
    tile_executor start_room:=true; False: only the back one (close_behind, as before).
    teleop: stops driven by hand, as at the competition (22 Nov: a stop, teleop at a penalty,
    then 'explore' again on the same map), a list of dicts, each once, in order:
      at    s: not before this time; on: tile: only once the mission stands on it (optional)
      path  tiles to drive through by hand (their centres, 0.4 m/s), [] for none; or
            path(mission, tile_map, tile under the robot) -> tiles, or (tiles, {'yaw': ...,
            'off': ...}), called at the stop
      yaw   deg of the grid at the end (None: as driven); off: (dx, dy) m off the last centre
      wait  s still before the new command (default 2.0)
      on_end  True: also once the mission has ended (FAILED / EXPLORED ...), then resumed
    as tile_executor: the stop (zero speed, the terrain node idle, the map kept up), the tiles
    the robot is on while stopped, then the resume (resume_pose / resume_flat / resume_terrain
    and Mission(resume=...)). Wall contact while driven by hand is counted apart
    ('hand_contact'); out['teleops']: one dict per stop.
    """
    add_paths(pkg)
    import numpy as np
    from lite3_uneven_terrain.common import Cmd as NodeCmd, TerrainClass
    from lite3_uneven_terrain.params import Params
    from sim_helpers import body_hits_wall, Episode, SimRobot

    from lite3_tiles.executor import ExecObs, roller_crossing
    from lite3_tiles.curtains import MapFreeze
    from lite3_tiles.grid_fit import GridSnap
    from lite3_tiles.mission import (feet_on_terrain, hand_tile, Mission, resume_flat,
                                     resume_pose, resume_terrain, terrain_idle, terrain_push)
    from lite3_tiles.routines import RUNNING
    from lite3_tiles.tiles import ClassGrid, stairs_tile, TileGrid, TileMap

    p = Params()
    p.ground.max_below_feet = 0.05             # as uneven_terrain.yaml (runs start on the floor)
    # LITE3_MAX_BELOW_FEET: tiles.launch.py sets 0.10; the robot's standing height varies
    # (0.31-0.34 m implied on 20 Nov), so a first estimate 13 cm below may pass on the robot
    if os.environ.get('LITE3_MAX_BELOW_FEET'):
        p.ground.max_below_feet = float(os.environ['LITE3_MAX_BELOW_FEET'])
    # LITE3_RELEVEL_RADIUS: the terrain node's ground.relevel_radius (default 0.6; to try others)
    if os.environ.get('LITE3_RELEVEL_RADIUS'):
        p.ground.relevel_radius = float(os.environ['LITE3_RELEVEL_RADIUS'])
    # LITE3_RELEVEL_SHARE_HINT: ground.relevel_share_hint (tiles.launch.py relevel_share_hint)
    if os.environ.get('LITE3_RELEVEL_SHARE_HINT'):
        p.ground.relevel_share_hint = float(os.environ['LITE3_RELEVEL_SHARE_HINT'])
    # LITE3_CONTACT_LENGTH=0.61: count wall contact with this body length (comparing branches
    # whose robot.body_length differ); the terrain node keeps its own.
    contact_len = float(os.environ.get('LITE3_CONTACT_LENGTH', '0') or 0)
    # LITE3_TERRAIN_SPEED=1.3: as tile_executor terrain_speed:=1.3 (terrain_speed.py)
    from lite3_tiles import terrain_speed
    speed = terrain_speed.clamp(os.environ.get('LITE3_TERRAIN_SPEED', '1.0'))
    terrain_speed.apply_terrain(p, speed)
    if speed != 1.0:
        from lite3_tiles.executor import ExecParams
        params = terrain_speed.apply_exec(params or ExecParams(), speed)
    sx, sy, syaw = start
    robot = SimRobot(sx, sy, syaw, p, seed=seed)
    if getattr(world, 'solid_walls', False):
        # world.solid_walls (sim_curtain_course --false-wall): the walls stop the robot (a
        # step that would overlap one more than before is not taken; counted in world.bumps),
        # so a push into a wall the camera took for a curtain does not go through it.
        step0 = robot.step
        world.bumps = 0

        def solid_step(cmd, dt_, step0=step0):
            x0, y0, yaw0 = robot.x, robot.y, robot.yaw
            was = body_hits_wall(world, robot)
            step0(cmd, dt_)
            if not was and body_hits_wall(world, robot):
                robot.x, robot.y, robot.yaw = x0, y0, yaw0
                world.bumps += 1
        robot.step = solid_step
    ep = Episode(world, robot, (sx, sy), p, planner_on=False)
    ep.prime()
    pipe = ep.pipe
    # LITE3_SIM_REFUSE=x0,x1,y0,y1,yaw: the terrain node reads a wall at the front feet
    # (0.35 m) while the robot's centre is in that box, facing within 45 deg of yaw (18 Nov
    # D1: off the ladder onto the floor tile it read one there three times, cells round the
    # robot it could not see). Its tile map is not touched; the executor's push through (node
    # in pass-through) is what gets past it. D1's edge in sim_lowfloor: 0.45,1.3,0.6,1.4,180.
    refuse = os.environ.get('LITE3_SIM_REFUSE')
    if refuse:
        rx0, rx1, ry0, ry1, ryaw = (float(v) for v in refuse.split(','))
        real_wall = pipe._wall_ahead

        def phantom_wall(a, geom, x, y, yaw, *args, **kw):
            w = real_wall(a, geom, x, y, yaw, *args, **kw)
            if rx0 <= robot.x <= rx1 and ry0 <= robot.y <= ry1 \
                    and math.cos(robot.yaw - math.radians(ryaw)) > math.cos(math.pi / 4):
                return 0.35 if w is None else min(w, 0.35)
            return w
        pipe._wall_ahead = phantom_wall
    # (LITE3_ARC_FROM_MODULE=0: as arc_from_module:=false; on by default since 21 Nov)
    if os.environ.get('LITE3_LADDER_ARC', '0') == '1':   # as tile_executor ladder_arc:=true
        from dataclasses import replace
        from lite3_tiles.executor import ExecParams
        params = replace(params or ExecParams(), ladder_arc=True,
                         arc_from_module=os.environ.get('LITE3_ARC_FROM_MODULE', '1') != '0')
    if os.environ.get('LITE3_SIDE_MIN_GAP'):    # as side_min_gap:= (SideCross and SideOff)
        from dataclasses import replace
        from lite3_tiles.executor import ExecParams
        params = params or ExecParams()
        params = replace(params, side=replace(params.side,
                                              min_gap=float(os.environ['LITE3_SIDE_MIN_GAP'])))
    if os.environ.get('LITE3_ARC_DOOR_LINEUP', '0') == '1':   # as arc_door_lineup:=true
        from dataclasses import replace
        from lite3_tiles.executor import ExecParams
        params = params or ExecParams()
        params = replace(params, arc=replace(params.arc, door_lineup=True))
    # LITE3_JUNCTION_LOOK=1 / LITE3_FINISH_INSIDE=1 / LITE3_ARENA=3x5: as tile_executor's
    # junction_look / finish_inside / arena; LITE3_EXIT=1: 'explore exit' (20 Nov).
    env_flags = {k: os.environ.get(e, '0') == '1' for k, e in (
        ('junction_look', 'LITE3_JUNCTION_LOOK'), ('finish_inside', 'LITE3_FINISH_INSIDE'))}
    arena_s = os.environ.get('LITE3_ARENA', '')
    if any(env_flags.values()) or arena_s:
        from dataclasses import replace
        from lite3_tiles.executor import ExecParams
        extra = {k: v for k, v in env_flags.items() if v}
        if arena_s:
            extra['arena'] = tuple(int(v) for v in arena_s.lower().split('x'))
        params = replace(params or ExecParams(), **extra)
    if os.environ.get('LITE3_LADDER_SIDE_ALWAYS', '0') == '1':   # as ladder_side_always:=true
        from dataclasses import replace
        from lite3_tiles.executor import ExecParams
        params = replace(params or ExecParams(), ladder_side_always=True)
    # LITE3_ROLLER_DETECT=0 (on by default) / LITE3_ROLLER_STRATEGY=forward|side_in|side_off:
    # as tile_executor's
    # roller_detect:=true / roller_strategy (22 Nov, docs/PLAN_roller.md; the identifier on
    # too, as ladder_detect:=true, the robot's default)
    # (on by default, 22 Nov: with the identifier, as on the robot, where roller_detect needs
    # ladder_detect; LITE3_ROLLER_DETECT=1 switches the identifier on too, =0 the roller off)
    roller_env = os.environ.get('LITE3_ROLLER_DETECT')
    roller = roller_env == '1' or (roller_env is None
                                   and os.environ.get('LITE3_LADDER_DETECT', '0') == '1')
    if os.environ.get('LITE3_ROLLER_STRATEGY'):
        from dataclasses import replace
        from lite3_tiles.executor import ExecParams
        params = replace(params or ExecParams(),
                         roller_strategy=os.environ['LITE3_ROLLER_STRATEGY'].strip().lower())
    exit_mode = os.environ.get('LITE3_EXIT', '0') == '1'
    tm = TileMap(TileGrid(sx, sy, syaw))
    tm.close_start(start_room, close_behind=True)
    ex = Mission(tm, (0, 0), 0, tuple(goal) if goal is not None else None, params,
                 exit_mode=exit_mode)
    world.mission = ex                             # (a fake curtain detector may look at it)
    # Rooms, as tile_executor rooms:=true (no arena limit: the random courses are 5 x 4).
    # LITE3_ROOMS=0: none (and no room photos).
    from lite3_tiles.rooms import RoomFinder, RoomParams
    if os.environ.get('LITE3_STAIRS_AI', '0') == '1':    # as tile_executor stairs_ai:=true
        ex.p.stairs_ai = True
    # LITE3_LEVEL_HINT=0 / LITE3_STOP_ON_LOW_GOAL=0: as tile_executor level_hint:=false /
    # stop_on_low_goal:=false (the low floor, 21 Nov)
    if os.environ.get('LITE3_LEVEL_HINT', '1') == '0':
        ex.p.level_hint = False
    if os.environ.get('LITE3_STOP_ON_LOW_GOAL', '1') == '0':
        ex.p.stop_on_low_goal = False
    # LITE3_ROOM_ARENA=1: the room finder knows the arena (LITE3_ARENA), as tile_executor's
    # (its arena parameter, 3x5 by default); off by default here, as before 21 Nov.
    room_arena = (0, 0)
    if os.environ.get('LITE3_ROOM_ARENA', '0') == '1' and arena_s:
        room_arena = tuple(int(v) for v in arena_s.lower().split('x'))
    rooms = RoomFinder(RoomParams(arena=room_arena)) \
        if os.environ.get('LITE3_ROOMS', '1') == '1' else None
    snapper = GridSnap(0.0) if snap else None      # as tile_executor: grid onto the walls
    freeze = MapFreeze()                           # ... and no map updates while blinded
    zcheck = os.environ.get('LITE3_SIM_ZCHECK', '0') == '1'   # its height-jump check too
    k_tick = 0
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    from odom_fault import SimOdom                 # LITE3_ODOM_FAULT: FAST-LIO runs away
    odom = SimOdom()
    wd = None                                      # ... and tile_executor's restart of it
    if odom.kind and os.environ.get('LITE3_FASTLIO_RESTART', '1') != '0':
        from lite3_tiles.odom_watchdog import OdomWatchdog
        wd = OdomWatchdog(odom.restart)
        from lite3_tiles.odom_watchdog import MapHistory
        history = MapHistory()
    yaw_offset = 0.0                               # tile yaw = IMU yaw + offset
    pose, odom_t = (sx, sy, syaw), 0.0
    modules = None                                 # ladder_detect (LITE3_LADDER_DETECT=1)
    if os.environ.get('LITE3_LADDER_DETECT', '0') == '1' or roller:
        from lite3_tiles.module_kind import KindParams, ModuleMap
        modules = ModuleMap(KindParams(roller_detect=roller))
    # LITE3_SIM_LATE_KIND=1,1@1,0: tile (1, 1) stays unseen on the tile map and its kind from
    # the identifier is held back until the robot stands on (1, 0) and has turned there by
    # 20 deg (21 Nov V58, course 2: the explore goal was the unseen ladder (1, 1), identified
    # only during the turn on the slopes before it).
    late = None
    if os.environ.get('LITE3_SIM_LATE_KIND'):
        a_, b_ = os.environ['LITE3_SIM_LATE_KIND'].split('@')
        late = {'tile': tuple(int(v) for v in a_.split(',')),
                'from': tuple(int(v) for v in b_.split(',')), 'yaw0': None, 'open': False}
    detect = getattr(world, 'curtain_detect', None) if ex.p.curtain_checks else None
    value = {TerrainClass.UNKNOWN: -1, TerrainClass.FLAT: 0, TerrainClass.UNEVEN: 60,
             TerrainClass.OBSTACLE: 100}

    def class_grid():
        a, g = pipe.analysis, pipe.map.geometry
        vals = np.full(a.classes.shape, -1, dtype=int)
        for c, v in value.items():
            vals[a.classes == c] = v
        return ClassGrid(vals.T, (g.origin_x, g.origin_y), g.resolution)

    last = {}
    # Stairs (world.stairs, sim_random --stairs): the step detector (a riser 0.6-2.0 m
    # ahead, in line, through open edges) and /climb_stairs (carries the robot over to the
    # landing tile at 0.12 m/s, then CROSSED), played here.
    stairs_world = list(getattr(world, 'stairs', []))
    world_edges = getattr(world, 'edges', {})
    stairs_votes, climb = {}, None

    def riser_ahead():
        for st, axis in stairs_world:
            c, s_ = math.cos(robot.yaw), math.sin(robot.yaw)
            dx, dy = st[0] - robot.x, st[1] - robot.y
            along, lat = c * dx + s_ * dy, -s_ * dx + c * dy
            off = abs((robot.yaw - math.atan2(axis[1], axis[0]) + math.pi / 2) % math.pi
                      - math.pi / 2)
            d = along - 0.5
            if abs(lat) > 0.35 or math.degrees(off) > 20.0 or not 0.3 <= d <= 2.0:
                continue
            here = (int(round(robot.x)), int(round(robot.y)))
            step = (int(round(math.cos(robot.yaw))), int(round(math.sin(robot.yaw))))
            k, seen = here, True
            while k != tuple(st):                   # only through open edges (in view)
                n = (k[0] + step[0], k[1] + step[1])
                if world_edges.get(tuple(sorted((k, n)))) != 'open':
                    seen = False
                    break
                k = n
            if seen:
                return d
        return None
    tele_todo = [dict(e) for e in (teleop or [])]
    tele, teleops, hand_contact = None, [], 0
    trace = []                      # (t, x, y, yaw, routine, node state) per tick
    dt, t = 0.05, 0.0
    states, contact, last_wz = [], 0, 0.0
    status = RUNNING
    next_map = 0.0
    while t < duration and (status == RUNNING or (
            tele is None and tele_todo and tele_todo[0].get('on_end'))):
        # The odometry (odom <- world): the world frame unless LITE3_ODOM_FAULT (odom_fault.py).
        rep = odom.tick(t, (robot.x, robot.y, robot.yaw))
        ex.log += odom.log
        odom.log = []
        if rep is not None:
            pose, odom_t = rep, t
            pipe.update_base_pose(t, odom.t4() @ ep.pose())
        px, py = pose[0], pose[1]
        heading = math.atan2(math.sin(robot.yaw + yaw_offset),   # tile_executor: IMU + offset
                             math.cos(robot.yaw + yaw_offset))
        roll, pitch, wx, wy, wz = robot.imu(world)
        pipe.add_imu(t, roll, pitch, wx, wy, wz)
        if rep is not None and int(round(t / dt)) % 2 == 0:   # as Episode._map_tick
            pts = world.scan(robot.x, robot.y, robot.yaw) if ep.sensors_on \
                else np.zeros((0, 3))
            ep.mapper.fuse(odom.points(pts), odom.t4() @ ep.pose())
            snap_ = ep.mapper.publish()
            if snap_ is not None:
                pipe.set_map(t, snap_)
        rates_now = (abs(math.degrees(wx)), abs(math.degrees(wy)), abs(math.degrees(last_wz)))
        att = robot.attitude(world)
        n_log = len(freeze.log)
        zkw = {}
        if zcheck:                                  # LITE3_SIM_ZCHECK=1: as tile_executor
            zkw = {'z': float(ep.pose()[2, 3]), 'climbing': climb is not None}
            if k_tick % 10 == 0:                    # the step detector, 2 Hz: steps ahead
                ahead = [world.fn(np.array([robot.x + d * math.cos(robot.yaw)]),
                                  np.array([robot.y + d * math.sin(robot.yaw)]))[0]
                         for d in np.arange(0.25, 1.0, 0.04)]
                for a, b in zip(ahead, ahead[1:]):
                    if abs(b - a) >= freeze.p.step_min_m:
                        freeze.note_step(t, float(b - a))
            freeze.odom_bad = bool(pipe.odom_filter.bad)
        k_tick += 1
        frozen = freeze.update(t, max(abs(math.degrees(att[0])), abs(math.degrees(att[1]))),
                               rates_now, ex.routine, tm, **zkw)
        ex.log += freeze.log[n_log:]
        if wd is not None and wd.busy:
            frozen = True                           # FAST-LIO lost / restarting: no map updates
        # (as tile_executor: the executor's LOOK waits while the map is frozen)
        tm.map_frozen_since = (tm.__dict__.get('map_frozen_since') or t) if frozen else None
        tm.map_frozen_why = freeze.why if frozen else ''
        if freeze.curtain_done or ex.clear_request:   # as tile_executor: clear the junk
            freeze.curtain_done = False
            n = ep.mapper.grid.clear_disc(px, py, freeze.p.clear_r)
            tm.cleared_t = t                        # (as tile_executor: the free photos wait)
            pipe.reset_memory()
            ex.log.append(f'{t:7.2f} [MAP] after the curtain: cleared {n} height map cells')
        if detect is not None and ex.curtain_request is not None:
            ex.curtain_result(detect(robot.x, robot.y, robot.yaw))
        if modules is not None and pipe.map is not None and pipe.map is not last.get('mod_map') \
                and pipe.ground_ref is not None and not frozen:
            last['mod_map'] = m = pipe.map           # every new height map, as tile_executor
            skip = set(tm.stairs) | {k for k, i in tm.tiles.items() if i.kind == 'blocked'}
            for n in modules.update(m.height, m.variance, m.origin, m.res, tm.grid,
                                    (px, py), float(pipe.ground_ref), skip=skip):
                if late is None or late['open'] or not n.startswith(f"tile {late['tile']}"):
                    ex.log.append(f'{t:7.2f} [KIND] {n}')
            tm.modules = modules.kinds
            tm.roller_at = modules.rollers
            tm.levels = modules.levels
            if late is not None and not late['open']:
                tm.modules = {k: v for k, v in modules.kinds.items() if k != late['tile']}
        if late is not None and not late['open']:
            if tm.grid.tile_of((px, py)) != late['from']:
                late['yaw0'] = None
            elif late['yaw0'] is None:
                late['yaw0'] = robot.yaw
            elif abs(math.atan2(math.sin(robot.yaw - late['yaw0']),
                                math.cos(robot.yaw - late['yaw0']))) > math.radians(20.0):
                late['open'] = True
                tm.modules = modules.kinds if modules is not None else tm.modules
                kind_now = tm.modules.get(late['tile'])
                ex.log.append(f"{t:7.2f} [KIND] tile {late['tile']}: {kind_now} (held back "
                              f"until the turn on {late['from']}: LITE3_SIM_LATE_KIND)")
        if t >= next_map and pipe.analysis is not None and pipe.map is not None \
                and not frozen:
            next_map = t + 0.5
            last['cls'] = class_grid()
            if snapper is not None:
                n_log = len(snapper.log)
                snapper.check(tm, last['cls'], (px, py), t, ex.routine is None)
                ex.log += snapper.log[n_log:]
            for n in tm.update(last['cls'], t, (px, py)):
                ex.log.append(f'{t:7.2f} [MAP] {n}')
            if late is not None and not late['open']:
                tm.tiles.pop(late['tile'], None)    # ... and the tile unseen until then
            ex.note_map(last['cls'], (px, py))      # 'explore exit': out of the maze?
            if rooms is not None:
                for n in rooms.update(tm, t, ex.tile_path):
                    ex.log.append(f'{t:7.2f} [ROOM] {n}')
            ex.triggers.clear()                     # no camera in the simulator
        stairs_dist = riser_ahead() if stairs_world and climb is None else None
        if stairs_dist is not None:                 # as tile_executor's _on_stairs
            found = stairs_tile(tm.grid, (px, py, heading), stairs_dist, 0.0)
            if found is not None and found[0] in tm.stairs:   # from the other side (both ways)
                n_v = stairs_votes.get(found[0], 0) + 1
                stairs_votes = {found[0]: n_v}
                if n_v >= 3 and tm.stairs_seen_from(*found):
                    ex.log.append(f'{t:7.2f} [MAP] stairs: tile {found[0]} seen from the '
                                  'other side (crossed either way)')
            elif found is not None and not tm.stairs_next_to(*found):
                n_v = stairs_votes.get(found[0], 0) + 1
                stairs_votes = {found[0]: n_v}
                if n_v >= 3 and tm.set_stairs(found[0], found[1], 1):
                    ex.log.append(f'{t:7.2f} [MAP] stairs: tile {found[0]}, riser '
                                  f'{stairs_dist:.2f} m ahead')
        else:
            stairs_votes = {}
        if climb is None and ex.climb_request is not None:
            ex.climb_accepted()
            to = tm.grid.centre(ex.routine.landing)
            to = odom.to_world(float(to[0]), float(to[1]))     # (the tile map is in odom)
            climb = {'from': (robot.x, robot.y), 'to': (float(to[0]), float(to[1])), 't0': t}
        node_state = states[-1] if states else 'FLAT'
        o = ExecObs(t, px, py, heading,
                    (abs(math.degrees(wx)), abs(math.degrees(wy)), abs(math.degrees(last_wz))),
                    stairs_dist=stairs_dist,
                    # the camera's blind spot (14 Nov L4i: hidden at 0.56 m)
                    stairs_hidden=stairs_dist is not None and stairs_dist < 0.62,
                    node_state=node_state,
                    # as the ROS node does: the flag only means something while crossing
                    node_blocked=bool(node_state in ('CROSSING', 'EXIT_CONFIRM')
                                      and getattr(pipe.sm, 'wall_blocked', False)),
                    node_steering=bool(getattr(pipe.sm, 'steer_after_block', False)),
                    # (tilt only with SideCross on: its tilt stop; other runs as before)
                    tilt_deg=(max(abs(math.degrees(att[0])), abs(math.degrees(att[1])))
                              if ex.p.side_cross or ex.p.ladder_arc else None))
        of_ = getattr(pipe, 'odom_filter', None)    # as tile_executor: jumping odometry
        o.odom_bad = bool(of_ is not None and (of_.bad or of_.rejected))
        o.odom_hold = bool(of_ is not None and (of_.bad or len(of_.rejected) >= 2))
        if ex.p.side_cross:                         # as tile_executor: a push's level check
            o.roll_deg, o.pitch_deg = abs(math.degrees(att[0])), abs(math.degrees(att[1]))
            o.z = float(ep.pose()[2, 3])
            if k_tick % 10 == 1:                    # the step detector, 2 Hz: a step down ahead
                ds = np.arange(0.25, 1.0, 0.04)
                hs = world.fn(robot.x + ds * math.cos(robot.yaw),
                              robot.y + ds * math.sin(robot.yaw))
                drop = [d for d, a, b in zip(ds[1:], hs, hs[1:]) if a - b >= 0.04]
                last['step_down'] = (t, drop[0] if drop else None)
            sd = last.get('step_down')
            o.step_down_m = sd[1] if sd is not None and t - sd[0] < 1.0 else None
        if ex.p.ladder_arc and pipe.analysis is not None and pipe.map is not None:
            # as tile_executor: the body's distance to the terrain node's solid obstacle cells
            from lite3_tiles.arc import mask_clearance
            from lite3_uneven_terrain.terrain_classifier import solid_obstacles
            g = pipe.map.geometry
            o.wall_m = mask_clearance(solid_obstacles(pipe.analysis), (g.origin_x, g.origin_y),
                                      g.resolution, px, py, heading, ex.p.arc.body_length / 2,
                                      ex.p.arc.body_width / 2)
        held = False
        if wd is not None:                          # as tile_executor's _watch_odom
            of = pipe.odom_filter
            n_w = len(wd.log)
            was = wd.state
            ok = not of.bad and not of.rejected
            ai_climb = ex.ai_climbing                # as tile_executor: the AI climb walks on
            land = ex.take_ai_crossed()
            if land is not None:
                note = wd.carried_to(tm.grid.centre(land), f'the AI climb crossed to {land} '
                                     'while FAST-LIO was lost')
                if note:
                    ex.log.append(f'{t:7.2f} {note}')
                elif not ok:                        # as tile_executor: again next tick
                    tm.ai_crossed = land
            anchor = wd.update(t, ok, of.bad, pose, odom_t, heading,
                               climbing=climb is not None or ai_climb,
                               z=float(ep.pose()[2, 3]))
            ex.log += [f'{t:7.2f} {line}' for line in wd.log[n_w:]]
            if not ok or wd.busy or (freeze.frozen and 'height jump' in freeze.why):  # (V50)
                history.trouble(t)
            if len(ex.tile_path) != last.get('fenced_n', 0):     # as tile_executor (V57)
                last['fenced_n'] = len(ex.tile_path)
                if ok and not wd.busy:
                    history.fence(t)
            if was != 'OK' and wd.state == 'OK':    # as tile_executor: undo the jumps' marks
                back = history.restore(tm, wd.good_until, ex.tile_path, t)
                if back is not None:
                    ex.log.append(f'{t:7.2f} [ODOM] tile map back to {t - back:.1f} s ago '
                                  '(before FAST-LIO jumped)')
            elif wd.state == 'OK' and ok:
                history.note(t, tm)
            if anchor is not None:                  # as tile_executor's _reanchor
                from lite3_tiles.odom_watchdog import (anchor_on_tiles, known_tiles,
                                                       reanchor_tile_map, reset_terrain_node,
                                                       resume_mission, wrap)
                anchor, note = anchor_on_tiles(anchor, pose, tm.grid, known_tiles(ex))
                if note:
                    ex.log.append(f'{t:7.2f} {note}')
                reanchor_tile_map(tm, anchor)
                tm.protect(t + 3.0)
                history.fence(t)                    # older snapshots in the old frame (V57)
                yaw_offset = wrap(yaw_offset - anchor[2])
                ep.mapper.grid.clear_disc(px, py, 50.0)
                reset_terrain_node(pipe, float(ep.pose()[2, 3]), t)
                freeze.zs, freeze.z_jump = [], False
                if snapper is not None:
                    snapper.last_t = -math.inf
                last.pop('cls', None)
                heading = math.atan2(math.sin(robot.yaw + yaw_offset),
                                     math.cos(robot.yaw + yaw_offset))
                ex.log.append(f'{t:7.2f} [ODOM] '
                              f'{resume_mission(ex, anchor, (px, py, heading))}')
                reanchors = last.setdefault('reanchors', [])
                reanchors.append((t, anchor))
            held = wd.busy and not ai_climb
        ended = status != RUNNING
        if tele is None and tele_todo and (t >= tele_todo[0].get('at', 0.0) or ended) \
                and climb is None and not ex.ai_on and not ex.ai_climbing \
                and (ended or tele_todo[0].get('on') is None
                     or ex.tile == tuple(tele_todo[0]['on'])):
            ev = tele_todo.pop(0)                   # as tile_executor's _stop: all held
            status = RUNNING                        # (on_end: ended, stopped, resumed)
            if callable(ev.get('path')):            # (a path worked out at the stop)
                got = ev['path'](ex, tm, tuple(tm.grid.tile_of((px, py))))
                got, extra = got if isinstance(got, tuple) else (got, {})
                ev['path'] = list(got)
                ev.update(extra)                    # (yaw / off worked out with it)
            tele = {'ev': ev, 'old': ex, 'k': 0, 'idle': [], 't0': t, 'still': None,
                    'stop_tile': ex.tile, 'stop_state': pipe.sm.state.value,
                    'routine': ex.routine.name if ex.routine else ''}
            ex.log.append(f'{t:7.2f} [SIM] stop for teleop on {ex.tile} ({tele["routine"]}, '
                          f'terrain node {tele["stop_state"]})')
        if tele is not None:
            from lite3_tiles.routines import Cmd as ExCmd
            cmd, ev = ExCmd(), tele['ev']
            of_t = pipe.odom_filter                 # as tile_executor's idle_path
            here = None if of_t.bad or of_t.rejected else hand_tile(tm.grid, (px, py))
            if here is not None and (tele['idle'][-1] if tele['idle'] else ex.tile) != here:
                tele['idle'].append(here)
            path = list(ev.get('path', []))
            if tele['k'] < len(path):               # driven by hand, centre to centre
                c = tm.grid.centre(tuple(path[tele['k']]))
                if tele['k'] == len(path) - 1 and ev.get('off'):
                    c = c + np.asarray(ev['off'], dtype=float)
                wx_, wy_ = odom.to_world(float(c[0]), float(c[1]))
                dx_, dy_ = wx_ - robot.x, wy_ - robot.y
                dist = math.hypot(dx_, dy_)
                if dist < 0.02:
                    tele['k'] += 1
                else:
                    f = min(1.0, 0.4 * dt / dist)
                    robot.x, robot.y = robot.x + f * dx_, robot.y + f * dy_
                    robot.yaw = math.atan2(dy_, dx_)
            elif tele['still'] is None:
                if ev.get('yaw') is not None:
                    robot.yaw = tm.grid.yaw + math.radians(ev['yaw']) - yaw_offset
                tele['still'] = t
            elif t - tele['still'] >= ev.get('wait', 2.0):
                tile_r, head_r, off_r, err_r = resume_pose(tm.grid, (px, py), heading)
                old = tele['old']
                hand_r = list(tele['idle'])
                if pipe.odom_filter.bad:            # as tile_executor: where it stopped
                    tile_r, head_r, hand_r = old.tile, old.heading, []
                feet_r = feet_on_terrain(pipe)
                flat_r = resume_flat(tm, tile_r) and not feet_r
                note, gait = resume_terrain(pipe.sm, flat_r, t, bool(tele.get('by_hand')))
                if gait == 'rugged':
                    tm.resume_rugged = tile_r       # (as tile_executor)
                ex = Mission(tm, tile_r, head_r, tuple(goal) if goal is not None else None,
                             old.p, exit_mode=exit_mode, resume=old, teleop_path=hand_r, now=t)
                ex.log = old.log + [f'{t:7.2f} [SIM] resume on {tile_r} ({100 * off_r:.0f} cm '
                                    f'off, {err_r:+.0f} deg), floor {flat_r}'
                                    + (f'; {note}' if note else '')
                                    + (f'; {gait} gait code' if gait else '')] + ex.log
                world.mission = ex
                last['hand_tail'] = True            # (until it no longer touches a wall)
                teleops.append({'t': round(t, 1), 'from': tele['stop_tile'], 'to': tile_r,
                                'heading': head_r, 'idle': tele['idle'], 'floor': flat_r,
                                'node': tele['stop_state'], 'note': note, 'gait': gait,
                                'routine': tele['routine']})
                tele = None
            if tele is not None:                    # as tile_executor's _driven_by_hand
                if t - tele['t0'] < 1.5 and not tele.get('by_hand'):
                    tele['anchor'] = (px, py, heading)          # (still slowing down)
                x0_, y0_, yaw0_ = tele.setdefault('anchor', (px, py, heading))
                tele['by_hand'] = tele.get('by_hand') or math.hypot(px - x0_, py - y0_) >= 0.15 \
                    or abs(math.degrees(math.atan2(math.sin(heading - yaw0_),
                                                   math.cos(heading - yaw0_)))) >= 15.0
        if tele is not None or held:
            from lite3_tiles.routines import Cmd as ExCmd
            cmd = ExCmd()                           # held, the mission paused (or stopped)
        else:
            cmd, status = ex.step(o)
        ai = ex.take_ai_request()                   # as tile_executor's _ai_code (AIStairs)
        while ai is not None:
            ex.log.append(f'{t:7.2f} [NODE] AI gait: {ai}')
            ai = ex.take_ai_request()
        if ex.take_rugged_request():                # as tile_executor's _rugged_hold (SideCross)
            from lite3_uneven_terrain.common import GAIT_RUGGED, State as NodeState
            pipe.sm.reset(t)
            pipe.sm._reset_gait_flat = False          # as tile_executor (16 Nov R2)
            pipe.sm.state, pipe.sm.believed_gait = NodeState.RUGGED_HOLD, GAIT_RUGGED
            pipe.sm.keep_rugged = True
            pipe.sm.last_flat_t = pipe.sm.enter_t = t
            ex.log.append(f'{t:7.2f} [NODE] SIDE: rugged gait, RUGGED_HOLD')
        pipe.p.align.lane_bias = float(getattr(ex, 'lane_bias', 0.0))   # as tile_executor
        lb = last.setdefault('lateral_base', pipe.p.align.lateral_search)  # ... its centre lane
        pipe.p.align.lateral_search = 0.0 if getattr(ex, 'lane_centre', False) else lb
        _ln = None                                  # as tile_executor (F29): the tile line
        if getattr(ex, 'lane_centre', False) and getattr(ex, 'tile', None) is not None:
            _c = ex.tm.grid.centre(ex.tile)
            _ln = (float(_c[0]), float(_c[1]))
        pipe.p.align.line_xy = _ln
        pipe.p.align.line_heading = (float(ex.routine.heading) if _ln is not None
                                     and hasattr(ex.routine, 'heading') else None)
        cr = pipe.p.crossing                        # ... and its roller crossing (dash)
        base = last.setdefault('cross_base', (cr.straight_speed, cr.max_vx))
        line = roller_crossing(cr, base, getattr(ex, 'roller_speed_now', None),
                               pipe.p.safety.max_vx, ex.p,
                               float(getattr(ex, 'cross_speed_scale', 1.0)),
                               dash=not bool(getattr(ex, 'roller_no_dash', False)))
        if line:
            ex.log.append(f'{t:7.2f} [NODE] {line}')
        pipe.level_hint = bool(getattr(ex, 'level_hint', False))        # ... and its level_hint
        pipe.tip_watch = not (ex.climbing or ex.ai_climbing)            # ... and its tip_watch
        if ex.finish_request:                       # as tile_executor's _finish_crossing
            ex.log.append(f'{t:7.2f} [NODE] {pipe.sm.reset(t)}')
        if ex.regrid_request:                       # as tile_executor's _after_stairs
            ep.mapper.grid.clear_disc(px, py, freeze.p.clear_r)
            pipe.reset_memory()
            if snapper is not None:
                snapper.last_t = -math.inf
        pipe.set_planner_cmd(t, NodeCmd(cmd.vx, cmd.vy, cmd.wz))
        # the node's ~/enable and keep_rugged, as tile_executor sets them (also on the tick the
        # mission ends: held as when idle, 21 Nov gait audit, finding 1)
        if tele is None:
            pipe.enabled, pipe.sm.keep_rugged, _ = terrain_push(ex, o, status, pipe.sm)
        else:                                       # as tile_executor's IDLE branch
            pipe.sm.keep_rugged = terrain_idle(pipe.sm, t)[0]
            pipe.enabled = pipe.tip_watch = not tele.get('by_hand')
        _prev_state = pipe.sm.state.value
        res = pipe.tick(t)
        for e in res.events:
            ex.log.append(f'{t:7.2f} [NODE] {e}')
        _xl = last.setdefault('xline', {})          # (overnight audit: off the tile line)
        _r = ex.routine
        from lite3_tiles.executor import Cross as _Cross
        if res.state.value in ('CROSSING', 'EXIT_CONFIRM') and isinstance(_r, _Cross):
            _g = ex.tm.grid
            _c = _g.centre(ex.tile)
            _h = float(_r.heading)
            _lat = -math.sin(_h) * (px - _c[0]) + math.cos(_h) * (py - _c[1])
            _al = math.cos(_h) * (px - _c[0]) + math.sin(_h) * (py - _c[1])
            _ey = math.degrees(math.atan2(math.sin(heading - _h), math.cos(heading - _h)))
            if not _xl.get('on'):
                _xl.update(on=True, path=_prev_state, t0=t, lat0=_lat, ey0=_ey, mx=_lat,
                           tile=tuple(ex.tile), edge=None)
            if abs(_lat) > abs(_xl['mx']):
                _xl['mx'] = _lat
            if _xl['edge'] is None and _al >= 0.5:
                _xl['edge'] = _lat
            _xl['last'] = _lat
        elif _xl.get('on'):
            _xl['on'] = False
            _ed = 'nan' if _xl['edge'] is None else f"{100 * _xl['edge']:+.1f}"
            ex.log.append(f"{t:7.2f} [XLINE] from={_xl['path']} tile={_xl['tile']} "
                          f"lat0={100 * _xl['lat0']:+.1f} ey0={_xl['ey0']:+.1f} edge={_ed} "
                          f"max={100 * _xl['mx']:+.1f} end={100 * _xl['last']:+.1f} "
                          f'-> {res.state.value}')
        if not states or states[-1] != res.state.value:
            states.append(res.state.value)
        if res.state.value == 'ABORTED' and tele is not None:
            if not tele.get('aborted'):             # stopped: the resume resets it
                tele['aborted'] = True
                ex.log.append(f'{t:7.2f} [NODE] ABORTED while stopped: {pipe.sm.abort_reason}')
        elif res.state.value == 'ABORTED':
            ex.log.append(f'{t:7.2f} [NODE] ABORTED: {pipe.sm.abort_reason}')
            status = 'ABORTED'
            break
        if contact_len:                        # score contact with a fixed body length
            keep, p.robot.body_length = p.robot.body_length, contact_len
            hit = body_hits_wall(world, robot)
            p.robot.body_length = keep
        else:
            hit = body_hits_wall(world, robot)
        if hit and ex.ai_on:
            hit = False                             # over the stairs in the AI gait (no model)
        if hit and (tele is not None or last.get('hand_tail')):
            hand_contact += 1                       # driven by hand (or left touching by it)
            hit = False
        elif not hit:
            last['hand_tail'] = False
        if hit:
            contact += 1
            if not (trace and trace[-1][-1]):       # (22 Nov: where it began, for the logs)
                ex.log.append(f'{t:7.2f} [SIM] wall contact begins at ({robot.x:.2f}, '
                              f'{robot.y:.2f}), yaw {math.degrees(robot.yaw):.0f} deg, '
                              f'{ex.routine.name if ex.routine else "-"}')
        trace.append((t, robot.x, robot.y, robot.yaw,
                      ex.routine.name if ex.routine else '', res.state.value, bool(hit)))
        if climb is not None:                       # /climb_stairs carries the robot over
            (x0, y0), (x1, y1) = climb['from'], climb['to']
            length = max(math.hypot(x1 - x0, y1 - y0), 1e-6)
            f = min(1.0, (t - climb['t0']) * 0.12 / length)
            robot.x, robot.y = x0 + f * (x1 - x0), y0 + f * (y1 - y0)
            if f >= 1.0:
                land = getattr(ex.routine, 'landing', None)
                if wd is not None and land is not None:     # as tile_executor's _climb_done
                    note = wd.carried_to(tm.grid.centre(land), f'/climb_stairs crossed to '
                                         f'{land} while FAST-LIO was lost')
                    if note:
                        ex.log.append(f'{t:7.2f} {note}')
                ex.climb_result('CROSSED', 'simulated')
                climb = None
        else:
            robot.step(res.cmd, dt)
        last_wz = res.cmd.wz
        t += dt
    return {'status': status, 't': t, 'states': states, 'contact': contact, 'ex': ex,
            'robot': (robot.x, robot.y, math.degrees(robot.yaw)), 'tm': tm,
            'reanchors': last.get('reanchors', []), 'watchdog': wd.state if wd else None,
            'cls': last.get('cls'), 'trace': trace, 'world': world, 'teleops': teleops,
            'hand_contact': hand_contact, 'teleop_left': len(tele_todo) + (tele is not None)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--terrain-pkg', default=DEFAULT_PKG)
    ap.add_argument('--goal', type=int, nargs=2, default=[1, 3])
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--quiet', action='store_true', help='leave out the node and map lines')
    a = ap.parse_args()
    out = run(tuple(a.goal), a.seed, a.terrain_pkg)
    for line in out['ex'].log:
        if a.quiet and ('[NODE]' in line or '[MAP]' in line):
            continue
        print(line)
    x, y, yaw = out['robot']
    print(f"\n{out['status']} after {out['t']:.0f} s at ({x:.2f}, {y:.2f}), {yaw:.0f} deg; "
          f"wall contact ticks {out['contact']}; node states {' > '.join(out['states'])}")
    print('steps:', ', '.join(out['ex'].done_steps))


if __name__ == '__main__':
    main()
