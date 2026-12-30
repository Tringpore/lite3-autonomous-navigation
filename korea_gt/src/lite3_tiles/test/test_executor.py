"""Executor core on the fake robot, with hand-made tile maps (no terrain node)."""

from dataclasses import replace
import math

from lite3_tiles.executor import (ARRIVED, Climb, Cross, ExecObs, ExecParams, Executor,
                                  merge_cross, rugged_soon)
from lite3_tiles.fake_robot import FakeRobot
from lite3_tiles.planner import Step
from lite3_tiles.routines import Cmd, DONE, FAILED, RUNNING
from lite3_tiles.tiles import edge_key, EdgeInfo, TileGrid, TileInfo, TileMap
import numpy as np
import pytest


def tile_map(kinds, walls=(), grid=None):
    tm = TileMap(grid or TileGrid(0.0, 0.0, 0.0))
    for t, k in kinds.items():
        tm.tiles[t] = TileInfo(kind=k)
    wall = {edge_key(a, b) for a, b in walls}
    for a in kinds:
        for b in kinds:
            if abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1:
                tm.edges[edge_key(a, b)] = EdgeInfo('wall' if edge_key(a, b) in wall else 'open')
    return tm


def obs(r):
    o = r.obs()
    return ExecObs(o.t, o.x, o.y, o.yaw, o.rates_dps)


def drive(ex, r, limit=300.0):
    st = RUNNING
    while r.t < limit and st == RUNNING:
        cmd, st = ex.step(obs(r))
        r.step(cmd)
    return st


def test_flat_l_route_arrives_on_the_goal_centre():
    kinds = {(i, j): 'flat' for i in range(3) for j in range(2)}
    tm = tile_map(kinds, walls=[((1, 0), (2, 0))])
    ex = Executor(tm, (0, 0), 0, (2, 1), use_terrain_node=False)
    r = FakeRobot(seed=3)
    assert drive(ex, r) == ARRIVED, '\n'.join(ex.log)
    for _ in range(30):
        r.step(ex.step(obs(r))[0])
    assert np.linalg.norm([r.x - 2.0, r.y - 1.0]) <= 0.12, (r.x, r.y, ex.log)
    assert ex.done_steps[0].startswith('TURN') or ex.done_steps[0].startswith('WALK')


def test_unseen_next_tile_waits_then_goes_on():
    tm = tile_map({(0, 0): 'flat'})
    ex = Executor(tm, (0, 0), 0, (1, 0), use_terrain_node=False)
    r = FakeRobot(seed=1)
    assert drive(ex, r) == ARRIVED
    assert any('LOOK' in line for line in ex.log) and r.t > 3.0


def test_no_way_fails():
    tm = tile_map({(0, 0): 'flat', (1, 0): 'flat'}, walls=[((0, 0), (1, 0))])
    for a, b in [((0, 0), (0, 1)), ((0, 0), (0, -1)), ((0, 0), (-1, 0)),
                 ((1, 0), (1, 1)), ((1, 0), (1, -1)), ((1, 0), (2, 0))]:
        tm.close_edge(a, b)
    ex = Executor(tm, (0, 0), 0, (1, 0), use_terrain_node=False)
    assert drive(ex, FakeRobot()) == FAILED and any('no way' in line for line in ex.log)


def test_merge_cross_takes_the_uneven_run():
    steps = [Step('forward', (1, 0), 0, 'uneven'), Step('forward', (2, 0), 0, 'uneven'),
             Step('forward', (3, 0), 0, 'flat'), Step('left', (3, 0), 1, 'flat')]
    last, n = merge_cross(steps)
    assert n == 2 and last.tile == (2, 0)
    last, n = merge_cross(steps[2:])
    assert n == 1 and last.tile == (3, 0)


def test_rotated_grid():
    g = TileGrid(1.0, -2.0, math.radians(-40))
    kinds = {(0, 0): 'flat', (1, 0): 'flat', (1, 1): 'flat'}
    tm = tile_map(kinds, grid=g)
    ex = Executor(tm, (0, 0), 0, (1, 1), use_terrain_node=False)
    r = FakeRobot(x=g.x0, y=g.y0, yaw=g.yaw, seed=2)
    assert drive(ex, r) == ARRIVED, ex.log
    for _ in range(30):
        r.step(ex.step(obs(r))[0])
    assert np.linalg.norm(np.array([r.x, r.y]) - g.centre((1, 1))) <= 0.12


def test_tracks_the_tile_the_robot_really_ended_on():
    """CROSS ends where the terrain node stops: a tile further (back-to-back modules)."""
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'uneven', (3, 0): 'flat'}
    tm = tile_map(kinds)
    ex = Executor(tm, (0, 0), 0, (3, 0))
    t = 0.0

    def o(x, state):
        return ExecObs(t, x, 0.0, 0.0, (0.5, 0.5, 0.2), node_state=state)
    ex.step(o(0.0, 'FLAT'))                    # plans CROSS 2 tiles to (2, 0)
    assert ex.routine.name == 'CROSS'
    for x, state in ((0.3, 'APPROACH'), (1.0, 'CROSSING'), (2.8, 'FLAT')):
        t += 0.05
        ex.step(o(x, state))
    assert ex.tile == (3, 0), (ex.tile, ex.log)   # the node walked it onto (3, 0)
    assert any('ended on (3, 0)' in line for line in ex.log)


def test_walk_done_when_the_terrain_node_is_held_by_a_wall():
    from lite3_tiles.routines import DONE, Walk
    w = Walk((1.0, 0.0), 0.0)
    o = ExecObs(0.0, 0.8, 0.0, 0.0, (0.0, 0.0, 0.0), node_state='CROSSING', node_blocked=True)
    cmd, st = w.step(o)
    assert st == DONE and cmd.is_zero()


def test_just_past_a_tile_edge_keeps_the_planned_tile():
    """A routine that ends 5 cm past the edge: no flip to the next tile (a wasted turn)."""
    kinds = {(0, 0): 'flat', (1, 0): 'flat', (2, 0): 'flat'}
    tm = tile_map(kinds)
    ex = Executor(tm, (0, 0), 0, (2, 0), use_terrain_node=False)
    from lite3_tiles.routines import DONE
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2)))
    ex.routine.step = lambda o: (ex.routine.__class__.__mro__[0] and None) or (Cmd(), DONE)
    ex.step(ExecObs(0.1, 1.55, 0.0, 0.0, (0.5, 0.5, 0.2)))
    assert ex.tile == (1, 0), ex.log


def test_terrain_node_only_active_for_cross_or_mid_crossing():
    kinds = {(0, 0): 'flat', (1, 0): 'flat', (2, 0): 'uneven'}
    tm = tile_map(kinds)
    ex = Executor(tm, (0, 0), 0, (2, 0))
    o = ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='FLAT')
    ex.step(o)
    assert ex.routine.name == 'WALK' and not ex.terrain_wanted(o), 'pass-through for WALK'
    mid = ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING')
    assert ex.terrain_wanted(mid), 'stay active mid-crossing'
    ex.routine = None
    ex.tile = (1, 0)
    ex.step(ExecObs(0.1, 1.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='FLAT'))
    assert ex.routine.name == 'CROSS'
    assert not ex.terrain_wanted(o), 'pass-through while CROSS centres on the start tile'
    ex.routine.centring = False
    assert ex.terrain_wanted(o), 'active once centred'


def test_cross_centres_on_the_start_tile_before_the_node_takes_over():
    """12 Nov, T6b: handed over 10 cm off and turned, the node lined up on its own lane."""
    from lite3_tiles.executor import Cross
    c = Cross((1.0, 0.0), 0.0)
    c.start_xy = (0.0, 0.0)
    cmd, st = c.step(ExecObs(0.0, 0.02, -0.10, math.radians(5.0), (0.5, 0.5, 0.2),
                             node_state='FLAT'))
    assert st == 'RUNNING' and c.centring
    assert cmd.vy > 0.0 and cmd.wz < 0.0, 'sideways to the centre line, turn back square'
    t = 0.0
    for _ in range(60):                     # at the centre, square, standing still
        t += 0.05
        cmd, st = c.step(ExecObs(t, 0.0, 0.01, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert c.centring is False and any('centred before the crossing' in x for x in c.log)


def test_cross_held_short_of_a_doorway_steps_to_its_middle():
    from lite3_tiles.executor import Cross
    c = Cross((1.0, 0.0), 0.0, door_xy=(0.5, 0.10))
    o = ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING', node_blocked=True)
    c.step(o)                       # a block from the start may be left from the step before
    o = ExecObs(2.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING', node_blocked=True)
    c.step(o)
    assert not c.blocked_early
    o = ExecObs(3.1, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING', node_blocked=True)
    cmd, st = c.step(o)
    assert st == RUNNING and cmd.vy > 0.04 and cmd.vx <= 0.0, cmd
    late = ExecObs(9.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING',
                   node_blocked=True)
    cmd, st = c.step(late)
    assert st == FAILED and c.blocked_early


def test_cross_held_at_the_goal_tiles_edge_pushes_in_once():
    # 16 Nov: L5j / L5k 'arrived' at the goal with the body's centre on the tile's edge
    # (stopped at a wall 0.50 m from the target).
    from lite3_tiles.executor import Cross
    for goal_reach, want in ((None, DONE), (0.30, RUNNING)):
        c = Cross((1.0, 0.0), 0.0)
        c.goal_reach = goal_reach
        c.step(ExecObs(0.0, 0.40, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING'))
        cmd, st = c.step(ExecObs(1.0, 0.50, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING',
                                 node_blocked=True))
        assert st == want, (goal_reach, c.log)
    assert c.pushing and any('push in slowly' in x for x in c.log)
    cmd, st = c.step(ExecObs(1.1, 0.50, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING',
                             node_blocked=True))
    assert st == RUNNING and cmd.vx > 0, 'pushing in'
    cmd, st = c.step(ExecObs(5.0, 0.86, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING',
                             node_blocked=True))
    assert st == RUNNING and not c.pushing, 'pushed far enough: node back on'
    cmd, st = c.step(ExecObs(5.1, 0.86, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING',
                             node_blocked=True))
    assert st == DONE, c.log[-2:]


def _fenced(kinds):
    tm = tile_map(kinds)
    for (i, j) in kinds:
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if (i + di, j + dj) not in kinds:
                tm.close_edge((i, j), (i + di, j + dj))
    return tm


def _blocked_crossings(tm, goal, n):
    for k in range(n):
        ex = Executor(tm, (0, 0), 0, goal)
        ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='FLAT'))
        ex.step(ExecObs(0.05, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING'))
        ex.step(ExecObs(10.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING',
                        node_blocked=True))
    return ex


def test_edge_blocked_twice_on_the_terrain_is_closed_when_there_is_another_way():
    # The other way is over two modules, dearer than the suspect edge: it crosses again.
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (0, 1): 'uneven', (1, 1): 'uneven'}
    tm = _fenced(kinds)
    _blocked_crossings(tm, (1, 0), 2)
    assert tm.edge((0, 0), (1, 0)).state == 'wall' and tm.edge((0, 0), (1, 0)).fixed


def test_the_only_way_on_gets_a_third_try_before_it_is_closed():
    # 13 Nov L4: stepping off the ladder sideways the node refused twice (its rail); L1b got
    # over it on the second try. The only way on: closing it after two ended the run.
    kinds = {(0, 0): 'flat', (1, 0): 'uneven'}
    tm = _fenced(kinds)
    ex = _blocked_crossings(tm, (1, 0), 2)
    assert tm.edge((0, 0), (1, 0)).state != 'wall' and any('one more try' in x for x in ex.log)
    _blocked_crossings(tm, (1, 0), 1)
    assert tm.edge((0, 0), (1, 0)).state == 'wall' and tm.edge((0, 0), (1, 0)).fixed


# ------------------------------------------------- rugged gait between modules (8 Nov)
def _steps(*spec):
    """('f', kind) forward onto a tile of that kind, ('l',) / ('r',) a turn."""
    out, i = [], 0
    for s in spec:
        if s[0] == 'f':
            i += 1
            out.append(Step('forward', (i, 0), 0, s[1]))
        else:
            out.append(Step('left' if s[0] == 'l' else 'right', (i, 0), 1, 'flat'))
    return out


def test_rugged_soon_one_flat_tile_between_modules():
    st = _steps(('f', 'uneven'), ('l',), ('f', 'flat'), ('f', 'uneven'))
    assert rugged_soon(st, False, 2)
    assert rugged_soon(_steps(('f', 'flat'), ('f', 'flat'), ('f', 'uneven')), True, 2)


def test_rugged_soon_not_for_long_flat_gaps_stairs_or_the_end():
    assert not rugged_soon(_steps(('f', 'flat'), ('f', 'flat'), ('f', 'flat'),
                                  ('f', 'uneven')), True, 2), '3 flat tiles: switch to flat'
    assert not rugged_soon(_steps(('f', 'flat'), ('f', 'stairs')), True, 2), 'CLIMB: own gait'
    assert not rugged_soon(_steps(('f', 'uneven'), ('f', 'flat')), False, 2), 'no next module'
    assert not rugged_soon(_steps(('f', 'flat'), ('f', 'uneven')), False, 2), \
        'on flat ground in the flat gait: the first module, nothing to keep'
    assert not rugged_soon(_steps(('f', 'uneven'), ('f', 'uneven')), False, 2), \
        'back to back: the terrain node merges them itself'


def test_keep_rugged_set_from_the_plan_and_walks_with_the_rugged_walk_on():
    kinds = {(0, 0): 'uneven', (1, 0): 'flat', (2, 0): 'uneven'}
    ex = Executor(tile_map(kinds), (0, 0), 0, (2, 0))
    o = ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='RUGGED_HOLD')
    ex.step(o)
    assert ex.keep_rugged, ex.log
    assert ex.routine.name == 'WALK' and ex.routine.p.carry == ex.p.rugged_carry
    assert not ex.terrain_wanted(o), 'RUGGED_HOLD: pass-through for WALK'
    ex.keep_rugged = False
    assert ex.terrain_wanted(o), 'keep_rugged off: let the node switch to flat'


def test_flat_walk_keeps_the_flat_walk_on():
    ex = Executor(tile_map({(0, 0): 'flat', (1, 0): 'flat'}), (0, 0), 0, (1, 0))
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='FLAT'))
    assert ex.routine.p.carry == 0.15 and not ex.keep_rugged


def test_cross_is_done_when_the_node_holds_the_rugged_gait():
    c = Cross((1.0, 0.0), 0.0)
    c.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING'))
    _, st = c.step(ExecObs(0.1, 0.9, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='RUGGED_HOLD'))
    assert st == DONE


def test_cross_from_rugged_hold_walks_until_the_node_crosses():
    c = Cross((1.0, 0.0), 0.0)
    cmd, st = c.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='RUGGED_HOLD'))
    assert st == RUNNING and cmd.vx > 0.0 and not c.engaged, 'a CROSS starting in the hold'


def test_mission_carries_keep_rugged_to_the_next_goal_and_clears_it_at_the_end():
    from lite3_tiles.mission import Mission
    kinds = {(0, 0): 'uneven', (1, 0): 'flat', (2, 0): 'uneven'}
    m = Mission(tile_map(kinds), (0, 0), 0, (2, 0))
    m.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='RUGGED_HOLD'))
    assert m.keep_rugged
    m.status = ARRIVED
    assert not m.keep_rugged


def test_turn_in_the_flat_gait_is_one_phase_even_on_a_tile_read_as_uneven():
    """12 Nov, T9c: a flat tile flickered to 'uneven' and got the 3-phase module turn."""
    kinds = {(0, 0): 'uneven', (0, 1): 'flat'}
    tm = tile_map(kinds)
    ex = Executor(tm, (0, 0), 0, (0, 1))
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='FLAT'))
    assert ex.routine.name == 'TURN' and ex.routine.p.phases == 1
    ex = Executor(tile_map(kinds), (0, 0), 0, (0, 1))
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING'))
    assert ex.routine.name == 'TURN' and ex.routine.p.phases == 2, 'rugged: 2 phases'


def test_on_the_goal_on_flat_ground_the_crossing_is_finished_then_centred():
    """12 Nov: after a module the node stayed CROSSING, the robot 13-20 cm short, then abort."""
    kinds = {(0, 0): 'uneven', (1, 0): 'flat'}
    tm = tile_map(kinds)
    ex = Executor(tm, (1, 0), 0, (1, 0))
    tm.tiles[(1, 0)].visited = True
    o = ExecObs(0.0, 0.84, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING', node_blocked=True)
    cmd, st = ex.step(o)
    assert st == 'RUNNING' and ex.finish_request, 'ask for FLAT before arriving'
    ex.finish_request = False
    ex.step(ExecObs(1.0, 0.84, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='SWITCH_TO_FLAT'))
    assert ex.status == 'RUNNING' and not ex.finish_request
    ex.step(ExecObs(4.0, 0.84, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='FLAT'))
    assert ex.routine is not None and ex.routine.name == 'WALK', '16 cm short: walk to centre'
    assert any('WALK to the centre' in x for x in ex.log)


def test_on_a_module_goal_it_arrives_without_finishing():
    kinds = {(0, 0): 'flat', (1, 0): 'uneven'}
    ex = Executor(tile_map(kinds), (1, 0), 0, (1, 0))
    ex.step(ExecObs(0.0, 0.85, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING',
                    node_blocked=True))
    assert ex.status == 'ARRIVED' and not ex.finish_request


def _stairs_map():
    """(0,0) flat, stairs (1,0) climbed ahead, (2,0) flat landing; side walls elsewhere."""
    kinds = {(0, 0): 'flat', (1, 0): 'blocked', (2, 0): 'flat'}
    tm = tile_map(kinds)
    tm.set_stairs((1, 0), 0)
    return tm


def test_stairs_are_planned_straight_through_and_climbed_with_the_action():

    tm = _stairs_map()
    ex = Executor(tm, (0, 0), 0, (2, 0))
    o = ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='FLAT', stairs_dist=0.9)
    ex.step(o)
    assert isinstance(ex.routine, Climb) and ex.routine.landing == (2, 0)
    assert not ex.terrain_wanted(o), 'terrain node in pass-through for the climb'
    t = 0.0
    for _ in range(100):                    # centred, in range, still (+ the stairs' middle wait)
        t += 0.05
        ex.step(ExecObs(t, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT', stairs_dist=0.9))
    assert ex.climb_request is not None and ex.climb_request['descend']
    ex.climb_accepted()
    assert ex.climbing and ex.climb_request is None
    ex.climb_result('CROSSED')
    ex.step(ExecObs(t + 60, 2.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert ex.tile == (2, 0) and ex.regrid_request
    assert edge_key((1, 0), (2, 0)) in tm.passed


def _no_room(stairs_dist, **climb):
    climb.setdefault('peek_back', 0.0)       # the no-room rules alone (the back-up: own tests)
    tm = _stairs_map()
    tm.close_edge((0, 0), (-1, 0))          # a wall right behind (the start's virtual wall)
    p = ExecParams()
    p.climb = replace(p.climb, **climb)
    ex = Executor(tm, (0, 0), 0, (2, 0), p)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT',
                    stairs_dist=stairs_dist))
    assert isinstance(ex.routine, Climb) and not ex.routine.p.room_behind
    assert any('no room behind' in x for x in ex.log)
    t, backed = 0.0, False
    for _ in range(120):                    # (+2.5 s waiting for the stairs' middle)
        t += 0.05
        cmd, _ = ex.step(ExecObs(t, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT',
                                 stairs_dist=stairs_dist))
        backed |= cmd.vx < -1e-6
    assert not backed, 'no backing up past the tile centre with a wall behind'
    return ex


def test_with_a_wall_behind_the_climb_starts_from_the_tile_centre_never_backwards():
    # 13 Nov: course 2's stairs are climbed from a dead-end tile, the first riser ~0.47 m
    # from its centre; the climb's own walk back to 1.0 m (13 Nov L1: 0.47 m back off the
    # start tile, pitched 19 deg) would hit the wall.
    ex = _no_room(0.47)
    req = ex.climb_request
    assert req is not None and req['wall_behind'] and req['standoff_min'] == 0.40, req


def test_with_a_wall_behind_a_hidden_riser_backs_up_within_the_tile_until_seen():
    # 14 Nov L4i: the first riser 0.56 m ahead, in the camera's blind spot; the climb needs it
    # seen clearly. Back up (at most peek_back), climb once it is seen. (Off by default since
    # 14 Nov: the climb used the estimate anyway.)
    tm = _stairs_map()
    tm.close_edge((0, 0), (-1, 0))
    p = ExecParams()
    p.climb = replace(p.climb, peek_back=0.08, stairs_centre=False)
    ex = Executor(tm, (0, 0), 0, (2, 0), p)
    t, x = 0.0, 0.0
    backs = []
    for _ in range(200):
        d = 0.56 - x
        o = ExecObs(t, x, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT', stairs_dist=d,
                    stairs_hidden=d < 0.62)
        cmd, _ = ex.step(o)
        if ex.climb_request is not None:
            break
        backs.append(cmd.vx)
        x += cmd.vx * 0.05
        t += 0.05
    req = ex.climb_request
    assert req is not None and req['wall_behind'], ex.log[-5:]
    msgs = ex.log + ex.routine.log
    assert any('backing up at most' in m for m in msgs)
    assert any('backed' in m for m in msgs), msgs[-5:]
    assert min(backs) < 0 and -0.09 <= x < -0.05, x


def test_with_a_wall_behind_a_riser_hidden_too_long_backs_at_most_peek_back():
    tm = _stairs_map()
    tm.close_edge((0, 0), (-1, 0))
    p = ExecParams()
    p.climb = replace(p.climb, peek_back=0.08, stairs_centre=False)
    ex = Executor(tm, (0, 0), 0, (2, 0), p)
    t, x = 0.0, 0.0
    for _ in range(400):
        o = ExecObs(t, x, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT',
                    stairs_dist=0.56 - x, stairs_hidden=True)
        cmd, _ = ex.step(o)
        if ex.climb_request is not None:
            break
        x += cmd.vx * 0.05
        t += 0.05
    assert ex.climb_request is not None and x >= -0.09, x
    assert any('backed 8 cm' in m or 'backed 9 cm' in m for m in ex.log + ex.routine.log)


def test_with_a_wall_behind_a_riser_too_close_is_refused():
    ex = _no_room(0.35)
    assert ex.climb_request is None
    assert ex.tm.edge((0, 0), (1, 0)).state == 'wall', 'that way closed, re-plan'


def test_with_tight_start_off_a_wall_behind_refuses_the_climb():
    ex = _no_room(0.64, tight_start=False)
    assert ex.climb_request is None
    assert ex.tm.edge((0, 0), (1, 0)).state == 'wall'


def test_a_climb_with_flat_ground_behind_lines_up_past_the_climbs_backup():
    kinds = {(-1, 0): 'flat', (0, 0): 'flat', (1, 0): 'blocked', (2, 0): 'flat'}
    tm = tile_map(kinds)
    tm.set_stairs((1, 0), 0)
    ex = Executor(tm, (0, 0), 0, (2, 0))
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT', stairs_dist=0.64))
    assert ex.routine.p.room_behind
    cmd, _ = ex.step(ExecObs(0.05, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT',
                             stairs_dist=0.64))
    assert cmd.vx < 0, 'backs off itself, onto the flat tile it came from'
    t = 0.05
    for _ in range(100):
        t += 0.05
        ex.step(ExecObs(t, -0.22, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT',
                        stairs_dist=0.86))
    assert ex.climb_request is not None, 'at 0.86 m the climb starts without backing up'


def test_a_climb_that_gives_up_on_the_floor_closes_that_way():
    tm = _stairs_map()
    ex = Executor(tm, (0, 0), 0, (2, 0))
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='FLAT', stairs_dist=0.9))
    ex.routine.phase = 'CLIMBING'
    ex.climb_result('GAVE_UP', 'not square')
    ex.step(ExecObs(1.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert ex.status == 'RUNNING' and ex.tm.edge((0, 0), (1, 0)).state == 'wall'
    ex.step(ExecObs(1.1, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert not isinstance(ex.routine, Climb), 'not the same stairs from the same tile again'


def test_a_climb_aborted_on_the_stairs_stops_everything():
    tm = _stairs_map()
    ex = Executor(tm, (0, 0), 0, (2, 0))
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='FLAT', stairs_dist=0.9))
    ex.routine.phase = 'CLIMBING'
    ex.climb_result('ABORTED', 'pitch over 40 deg')
    ex.step(ExecObs(1.0, 0.6, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert ex.status == 'FAILED' and ex.fail_reason == 'climb'


def test_a_climb_said_crossed_but_not_past_the_stairs_stops():
    """A stand-in climb that didn't move made the executor climb again and again."""
    tm = _stairs_map()
    ex = Executor(tm, (0, 0), 0, (2, 0))
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='FLAT', stairs_dist=0.9))
    ex.routine.phase = 'CLIMBING'
    ex.climb_result('CROSSED')
    ex.step(ExecObs(1.0, 0.05, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert ex.status == 'FAILED' and ex.fail_reason == 'climb'
    assert any('not past the stairs' in x for x in ex.log)


def test_a_module_crossing_stops_before_the_stairs():
    """Simulated course 19: CROSS over a module merged the stairs after it (pitch -37 deg)."""
    steps = [Step('forward', (1, 0), 0, 'uneven'), Step('forward', (2, 0), 0, 'stairs'),
             Step('forward', (3, 0), 0, 'flat')]
    last, n = merge_cross(steps)
    assert n == 1 and last.tile == (1, 0)


def test_it_looks_before_crossing_a_module_not_seen_head_on():
    # 13 Nov L1b: a goal through the stairs, read as a module from the side, would CROSS them
    # with the terrain node's gait instead of the climb.
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat'}
    p = ExecParams(stairs_looks=True)
    tm = tile_map(kinds)
    ex = Executor(tm, (0, 0), 0, (2, 0), p)
    cmd, st = ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert ex.routine is None and cmd.vx == 0 and any('look before the CROSS' in x
                                                      for x in ex.log)
    tm.set_stairs((1, 0), 0)                # the node saw 3 risers meanwhile
    ex.step(ExecObs(1.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT',
                    stairs_dist=0.9))
    assert isinstance(ex.routine, Climb), 'stairs: climbed, not crossed'


def test_a_module_with_no_stairs_seen_is_crossed_after_the_look():
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat'}
    tm = tile_map(kinds)
    ex = Executor(tm, (0, 0), 0, (2, 0), ExecParams(stairs_looks=True))
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert ex.routine is None
    ex.step(ExecObs(6.5, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert isinstance(ex.routine, Cross) and tm.faced[(1, 0)] == {0}


def test_a_cross_stops_before_a_second_module_not_seen_head_on():
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'uneven', (3, 0): 'flat'}
    tm = tile_map(kinds)
    tm.faced[(1, 0)] = {0}
    ex = Executor(tm, (0, 0), 0, (3, 0), ExecParams(stairs_looks=True))
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert isinstance(ex.routine, Cross) and ex.after.tile == (1, 0), 'one tile, then a look'


def test_the_last_try_on_the_only_way_pushes_through_slowly():
    # 13 Nov L4g: the third try was refused 0.9 s after the second, the same as before; L1b
    # walked over the same edge. The last try pushes through with the node in pass-through.
    tm = _fenced({(0, 0): 'flat', (1, 0): 'uneven'})
    _blocked_crossings(tm, (1, 0), 1)
    ex = _blocked_crossings(tm, (1, 0), 1)          # second refusal: one more try, pushing
    assert any('pushing through slowly' in x for x in ex.log)
    o = ExecObs(10.1, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING')
    ex.step(o)
    assert isinstance(ex.routine, Cross) and ex.routine.force_push
    ex.routine.engaged = ex.routine.seen_free = True
    blocked = ExecObs(10.2, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING',
                      node_blocked=True, tilt_deg=8.0)
    ex.step(blocked)
    assert ex.routine.pushing and not ex.terrain_wanted(blocked), 'node in pass-through'
    cmd, _ = ex.step(ExecObs(10.3, 0.05, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING',
                             node_blocked=True, tilt_deg=8.0))
    assert 0.0 < cmd.vx <= 0.08 + 1e-9, 'slowly forward'
    cmd, _ = ex.step(ExecObs(13.0, 0.41, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING',
                             tilt_deg=8.0))
    assert not ex.routine.pushing and any('terrain node back on' in x for x in ex.routine.log), \
        'at most 0.40 m, then back to the node'


def _refused(ex, t, x=0.0):
    """One CROSS refused by the node: started at t, blocked 10 s later; returns the time."""
    ex.step(ExecObs(t, x, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING'))
    ex.step(ExecObs(t + 10.0, x, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING',
                    node_blocked=True))
    return t + 10.1


def _pushed(ex, t, metres):
    """Run the push-through CROSS: push `metres`, then the node, back on, refuses again."""
    ex.step(ExecObs(t, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING'))
    assert isinstance(ex.routine, Cross) and ex.routine.force_push, ex.log[-3:]
    ex.routine.engaged = ex.routine.seen_free = True
    ex.step(ExecObs(t + 0.1, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING',
                    node_blocked=True, tilt_deg=5.0))
    ex.step(ExecObs(t + 6.0, metres, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING',
                    node_blocked=True, tilt_deg=5.0))
    ex.step(ExecObs(t + 10.0, metres, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING',
                    node_blocked=True, tilt_deg=5.0))
    return t + 10.1


def test_a_push_that_went_its_whole_way_gets_one_more_before_the_edge_closes():
    # 18 Nov D1: off the ladder onto the floor tile before the curtain (the only way to it):
    # refused twice, pushed its full 0.40 m, refused again at once (cells round the robot the
    # node could not see) and the edge was closed. A push that went its whole way met no wall.
    tm = _fenced({(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat'})
    ex = Executor(tm, (0, 0), 0, (2, 0))
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='FLAT'))
    t = _refused(ex, 0.05)
    t = _refused(ex, t)
    assert ex.push_next, ex.log[-3:]
    t = _pushed(ex, t, 0.40)
    assert tm.edge((0, 0), (1, 0)).state != 'wall' and ex.push_next, ex.log[-3:]
    assert any('one more push' in x for x in ex.log)
    _pushed(ex, t, 0.40)
    assert tm.edge((0, 0), (1, 0)).state == 'wall', 'a fourth refusal closes it'


def test_a_push_stopped_by_the_tilt_gets_no_second_push():
    tm = _fenced({(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat'})
    ex = Executor(tm, (0, 0), 0, (2, 0))
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='FLAT'))
    t = _refused(ex, 0.05)
    t = _refused(ex, t)
    ex.push_next = True
    ex.step(ExecObs(t, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING'))
    ex.routine.engaged = ex.routine.seen_free = True
    ex.step(ExecObs(t + 0.1, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING',
                    node_blocked=True, tilt_deg=5.0))
    ex.step(ExecObs(t + 6.0, 0.05, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING',
                    node_blocked=True, tilt_deg=30.0))           # tilted: stopped short
    ex.step(ExecObs(t + 10.0, 0.05, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING',
                    node_blocked=True, tilt_deg=5.0))
    assert not any('one more push' in x for x in ex.log), ex.log[-4:]
    assert ex.last_push[1] == 0.0, 'a stopped push records no distance'


def test_pushing_through_stops_at_once_if_the_body_tilts():
    tm = _fenced({(0, 0): 'flat', (1, 0): 'uneven'})
    ex = Executor(tm, (0, 0), 0, (1, 0))
    ex.push_next = True
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING'))
    ex.routine.engaged = ex.routine.seen_free = True
    ex.step(ExecObs(0.1, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING',
                    node_blocked=True, tilt_deg=5.0))
    assert ex.routine.pushing
    cmd, _ = ex.step(ExecObs(0.2, 0.05, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING',
                             node_blocked=True, tilt_deg=30.0))
    assert cmd.vx == 0.0 and any('tilted 30 deg: stop' in x for x in ex.log + (
        ex.routine.log if ex.routine else []))


def test_a_cross_followed_by_a_turn_there_lines_up_towards_the_turn_side():
    # 14 Nov: onto the ladder, then turn left on it: line up left before the crossing, and
    # keep that for the turn.
    from lite3_tiles.executor import Cross
    from lite3_tiles.routines import Turn
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (1, 1): 'flat'}
    tm = tile_map(kinds)
    for t in kinds:
        tm.tiles[t].visited = t == (0, 0)
    for a, b in (((1, 0), (2, 0)), ((1, 0), (1, -1)), ((0, 0), (0, 1)), ((1, 1), (0, 1))):
        tm.close_edge(a, b)
    p = ExecParams(cross_side_offset=0.08)      # off by default since 14 Nov L4q
    ex = Executor(tm, (0, 0), 0, (1, 1), p, use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert isinstance(ex.routine, Cross), ex.log
    assert abs(ex.routine.pre_lat - 0.08) < 1e-9, ex.log
    assert any('lining up 8 cm to the left' in m for m in ex.log), ex.log
    assert ex.turn_centre[0] == (1, 0) and abs(ex.turn_centre[1][1] - 0.08) < 1e-6
    # on the ladder: the turn keeps the offset as its centre
    ex.routine = None
    ex.tile = (1, 0)
    ex.step(ExecObs(1.0, 1.0, 0.08, 0.0, (0.1, 0.1, 0.1), node_state='CROSSING'))
    assert isinstance(ex.routine, Turn), ex.log
    assert abs(ex.routine.centre[1] - 0.08) < 1e-6 and abs(ex.routine.centre[0] - 1.0) < 1e-6


def test_a_look_turn_on_a_module_is_slow_and_keeps_to_the_turn_side():
    # 14 Nov L4p: the stairs look on the ladder turned with the flat turn, centred.
    from lite3_tiles.routines import Turn
    kinds = {(0, 0): 'uneven', (0, 1): 'blocked', (-1, 0): 'flat'}   # came from flat ground
    tm = tile_map(kinds)
    ex = Executor(tm, (0, 0), 0, (0, 0), use_terrain_node=True)
    ex.face, ex.face_why = 1, 'stairs look'
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='CROSSING'))
    assert isinstance(ex.routine, Turn), ex.log
    assert ex.routine.p.phases == 2, 'the module turn'
    assert abs(ex.routine.centre[1] - 0.08) < 1e-6 and abs(ex.routine.centre[0]) < 1e-6


def test_no_cross_line_up_by_default_and_no_turn_offset_coming_from_a_module():
    from lite3_tiles.executor import Cross
    from lite3_tiles.routines import Turn
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (1, 1): 'flat'}
    tm = tile_map(kinds)
    for a, b in (((1, 0), (2, 0)), ((1, 0), (1, -1)), ((0, 0), (0, 1)), ((1, 1), (0, 1))):
        tm.close_edge(a, b)
    ex = Executor(tm, (0, 0), 0, (1, 1), use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert isinstance(ex.routine, Cross) and ex.routine.pre_lat == 0.0, ex.log
    # course 2's (1, 2): reached from module (1, 1); turning there stays centred
    kinds = {(0, 0): 'uneven', (0, 1): 'uneven', (-1, 1): 'uneven'}
    tm = tile_map(kinds)
    ex = Executor(tm, (0, 1), 1, (-1, 1), ExecParams(low_tile_flat=False),
                  use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 1.0, math.pi / 2, (0.1, 0.1, 0.1), node_state='CROSSING'))
    assert isinstance(ex.routine, Turn), ex.log
    assert abs(ex.routine.centre[0]) < 1e-6 and abs(ex.routine.centre[1] - 1.0) < 1e-6


def test_turns_in_a_row_on_one_tile_are_one_turn():
    from lite3_tiles.routines import Turn
    kinds = {(0, 0): 'flat', (-1, 0): 'flat'}
    tm = tile_map(kinds)
    ex = Executor(tm, (0, 0), 0, (-1, 0), use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert isinstance(ex.routine, Turn), ex.log
    assert abs(abs(ex.routine.goal) - math.pi) < 1e-6, 'straight to facing behind'


def test_a_turn_on_a_module_keeps_the_terrain_node_active():
    # 14 Nov: pass-through for module turns was tried and taken out again: held at a wall
    # ('planner steers') the node passes our sideways moves, and keeps its tipping checks.
    from lite3_tiles.routines import Turn
    kinds = {(0, 0): 'uneven', (0, 1): 'blocked', (-1, 0): 'flat'}
    tm = tile_map(kinds)
    ex = Executor(tm, (0, 0), 0, (0, 0), use_terrain_node=True)
    ex.face, ex.face_why = 1, 'stairs look'
    o = ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='CROSSING')
    cmd, _ = ex.step(o)
    assert isinstance(ex.routine, Turn) and ex.routine.phase == 'CENTRE'
    assert ex.terrain_wanted(o) and cmd.vy > 0, 'node active, moving left (turn side)'
    assert ex.routine.p.rate == 0.15


def test_the_start_tile_counts_as_flat_ground_behind_for_the_turn_offset():
    # 14 Nov L4s: the start tile reads 'unknown' (stood on, never seen from outside).
    from lite3_tiles.routines import Turn
    kinds = {(0, 0): 'uneven', (0, 1): 'blocked', (-1, 0): 'unknown'}
    tm = tile_map(kinds)
    tm.tiles[(-1, 0)].visited = True
    ex = Executor(tm, (0, 0), 0, (0, 0), use_terrain_node=True)
    ex.face, ex.face_why = 1, 'stairs look'
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='CROSSING'))
    assert isinstance(ex.routine, Turn) and abs(ex.routine.centre[1] - 0.08) < 1e-6


def test_a_descent_that_gave_up_with_the_robot_past_the_stairs_counts_as_crossed():
    # 14 Nov L4s: over the top and down in one go, then 'no staircase down seen'.
    ex = _no_room(0.47)
    assert ex.climb_request is not None
    ex.climb_accepted()
    ex.climb_result('GAVE_UP', 'no staircase down seen while level on top')
    cmd, st = ex.step(ExecObs(60.0, 2.4, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT',
                              tilt_deg=2.0))
    assert any('past the stairs' in m and 'crossed' in m for m in ex.log), ex.log[-4:]
    assert ex.status != 'FAILED'


def test_the_climb_lines_up_on_the_stairs_middle_first():
    # 14 Nov: the climb sidestepped up to 14 cm in H-Step (L4s: 3 align moves); line up on the
    # stairs' middle in the flat gait first.
    tm = _stairs_map()
    tm.close_edge((0, 0), (-1, 0))
    ex = Executor(tm, (0, 0), 0, (2, 0))
    t, y = 0.0, 0.0
    for _ in range(300):
        o = ExecObs(t, 0.0, y, 0.0, (0.1, 0.1, 0.1), node_state='FLAT', stairs_dist=0.6,
                    stairs_centre=0.10 - y)
        cmd, _ = ex.step(o)
        if ex.climb_request is not None:
            break
        y += cmd.vy * 0.05
        t += 0.05
    assert ex.climb_request is not None, ex.routine.log[-4:]
    assert abs(y - 0.10) <= 0.035, y
    assert any("stairs' middle +10 cm left" in m for m in ex.routine.log), ex.routine.log


def test_a_flat_turn_off_centre_turns_and_centres_at_once():
    from lite3_tiles.routines import Turn
    from lite3_tiles.steps import StepParams
    t = Turn(math.pi / 2, StepParams().turn_flat, centre=(0.0, 0.10))
    cmd, _ = t.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1)))
    assert cmd.wz > 0 and cmd.vy > 0, (cmd, t.log)


def test_the_climb_switches_the_terrain_node_to_flat_first():
    # 14 Nov L4s: still CROSSING (rugged) on course 2's low tile before the stairs.
    ex = _no_room(0.47)
    ex2_log = len(ex.log)
    ex.routine.phase, ex.routine.phase_t = 'CENTRE', None
    ex.routine.request = None
    cmd, st = ex.step(ExecObs(10.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='CROSSING',
                              stairs_dist=0.47))
    assert ex.finish_request and abs(cmd.vx) + abs(cmd.vy) + abs(cmd.wz) < 1e-9
    assert any('flat floor' in m for m in ex.log[ex2_log:]), ex.log[-3:]


def _low_tile_map(module=None):
    # course 2's (1, 2) / 16 Nov K4's ladder: a level dead end after a tile mapped 'uneven'
    kinds = {(0, 0): 'uneven', (0, 1): 'uneven', (-1, 1): 'uneven'}
    tm = tile_map(kinds)
    for a, b in (((0, 1), (1, 1)), ((0, 1), (0, 2))):
        tm.close_edge(a, b)
    tm.tiles[(0, 0)].visited = True
    if module is not None:
        tm.modules[(0, 1)] = module
    return tm


def _run_low_tile(tm, steps=30):
    ex = Executor(tm, (0, 1), 1, (-1, 1), use_terrain_node=True)
    cmds = []
    for k in range(steps):
        cmd, _ = ex.step(ExecObs(0.05 * k, 0.0, 1.0, math.pi / 2, (0.1, 0.1, 0.1),
                                 node_state='CROSSING', tilt_deg=1.5))
        cmds.append(cmd)
    return ex, cmds


def test_a_tile_identified_flat_gets_the_flat_gait_first():
    # 14 Nov L4s: course 2's low tile (1, 2) before the stairs, rugged gait all the way.
    ex, cmds = _run_low_tile(_low_tile_map(('flat', None)))
    assert all(abs(c.vx) + abs(c.vy) + abs(c.wz) < 1e-9 for c in cmds), 'holds still'
    assert ex.finish_request and any('identified as flat' in m for m in ex.log), ex.log[-3:]
    ex.tm.tiles[(0, 1)].kind = 'flat'    # (21 Nov: the plan waits for the map to read it flat,
    #                                       level_hint_wait; TileParams.relabel_flat_here)
    ex.step(ExecObs(2.0, 0.0, 1.0, math.pi / 2, (0.1, 0.1, 0.1), node_state='FLAT',
                    tilt_deg=1.5))
    assert ex.routine is not None, 'on, once FLAT'


def test_no_flat_gait_on_a_level_dead_end_not_identified_flat():
    # 16 Nov K4: the start tile behind read 'uneven', the ladder's top is level with the
    # floor: the old guess (level dead end after a module) went to the flat gait on the ladder.
    for module in (None, ('ladder', 'u'), ('blocks', None), ('ramps', None)):
        ex, _ = _run_low_tile(_low_tile_map(module), steps=5)
        assert not ex.finish_request and ex.routine is not None, (module, ex.log[-3:])


def test_the_first_module_after_flat_ground_keeps_the_rugged_gait():
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (1, 1): 'uneven'}
    tm = tile_map(kinds)
    tm.tiles[(0, 0)].visited = True
    ex = Executor(tm, (1, 0), 0, (1, 1), use_terrain_node=True)
    ex.step(ExecObs(0.0, 1.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='CROSSING', tilt_deg=1.0))
    assert not ex.finish_request and ex.routine is not None


def test_the_stairs_middle_read_facing_them_is_kept_for_the_climb():
    ex = _no_room(0.47)
    tm = ex.tm
    tm.stairs_mid = ((0, 0), 0, (0.0, 0.09), 0.09)
    ex2 = Executor(tm, (0, 0), 0, (2, 0))
    ex2.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT', stairs_dist=0.6))
    assert ex2.routine.stairs_xy == (0.0, 0.09)
    assert any('read facing them before' in m for m in ex2.log), ex2.log


def test_a_flat_turn_far_from_its_centre_centres_first():
    # 14 Nov L4s: 33 cm short of the tile centre, turning swung the rear over the next tile.
    from lite3_tiles.routines import Turn
    from lite3_tiles.steps import StepParams
    t = Turn(math.pi / 2, StepParams().turn_flat, centre=(0.30, 0.0))
    cmd, _ = t.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1)))
    assert t.phase == 'CENTRE' and cmd.vx > 0 and cmd.wz == 0, (cmd, t.phase)


def test_the_back_up_stops_once_the_first_riser_is_0_60_m_away_then_holds():
    # 14 Nov L4u: from 0.54 m the step detector saw none of the stairs' sides.
    tm = _stairs_map()
    tm.close_edge((0, 0), (-1, 0))
    p = ExecParams()
    ex = Executor(tm, (0, 0), 0, (2, 0), p)
    t, x = 0.0, 0.0
    for _ in range(300):
        cmd, _ = ex.step(ExecObs(t, x, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT',
                                 stairs_dist=0.54 - x))
        if ex.climb_request is not None:
            break
        x += cmd.vx * 0.05
        t += 0.05
    assert ex.climb_request is not None, ex.routine.log[-4:]
    assert -0.06 <= x <= -0.04, x    # at most peek_back (0.05) since 14 Nov L4z


def test_a_module_seen_head_on_ahead_is_a_way_on_not_a_dead_end():
    # 14 Nov L4u: (1, 1) waited 3 s for 'level' with (1, 2) seen head-on ahead.
    kinds = {(0, 0): 'uneven', (0, 1): 'uneven', (-1, 1): 'uneven'}
    tm = tile_map(kinds)
    for a, b in (((0, 1), (1, 1)), ((0, 1), (0, 2))):
        tm.close_edge(a, b)
    tm.tiles[(0, 0)].visited = True
    tm.faced[(-1, 1)] = {0}
    ex = Executor(tm, (0, 1), 1, (-1, 1), use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 1.0, math.pi / 2, (0.1, 0.1, 0.1), node_state='CROSSING',
                    tilt_deg=6.0))
    assert not ex.finish_request and ex.routine is not None


def test_a_cross_with_a_turn_on_the_module_next_asks_for_a_lane_to_that_side():
    from lite3_tiles.executor import Cross
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (1, 1): 'flat'}
    tm = tile_map(kinds)
    for a, b in (((1, 0), (2, 0)), ((1, 0), (1, -1)), ((0, 0), (0, 1)), ((1, 1), (0, 1))):
        tm.close_edge(a, b)
    ex = Executor(tm, (0, 0), 0, (1, 1), ExecParams(centre_lane_all=False),
                  use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert isinstance(ex.routine, Cross) and abs(ex.lane_bias - 0.15) < 1e-9, ex.log
    ex = Executor(tm, (0, 0), 0, (1, 1), use_terrain_node=True)     # the centre lane: no bias
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert isinstance(ex.routine, Cross) and ex.lane_bias == 0.0, ex.log


def test_no_blind_step_on_while_the_terrain_node_holds_at_an_obstacle_ahead():
    # 14 Nov L4w: walked blind into the ladder's end wall.
    kinds = {(0, 0): 'uneven'}
    tm = tile_map(kinds)
    tm.tiles[(0, 0)].visited = True
    tm.edges[edge_key((0, 0), (1, 0))] = EdgeInfo('open')
    ex = Executor(tm, (0, 0), 0, (1, 0), use_terrain_node=True)
    for k in range(80):
        cmd, _ = ex.step(ExecObs(0.05 * k, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='CROSSING',
                                 node_blocked=True))
        assert cmd.vx <= 1e-9, 'never walks on into it'
    assert tm.edge((0, 0), (1, 0)).state == 'wall', ex.log[-3:]


def test_side_cross_turns_on_the_flat_tile_and_sidesteps_over_the_ladder():
    # 14 Nov S1: course 2's ladder (1, 0), then left onto (1, 1). With side_cross: turn left
    # at (0, 0)'s centre, rugged gait once, sidestep to the ladder's centre, facing left; the
    # next step is the CROSS off the module, no TURN on it.
    from lite3_tiles.executor import SideCross
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (1, 1): 'uneven'}
    tm = tile_map(kinds)
    for t in kinds:
        tm.tiles[t].visited = t == (0, 0)
    for a, b in (((1, 0), (2, 0)), ((1, 0), (1, -1)), ((0, 0), (0, 1)), ((1, 1), (0, 1))):
        tm.close_edge(a, b)
    ex = Executor(tm, (0, 0), 0, (1, 1), ExecParams(side_cross=True), use_terrain_node=True)
    r = FakeRobot(seed=2)
    state, gait = 'FLAT', 0
    first = None
    while r.t < 90.0:
        o = obs(r)
        o.node_state, o.tilt_deg = state, 3.0
        cmd, st = ex.step(o)
        if first is None and ex.routine is not None:
            first = ex.routine
        assert not ex.terrain_wanted(o) or not isinstance(ex.routine, SideCross)
        if ex.take_rugged_request():
            gait += 1
            state = 'RUGGED_HOLD'
        r.step(cmd)
        if ex.done_steps:
            break
    assert isinstance(first, SideCross), ex.log
    assert gait == 1, ex.log
    assert ex.done_steps[0].startswith('SIDE->(1, 0)'), (ex.done_steps, ex.log)
    assert ex.tile == (1, 0) and ex.heading == 1, ex.log
    assert abs(r.x - 0.75) <= 0.08 and abs(r.y) <= 0.08, (r.x, r.y)   # 0.25 m past the edge
    assert ex.keep_rugged
    o = ExecObs(r.t, r.x, r.y, r.yaw, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD')
    ex.step(o)
    assert isinstance(ex.routine, Cross), ex.log
    assert ex.routine.centring is False, ex.log   # straight on, no centring
    assert ex.keep_rugged, ex.log                  # never the flat gait on the slots
    assert any('SIDE over (1, 0): turn left' in m for m in ex.log), ex.log


def test_side_cross_off_by_default_and_stops_when_tipping():
    from lite3_tiles.executor import SideCross, SideParams
    from lite3_tiles.routines import Turn, TurnParams
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (1, 1): 'uneven'}
    tm = tile_map(kinds)
    tm.close_edge((1, 0), (2, 0))
    ex = Executor(tm, (0, 0), 0, (1, 1), use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert not isinstance(ex.routine, SideCross)
    sc = SideCross((0.0, 0.0), math.pi / 2, (1.0, 0.0), Turn(math.pi / 2, TurnParams()),
                   SideParams())
    sc.phase, sc.phase_t = 'SIDE', 0.0
    o = ExecObs(1.0, 0.3, 0.0, math.pi / 2, (0.1, 0.1, 0.1), tilt_deg=25.0)
    assert sc.step(o)[1] == FAILED and sc.fatal


def test_mission_passes_the_rugged_request_on():
    # 14 Nov: the node talks to a Mission, not the Executor (the first ROS run crashed).
    from lite3_tiles.executor import SideCross
    from lite3_tiles.mission import Mission
    from lite3_tiles.routines import Turn, TurnParams
    tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven'})
    m = Mission(tm, (0, 0), 0, (1, 0), ExecParams(side_cross=True), use_terrain_node=True)
    assert m.take_rugged_request() is False
    m.ex.routine = SideCross((0.0, 0.0), 0.0, (1.0, 0.0), Turn(0.0, TurnParams()))
    m.ex.routine.rugged_request = True
    assert m.take_rugged_request() is True and m.take_rugged_request() is False


def test_side_cross_skips_a_narrow_opening_with_min_gap():
    from lite3_tiles.executor import SideCross, SideParams
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (1, 1): 'uneven'}
    tm = tile_map(kinds)
    for t in kinds:
        tm.tiles[t].visited = t == (0, 0)
    for a, b in (((1, 0), (2, 0)), ((1, 0), (1, -1)), ((0, 0), (0, 1)), ((1, 1), (0, 1))):
        tm.close_edge(a, b)
    tm.edge((0, 0), (1, 0)).gap = 0.45                  # a doorway as mapped
    p = ExecParams(side_cross=True, side=SideParams(min_gap=0.75))
    ex = Executor(tm, (0, 0), 0, (1, 1), p, use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert ex.routine is not None and not isinstance(ex.routine, SideCross), ex.log
    p = ExecParams(side_cross=True)                    # min_gap 0 (the robot): sideways
    ex = Executor(tm, (0, 0), 0, (1, 1), p, use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert isinstance(ex.routine, SideCross), ex.log


def test_after_side_cross_the_way_off_is_a_cross_whatever_the_map_says():
    # 15 Nov, course-2 replica with a doorway: after the sidestep the map read the blocks
    # tile ahead flat; the plan walked onto it and the node switched to flat on the ladder.
    from lite3_tiles.executor import SideCross
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (1, 1): 'flat', (1, 2): 'flat'}
    tm = tile_map(kinds)
    for t in kinds:
        tm.tiles[t].visited = t == (0, 0)
    for a, b in (((1, 0), (2, 0)), ((1, 0), (1, -1)), ((0, 0), (0, 1)), ((1, 1), (0, 1))):
        tm.close_edge(a, b)
    ex = Executor(tm, (0, 0), 0, (1, 2), ExecParams(side_cross=True), use_terrain_node=True)
    ex.routine = None
    ex.tile, ex.heading, ex.after_side = (1, 0), 1, True
    tm.tiles[(1, 0)].kind = 'flat'                     # the map misreads the ladder too
    ex.step(ExecObs(10.0, 1.0, -0.25, math.pi / 2, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD'))
    assert isinstance(ex.routine, Cross), ex.log
    assert ex.keep_rugged, ex.log
    assert not isinstance(ex.routine, SideCross)


def _side_map():
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (1, 1): 'uneven'}
    tm = tile_map(kinds)
    for t in kinds:
        tm.tiles[t].visited = t == (0, 0)
    for a, b in (((1, 0), (2, 0)), ((1, 0), (1, -1)), ((0, 0), (0, 1)), ((1, 1), (0, 1))):
        tm.close_edge(a, b)
    return tm


def test_side_cases_gate_side_cross_by_the_ladder_case():
    # PLAN_ladder.md section 4 (ladder_detect): sideways only onto an identified ladder met as
    # an allowed case; entering along +u, slots along v is case C (course 2), along u case D.
    from lite3_tiles.executor import SideCross, SideParams

    def first_routine(module, cases, t=0.0):
        tm = _side_map()
        if module is not None:
            tm.modules[(1, 0)] = module
        ex = Executor(tm, (0, 0), 0, (1, 1),
                      ExecParams(side_cross=True, side=SideParams(cases=cases)),
                      use_terrain_node=True)
        ex.step(ExecObs(t, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
        return ex
    ex = first_routine(('ladder', 'v'), 'C')
    assert isinstance(ex.routine, SideCross), ex.log
    assert any('SIDE over (1, 0) (ladder case C)' in m for m in ex.log), ex.log
    ex = first_routine(('ladder', 'u'), 'C')
    assert ex.routine is not None and not isinstance(ex.routine, SideCross), ex.log
    ex = first_routine(('ladder', 'u'), 'CD')
    assert isinstance(ex.routine, SideCross), ex.log
    assert any('(ladder case D)' in m for m in ex.log), ex.log
    for m in (('blocks', None), ('ramps', None), ('flat', None)):
        ex = first_routine(m, 'CD')
        assert ex.routine is not None and not isinstance(ex.routine, SideCross), (m, ex.log)
    ex = first_routine(('blocks', None), '')                # '' = any module (detect off)
    assert isinstance(ex.routine, SideCross), ex.log


def test_side_cases_wait_for_the_module_kind_and_look_again_never_on_without_it():
    from lite3_tiles.executor import SideCross, SideParams
    tm = _side_map()
    p = ExecParams(side_cross=True, side=SideParams(cases='C', kind_wait_s=3.0,
                                                    kind_closer_s=0.0))   # (F15 off here)
    ex = Executor(tm, (0, 0), 0, (1, 1), p, use_terrain_node=True)
    t = 0.0
    while t < 2.5:
        cmd, _ = ex.step(ExecObs(t, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
        assert ex.routine is None and abs(cmd.vx) + abs(cmd.vy) + abs(cmd.wz) < 1e-9, ex.log
        t += 0.1
    assert any('kind not known yet' in m for m in ex.log), ex.log
    tm.modules[(1, 0)] = ('ladder', 'v')                    # known in time: sideways
    ex.step(ExecObs(t, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert isinstance(ex.routine, SideCross), ex.log
    tm = _side_map()                     # never known (23 Nov, the user): stop, look again
    ex = Executor(tm, (0, 0), 0, (1, 1), p, use_terrain_node=True)
    t = 0.0
    while ex.routine is None and t < 10.0:
        ex.step(ExecObs(t, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
        t += 0.1
    assert ex.routine is None, ex.log
    assert sum('stop and look again' in m for m in ex.log) >= 2, ex.log
    assert not any('on without it' in m for m in ex.log), ex.log


def test_cross_stop_on_a_module_held_short_asks_the_rugged_hold():
    # 17 Nov F2: on the blocks the node stopped 0.17 m short of the centre ('a wall'); the
    # crossing ended with the node still CROSSING, so the photo turn could not centre.
    from lite3_tiles.executor import Cross
    c = Cross((1.0, 0.0), 0.0)
    c.stop_on = True
    c.step(ExecObs(0.0, 0.40, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING'))
    cmd, st = c.step(ExecObs(1.0, 0.83, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING',
                             node_blocked=True))
    assert st == RUNNING and cmd.is_zero() and c.rugged_request, c.log
    assert any('stop here, the rugged gait held' in x for x in c.log), c.log
    cmd, st = c.step(ExecObs(1.05, 0.83, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='RUGGED_HOLD'))
    assert st == DONE, c.log
    # Not a module to stop on: done at the wall as before, no hold.
    c = Cross((1.0, 0.0), 0.0)
    c.step(ExecObs(0.0, 0.40, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING'))
    cmd, st = c.step(ExecObs(1.0, 0.83, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING',
                             node_blocked=True))
    assert st == DONE and not c.rugged_request, c.log


def test_no_flat_gait_while_the_odometry_jumps():
    # 17 Nov C1: FAST-LIO jumping on the ladder put the pose on a flat tile; the executor
    # asked for the flat gait on the slats ('mid-crossing on flat ground').
    ex = Executor(tile_map({(0, 0): 'flat', (1, 0): 'flat'}), (0, 0), 0, (1, 0),
                  use_terrain_node=True)
    o = ExecObs(10.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING', odom_bad=True)
    ex._ask_finish(o, 'terrain node holds the robot mid-crossing on flat ground')
    assert not ex.finish_request, ex.log
    assert any('the odometry is jumping (FAST-LIO): no flat gait now' in x for x in ex.log)
    n = len(ex.log)
    ex._ask_finish(ExecObs(11.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), odom_bad=True), 'again')
    assert len(ex.log) == n, 'said once per 8 s'
    o = ExecObs(12.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING')
    ex._ask_finish(o, 'terrain node holds the robot mid-crossing on flat ground')
    assert ex.finish_request, 'odometry fine again: as before'


# 17 Nov C6 (the start tile of the lab course): aligned, the rugged gait, then aligned again.

def test_cross_centring_leaves_fore_aft_to_the_node_and_does_not_wait_for_calm():
    # C6 673.2-679.2 s: 17 cm behind the tile centre, 6 s of 0.06 m/s nudges along that the
    # robot barely followed, waiting for a 'calm' the flat gait never read; the node then
    # staged where it wanted anyway.
    c = Cross((1.0, 0.0), 0.0)
    c.start_xy = (0.0, 0.0)
    rates = (2.0, 15.0, 6.0)                       # marching on the spot: never 'calm'
    cmd, st = c.step(ExecObs(0.0, -0.17, 0.0, 0.0, rates, node_state='FLAT'))
    assert st == 'RUNNING' and abs(cmd.vx) < 1e-9, 'no fore / aft nudge'
    t = 0.0
    while c.centring and t < 10.0:
        t += 0.05
        c.step(ExecObs(t, -0.17, 0.0, 0.0, rates, node_state='FLAT'))
    assert c.centring is False and t <= 2.0, t
    assert any('centred before the crossing: +17 cm along' in x for x in c.log), c.log


def test_climb_lined_up_waits_for_calm_at_most_settle_max():
    # 13 Nov L1: 'lined up for the stairs' only after 16.5 s (centre_time 15 + 1.5): lined
    # up, then waiting for a calm the flat gait never read.
    from lite3_tiles.executor import ClimbParams
    c = Climb((0.0, 0.0), 0.0, (2, 0), ClimbParams(stairs_centre=False, peek_back=0.0))
    t = 0.0
    while c.request is None and t < 30.0:
        c.step(ExecObs(t, 0.0, 0.0, 0.0, (2.0, 15.0, 6.0), stairs_dist=1.0))
        t += 0.05
    assert c.request is not None and t <= 2.0, (t, c.log)


def test_ai_stairs_lined_up_waits_for_calm_at_most_settle_max():
    from lite3_tiles.executor import AIStairs, ClimbParams
    a = AIStairs((0.0, 0.0), 0.0, (2, 0), (2.0, 0.0), ClimbParams(stairs_centre=False))
    t = 0.0
    while a.phase == 'CENTRE' and t < 30.0:
        a.step(ExecObs(t, 0.0, 0.0, 0.0, (2.0, 15.0, 6.0)))
        t += 0.05
    assert a.phase == 'ENTER' and t <= 2.0, (t, a.log)


def test_cross_holds_still_quietly_while_the_node_switches_gait():
    # L-course sim, 17 Nov: 'stop -0.88 m before the target' logged every tick (20 / s) while
    # the node switched to the flat gait past the target.
    c = Cross((1.0, 0.0), 0.0)
    c.step(ExecObs(0.0, 0.5, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='CROSSING'))
    for k in range(40):
        cmd, st = c.step(ExecObs(0.1 + 0.05 * k, 1.88, 0.0, 0.0, (0.1, 0.1, 0.1),
                                 node_state='SWITCH_TO_FLAT'))
        assert st == 'RUNNING' and cmd.is_zero()
    assert sum('before the target' in x for x in c.log) <= 1, c.log


def test_a_crossing_onto_a_module_goal_to_face_from_stops_on_it():
    # Random course 5 (17 Nov): a curtain check from the ladder (1, -2); every CROSS onto it
    # crossed it and the blocks beyond as one zone, a tile past it, back and forth for 230 s.
    tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'uneven'})
    for face, stop in ((1, True), (None, False)):
        ex = Executor(tm, (0, 0), 0, (1, 0), use_terrain_node=True, face=face)
        ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
        assert isinstance(ex.routine, Cross), ex.log
        assert ex.routine.stop_on == stop and ex.keep_rugged == stop, (face, ex.log)


def test_no_crossing_centring_from_the_rugged_hold():
    # 17 Nov F3 462.7-466.2 s: after SideCross and a stairs look (a new executor, after_side
    # lost) the CROSS off the ladder centred: 30 cm sideways over the slats, rear onto the wall.
    tm = tile_map({(1, 0): 'uneven', (2, 0): 'uneven', (3, 0): 'flat'})
    ex = Executor(tm, (1, 0), 0, (3, 0), use_terrain_node=True)
    ex.step(ExecObs(0.0, 1.0, 0.3, 0.0, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD'))
    assert isinstance(ex.routine, Cross) and ex.routine.centring is False, ex.log
    ex = Executor(tm, (1, 0), 0, (3, 0), use_terrain_node=True)
    ex.step(ExecObs(0.0, 1.0, 0.3, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert isinstance(ex.routine, Cross) and ex.routine.centring is not False, 'FLAT: as before'


def _dead_end():
    """Course 2's (1, 2) as (0, 0): reached over a module (-1, 0), the stairs (1, 0), walls."""
    tm = tile_map({(-1, 0): 'uneven', (0, 0): 'uneven', (1, 0): 'uneven', (2, 0): 'flat'})
    for n in ((0, 1), (0, -1)):
        tm.close_edge((0, 0), n)
    tm.set_stairs((1, 0), 0, 1)
    return tm


def test_turns_on_the_dead_end_before_the_stairs_hold_the_rugged_gait_and_centre():
    # Course 2's (1, 2): every CROSS onto it ended 'stopped at a wall' 0.19-0.29 m short with
    # the node CROSSING; the turn to the stairs could not centre forward ('centring first: +31
    # .. +35 cm ahead', L4x / L4z / L5c) and swept its corner to 1-5 cm of the walls (R3, F1).
    from lite3_tiles.routines import Turn
    ex = Executor(_dead_end(), (0, 0), 1, (2, 0), use_terrain_node=True)     # facing left
    ex.step(ExecObs(0.0, -0.3, 0.0, math.pi / 2, (0.1, 0.1, 0.1), node_state='CROSSING',
                    node_blocked=True))
    assert isinstance(ex.routine, Turn) and ex.take_rugged_request(), ex.log
    # The stairs look / room photos there (a face turn): the same, no flat way off.
    ex = Executor(_dead_end(), (0, 0), 1, (0, 0), use_terrain_node=True, face=0)
    ex.step(ExecObs(0.0, -0.3, 0.0, math.pi / 2, (0.1, 0.1, 0.1), node_state='CROSSING',
                    node_blocked=True))
    assert isinstance(ex.routine, Turn) and ex.take_rugged_request(), ex.log
    # A flat way off: the hold too (21 Nov gait audit, finding 6; the step off the module after
    # it is a CROSS now, so no WALK leaves the module in the hold).
    tm = _dead_end()
    tm.tiles[(-1, 0)].kind = 'flat'
    ex = Executor(tm, (0, 0), 1, (0, 0), use_terrain_node=True, face=0)
    ex.step(ExecObs(0.0, -0.3, 0.0, math.pi / 2, (0.1, 0.1, 0.1), node_state='CROSSING',
                    node_blocked=True))
    assert isinstance(ex.routine, Turn) and ex.take_rugged_request(), ex.log


def _turn_on_the_dead_end(hold: bool):
    """
    Course 2's (1, 2) as (0, 0), closed loop: min body-to-wall clearance through the turn.

    Arrived facing +y over a module, stopped 0.30 m short and 0.20 m towards the +x wall (as
    on the robot: R3 / F1 / L4x poses); walls at +x and +y; the stairs at (-1, 0). The node:
    CROSSING and 'blocked' (it passes no linear move and caps turning at 0.15 rad/s, C6
    722-730 s) until the rugged hold, then pass-through.
    """
    from lite3_tiles.routines import Turn
    tm = tile_map({(0, 0): 'uneven', (0, -1): 'uneven', (-1, 0): 'uneven', (-2, 0): 'flat'})
    tm.close_edge((0, 0), (1, 0))
    tm.close_edge((0, 0), (0, 1))
    tm.set_stairs((-1, 0), 2, 1)
    ex = Executor(tm, (0, 0), 1, (-2, 0), use_terrain_node=True)
    if not hold:
        ex._hold_for_turn = lambda o, on_module: None           # as before
    r = FakeRobot(x=0.20, y=-0.30, yaw=math.pi / 2, seed=4, drift=0.0, yaw_noise=0.0,
                  min_ang=0.1)
    h = tm.grid.size / 2.0
    walls = [((h, -h), (h, h)), ((-h, h), (h, h))]
    held, worst, turned = False, math.inf, False
    while r.t < 90.0:
        o = r.obs()
        state = 'RUGGED_HOLD' if held else 'CROSSING'
        cmd, st = ex.step(ExecObs(o.t, o.x, o.y, o.yaw, o.rates_dps, node_state=state,
                                  node_blocked=not held))
        if ex.take_rugged_request():
            held = True
        if not held:
            cmd = Cmd(0.0, 0.0, max(-0.15, min(0.15, cmd.wz)))
        if isinstance(ex.routine, Turn):
            turned = True
            c, s = math.cos(r.yaw), math.sin(r.yaw)
            for (x0, y0), (x1, y1) in walls:
                for k in range(51):
                    px = x0 + (x1 - x0) * k / 50 - r.x
                    py = y0 + (y1 - y0) * k / 50 - r.y
                    u, v = c * px + s * py, -s * px + c * py
                    du, dv = abs(u) - 0.305, abs(v) - 0.185
                    d = math.hypot(max(du, 0), max(dv, 0)) if du > 0 or dv > 0 else max(du, dv)
                    worst = min(worst, d)
        elif turned:
            break
        r.step(cmd)
    return worst, turned


def test_the_turn_to_the_stairs_on_the_dead_end_clears_the_walls():
    before, t0 = _turn_on_the_dead_end(hold=False)
    after, t1 = _turn_on_the_dead_end(hold=True)
    assert t0 and t1
    assert before < 0.0, f'as on the robot: into the side wall ({100 * before:+.0f} cm)'
    assert after >= 0.10, f'centred first: {100 * after:+.0f} cm'


def test_the_climb_after_a_held_turn_lets_the_gait_go_flat():
    ex = Executor(_dead_end(), (0, 0), 0, (2, 0), use_terrain_node=True)     # facing the stairs
    ex.hold_tile = (0, 0)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD'))
    assert isinstance(ex.routine, Climb), ex.log
    ex.step(ExecObs(0.05, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD'))
    assert not ex.keep_rugged, 'the tile before the stairs: the flat gait (Climb.flat_first)'


def test_cross_does_not_centre_on_a_start_tile_far_away():
    c = Cross((1.0, 0.0), 0.0)
    c.start_xy = (0.0, 0.0)
    cmd, st = c.step(ExecObs(0.0, -3.0, 2.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert c.centring is False and st == 'RUNNING', c.log
    assert any('(odometry?): no centring' in x for x in c.log), c.log


def test_cross_centring_latches_once_within_tolerance():
    c = Cross((1.0, 0.0), 0.0)
    c.start_xy = (0.0, 0.0)
    rates = (2.0, 15.0, 6.0)
    c.step(ExecObs(0.0, 0.0, 0.01, 0.0, rates, node_state='FLAT'))       # within 3 cm
    cmd, _ = c.step(ExecObs(0.05, 0.0, 0.045, 0.0, rates, node_state='FLAT'))   # drifts out
    assert cmd.vy == 0.0 and cmd.vx == 0.0, 'no new correction after it was in tolerance'


def test_cross_block_counts_only_after_3_s_of_crossing_not_of_the_routine():
    # C6 684.16 s: blocked 0.08 s into CROSSING after 11 s of centring and APPROACH; the 3 s
    # grace had run from the routine's start and 'free' was seen in FLAT: the step failed
    # ('way blocked'), the edge went suspect and the same CROSS was sent again.
    c = Cross((1.0, 0.0), 0.0)
    t = 0.0
    for state in ['FLAT'] * 20 + ['APPROACH'] * 20 + ['SWITCH_TO_RUGGED'] * 20:
        t += 0.25
        c.step(ExecObs(t, -0.2, 0.0, 0.0, (0.1, 0.1, 0.1), node_state=state))
    t += 0.1
    cmd, st = c.step(ExecObs(t, -0.2, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='CROSSING',
                             node_blocked=True, node_steering=True))
    assert st == 'RUNNING' and not c.blocked_early, c.log[-3:]
    cmd, st = c.step(ExecObs(t + 3.1, -0.2, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='CROSSING',
                             node_blocked=True, node_steering=True))
    assert st == 'FAILED' and c.blocked_early, 'still held after 3 s of crossing: blocked'


def test_cross_steering_keeps_the_nodes_lane():
    # C6 685.6-686.5 s: the node staged 12 cm to the turn side; when it let the planner steer,
    # WALK pulled the robot back onto the tile's centre line.
    c = Cross((1.0, 0.0), 0.0)
    for k in range(5):                         # the node's APPROACH put it there
        c.step(ExecObs(0.05 * k, -0.3, 0.12, 0.0, (0.1, 0.1, 0.1), node_state='APPROACH'))
    for k in range(5):
        cmd, st = c.step(ExecObs(0.3 + 0.05 * k, -0.2 + 0.01 * k, 0.12, 0.0, (0.1, 0.1, 0.1),
                                 node_state='CROSSING', node_steering=True))
    assert st == 'RUNNING' and cmd.vx > 0.0 and abs(cmd.vy) < 1e-9, cmd
    assert abs(c.lane_off - 0.12) < 1e-9


def test_cross_from_the_rugged_hold_keeps_no_lane():
    # 18 Nov random courses: after a SIDE the robot stood 0.25 m into the ladder; the CROSS off
    # it (RUGGED_HOLD -> CROSSING, no APPROACH) kept that as 'the lane': blocked by the next
    # doorway's post it stepped away, clear it stepped back onto the post (77 contact ticks).
    c = Cross((1.0, 0.0), 0.0)
    c.step(ExecObs(0.0, -0.4, 0.2, 0.0, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD'))
    for k in range(5):
        cmd, st = c.step(ExecObs(0.05 * (k + 1), -0.4, 0.2, 0.0, (0.1, 0.1, 0.1),
                                 node_state='CROSSING', node_steering=True))
    assert c.lane_off is None
    assert st == 'RUNNING' and cmd.vy < 0.0, ('back towards the tile line', cmd)


def test_a_push_lines_up_on_the_tile_line_first():
    # 18 Nov random courses: a walk through 'a way walked before' started 0.25 m off the line
    # after a SIDE, at most 0.05 m/s sideways, and ran into the doorway's post.
    c = Cross((1.0, 0.0), 0.0)
    c.engaged, c.pushing = True, True
    cmd, st = c.step(ExecObs(0.0, -0.6, 0.22, 0.0, (0.1, 0.1, 0.1), node_state='CROSSING'))
    assert st == 'RUNNING' and cmd.vx == 0.0 and cmd.vy < -0.05, cmd
    cmd, st = c.step(ExecObs(0.1, -0.6, 0.03, 0.0, (0.1, 0.1, 0.1), node_state='CROSSING'))
    assert cmd.vx > 0.0 and abs(cmd.vy) <= 0.05, ('on the line: walk on', cmd)


def test_cross_sidesteps_only_to_a_doorway_narrower_than_the_tile():
    # C6 684.3-685.1 s: held at the slope's edge, it stepped 9 cm to the 'doorway's' middle:
    # the middle of a fully open edge, off the node's lane.
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat'}
    for gap, door in ((0.98, False), (0.5, True)):
        tm = tile_map(kinds)
        tm.edges[edge_key((0, 0), (1, 0))] = EdgeInfo('open', gap=gap, gap_xy=(0.51, 0.0))
        ex = Executor(tm, (0, 0), 0, (2, 0), use_terrain_node=True)
        ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
        assert isinstance(ex.routine, Cross), ex.log
        assert (ex.routine.door_xy is not None) == door, (gap, ex.routine.door_xy)


def test_a_turn_on_a_module_with_the_node_still_crossing_holds_the_rugged_gait_first():
    # C6 692.6-717.3 s: 25 s for 89 deg on the slope, the node CROSSING (held at a wall after
    # the CROSS): capped at 0.15 rad/s with stops. In the rugged hold the turn is pass-through.
    from lite3_tiles.routines import Turn
    tm = tile_map({(0, 0): 'uneven', (0, 1): 'uneven', (0, 2): 'flat'})
    ex = Executor(tm, (0, 0), 0, (0, 2), use_terrain_node=True)
    o = ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='CROSSING', node_blocked=True)
    ex.step(o)
    assert isinstance(ex.routine, Turn), ex.log
    assert ex.take_rugged_request() and not ex.take_rugged_request(), 'once'
    assert ex.keep_rugged, 'never the flat gait on the module'
    held = ExecObs(0.1, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD')
    assert not ex.terrain_wanted(held), 'the turn in pass-through'
    assert any('rugged hold first' in x for x in ex.log), ex.log
    # The map flickers the module to 'flat' during the turn: still the rugged gait there.
    ex.routine = None
    tm.tiles[(0, 0)].kind = 'flat'
    ex.step(ExecObs(5.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD'))
    assert ex.keep_rugged, ex.log[-3:]
    # Not on flat ground, nor when the node is already FLAT / RUGGED_HOLD.
    for kinds, state in (({(0, 0): 'flat', (0, 1): 'flat'}, 'CROSSING'),
                         ({(0, 0): 'uneven', (0, 1): 'uneven'}, 'RUGGED_HOLD')):
        ex = Executor(tile_map(kinds), (0, 0), 0, (0, 1), use_terrain_node=True)
        ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state=state))
        assert not ex.take_rugged_request(), (kinds, state, ex.log)
    # With flat ground next too (21 Nov gait audit, finding 6; it was left out because a WALK
    # off the module in the hold stayed rugged in pass-through, random course 2: that step is
    # a CROSS now, test_gait_audit).
    ex = Executor(tile_map({(0, 0): 'uneven', (0, 1): 'flat'}), (0, 0), 0, (0, 1),
                  use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='CROSSING'))
    assert ex.take_rugged_request(), ex.log


def _push_cross(x0=0.9):
    """Start a push: a Cross to (2, 0) (1 m tiles), held by the node at x0 on its only way."""
    c = Cross((2.0, 0.0), 0.0)
    c.tile_size, c.force_push = 1.0, True
    c.engaged = c.seen_free = True
    for k in range(5):                     # standing, level, z 0
        c.step(ExecObs(0.1 * k, x0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='CROSSING',
                       roll_deg=1.0, pitch_deg=1.0, z=0.0))
    c.step(ExecObs(0.5, x0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='CROSSING',
                   node_blocked=True, roll_deg=1.0, pitch_deg=1.0, z=0.0))
    assert c.pushing, c.log
    return c


def _push_obs(t, x, pitch=1.0, z=0.0, roll=1.0, down=None):
    return ExecObs(t, x, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='CROSSING', node_blocked=True,
                   roll_deg=roll, pitch_deg=pitch, z=z, step_down_m=down)


def test_a_push_that_ends_across_an_edge_not_level_finishes_the_step():
    # 18 Nov D1 (80.8-88.6 s): the push off the ladder stopped at its 0.40 m on the box's end
    # rim, 4-13 cm up, pitched 5-9 deg; the node refused, the robot stood, tipped off and slid
    # into the wall. Across the edge and not level: on until the body is past the edge.
    c = _push_cross()
    assert c.push_edge == 0.5, 'the edge half a tile on from the start tile centre'
    for k in range(10):                     # up onto the rim
        c.step(_push_obs(0.6 + 0.5 * k, 0.9 + 0.04 * k, pitch=7.0, z=0.07))
    cmd, st = c.step(_push_obs(5.6, 1.30, pitch=7.0, z=0.07))
    assert st == RUNNING and c.pushing and c.push_phase == 'FINISH', c.log[-2:]
    assert cmd.vx > 0.0 and any('finish the step' in x for x in c.log)
    cmd, st = c.step(_push_obs(7.0, 1.50, pitch=20.0, z=0.0, down=0.3))
    assert c.push_phase == 'FINISH' and cmd.vx > 0.0, 'stepping down: on'
    cmd, st = c.step(_push_obs(9.0, 1.76, pitch=2.0, z=-0.08))
    assert st == RUNNING and not c.pushing and any('over the edge' in x for x in c.log), c.log[-2:]
    assert abs(c.pushed_m - 0.86) < 1e-6


def test_a_push_stuck_across_an_edge_walks_back_to_its_start():
    c = _push_cross()
    c.step(_push_obs(3.0, 1.10, pitch=7.0, z=0.07))
    c.step(_push_obs(5.6, 1.30, pitch=7.0, z=0.07))
    assert c.push_phase == 'FINISH'
    c.step(_push_obs(7.0, 1.33, pitch=7.0, z=0.07))
    cmd, st = c.step(_push_obs(9.7, 1.33, pitch=7.0, z=0.07))     # no 5 cm on in 4 s
    assert c.push_phase == 'BACK' and cmd.vx < 0.0, c.log[-2:]
    assert abs(cmd.vx + 0.06) < 1e-9 and cmd.wz == 0.0
    cmd, st = c.step(_push_obs(12.0, 1.10, pitch=7.0, z=0.07))
    assert st == RUNNING and cmd.vx < 0.0
    cmd, st = c.step(_push_obs(16.0, 0.92, pitch=1.0, z=0.0))
    assert st == FAILED and c.blocked_early and c.backed_off and c.pushed_m == 0.0, c.log[-2:]
    assert cmd.vx == 0.0 and any('back where the push started' in x for x in c.log)


def test_a_push_that_ends_level_hands_back_as_before():
    for z, pitch, x0 in ((0.0, 1.0, 0.9),       # across the edge, level and at the same height
                         (0.10, 8.0, 0.5)):     # up and pitched, but on the next tile (ramp)
        c = _push_cross(x0)
        c.step(_push_obs(3.0, x0 + 0.2, pitch=pitch, z=z))
        cmd, st = c.step(_push_obs(5.6, x0 + 0.40, pitch=pitch, z=z))
        assert st == RUNNING and not c.pushing and c.push_phase == 'PUSH', (x0, c.log[-2:])
        assert abs(c.pushed_m - 0.40) < 1e-6 and cmd.vx == 0.0


def test_a_push_walks_back_when_pitched_and_stops_when_rolled():
    c = _push_cross()
    cmd, st = c.step(_push_obs(1.0, 1.0, pitch=27.0))       # no step down seen: over 25
    assert c.push_phase == 'BACK' and cmd.vx < 0.0, c.log[-1:]
    c = _push_cross()
    c.step(_push_obs(1.0, 1.0, pitch=5.0, down=0.45))       # a step down just ahead
    cmd, st = c.step(_push_obs(1.5, 1.05, pitch=32.0))
    assert c.push_phase == 'PUSH' and cmd.vx > 0.0, 'stepping down: up to 35 deg'
    cmd, st = c.step(_push_obs(2.0, 1.08, pitch=37.0))
    assert c.push_phase == 'BACK' and cmd.vx < 0.0
    cmd, st = c.step(_push_obs(2.5, 1.05, pitch=46.0))
    assert st == FAILED and cmd.vx == 0.0, 'walking back: a hard stop at 45 deg'
    c = _push_cross()
    cmd, st = c.step(_push_obs(1.0, 1.0, roll=22.0))        # sideways: stop at once
    assert st == FAILED and cmd.vx == 0.0 and not c.pushing
    assert any('roll 22' in x for x in c.log)


def test_a_push_onto_the_goal_tile_that_walks_back_ends_at_the_goal():
    c = _push_cross()
    c.goal_pushed = True
    c.step(_push_obs(1.0, 1.0, pitch=27.0))
    cmd, st = c.step(_push_obs(3.0, 0.9, pitch=1.0))
    assert st == DONE and not c.blocked_early, c.log[-1:]


def test_a_push_that_walked_back_gets_no_second_push():
    tm = _fenced({(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat'})
    ex = Executor(tm, (0, 0), 0, (2, 0))
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='FLAT'))
    t = _refused(ex, 0.05)
    t = _refused(ex, t)
    assert ex.push_next
    ex.step(ExecObs(t, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING',
                    roll_deg=1.0, pitch_deg=1.0, z=0.0))
    r = ex.routine
    assert isinstance(r, Cross) and r.force_push and r.tile_size == tm.grid.size
    r.engaged = r.seen_free = True
    ex.step(_push_obs(t + 0.1, 0.0))
    assert r.pushing
    ex.step(_push_obs(t + 1.0, 0.1, pitch=27.0))            # pitched: back
    ex.step(_push_obs(t + 4.0, 0.01))
    assert ex.routine is None and ex.last_push[1] == 0.0, ex.log[-3:]
    assert tm.edge((0, 0), (1, 0)).state == 'wall', 'the third block closes it'
    assert not any('one more push' in x for x in ex.log)


def _course2_ramp_map():
    """Course 2 on 20 Nov (V14-V17): the ramp (1, 0), the ladder (1, 1), the floor (0, 1)."""
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (1, 1): 'uneven', (0, 1): 'flat'}
    tm = tile_map(kinds, walls=(((0, 0), (0, 1)),))
    for t in kinds:
        tm.tiles[t].visited = t in ((0, 0), (1, 0))
    for a, b in (((1, 0), (2, 0)), ((1, 0), (1, -1)), ((1, 1), (2, 1)), ((1, 1), (1, 2)),
                 ((0, 1), (-1, 1)), ((0, 1), (0, 2))):
        tm.close_edge(a, b)
    tm.modules[(1, 1)] = ('ladder', 'u')                 # slots along i: entered across (C)
    return tm


def test_side_cross_from_a_ramp_tile_only_with_side_from_module():
    # 20 Nov V14-V17: on the ramp (1, 0) facing left, the ladder (1, 1) ahead, then left onto
    # (0, 1). side_from_module: SideCross from the ramp (module turn, tilt stop at 30 deg);
    # off (the default): the CROSS onto the ladder as before (the step off the ladder follows).
    from lite3_tiles.executor import SideCross, SideOff, SideParams

    def first(from_module):
        ex = Executor(_course2_ramp_map(), (1, 0), 1, (0, 1),
                      ExecParams(side_cross=True, side_from_module=from_module,
                                 side=SideParams(cases='CD')), use_terrain_node=True)
        ex.step(ExecObs(0.0, 1.0, 0.0, math.pi / 2, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD'))
        return ex
    ex = first(True)
    assert isinstance(ex.routine, SideCross) and not isinstance(ex.routine, SideOff), ex.log
    assert ex.routine.p.tilt_max == 30.0
    assert any('(1, 0) (a module): SIDE over (1, 1) (ladder case C)' in m for m in ex.log)
    ex = first(False)
    assert isinstance(ex.routine, Cross), ex.log


def test_on_an_identified_ladder_a_turn_is_a_sidestep_off_it():
    # 20 Nov V14 / V17: on the ladder (1, 1) facing left, the plan turned left on the slats
    # (V14: roll -55 deg). Now SIDEOFF: sideways left onto (0, 1), still facing left, no turn.
    from lite3_tiles.executor import SideOff
    tm = _course2_ramp_map()
    ex = Executor(tm, (1, 1), 1, (0, 1), ExecParams(side_cross=True), use_terrain_node=True)
    r = FakeRobot(x=1.0, y=1.0, yaw=math.pi / 2, seed=1)
    state, first, turned = 'RUGGED_HOLD', None, False
    while r.t < 60.0 and not ex.done_steps:
        o = obs(r)
        o.node_state, o.tilt_deg = state, 3.0
        cmd, st = ex.step(o)
        first = first or ex.routine
        turned |= abs(cmd.wz) > 0.25
        ex.take_rugged_request()
        r.step(cmd)
    assert isinstance(first, SideOff), ex.log
    assert ex.done_steps[0] == 'SIDEOFF->(0, 1)', (ex.done_steps, ex.log)
    assert ex.tile == (0, 1) and ex.heading == 1, ex.log
    assert abs(r.x) <= 0.1 and abs(r.y - 1.0) <= 0.1 and not turned, (r.x, r.y)
    assert abs(math.degrees(r.yaw) - 90.0) < 6.0
    assert any('no turn left on the slats: SIDEOFF sideways left onto (0, 1)' in m
               for m in ex.log), ex.log
    ex = Executor(_course2_ramp_map(), (1, 1), 1, (0, 1),
                  ExecParams(side_cross=True, ladder_step_off=False), use_terrain_node=True)
    ex.step(ExecObs(0.0, 1.0, 1.0, math.pi / 2, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD'))
    assert not isinstance(ex.routine, SideOff), ex.log      # off: the turn as before


def test_no_step_off_on_an_unidentified_module_a_turn_round_backs_off():
    from lite3_tiles.executor import BackOff, SideOff
    tm = _course2_ramp_map()
    tm.modules.pop((1, 1))
    ex = Executor(tm, (1, 1), 1, (0, 1), ExecParams(side_cross=True), use_terrain_node=True)
    ex.step(ExecObs(0.0, 1.0, 1.0, math.pi / 2, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD'))
    assert ex.routine is not None and not isinstance(ex.routine, SideOff), ex.log
    tm = _course2_ramp_map()
    tm.close_edge((1, 1), (0, 1))                          # the only way off: back the way in
    ex = Executor(tm, (1, 1), 1, (1, 0), ExecParams(side_cross=True), use_terrain_node=True)
    ex.step(ExecObs(0.0, 1.0, 1.0, math.pi / 2, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD'))
    # (21 Nov review: no turn round on the slats either: straight back onto the ramp it came
    # from, in the rugged gait)
    assert isinstance(ex.routine, BackOff) and ex.after.tile == (1, 0), ex.log
    assert any('no turn round on the slats' in m and 'BACKOFF straight back onto (1, 0) '
               '(a module: in the rugged gait)' in m for m in ex.log), ex.log
    assert not any('turning on the slats' in m or 'turns round on the slats' in m
                   for m in ex.log), ex.log


def test_a_push_through_holds_while_the_odometry_jumps():
    # 20 Nov V15: the push onto the ladder (terrain node in pass-through) went on with FAST-LIO
    # lost. Now it holds still until the odometry is steady again.
    c = Cross((1.0, 0.0), 0.0)
    c.pushing, c.push_from, c.t0 = True, (0.0, 0.0), 0.0
    o = ExecObs(1.0, 0.3, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='CROSSING')
    o.odom_bad = True
    cmd, st = c._push(o, 0.7)
    assert st == RUNNING and cmd.vx == cmd.vy == cmd.wz == 0.0
    assert any('odometry jumping' in m for m in c.log), c.log


def _ladder_then_blocks_map():
    """Old course 2 (sim_course2): start (0, 0), ladder (1, 0) ahead, blocks (1, 1) to its left."""
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (1, 1): 'uneven'}
    tm = tile_map(kinds)
    tm.tiles[(0, 0)].visited = tm.tiles[(1, 0)].visited = True
    for a, b in (((1, 0), (2, 0)), ((1, 0), (1, -1)), ((0, 0), (0, 1)), ((0, 0), (0, -1)),
                 ((1, 1), (2, 1)), ((1, 1), (0, 1))):
        tm.close_edge(a, b)
    tm.modules[(1, 0)] = ('ladder', 'v')                 # slots across the way in (C)
    tm.modules[(1, 1)] = ('blocks', None)
    return tm


def test_on_a_ladder_with_a_module_beside_it_back_off_instead_of_a_sidestep():
    # 20 Nov, the user: sideways off a ladder only onto flat floor; else straight back to the
    # flat tile the robot came from (the course 2 replica's blocks: the sidestep onto them
    # failed and was retried for 250 s). Heading kept, no turn on the slats.
    from lite3_tiles.executor import BackOff
    tm = _ladder_then_blocks_map()
    ex = Executor(tm, (1, 0), 0, (1, 1), ExecParams(side_cross=True), use_terrain_node=True)
    r = FakeRobot(x=1.0, y=0.0, yaw=0.0, seed=1)
    first, turned = None, False
    while r.t < 40.0 and not ex.done_steps:
        o = obs(r)
        o.node_state, o.tilt_deg = 'RUGGED_HOLD', 3.0
        cmd, st = ex.step(o)
        first = first or ex.routine
        turned |= abs(cmd.wz) > 0.25
        r.step(cmd)
    assert isinstance(first, BackOff), ex.log
    assert ex.done_steps[0] == 'BACKOFF->(0, 0)', (ex.done_steps, ex.log)
    assert ex.tile == (0, 0) and ex.heading == 0 and not turned, ex.log
    assert r.x < 0.2 and abs(r.y) < 0.1, (r.x, r.y)
    assert any('(1, 1) is not flat floor' in m and 'BACKOFF straight back onto (0, 0)' in m
               for m in ex.log), ex.log


def test_no_sidestep_off_through_an_opening_narrower_than_side_min_gap():
    # 21 Nov sim_random seeds 2, 3, 8, 10: SideOff sidestepped through 0.56 m doorways (the
    # body's 0.61 m length side-on) and touched the posts; it ignored side_min_gap. Now the
    # gap counts as for SideCross: narrower, straight back (and the arc), not sideways.
    from lite3_tiles.executor import BackOff, SideOff, SideParams
    tm = _ladder_then_blocks_map()
    tm.modules[(1, 1)] = ('flat', None)
    tm.tiles[(1, 1)].kind = 'flat'
    e = tm.edge((1, 0), (1, 1))
    e.gap, e.gap_xy = 0.52, (1.0, 0.5)

    def first(min_gap):
        ex = Executor(tm, (1, 0), 0, (1, 1), ExecParams(side_cross=True,
                                                        side=SideParams(min_gap=min_gap)),
                      use_terrain_node=True)
        ex.step(ExecObs(0.0, 1.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD'))
        return ex
    ex = first(0.0)                                      # the default: any opening, as before
    assert isinstance(ex.routine, SideOff), ex.log
    assert any('SIDEOFF sideways left onto (1, 1)' in m and 'opening 0.52 m' in m
               for m in ex.log), ex.log
    ex = first(0.6)
    assert isinstance(ex.routine, BackOff), ex.log
    assert any('the opening onto (1, 1) maps 0.52 m (< side_min_gap 0.60 m): BACKOFF' in m
               for m in ex.log), ex.log
    e.gap = 0.9
    assert isinstance(first(0.6).routine, SideOff)       # wide enough: sideways
    e.gap = 0.52
    tm.close_edge((1, 0), (0, 0))                        # no way back: sideways all the same,
    ex = first(0.6)                                      # not a turn on the slats
    assert isinstance(ex.routine, SideOff), ex.log
    assert any('no way straight back: sideways all the same' in m for m in ex.log), ex.log


def test_after_backing_off_the_arc_takes_the_ladder():
    from lite3_tiles.arc import ArcCross
    tm = _ladder_then_blocks_map()
    tm.backed_off = {(1, 0)}
    tm.tiles[(1, 0)].visited = False
    ex = Executor(tm, (0, 0), 0, (1, 1), ExecParams(side_cross=True, ladder_arc=True),
                  use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.1, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='CROSSING'))
    assert isinstance(ex.routine, ArcCross), ex.log
    ex = Executor(tm, (0, 0), 0, (1, 1), ExecParams(side_cross=True, ladder_arc=True),
                  use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.1, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='SWITCH_TO_FLAT'))
    assert ex.routine is None                    # a gait switch under way: wait for it first


def test_a_failed_sidestep_is_not_tried_again_and_backs_off_once():
    from lite3_tiles.executor import BackOff, SideOff
    tm = _course2_ramp_map()                          # (0, 1) beside the ladder is flat
    tm.tiles[(1, 0)].kind = 'flat'                    # ... and the tile behind it (not a ramp)
    tm.side_off_failed = {((1, 1), (0, 1))}
    ex = Executor(tm, (1, 1), 1, (0, 1), ExecParams(side_cross=True), use_terrain_node=True)
    ex.step(ExecObs(0.0, 1.0, 1.0, math.pi / 2, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD'))
    assert isinstance(ex.routine, BackOff) and not isinstance(ex.routine, SideOff), ex.log
    assert (1, 1) not in getattr(tm, 'backed_off', set())   # only once the back-off is done
    tm.backed_off = {(1, 1)}                                  # (as after a back-off done)
    # once per ladder: backed off already, no second back-off; and no turn on the slats
    # either (21 Nov review): the run stops with the robot on the ladder
    ex = Executor(tm, (1, 1), 1, (0, 1), ExecParams(side_cross=True), use_terrain_node=True)
    _, st = ex.step(ExecObs(0.0, 1.0, 1.0, math.pi / 2, (0.1, 0.1, 0.1),
                            node_state='RUGGED_HOLD'))
    assert ex.routine is None and st == FAILED and ex.fail_reason == 'ladder', ex.log
    assert any('ladder: no safe way off (1, 1)' in m for m in ex.log), ex.log
    assert not any('turning on the slats' in m for m in ex.log), ex.log


def test_off_the_ladder_onto_an_unmapped_tile_the_rugged_gait_is_kept():
    # 20 Nov V31: the arc ended on course 3's blocks (1, 1), unknown on the map (the sensors'
    # blind spot round the ladder's corner); with nothing uneven ahead the executor let the
    # node switch to the flat gait on the blocks. Now rugged until the tile reads flat.
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (1, 2): 'flat'}
    tm = tile_map(kinds)
    tm.tiles[(0, 0)].visited = tm.tiles[(1, 0)].visited = True
    tm.edges[edge_key((1, 0), (1, 1))] = EdgeInfo('open')
    tm.edges[edge_key((1, 1), (1, 2))] = EdgeInfo('open')
    ex = Executor(tm, (1, 1), 1, (1, 2), ExecParams(), use_terrain_node=True)
    ex.after_side = True                              # as after the arc
    ex.step(ExecObs(0.0, 1.0, 1.0, math.pi / 2, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD'))
    assert ex.keep_rugged, ex.log
    assert any('not mapped yet (after the ladder): keep the rugged gait' in m for m in ex.log)
    tm.tiles.setdefault((1, 1), TileInfo()).kind = 'flat'      # now it reads flat
    ex2 = Executor(tm, (1, 1), 1, (1, 2), ExecParams(), use_terrain_node=True)
    ex2.after_side = True
    ex2.step(ExecObs(0.0, 1.0, 1.0, math.pi / 2, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert not any('not mapped yet' in m for m in ex2.log), ex2.log


def _arc_end_map(read_all=False):
    """Course 3 (V31): the arc over the ladder (1, 0) ended on (1, 1); the room (0, 1) beside."""
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (1, 1): 'uneven', (1, 2): 'flat'}
    tm = tile_map(kinds)
    for t in ((0, 0), (1, 0), (1, 1)):
        tm.tiles[t].visited = True
    tm.modules[(1, 0)] = ('ladder', 'v')
    tm.edges.pop(edge_key((1, 1), (0, 1)), None)        # the room's opening: not read yet
    if read_all:
        tm.close_edge((1, 1), (0, 1))
    tm.close_edge((1, 1), (2, 1))
    tm.look_back_at = ((1, 1), (1, 0))
    return tm


def test_after_the_arc_a_look_at_an_unread_edge_of_its_end_tile():
    # 20 Nov V31 (the user): the room (0, 1) beside the arc's end tile (1, 1) was behind the
    # robot; its opening read only 35 s later. Now: turn to face it, stand still, then on.
    from lite3_tiles.executor import LookBack
    tm = _arc_end_map()
    ex = Executor(tm, (1, 1), 1, (1, 2), ExecParams(), use_terrain_node=True)
    r = FakeRobot(x=1.0, y=1.0, yaw=math.pi / 2, seed=1)
    first = None
    while r.t < 30.0 and not ex.done_steps:
        o = obs(r)
        o.node_state = 'RUGGED_HOLD'
        cmd, st = ex.step(o)
        first = first or ex.routine
        r.step(cmd)
    assert isinstance(first, LookBack), ex.log
    assert ex.heading == 2 and abs(abs(math.degrees(r.yaw)) - 180.0) < 8.0, (ex.log, r.yaw)
    assert any('the edge to (0, 1) not read yet: LOOK behind' in m for m in ex.log), ex.log
    ex.step(obs(r))                                      # the next step: nothing left unread
    assert tm.look_back_at is None and not isinstance(ex.routine, LookBack), ex.log[-3:]


def test_after_the_arc_every_unread_way_is_looked_at_nearest_first():
    # 21 Nov V41 (the user): two unread ways from the arc's end (1, 1), (1, 2) ahead and the
    # room (0, 1) behind; the look faced only the one ahead. Now each in turn, once.
    from lite3_tiles.executor import LookBack
    tm = _arc_end_map()
    tm.edges.pop(edge_key((1, 1), (1, 2)), None)         # ahead: not read yet either
    ex = Executor(tm, (1, 1), 1, (1, 2), ExecParams(), use_terrain_node=True)
    r = FakeRobot(x=1.0, y=1.0, yaw=math.pi / 2, seed=1)
    looks = []
    while r.t < 60.0 and len(looks) < 3:
        o = obs(r)
        o.node_state = 'RUGGED_HOLD'
        cmd, st = ex.step(o)
        if isinstance(ex.routine, LookBack) and (not looks or looks[-1] is not ex.routine):
            looks.append(ex.routine)
        if st != RUNNING:
            break
        r.step(cmd)
    said = [m for m in ex.log if 'LOOK' in m and 'after the arc' in m]
    assert len(said) == 2, said
    assert 'LOOK left' in said[0] and 'LOOK behind' in said[1], said


def test_after_the_arc_a_look_through_an_opening_into_a_tile_not_seen():
    # 21 Nov V40: the edge to the room (0, 1) had read open from the start tile, the room
    # itself never seen: no look-back, the robot went on over the stairs. Now looked at too.
    from lite3_tiles.executor import LookBack
    tm = _arc_end_map()
    tm.edges[edge_key((1, 1), (0, 1))] = EdgeInfo(state='open')
    assert (0, 1) not in tm.tiles
    ex = Executor(tm, (1, 1), 1, (1, 2), ExecParams(), use_terrain_node=True)
    ex.step(ExecObs(0.0, 1.0, 1.0, math.pi / 2, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD'))
    assert isinstance(ex.routine, LookBack), ex.log
    assert any('the opening to (0, 1), not seen yet: LOOK behind' in m for m in ex.log), ex.log


def test_no_look_back_when_all_read_on_a_ladder_or_switched_off():
    from lite3_tiles.executor import LookBack
    for tm, p, tile in ((_arc_end_map(read_all=True), ExecParams(), (1, 1)),
                        (_arc_end_map(), ExecParams(look_back_s=0.0), (1, 1))):
        ex = Executor(tm, tile, 1, (1, 2), p, use_terrain_node=True)
        ex.step(ExecObs(0.0, 1.0, 1.0, math.pi / 2, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD'))
        assert not isinstance(ex.routine, LookBack), ex.log
    tm = _arc_end_map()                                  # still on the ladder: not yet
    ex = Executor(tm, (1, 0), 1, (1, 1), ExecParams(), use_terrain_node=True)
    ex.step(ExecObs(0.0, 1.0, 0.0, math.pi / 2, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD'))
    assert not isinstance(ex.routine, LookBack) and tm.look_back_at == ((1, 1), (1, 0))


def _room_beside_map():
    """Robot on (0, 0); (0, 1) beside it seen with walls read, its way in not (V31)."""
    tm = tile_map({(0, 0): 'flat', (1, 0): 'flat', (0, 1): 'flat'})
    tm.tiles[(0, 0)].visited = True
    tm.edges.pop(edge_key((0, 0), (0, 1)))
    tm.edges.pop(edge_key((1, 0), (0, 1)), None)
    tm.close_edge((0, 1), (0, 2))
    tm.close_edge((0, 1), (-1, 1))
    tm.close_edge((0, 1), (1, 1))
    return tm


def test_at_a_stop_beside_a_possible_room_look_at_its_unread_way_in():
    # 20 Nov (the user): the look-back at every stop, not only after the arc.
    from lite3_tiles.executor import LookBack
    tm = _room_beside_map()
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(), use_terrain_node=False)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1)))
    assert isinstance(ex.routine, LookBack) and ex.after.heading == 1, ex.log
    assert any('(0, 1) could be a room' in m and 'LOOK left' in m for m in ex.log), ex.log
    # once per edge
    ex2 = Executor(tm, (0, 0), 0, (1, 0), ExecParams(), use_terrain_node=False)
    ex2.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1)))
    assert not isinstance(ex2.routine, LookBack), ex2.log


def test_no_look_round_at_a_ladder_a_tile_ahead_or_with_the_knob_off():
    from lite3_tiles.executor import LookBack
    tm = _room_beside_map()
    tm.modules[(0, 1)] = ('ladder', 'u')                 # a module, not a room
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(), use_terrain_node=False)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1)))
    assert not isinstance(ex.routine, LookBack), ex.log
    tm = _room_beside_map()
    ex = Executor(tm, (0, 0), 1, (1, 0), ExecParams(), use_terrain_node=False)
    ex.step(ExecObs(0.0, 0.0, 0.0, math.pi / 2, (0.1, 0.1, 0.1)))
    assert not isinstance(ex.routine, LookBack), ex.log      # facing it already
    tm = _room_beside_map()
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(look_back_s=0.0), use_terrain_node=False)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1)))
    assert not isinstance(ex.routine, LookBack), ex.log


# ------------------------------------------------- the low floor (21 Nov, 13 cm below the start)
@pytest.mark.parametrize('module, xy, tilt, on, expect', [
    (('flat', None), (0.0, 1.0), 1.5, True, True),       # level at the centre of a flat tile
    (('flat', None), (0.0, 1.3), 1.5, True, True),       # 0.30 m off its centre (K2)
    (('flat', None), (0.0, 1.4), 1.5, True, False),      # 0.40 m off its centre
    (('flat', None), (0.0, 1.0), 6.0, True, False),      # tilted
    (('ladder', 'u'), (0.0, 1.0), 1.5, True, False),     # not on a ladder
    (None, (0.0, 1.0), 1.5, True, False),                # not identified
    (('flat', None), (0.0, 1.0), 1.5, False, False)])    # ExecParams.level_hint off
def test_the_level_hint_only_level_near_the_centre_of_a_flat_tile(module, xy, tilt, on, expect):
    ex = Executor(_low_tile_map(module), (0, 1), 1, (-1, 1), ExecParams(level_hint=on),
                  use_terrain_node=True)
    ex.step(ExecObs(0.0, xy[0], xy[1], math.pi / 2, (0.1, 0.1, 0.1), node_state='CROSSING',
                    tilt_deg=tilt))
    assert ex.level_hint is expect


@pytest.mark.parametrize('module, on, expect', [
    (('flat', None), True, True), (('ladder', 'u'), True, False), (('flat', None), False, False)])
def test_a_cross_onto_a_low_flat_goal_stops_on_it(module, on, expect):
    """sim_lowcourse 'side', start high: the CROSS to the low tile went on over the ladder."""
    tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'uneven'})
    tm.tiles[(0, 0)].visited = True
    tm.modules[(1, 0)] = module
    tm.modules[(2, 0)] = ('ladder', 'v')
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(stop_on_low_goal=on), use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT', tilt_deg=1.0))
    assert isinstance(ex.routine, Cross), ex.log[-3:]
    assert ex.routine.stop_on is expect


def test_planning_from_a_low_flat_tile_waits_for_the_map_to_read_it_flat():
    """... then the arc over the ladder beside it, not a CROSS onto the slats (sim 'side')."""
    tm = _low_tile_map(('flat', None))
    ex = Executor(tm, (0, 1), 1, (-1, 1), ExecParams(low_tile_flat=False), use_terrain_node=True)
    for k in range(10):                                  # 1 s: held still
        cmd, _ = ex.step(ExecObs(0.1 * k, 0.0, 1.0, math.pi / 2, (0.1, 0.1, 0.1),
                                 node_state='FLAT', tilt_deg=1.0))
        assert ex.routine is None and abs(cmd.vx) + abs(cmd.vy) + abs(cmd.wz) < 1e-9
    assert any('waiting up to 3 s' in m for m in ex.log), ex.log[-3:]
    tm.tiles[(0, 1)].kind = 'flat'                       # the map reads it flat
    ex.step(ExecObs(1.0, 0.0, 1.0, math.pi / 2, (0.1, 0.1, 0.1), node_state='FLAT',
                    tilt_deg=1.0))
    assert ex.routine is not None


def test_planning_from_a_low_flat_tile_waits_at_most_level_hint_wait():
    tm = _low_tile_map(('flat', None))
    ex = Executor(tm, (0, 1), 1, (-1, 1), ExecParams(low_tile_flat=False), use_terrain_node=True)
    k = 0
    while ex.routine is None and k < 100:
        ex.step(ExecObs(0.1 * k, 0.0, 1.0, math.pi / 2, (0.1, 0.1, 0.1), node_state='FLAT',
                        tilt_deg=1.0))
        k += 1
    assert ex.routine is not None and 3.0 <= 0.1 * (k - 1) <= 3.2, k
    assert any('planned as a module' in m for m in ex.log)


@pytest.mark.parametrize('overrun, state, x, held', [
    (0.10, 'CROSSING', 1.12, True),       # 12 cm past the flat goal's centre, still crossing
    (0.10, 'CROSSING', 1.05, False),      # not yet
    (0.10, 'EXIT_CONFIRM', 1.12, False),  # the node is ending it itself
    (None, 'CROSSING', 1.12, False)])     # off (a module goal, or flat_goal_overrun 0)
def test_a_cross_onto_a_flat_goal_stops_once_past_its_centre(overrun, state, x, held):
    """sim_lowcourse 'side', start high: off the ladder the node ran on up onto the start tile."""
    from lite3_tiles.executor import Cross
    c = Cross((1.0, 0.0), 0.0)
    c.overrun = overrun
    c.step(ExecObs(0.0, 0.40, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING'))
    cmd, st = c.step(ExecObs(1.0, x, 0.0, 0.0, (0.5, 0.5, 0.2), node_state=state))
    assert c.rugged_request is held, c.log
    if held:
        assert st == RUNNING and cmd.is_zero()
        assert any('past the centre of the goal tile' in m for m in c.log), c.log


def test_the_cross_onto_a_flat_goal_gets_the_overrun_stop():
    """Off the ladder after the arc (after_side, rugged hold): the CROSS onto the flat tile."""
    tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat'})
    tm.tiles[(0, 0)].visited = True
    for p, expect in ((ExecParams(), 0.10), (ExecParams(flat_goal_overrun=0.0), None)):
        ex = Executor(tm, (1, 0), 0, (2, 0), p, use_terrain_node=True)
        ex.after_side = True
        ex.step(ExecObs(0.0, 1.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD',
                        tilt_deg=1.0))
        assert isinstance(ex.routine, Cross) and ex.routine.overrun == expect, ex.log[-3:]
    ex = Executor(tm, (0, 0), 0, (1, 0), use_terrain_node=True)        # onto the module
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT', tilt_deg=1.0))
    assert isinstance(ex.routine, Cross) and ex.routine.overrun is None, ex.log[-3:]


def test_no_overrun_stop_with_straight_on_next():
    """Random course 2: off the arc onto a flat tile, then straight on into the next module."""
    tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat', (3, 0): 'uneven',
                   (4, 0): 'flat'})
    tm.tiles[(0, 0)].visited = True
    tm.faced[(3, 0)] = {0}
    ex = Executor(tm, (1, 0), 0, (4, 0), use_terrain_node=True)
    ex.after_side = True
    ex.step(ExecObs(0.0, 1.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD',
                    tilt_deg=1.0))
    r = ex.routine
    assert isinstance(r, Cross) and r.overrun is None, ex.log[-3:]


def test_a_turn_on_flat_ground_waits_for_the_flat_gait_v41():
    # 21 Nov V41: on the low tile (1, 2) the CROSS stopped at its wall with the node still
    # CROSSING; 'another module close ahead' (the stairs (0, 2), the blocks) kept the rugged
    # gait and the turn ran through the node: 20-27 cm off centre, pitch -35 deg, abort.
    from lite3_tiles.routines import Turn
    kinds = {(1, 2): 'flat', (0, 2): 'uneven', (1, 1): 'uneven', (-1, 2): 'flat'}
    tm = tile_map(kinds)
    tm.tiles[(1, 2)].visited = True
    tm.close_edge((1, 2), (1, 3))
    tm.close_edge((1, 2), (2, 2))
    tm.modules[(0, 2)] = ('stairs', None)
    tm.modules[(1, 2)] = ('flat', None)
    ex = Executor(tm, (1, 2), 1, (0, 2), ExecParams(), use_terrain_node=True)
    o = ExecObs(0.0, 1.2, 1.95, math.pi / 2, (0.1, 0.1, 0.1), node_state='CROSSING')
    ex.step(o)
    assert ex.routine is None and ex.finish_request and not ex.keep_rugged, ex.log
    assert any('on flat ground ((1, 2)) next: finish the crossing' in m for m in ex.log), ex.log
    o = ExecObs(1.0, 1.2, 1.95, math.pi / 2, (0.1, 0.1, 0.1), node_state='FLAT')
    ex.step(o)
    assert isinstance(ex.routine, Turn) and ex.routine.centre is not None, ex.log[-3:]
    assert abs(ex.routine.centre[0] - 1.0) < 0.01 and abs(ex.routine.centre[1] - 2.0) < 0.01


def test_a_turn_on_a_module_keeps_the_rugged_gait():
    kinds = {(1, 2): 'uneven', (1, 3): 'flat', (0, 2): 'flat'}
    tm = tile_map(kinds)
    tm.tiles[(1, 2)].visited = True
    tm.close_edge((1, 2), (1, 3))
    tm.modules[(1, 2)] = ('blocks', None)
    ex = Executor(tm, (1, 2), 1, (0, 2), ExecParams(), use_terrain_node=True)
    ex.step(ExecObs(0.0, 1.0, 2.0, math.pi / 2, (0.1, 0.1, 0.1), node_state='CROSSING'))
    assert not ex.finish_request and not any('on flat ground' in m for m in ex.log), ex.log


def test_the_crossing_stops_on_the_arcs_end_tile_for_the_look_back_v44():
    # 21 Nov V44: the arc ended at the ladder's edge (still on (1, 0)); the CROSS over the
    # blocks (1, 1) went on to (1, 2) and the look-back at (1, 1) was dropped as too late.
    from lite3_tiles.executor import Cross
    tm = _arc_end_map()
    ex = Executor(tm, (1, 0), 1, (1, 2), ExecParams(), use_terrain_node=True)
    ex.step(ExecObs(0.0, 1.0, 0.3, math.pi / 2, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD'))
    assert isinstance(ex.routine, Cross) and ex.routine.stop_on, ex.log
    assert ex.after.tile == (1, 1), ex.after
    assert any("the arc's end tile (1, 1): stop on it" in m for m in ex.log), ex.log
    tm.look_back_at = None                               # none due: across as before
    ex = Executor(tm, (1, 0), 1, (1, 2), ExecParams(), use_terrain_node=True)
    ex.step(ExecObs(0.0, 1.0, 0.3, math.pi / 2, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD'))
    assert not any('stop on it to look round' in m for m in ex.log), ex.log


def test_straight_over_a_ladder_waits_for_its_far_edge_v45():
    # 21 Nov V45: the wall past the ladder (1, 0)-(2, 0) was lost in the start's grid fit;
    # the plan went straight over the ladder (no arc) and met the wall on it. Now: centre,
    # stand up to ladder_look_s for the far edge, then suspect. (ladder_peek off: the ladder
    # look replaces this when on; test_the_ladder_look_* below.)
    from lite3_tiles.routines import Walk
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (1, 1): 'flat', (2, 0): 'flat'}
    tm = tile_map(kinds)
    tm.tiles[(0, 0)].visited = True
    tm.modules[(1, 0)] = ('ladder', 'v')
    tm.edges.pop(edge_key((1, 0), (2, 0)), None)         # not read
    tm.tiles.pop((2, 0))                                 # unseen
    key = edge_key((1, 0), (2, 0))
    ex = Executor(tm, (0, 0), 0, (2, 0), ExecParams(ladder_peek=False), use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert ex.routine is None and key not in tm.suspect, ex.log
    assert any('its far edge to (2, 0) not read yet: stand and look' in m for m in ex.log)
    ex.step(ExecObs(3.5, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert key in tm.suspect, ex.log[-2:]
    # 30 cm off the tile's centre (V45): to the centre first
    tm.suspect.discard(key)
    ex = Executor(tm, (0, 0), 0, (2, 0), ExecParams(ladder_peek=False), use_terrain_node=True)
    ex.step(ExecObs(0.0, -0.3, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert isinstance(ex.routine, Walk), ex.log
    assert any('to the centre of (0, 0) (30 cm off)' in m for m in ex.log), ex.log
    # read (a wall): no wait
    tm.edges[key] = EdgeInfo('wall')
    ex = Executor(tm, (0, 0), 0, (1, 1), ExecParams(ladder_peek=False), use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert not any('far edge' in m for m in ex.log), ex.log


def test_stopping_on_the_arcs_end_module_keeps_the_rugged_gait_v47():
    # 21 Nov V47: the CROSS stopped on (1, 1), the blocks, for the look-back, but only flat tiles
    # past it: 'no module close ahead', the flat gait with all four feet on the blocks.
    tm = _arc_end_map()
    ex = Executor(tm, (1, 0), 1, (1, 2), ExecParams(), use_terrain_node=True)
    ex.step(ExecObs(0.0, 1.0, 0.3, math.pi / 2, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD'))
    assert ex.after.tile == (1, 1) and ex.routine.stop_on, ex.log
    assert ex.keep_rugged, ex.log
    assert not any('back to the flat gait' in m for m in ex.log), ex.log


@pytest.mark.parametrize('cap, state, x, tilt, held', [
    (0.93, 'CROSSING', 1.90, 2.0, False),      # 0.90 m past the centre: not yet
    (0.93, 'CROSSING', 1.95, 2.0, True),       # past the cap, level
    (0.93, 'EXIT_CONFIRM', 1.95, 2.0, True),   # the node still driving on (R6c)
    (0.93, 'CROSSING', 1.95, 12.0, False),     # tilted: the rear feet on the pipe still
    (0.93, 'CROSSING', 2.25, 12.0, True),      # past the hard cap, tilted or not
    (None, 'CROSSING', 2.50, 2.0, False)])     # off (not a fast roller crossing)
def test_the_fast_roller_crossing_stops_past_its_cap_r6c(cap, state, x, tilt, held):
    """22 Nov R6c: the node crossed on at 0.35 m/s, 1.53 m past the roller tile's centre."""
    c = Cross((1.0, 0.0), 0.0)
    c.fast_cap = cap
    c.step(ExecObs(0.0, 0.40, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING', tilt_deg=2.0))
    cmd, st = c.step(ExecObs(1.0, x, 0.0, 0.0, (0.5, 0.5, 0.2), node_state=state,
                             tilt_deg=tilt))
    assert c.rugged_request is held, c.log
    if held:
        assert st == RUNNING and cmd.is_zero()
        assert any('after the fast crossing' in m for m in c.log), c.log


def test_a_slip_while_the_node_drives_does_not_freeze_the_cross_r6c():
    """22 Nov R6c: the 'stop and wait' never reached the node and froze the step's checks."""
    c = Cross((1.0, 0.0), 0.0)
    c.fast_cap = 0.93
    c.step(ExecObs(0.0, 0.40, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING', tilt_deg=2.0))
    for k in range(1, 6):                      # jolting on the pipe, then past the cap
        c.step(ExecObs(0.1 * k, 0.40 + 0.4 * k, 0.0, 0.0, (60.0, 40.0, 100.0),
                       node_state='CROSSING', tilt_deg=2.0))
    assert any('while the terrain node drives the crossing' in m for m in c.log), c.log
    assert not any('stop and wait' in m for m in c.log), c.log
    assert c.slips >= 1 and c.rugged_request, c.log
    # held at something (the planner's commands pass), pushing, or not crossing: the slip
    # stop as before
    b = Cross((1.0, 0.0), 0.0)
    b.engaged = True
    rates = (60.0, 40.0, 100.0)
    assert b.slip_watch(ExecObs(1.0, 0.5, 0.0, 0.0, rates, node_state='CROSSING',
                                node_blocked=True))
    assert b.slip_watch(ExecObs(1.0, 0.5, 0.0, 0.0, rates, node_state='FLAT'))
    assert not b.slip_watch(ExecObs(1.0, 0.5, 0.0, 0.0, rates, node_state='EXIT_CONFIRM'))
    b.pushing = True
    assert b.slip_watch(ExecObs(1.0, 0.5, 0.0, 0.0, rates, node_state='CROSSING'))


def test_the_fast_roller_crossing_gets_its_cap():
    tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat', (3, 0): 'flat'})
    tm.tiles[(0, 0)].visited = True
    for p, expect in ((ExecParams(roller_speed_all_modules=True), True),
                      (ExecParams(roller_speed_all_modules=True, roller_overrun=0.0), False),
                      (ExecParams(), False)):                      # not a roller tile
        ex = Executor(tm, (0, 0), 0, (3, 0), p, use_terrain_node=True)
        ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT', tilt_deg=1.0))
        r = ex.routine
        assert isinstance(r, Cross) and not r.stop_on, ex.log[-3:]
        assert (r.fast_cap is not None) is expect, (p, r.fast_cap)
        if expect:
            assert r.fast_cap == pytest.approx(r.tile_size / 2 + 0.45)


def test_roller_crossing_sets_the_dash_and_back():
    from types import SimpleNamespace
    from lite3_tiles.executor import roller_crossing
    cr = SimpleNamespace(straight_speed=0.15, max_vx=0.20, dash=False, dash_speed=0.45,
                         dash_gap=0.10, dash_pause=1.0)
    base = (0.15, 0.20)
    line = roller_crossing(cr, base, 0.45, 0.8, ExecParams())
    assert cr.dash and cr.straight_speed == 0.15 and cr.dash_speed == 0.45 and cr.max_vx == 0.45
    assert 'before the pipe' in line
    assert roller_crossing(cr, base, 0.45, 0.8, ExecParams()) is None
    roller_crossing(cr, base, None, 0.8, ExecParams())
    assert not cr.dash and (cr.straight_speed, cr.max_vx) == base
    roller_crossing(cr, base, 0.35, 0.8, ExecParams(roller_dash=False))
    assert not cr.dash and cr.straight_speed == 0.35


def test_a_resume_off_the_floor_keeps_the_rugged_gait_on_a_flat_reading_tile():
    """22 Nov review: RUGGED_HOLD set by the resume was dropped on the first tick."""
    tm = tile_map({(0, 0): 'flat', (1, 0): 'flat'})
    tm.resume_rugged = (0, 0)
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(), use_terrain_node=True)
    ex._keep_on_module_start(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1,) * 3, node_state='RUGGED_HOLD'))
    assert ex.keep_rugged and 'resume_rugged' not in tm.__dict__, ex.log


def _ladder_ahead(sides_read=False, far=True):
    """(0, 0) flat, the ladder (1, 0), (2, 0) past it; its sides (1, +-1) read or not."""
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat'}
    tm = tile_map(kinds)
    tm.tiles[(0, 0)].visited = True
    tm.modules[(1, 0)] = ('ladder', 'v')
    if sides_read:
        for s in ((1, 1), (1, -1)):
            tm.edges[edge_key((1, 0), s)] = EdgeInfo('wall')
    if not far:
        tm.edges.pop(edge_key((1, 0), (2, 0)), None)
    return tm


def test_the_ladder_look_walks_up_then_looks_45_deg_to_each_unread_side():
    """22 Nov, the user: rooms beside a ladder were only found after crossing it."""
    from lite3_tiles.routines import Turn, Walk
    tm = _ladder_ahead()
    ex = Executor(tm, (0, 0), 0, (2, 0), ExecParams(), use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert isinstance(ex.routine, Walk) and ex.routine is ex.peek_routine, ex.log
    assert ex.routine.target[0] == pytest.approx(0.08) and abs(ex.routine.target[1]) < 1e-9
    assert any('its left side ((1, 1)), its right side ((1, -1)) not read' in m for m in ex.log)
    # at the look point: still ladder_peek_s, then 45 deg to the left side first
    ex.routine, ex.status = None, RUNNING
    t = 0.1
    while ex.routine is None and t < 4.0:
        ex.step(ExecObs(t, 0.08, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
        t += 0.1
    # 22 Nov, the user: 7 cm further first, square, then the 45 deg view (round that spot)
    assert isinstance(ex.routine, Walk) and ex.routine is ex.peek_routine, ex.log[-3:]
    assert ex.routine.target[0] == pytest.approx(0.15), ex.routine.target
    assert any('onto the look spot 7 cm away' in m for m in ex.log), ex.log[-2:]
    ex.routine = None
    ex.step(ExecObs(t, 0.15, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert isinstance(ex.routine, Turn) and ex.routine is ex.peek_routine, ex.log[-3:]
    assert t >= ExecParams().ladder_peek_s
    assert ex.routine.goal == pytest.approx(math.radians(45.0)), ex.routine.goal
    assert ex.routine.centre == pytest.approx((0.15, 0.0)), ex.routine.centre
    assert not ex._loop_guard(ExecObs(t, 0.08, 0.0, 0.0, (0.1,) * 3), ex.after)  # (exempt)


def test_no_ladder_look_with_its_sides_and_far_edge_read():
    tm = _ladder_ahead(sides_read=True)
    ex = Executor(tm, (0, 0), 0, (2, 0), ExecParams(), use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert isinstance(ex.routine, Cross), ex.log
    assert not any('ladder look' in m for m in ex.log), ex.log


def test_the_ladder_look_ends_with_the_far_edge_suspect_if_still_unread():
    tm = _ladder_ahead(sides_read=True, far=False)
    key = edge_key((1, 0), (2, 0))
    ex = Executor(tm, (0, 0), 0, (2, 0), ExecParams(), use_terrain_node=True)
    t = 0.0
    while key not in tm.suspect and t < 6.0:
        ex.step(ExecObs(t, 0.08, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
        ex.routine = None if ex.routine is ex.peek_routine else ex.routine
        t += 0.1
    assert key in tm.suspect and ((1, 0), 0) in tm.ladder_peeked, ex.log[-3:]
    assert any('still not read after the ladder look' in m for m in ex.log), ex.log[-3:]


@pytest.mark.parametrize('z_before, z_after, want', [
    (0.0, -0.13, 'SideCross'),     # the tile beside it the low floor: the turn before (high)
    (-0.13, 0.0, 'Cross'),         # the tile before it low: straight on, the turn after
    (0.0, 0.0, 'SideCross')])      # level: before
def test_a_ladder_turn_with_a_possible_room_turns_on_the_higher_tile(z_before, z_after, want):
    """22 Nov, the user: never a turn on the ladder; no arc with a room beside it."""
    from lite3_tiles.executor import SideCross
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (1, 1): 'flat', (1, -1): 'flat'}
    tm = tile_map(kinds)
    tm.tiles[(0, 0)].visited = True
    tm.close_start(True, True)                      # the start room: out only onto the ladder
    tm.edges[edge_key((1, 0), (2, 0))] = EdgeInfo('wall')     # ... and the turn on it
    tm.modules[(1, 0)] = ('ladder', 'v')
    tm.levels = {(0, 0): z_before, (1, 1): z_after}
    p = ExecParams(ladder_peek=False, ladder_arc=True)
    ex = Executor(tm, (0, 0), 0, (1, 1), p, use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert type(ex.routine).__name__ == want, ex.log
    if want == 'Cross':
        assert ex.after.tile == (1, 0) and not isinstance(ex.routine, SideCross)
    assert any('a room possible on (1, -1)' in m and 'no arc' in m for m in ex.log), ex.log


def test_the_ladder_look_keeps_facing_the_ladder_after_its_45_deg_views():
    """22 Nov review: a view ending past 45 deg rounded the heading to the side; re-planned."""
    tm = _ladder_ahead()
    ex = Executor(tm, (0, 0), 0, (2, 0), ExecParams(), use_terrain_node=True)
    r = FakeRobot(seed=2)
    while r.t < 40.0 and not any('look done' in m for m in ex.log):
        r.step(ex.step(obs(r))[0])
    assert any('look done' in m for m in ex.log), ex.log[-6:]
    assert sum('not read: the ladder look' in m for m in ex.log) == 1, ex.log
    assert not any('ended on (0, 0) facing' in m for m in ex.log), ex.log
    assert ex.heading == 0 and ((1, 0), 0) in tm.ladder_peeked


@pytest.mark.parametrize('peeked, look', [(((1, 0), 1), True), (((1, 0), 0), False)])
def test_the_ladder_look_is_once_per_ladder_and_direction(peeked, look):
    tm = _ladder_ahead()
    tm.ladder_peeked = {peeked}
    for s_ in ((1, 1), (1, -1)):
        tm.edges[edge_key((1, 0), s_)] = EdgeInfo('wall')
    tm.edges.pop(edge_key((1, 0), (2, 0)), None)
    ex = Executor(tm, (0, 0), 0, (2, 0), ExecParams(), use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert any('not read: the ladder look' in m for m in ex.log) == look, ex.log
    assert (edge_key((1, 0), (2, 0)) in tm.suspect) == (not look), ex.log


def test_no_45_deg_ladder_looks_with_the_node_in_the_rugged_gait():
    """22 Nov review: off a module, CROSSING with keep_rugged: the still look only."""
    tm = _ladder_ahead()
    ex = Executor(tm, (0, 0), 0, (2, 0), ExecParams(), use_terrain_node=True)
    t = 0.0
    while t < 4.0 and not any('look done' in m for m in ex.log):
        ex.step(ExecObs(t, 0.08, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='CROSSING'))
        ex.routine = None if ex.routine is ex.peek_routine else ex.routine
        t += 0.1
    assert any('not FLAT: no 45 deg looks' in m for m in ex.log), ex.log[-4:]
    assert not any('look 45 deg towards it' in m for m in ex.log), ex.log


def test_a_ladder_turn_never_on_a_roller_or_stairs_tile_before_it():
    """22 Nov review: the own tile ranked 3 (roller / stairs) won a tie: 'before'."""
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (1, 1): 'flat', (1, -1): 'flat'}
    tm = tile_map(kinds)
    tm.tiles[(0, 0)].visited = True
    tm.close_start(True, True)
    tm.edges[edge_key((1, 0), (2, 0))] = EdgeInfo('wall')
    tm.modules[(1, 0)] = ('ladder', 'v')
    tm.modules[(0, 0)] = ('roller', 'v')
    ex = Executor(tm, (0, 0), 0, (1, 1), ExecParams(ladder_peek=False), use_terrain_node=True)
    assert ex._ladder_turn_where(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1,) * 3), (1, 0),
                                 Step('forward', (1, 1), 1, 'flat')) == 'after', ex.log
    tm.modules[(1, 1)] = ('stairs', 'v')
    assert ex._ladder_turn_where(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1,) * 3), (1, 0),
                                 Step('forward', (1, 1), 1, 'flat')) is None


def test_a_high_flat_tile_beside_raised_terrain_is_not_low():
    """22 Nov review: levels only flat against flat."""
    tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven'})
    tm.modules[(1, 0)] = ('blocks', 'v')
    tm.levels = {(0, 0): 0.0, (1, 0): 0.20}
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(), use_terrain_node=True)
    o = ExecObs(0.0, 0.0, 0.0, 0.0, (0.1,) * 3)
    assert ex._turn_tile_rank((0, 0), (1, 0), o)[0] == 0
    tm.modules[(1, 0)] = ('flat', 'v')
    tm.tiles[(1, 0)].kind = 'flat'
    assert ex._turn_tile_rank((0, 0), (1, 0), o)[0] == 1


def test_a_ladder_turn_with_a_wall_on_its_other_side_keeps_the_old_choice():
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (1, 1): 'flat'}
    tm = tile_map(kinds)
    tm.tiles[(0, 0)].visited = True
    tm.close_start(True, True)
    tm.edges[edge_key((1, 0), (2, 0))] = EdgeInfo('wall')
    tm.modules[(1, 0)] = ('ladder', 'v')
    tm.edges[edge_key((1, 0), (1, -1))] = EdgeInfo('wall')
    ex = Executor(tm, (0, 0), 0, (1, 1), ExecParams(ladder_peek=False), use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert not any('a room possible' in m for m in ex.log), ex.log


def test_a_stop_on_the_blocks_keeps_the_rugged_gait_until_the_cross_off():
    """22 Nov F1: the stop on the blocks held the node rugged, keep_rugged stayed off: flat."""
    tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat'})
    tm.modules[(1, 0)] = ('blocks', None)
    ex = Executor(tm, (0, 0), 0, (1, 0), use_terrain_node=True, face=1)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert isinstance(ex.routine, Cross) and ex.routine.stop_on, ex.log
    ex.keep_rugged = False                         # (the plan's: no module close ahead)
    ex.routine.rugged_request = True               # (the stop on the goal tile's centre)
    assert ex.take_rugged_request()
    assert ex.keep_rugged and ex.hold_tile == (1, 0) and ex.keep_release is False
    # the overrun hold past a flat goal: as before (no keep)
    tm2 = tile_map({(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat'})
    ex = Executor(tm2, (0, 0), 0, (2, 0), use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert isinstance(ex.routine, Cross), ex.log
    ex.keep_rugged, ex.routine.rugged_request = False, True
    ex.after = Step('forward', (2, 0), 0, 'flat')
    assert ex.take_rugged_request() and not ex.keep_rugged


@pytest.mark.parametrize('module, at, hold', [
    (('blocks', None), (2.0, 0.0), True),          # F1: on the blocks, at the centre
    (('blocks', None), (2.42, 0.0), False),        # at its far edge (the zone's exit): no
    (('flat', None), (2.0, 0.0), False),           # a low flat tile the map reads uneven: no
    (None, (2.0, 0.0), False)])                    # not identified (12 Nov T9c): no
def test_no_turn_on_an_identified_module_in_the_flat_gait(module, at, hold):
    """22 Nov F1: a curtain check on the blocks turned -94 / -172 deg in the flat gait: tipped."""
    from lite3_tiles.routines import Turn
    tm = tile_map({(1, 0): 'flat', (2, 0): 'uneven', (2, 1): 'flat'})
    if module:
        tm.modules[(2, 0)] = module
    ex = Executor(tm, (2, 0), 0, (2, 0), use_terrain_node=True, face=3)
    t = 0.0
    ex.step(ExecObs(t, at[0], at[1], 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    if not hold:
        assert isinstance(ex.routine, Turn) and not ex.take_rugged_request(), ex.log
        return
    assert ex.routine is None and ex.take_rugged_request(), ex.log
    assert ex.keep_rugged and any('rugged hold first' in x for x in ex.log), ex.log
    while ex.routine is None and t < 5.0:
        t += 0.1
        ex.step(ExecObs(t, at[0], at[1], 0.0, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD'))
    assert isinstance(ex.routine, Turn) and t >= ex.p.module_hold_settle_s, ex.log[-3:]
    assert ex.routine.p == ex.p.steps.turn_uneven, 'the module turn, rugged'
    assert not ex.terrain_wanted(ExecObs(t, at[0], at[1], 0.0, (0.1,) * 3,
                                         node_state='RUGGED_HOLD')), 'pass-through'
    assert ex.keep_rugged


def test_the_module_hold_gives_up_and_goes_on_as_before():
    from lite3_tiles.routines import Turn
    tm = tile_map({(2, 0): 'uneven', (2, 1): 'flat'})
    tm.modules[(2, 0)] = ('blocks', None)
    ex = Executor(tm, (2, 0), 0, (2, 0), use_terrain_node=True, face=1)
    t = 0.0
    while ex.routine is None and t < 10.0:
        ex.step(ExecObs(t, 2.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
        t += 0.1
    assert isinstance(ex.routine, Turn) and t >= ex.p.module_hold_wait_s, ex.log[-3:]
    assert any('on as it is' in x for x in ex.log)


def test_off_a_ladder_forward_then_round_before_backing_up_over_the_slats():
    """22 Nov F10 / the user: BackOff over the slats slipped twice, robot down; forward off."""
    tm = _ladder_then_blocks_map()
    tm.edges.pop(edge_key((1, 0), (2, 0)), None)
    tm.edges[edge_key((1, 0), (2, 0))] = EdgeInfo('open')
    tm.tiles[(2, 0)] = TileInfo(kind='flat')
    ex = Executor(tm, (1, 0), 0, (1, 1), ExecParams(side_cross=True), use_terrain_node=True)
    ex.step(ExecObs(0.0, 1.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD'))
    assert type(ex.routine).__name__ == 'Walk' and ex.after.tile == (2, 0), ex.log
    assert any('off it straight on onto (2, 0)' in m for m in ex.log), ex.log
    assert ex.routine.p.speed <= 2 * ex.p.ladder_back_speed + 1e-9 and ex.keep_rugged


def test_no_stop_on_an_unrecognised_module_to_look_past_it():
    """22 Nov F10: the ladder not identified; the look-from-it stop put the robot on its slats."""
    kinds = {(0, 0): 'flat', (1, 0): 'uneven'}
    tm = tile_map(kinds)
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(), use_terrain_node=True)
    from lite3_tiles.planner import from_tile_map
    kind, edge = from_tile_map(tm)
    last = Step('forward', (1, 0), 0, 'uneven')
    assert ex._carried_past(last, None, kind, edge) == '', 'unknown module: no stop on it'
    tm.modules[(1, 0)] = ('blocks', None)
    assert 'look from the module first' in ex._carried_past(last, None, kind, edge)


def test_from_a_low_flat_tile_onto_a_ladder_the_crossing_is_1_5_times_faster():
    """22 Nov, the user (F14: from any flat tile onto terrain, onto a ladder from anywhere)."""
    from lite3_tiles.executor import roller_crossing
    from types import SimpleNamespace
    tm = tile_map({(0, 0): 'uneven', (1, 0): 'uneven', (2, 0): 'flat'})
    tm.modules[(0, 0)] = ('flat', None)                 # the low tile: flat, the map 'uneven'
    tm.modules[(1, 0)] = ('ladder', 'v')
    ex = Executor(tm, (0, 0), 0, (2, 0), ExecParams(ladder_arc=False, ladder_peek=False,
                                                    centre_lane_all=False),
                  use_terrain_node=True)
    ex.routine, ex.after = Cross((1.0, 0.0), 0.0), Step('forward', (1, 0), 0, 'uneven')
    assert ex.cross_speed_scale == 1.5
    assert ex.lane_centre, 'the centre lane onto a ladder (F14)'
    tm.modules[(0, 0)] = ('blocks', None)
    tm.__dict__.pop('low_seen', None)
    assert ex.cross_speed_scale == 1.5, 'F14, the user: onto a ladder from anywhere'
    tm.modules[(1, 0)] = ('blocks', None)
    tm.__dict__.pop('ladder_seen', None)             # (the run's ladder memory)
    assert ex.cross_speed_scale == 1.0 and not ex.lane_centre, 'module to module: as usual'
    tm.modules[(0, 0)] = ('flat', None)
    assert ex.cross_speed_scale == 1.5, 'the user: from any flat tile onto terrain'
    tm.modules[(1, 0)] = ('stairs', 'u')
    assert ex.cross_speed_scale == 1.0, 'never onto the stairs'
    cr = SimpleNamespace(straight_speed=0.24, max_vx=0.32, dash=False, dash_speed=0.45,
                         dash_gap=0.1, dash_pause=1.0)
    line = roller_crossing(cr, (0.24, 0.32), None, 0.8, ExecParams(), 1.5)
    assert cr.straight_speed == pytest.approx(0.36) and cr.max_vx == pytest.approx(0.36), line
    roller_crossing(cr, (0.24, 0.32), None, 0.8, ExecParams(), 1.0)
    assert cr.straight_speed == pytest.approx(0.24), 'back to the usual after'


def test_a_step_up_onto_a_high_flat_tile_is_1_5_times_faster_not_down():
    """22 Nov, the user: the ladder swapped for a high flat tile, the step up at 1.5x too."""
    tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat'})
    tm.modules[(0, 0)] = ('flat', None)
    tm.modules[(1, 0)] = ('flat', None)                 # high flat: the map reads it 'uneven'
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(ladder_arc=False, ladder_peek=False),
                  use_terrain_node=True)
    ex.routine, ex.after = Cross((1.0, 0.0), 0.0), Step('forward', (1, 0), 0, 'uneven')
    assert ex.cross_speed_scale == 1.0, 'no levels: as usual'
    tm.levels = {(0, 0): -0.12, (1, 0): 0.0}
    assert ex.cross_speed_scale == 1.5, '12 cm up onto a flat tile'
    tm.levels = {(0, 0): 0.0, (1, 0): -0.12}
    assert ex.cross_speed_scale == 1.0, 'down: as usual'
    tm.levels = {(0, 0): 0.0, (1, 0): 0.03}
    assert ex.cross_speed_scale == 1.0, 'level floor: as usual'
    tm.levels = {(1, 0): 0.0}
    ex.last_obs = ExecObs(0.0, 0.0, 0.0, 0.0, (0.0, 0.0, 0.0), z=0.18)   # base 0.30 up
    assert ex.cross_speed_scale == 1.5, 'the own tile from the base height'


def test_a_crossing_onto_the_ladder_with_a_sidestep_next_stops_on_it():
    """22 Nov F11: not stopped on the ladder, the node crossed it whole, 1.63 m past the target."""
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (1, -1): 'flat'}
    tm = tile_map(kinds)
    tm.tiles[(0, 0)].visited = True
    tm.modules[(1, 0)] = ('ladder', 'v')
    for a, b in (((0, 0), (0, -1)), ((0, 0), (0, 1)), ((1, 0), (2, 0)), ((1, 0), (1, 1))):
        tm.close_edge(a, b)
    p = ExecParams(side_cross=False, ladder_arc=False, ladder_peek=False)
    ex = Executor(tm, (0, 0), 0, (1, -1), p, use_terrain_node=True)
    t = 0.0
    while ex.routine is None and t < 15.0:
        ex.step(ExecObs(t, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
        t += 0.1
    assert isinstance(ex.routine, Cross) and ex.after.tile == (1, 0), ex.log
    assert ex.routine.stop_on, ex.log
    assert any('a turn planned on the ladder next' in m for m in ex.log), ex.log
    # 22 Nov F13 / the user: held short of the ladder's centre, on at the low-to-ladder speed
    assert ex.routine.ladder_push and ex.routine.goal_reach == pytest.approx(0.15)
    assert ex.routine.push_speed == pytest.approx(0.36)


def test_off_centre_on_a_ladder_walk_to_its_centre_before_sidestepping_off():
    """22 Nov F13: SideOff began 0.50 m short of the ladder's centre, half on the slats."""
    tm = _ladder_then_blocks_map()
    tm.modules[(1, 1)] = ('flat', None)
    tm.tiles[(1, 1)].kind = 'flat'
    ex = Executor(tm, (1, 0), 0, (1, 1), ExecParams(side_cross=True), use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.55, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD'))
    assert type(ex.routine).__name__ == 'Walk' and ex.after.tile == (1, 0), ex.log
    assert any('-45 cm from its centre: to the centre first' in m for m in ex.log), ex.log


@pytest.mark.parametrize('tilt, want', [(2.0, 'BackOff'), (12.0, 'Walk')])
def test_ahead_of_the_ladders_centre_level_backs_up_tilted_goes_off_forward(tilt, want):
    """22 Nov F15 / the user: level: back to the centre; half off (tilted): off it forward."""
    tm = _ladder_then_blocks_map()
    tm.modules[(1, 1)] = ('flat', None)
    tm.tiles[(1, 1)].kind = 'flat'
    tm.edges.pop(edge_key((1, 0), (2, 0)), None)
    tm.edges[edge_key((1, 0), (2, 0))] = EdgeInfo('open')
    tm.tiles[(2, 0)] = TileInfo(kind='flat')
    ex = Executor(tm, (1, 0), 0, (1, 1), ExecParams(side_cross=True), use_terrain_node=True)
    o = ExecObs(0.0, 1.40, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD')
    o.tilt_deg = tilt
    ex.step(o)
    assert type(ex.routine).__name__ == want, ex.log
    if want == 'BackOff':
        assert ex.after.tile == (1, 0) and any('back to its centre at a crawl' in m
                                               for m in ex.log), ex.log
    else:
        assert ex.after.tile == (2, 0) and any('off it straight on onto (2, 0)' in m
                                               for m in ex.log), ex.log


def test_an_unidentified_module_after_the_wait_closer_first_then_more_wait():
    """22 Nov F15: not identified in 8 s from the tile's centre; it was 2 s into the approach."""
    tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven', (1, 1): 'flat'})
    tm.tiles[(0, 0)].visited = True
    tm.close_edge((1, 0), (2, 0))
    p = ExecParams(side_cross=False, ladder_arc=True, ladder_peek=False)
    ex = Executor(tm, (0, 0), 0, (1, 1), p, use_terrain_node=True)
    t = 0.0
    while ex.routine is None and t < 12.0:
        ex.step(ExecObs(t, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
        t += 0.1
    assert type(ex.routine).__name__ == 'Walk' and t >= p.side.kind_wait_s, ex.log[-2:]
    assert ex.routine.target[0] == pytest.approx(0.15), ex.routine.target
    assert any('kind still not known: up 15 cm ahead' in m for m in ex.log), ex.log[-2:]
    ex.routine = None
    t0 = t
    while ex.routine is None and t < t0 + 8.0:
        ex.step(ExecObs(t, 0.15, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
        t += 0.1
    # (23 Nov, the user: then stop and look again, never on without it)
    assert ex.routine is None and t - t0 >= 8.0 - 0.2, (t - t0, ex.log[-2:])
    assert any('kind still not known: stop and look again' in m for m in ex.log), ex.log[-2:]


def _ladder_straight_map():
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat', (1, -1): 'flat'}
    tm = tile_map(kinds)
    tm.tiles[(0, 0)].visited = True
    tm.modules[(1, 0)] = ('ladder', 'v')
    for a, b in (((0, 0), (0, 1)), ((0, 0), (0, -1)), ((1, 0), (1, 1)), ((2, 0), (3, 0)),
                 ((2, 0), (2, 1)), ((2, 0), (2, -1))):
        tm.close_edge(a, b)
    return tm


def test_ladder_side_always_straight_over_sideways_on_then_sideways_off():
    """22 Nov F16 / the user (teleop): head-on onto the ladder stuck at its frame."""
    from lite3_tiles.executor import SideCross, SideOff
    p = ExecParams(ladder_side_always=True, ladder_peek=False)
    tm = _ladder_straight_map()
    tm.close_edge((1, 0), (1, -1))                     # straight over only
    ex = Executor(tm, (0, 0), 0, (2, 0), p, use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert isinstance(ex.routine, SideCross), ex.log
    assert ex.after.tile == (1, 0) and ex.after.heading == 1, ex.after
    assert any('sideways off it straight on' in m for m in ex.log), ex.log
    # on the ladder facing left: off it sideways (right) onto (2, 0)
    ex.routine, ex.tile, ex.heading = None, (1, 0), 1
    ex.after_side = True
    ex.step(ExecObs(1.0, 1.0, 0.0, math.pi / 2, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD'))
    assert isinstance(ex.routine, SideOff) and ex.after.tile == (2, 0), ex.log[-2:]


def test_ladder_side_always_with_a_turn_after_it_sideways_on_then_forward_off():
    from lite3_tiles.executor import SideCross
    p = ExecParams(ladder_side_always=True, ladder_peek=False)
    tm = _ladder_straight_map()
    tm.close_edge((0, 0), (-1, 0))
    tm.close_edge((1, 0), (2, 0))
    ex = Executor(tm, (0, 0), 0, (1, -1), p, use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert isinstance(ex.routine, SideCross) and ex.after.heading == 3, ex.log


def test_side_always_sidesteps_off_onto_the_planned_tile_even_if_it_reads_as_terrain():
    """22 Nov F17: (2, 0) read 'ramps'; 'forward' went off the ladder's side onto the ramps."""
    from lite3_tiles.executor import SideOff
    tm = _ladder_straight_map()
    tm.close_edge((1, 0), (1, -1))
    tm.tiles[(1, 1)] = TileInfo(kind='uneven')
    tm.modules[(1, 1)] = ('ramps', None)
    tm.edges[edge_key((1, 0), (1, 1))] = EdgeInfo('open')
    tm.tiles[(2, 0)].kind = 'uneven'
    tm.modules[(2, 0)] = ('ramps', None)               # (the weak read)
    p = ExecParams(ladder_side_always=True, ladder_peek=False)
    ex = Executor(tm, (1, 0), 1, (2, 0), p, use_terrain_node=True)   # on it, facing left
    ex.after_side = True
    o = ExecObs(0.0, 1.0, 0.0, math.pi / 2, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD')
    o.tilt_deg = 2.0
    ex.step(o)
    assert isinstance(ex.routine, SideOff) and ex.after.tile == (2, 0), ex.log
    assert not any('off it straight on' in m for m in ex.log), ex.log


def test_forward_off_a_ladder_only_onto_flat_floor():
    """22 Nov F17: never 'straight on' off a ladder onto ramps / blocks."""
    tm = _ladder_straight_map()
    tm.tiles[(1, 1)] = TileInfo(kind='uneven')
    tm.modules[(1, 1)] = ('ramps', None)
    tm.edges[edge_key((1, 0), (1, 1))] = EdgeInfo('open')
    ex = Executor(tm, (1, 0), 1, (2, 0), ExecParams(), use_terrain_node=True)
    kind, _ = __import__('lite3_tiles.planner', fromlist=['x']).from_tile_map(tm)
    ok, why = ex._forward_off(ExecObs(0.0, 1.0, 0.0, math.pi / 2, (0.1,) * 3), 'right', kind)
    assert not ok and 'not flat floor' in why, why
