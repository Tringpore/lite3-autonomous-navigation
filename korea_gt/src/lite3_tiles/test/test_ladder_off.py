"""
21 Nov review: off a ladder, never a turn on its slats (Executor._step_off, planner._search).

- a turn round (180 deg) on the ladder: BackOff first (onto the tile it came from, a module
  too, in the rugged gait), then SideOff to either side;
- SideOff onto floor by the identifier's votes or stood on level (V57 / V61: the low tile
  (0, 1), read 'uneven' on the map, refused: 'turning on the slats'), else onto a module that
  is not a ladder in the rugged gait; never onto a ladder, the stairs or a blocked tile;
- nothing: the run stops ('ladder: no safe way off'), no turn on the slats;
- the planner: turns on a ladder cost a lot (plans go round where they can); a ladder once
  identified stays one for the run (TileMap.ladder_seen).
"""

import math

from lite3_tiles.executor import BackOff, ExecObs, ExecParams, Executor, SideOff
from lite3_tiles.mission import Mission
from lite3_tiles.planner import from_tile_map, plan
from lite3_tiles.routines import FAILED
from lite3_tiles.tiles import edge_key, EdgeInfo, TileGrid, TileInfo, TileMap
import pytest

LADDER = (1, 0)


def corridor(behind='flat', left='flat', right='flat', left_edge='wall', right_edge='wall'):
    """
    Put the robot on the ladder (1, 0) facing ahead (+i), a dead end ahead (2, 0) walled.

    (0, 0) behind it (the way in, walked), (1, 1) left, (1, -1) right (walls by default); the
    goal is (0, 0): the plan turns round on the slats (the planner turns on a module only
    where the terrain node stops: no way on ahead).
    """
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    tm.tiles[(0, 0)] = TileInfo(kind=behind, visited=True)
    tm.tiles[LADDER] = TileInfo(kind='uneven', visited=True)
    tm.modules[LADDER] = ('ladder', 'v')
    for t, k in (((1, 1), left), ((1, -1), right)):
        if k is not None:
            tm.tiles[t] = TileInfo(kind=k)
    tm.edges[edge_key((0, 0), LADDER)] = EdgeInfo('open')
    tm.passed.add(edge_key((0, 0), LADDER))
    tm.edges[edge_key(LADDER, (1, 1))] = EdgeInfo(left_edge)
    tm.edges[edge_key(LADDER, (1, -1))] = EdgeInfo(right_edge)
    tm.close_edge(LADDER, (2, 0))
    for a, b in (((0, 0), (0, 1)), ((0, 0), (0, -1)), ((0, 0), (-1, 0))):
        tm.close_edge(a, b)
    return tm


def start(tm, goal=(0, 0), heading=0, **kw):
    ex = Executor(tm, LADDER, heading, goal, ExecParams(side_cross=True, **kw),
                  use_terrain_node=True)
    _, st = ex.step(ExecObs(0.0, 1.0, 0.0, heading * math.pi / 2, (0.1, 0.1, 0.1),
                            node_state='RUGGED_HOLD', tilt_deg=2.0))
    return ex, st


def no_slat_turn(ex):
    return not any('turning on the slats' in m or 'turns round on the slats' in m
                   for m in ex.log)


def test_turn_round_backs_off_first_even_onto_a_module():
    ex, _ = start(corridor())
    assert isinstance(ex.routine, BackOff) and ex.after.tile == (0, 0), ex.log
    assert ex.heading == 0 and no_slat_turn(ex), ex.log
    ex, _ = start(corridor(behind='uneven'))               # came from the blocks: back onto them
    assert isinstance(ex.routine, BackOff) and ex.after.tile == (0, 0), ex.log
    assert ex.keep_rugged and any('(a module: in the rugged gait)' in m for m in ex.log)


def test_turn_round_backed_off_once_already_sidesteps_onto_floor_beside():
    # The plan turns round only where the terrain node stops (no way on ahead or to the sides
    # in the plan's eyes): here (1, -1) reads blocked on the map but the robot stood on it
    # (a low tile read so), the left side is a wall.
    tm = corridor(right='blocked', right_edge='open')
    tm.tiles[(1, -1)].visited = True
    tm.backed_off = {LADDER}
    ex, _ = start(tm)
    assert isinstance(ex.routine, SideOff) and ex.after.tile == (1, -1), ex.log
    assert any('no turn round on the slats: SIDEOFF sideways right onto (1, -1)' in m
               and "not the plan's way: re-plan there" in m for m in ex.log), ex.log
    assert ex.heading == 0 and ex.keep_rugged and no_slat_turn(ex)


def test_never_sideways_onto_a_ladder_the_stairs_a_blocked_tile_or_a_room_then_a_stop():
    tm = corridor(right='blocked', right_edge='open')      # blocked, never stood on
    tm.backed_off = {LADDER}
    ex, st = start(tm)
    assert ex.routine is None and st == FAILED and ex.fail_reason == 'ladder', ex.log
    line = [m for m in ex.log if 'ladder: no safe way off (1, 0)' in m]
    assert line and 'no way straight back (backed off this ladder once already' in line[0]
    assert '(1, -1) is blocked' in line[0] and '(1, 1) is wall' in line[0], line
    assert no_slat_turn(ex)
    tm = corridor(right='blocked', right_edge='open')
    tm.tiles[(1, -1)].visited = True
    tm.backed_off = {LADDER}
    tm.room_off_limits = {(1, -1)}
    ex, st = start(tm)
    assert st == FAILED and any('(1, -1) is a room' in m for m in ex.log), ex.log


def test_no_way_back_onto_the_stairs():
    tm = corridor()
    tm.set_stairs((0, 0), 0, 1)                            # came off the stairs (never)
    ex, st = start(tm, goal=(-1, 0))
    assert not isinstance(ex.routine, BackOff), ex.log
    assert no_slat_turn(ex)


def _v57(votes=True):
    """
    Return V57 / V61's map (course 2) with the robot on the ladder (1, 1).

    Facing left (+j) after the crossing from the ramp (1, 0); (0, 1) the low floor tile the
    map reads 'uneven', the identifier flat.
    """
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    tm.tiles[(0, 0)] = TileInfo(kind='flat', visited=True)
    tm.tiles[(1, 0)] = TileInfo(kind='uneven', visited=True)
    tm.tiles[(1, 1)] = TileInfo(kind='uneven', visited=True)
    tm.tiles[(0, 1)] = TileInfo(kind='uneven')
    tm.modules[(1, 0)] = ('ramps', None)
    tm.modules[(1, 1)] = ('ladder', 'u')
    for a, b in (((0, 0), (1, 0)), ((1, 0), (1, 1)), ((1, 1), (0, 1))):
        tm.edges[edge_key(a, b)] = EdgeInfo('open')
    tm.passed.add(edge_key((1, 0), (1, 1)))
    for a, b in (((1, 0), (2, 0)), ((1, 0), (1, -1)), ((1, 1), (2, 1)), ((1, 1), (1, 2)),
                 ((0, 0), (0, 1)), ((0, 1), (0, 2)), ((0, 1), (-1, 1))):
        tm.close_edge(a, b)
    return tm


def test_v57_sideoff_onto_a_low_tile_floor_by_the_votes():
    # V57 / V61: "no sidestep onto (0, 1) ((0, 1) is not flat floor (uneven)) ... turning on
    # the slats". The identifier had called (0, 1) flat (a low tile, 'uneven' on the map).
    tm = _v57()
    tm.backed_off = {(1, 1)}                               # (no way back either, as in V61)
    m = Mission(tm, (1, 1), 1, goal=(0, 1), p=ExecParams(side_cross=True),
                use_terrain_node=True)
    m.kind_votes[(0, 1)] = {'flat': 6}
    m._executor((0, 1))
    m.step(ExecObs(0.0, 1.0, 1.0, math.pi / 2, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD',
                   tilt_deg=2.0))
    assert isinstance(m.ex.routine, SideOff) and m.ex.after.tile == (0, 1), m.log
    # (13 cm down sideways rolls the body ~22 deg: the module's tilt limit, not 20 deg)
    assert m.ex.routine.p.tilt_max == 30.0
    assert any('SIDEOFF sideways left onto (0, 1) ((0, 1) is floor)' in s for s in m.log), \
        m.log
    assert not any('turning on the slats' in s for s in m.log), m.log


def test_v57_without_votes_a_module_beside_is_a_rugged_sidestep_not_a_slat_turn():
    tm = _v57()
    tm.backed_off = {(1, 1)}
    ex = Executor(tm, (1, 1), 1, (0, 1), ExecParams(side_cross=True), use_terrain_node=True)
    ex.step(ExecObs(0.0, 1.0, 1.0, math.pi / 2, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD',
                    tilt_deg=2.0))
    assert isinstance(ex.routine, SideOff) and ex.after.tile == (0, 1), ex.log
    assert any('sideways only in the rugged gait' in s for s in ex.log), ex.log
    assert ex.keep_rugged and no_slat_turn(ex)


def test_stood_on_level_is_floor_too():
    tm = _v57()
    tm.backed_off = {(1, 1)}
    m = Mission(tm, (1, 1), 1, goal=(0, 1), p=ExecParams(side_cross=True),
                use_terrain_node=True)
    m.kind_votes[(0, 1)] = {'flat': 1}
    m.level_tiles.add((0, 1))
    assert m._flat_tile((0, 1))
    m._executor((0, 1))
    assert m.ex.floor_fn((0, 1))


def test_a_ladder_once_identified_keeps_the_ladder_rules():
    tm = corridor()
    ex, _ = start(tm)
    assert LADDER in tm.ladder_seen
    tm.modules.pop(LADDER)                                 # misread later (half a view)
    ex, _ = start(tm)
    assert isinstance(ex.routine, BackOff), ex.log         # still no turn on it
    # ... and the mission's votes remember it as well
    tm = corridor()
    tm.tiles[(2, 0)] = TileInfo(kind='flat')
    tm.modules[(2, 0)] = ('ladder', 'u')
    m = Mission(tm, LADDER, 0, goal=(0, 0), p=ExecParams(side_cross=True),
                use_terrain_node=True)
    m.step(ExecObs(0.0, 1.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD',
                   tilt_deg=2.0))
    assert (2, 0) in tm.ladder_seen and m._on_ladder((2, 0))


def test_a_flat_tile_read_ladder_once_is_not_kept_a_ladder():
    # 22 Nov V58: the curtain's flat tile (-1, 1) read flat 28 s, ladder 23 s, flat again.
    tm = corridor()
    tm.tiles[(2, 0)] = TileInfo(kind='flat')
    m = Mission(tm, LADDER, 0, goal=(0, 0), p=ExecParams(side_cross=True),
                use_terrain_node=True)
    m.kind_votes[(2, 0)] = {'flat': 280, 'ladder': 230}
    tm.modules[(2, 0)] = ('flat', None)
    m.step(ExecObs(0.0, 1.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD',
                   tilt_deg=2.0))
    assert (2, 0) not in tm.ladder_seen and not m._on_ladder((2, 0))
    assert LADDER in tm.ladder_seen                        # the real one stays


def test_planner_turns_on_a_ladder_cost_a_lot():
    # A loop: from (0, 0) facing ahead to (1, 1) either over the ladder (1, 0), turning left
    # on it, or left first and round by (0, 1) (flat). The plan goes round the ladder's slats.
    # (round by a module too, (0, 1): 6.5 against 6.0 over the ladder before)
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    for t in ((0, 0), (1, 1)):
        tm.tiles[t] = TileInfo(kind='flat', visited=t == (0, 0))
    tm.tiles[(1, 0)] = TileInfo(kind='uneven')
    tm.tiles[(0, 1)] = TileInfo(kind='uneven')
    for a, b in (((0, 0), (1, 0)), ((1, 0), (1, 1)), ((0, 0), (0, 1)), ((0, 1), (1, 1))):
        tm.edges[edge_key(a, b)] = EdgeInfo('open')
    tm.close_edge((1, 0), (2, 0))
    tm.close_edge((0, 1), (0, 2))
    kind, edge = from_tile_map(tm)
    pl = plan(kind, edge, (0, 0), 0, (1, 1))
    assert pl.steps[0].tile == (1, 0), [str(s) for s in pl.steps]   # a module: over it
    tm.modules[(1, 0)] = ('ladder', 'v')
    kind, edge = from_tile_map(tm)
    pl = plan(kind, edge, (0, 0), 0, (1, 1))
    assert all(s.tile != (1, 0) for s in pl.steps), [str(s) for s in pl.steps]
    tm.modules.pop((1, 0))
    tm.ladder_seen = {(1, 0)}                                # identified once this run
    kind, edge = from_tile_map(tm)
    pl = plan(kind, edge, (0, 0), 0, (1, 1))
    assert all(s.tile != (1, 0) for s in pl.steps), [str(s) for s in pl.steps]


def _c15():
    """
    Return the map of the teammate's C15 / C16 runs (course 2) on the ladder (1, 1).

    The robot faces left (+j) after the CROSS from the ramps (1, 0); (0, 1) beside the ladder
    not seen yet (its edge read open), (0, 2) beyond it read uneven (props).
    """
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    tm.close_start(True)
    tm.tiles[(0, 0)] = TileInfo(kind='flat', visited=True)
    tm.tiles[(1, 0)] = TileInfo(kind='uneven', visited=True)
    tm.tiles[(1, 1)] = TileInfo(kind='uneven', visited=True)
    tm.tiles[(0, 2)] = TileInfo(kind='uneven')
    tm.modules[(1, 0)] = ('ramps', None)
    tm.modules[(1, 1)] = ('ladder', 'v')
    for a, b in (((0, 0), (1, 0)), ((1, 0), (1, 1)), ((0, 1), (1, 1)), ((0, 1), (0, 2))):
        tm.edges[edge_key(a, b)] = EdgeInfo('open')
    tm.passed |= {edge_key((0, 0), (1, 0)), edge_key((1, 0), (1, 1))}
    for a, b in (((0, 2), (1, 2)), ((1, 1), (2, 1)), ((1, 1), (1, 2)), ((1, 0), (2, 0)),
                 ((1, 0), (1, -1))):
        tm.close_edge(a, b)
    return tm


def test_c15_c16_sideoff_onto_the_floor_beside_the_ladder_not_seen_yet():
    # C15 / C16 (21 Nov, the teammate): "on the ladder (1, 1): no sidestep onto (0, 1) ((0, 1)
    # is not flat floor (unknown)) and no way straight back: turning on the slats" (C16: a
    # SLIP, roll 118 deg/s). Now SideOff onto (0, 1), nothing known against it.
    ex = Executor(_c15(), (1, 1), 1, (0, 1), ExecParams(side_cross=True, arena=(2, 3)),
                  use_terrain_node=True)
    ex.step(ExecObs(0.0, 1.0, 1.0, math.pi / 2, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD',
                    tilt_deg=2.0))
    assert isinstance(ex.routine, SideOff) and ex.after.tile == (0, 1), ex.log
    assert ex.heading == 1 and no_slat_turn(ex), ex.log


@pytest.mark.parametrize('why', ['ladder', 'closed'])
def test_c15_c16_no_sidestep_onto_it_back_onto_the_ramps_not_a_slat_turn(why):
    # The same with (0, 1) refused (identified as a ladder, or its edge closed by hand):
    # straight back onto the ramps the robot came from (a module: rugged gait), never the turn.
    tm = _c15()
    if why == 'closed':
        tm.close_edge((0, 1), (1, 1))
        tm.edges[edge_key((0, 1), (1, 1))].state = 'open'     # (read open, closed by hand)
    else:
        tm.modules[(0, 1)] = ('ladder', 'u')
    ex = Executor(tm, (1, 1), 1, (0, 1), ExecParams(side_cross=True, arena=(2, 3)),
                  use_terrain_node=True)
    ex.step(ExecObs(0.0, 1.0, 1.0, math.pi / 2, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD',
                    tilt_deg=2.0))
    assert no_slat_turn(ex), ex.log
    assert isinstance(ex.routine, BackOff) and ex.after.tile == (1, 0), ex.log


def test_planner_no_extra_cost_for_the_ladder_the_robot_stands_on():
    # On it, any turn is taken off the slats (BackOff / SideOff): a turn round, straight back
    # the way it came, must not lose to a sidestep into unseen tiles (sim_random35 seed 10:
    # SIDEOFF into the room (4, 0) not confirmed yet instead of BACKOFF onto (3, 1)).
    tm = corridor()
    kind, edge = from_tile_map(tm)
    pl = plan(kind, edge, LADDER, 0, (0, 0))
    assert [s.action for s in pl.steps] == ['left', 'left', 'forward'], pl.steps
    assert pl.cost == 2 * 2.0 + 1.0, pl.cost
