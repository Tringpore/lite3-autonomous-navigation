"""
The 21 Nov gait audit: never the flat gait on a module (findings 1-6).

Each test sets up the case the audit reproduced (its r1-r4 scripts, the robot logs V31 / V41 /
V42 / V48, the random explore runs) and checks the gait the executor asks for.
"""

import math

from lite3_tiles.executor import ARRIVED, Cross, ExecObs, ExecParams, Executor
from lite3_tiles.mission import Mission, terrain_push
from lite3_tiles.planner import from_tile_map
from lite3_tiles.routines import FAILED, RUNNING, Turn, Walk
from lite3_tiles.tiles import edge_key, EdgeInfo, TileInfo
import pytest
from test_executor import tile_map

RATES = (0.5, 0.5, 0.2)


def _node_in_hold():
    """Return the in-process terrain node's state machine, held rugged (after a turn)."""
    pytest.importorskip('lite3_uneven_terrain.state_machine')
    from lite3_uneven_terrain.common import GAIT_RUGGED, State
    from lite3_uneven_terrain.params import Params
    from lite3_uneven_terrain.state_machine import TerrainStateMachine
    sm = TerrainStateMachine(Params())
    sm.state, sm.believed_gait, sm.keep_rugged = State.RUGGED_HOLD, GAIT_RUGGED, True
    return sm


def test_the_tick_the_mission_ends_on_a_module_keeps_the_rugged_hold():
    # Finding 1 (random explore seeds 2, 16, 19: SWITCH_FLAT_ON_MODULE feet_on=4 from
    # RUGGED_HOLD): the mission ends on a module; on that tick Mission.terrain_wanted is True
    # and keep_rugged off, and the node ticks right after: RUGGED_HOLD -> SWITCH_TO_FLAT.
    pytest.importorskip('lite3_uneven_terrain.state_machine')
    from lite3_uneven_terrain.common import State
    from lite3_uneven_terrain.state_machine import Observation
    for end in (ARRIVED, FAILED):
        sm = _node_in_hold()
        m = Mission(tile_map({(0, 0): 'uneven', (1, 0): 'flat'}), (0, 0), 0, (1, 0))
        o = ExecObs(10.0, 0.5, 0.5, 0.2, RATES, node_state='RUGGED_HOLD')
        m.step(o)
        assert terrain_push(m, o, m.status, sm) == (m.terrain_wanted(o), m.keep_rugged, '')
        m.status = end
        assert m.terrain_wanted(o) and not m.keep_rugged, 'what was pushed before'
        enable, keep, note = terrain_push(m, o, m.status, sm)
        assert enable and keep and not note
        sm.keep_rugged = keep
        sm.step(Observation(t=10.0))
        assert sm.state == State.RUGGED_HOLD, f'{end}: the hold kept on the module'
        # no in-process node (the separate node): as before
        assert terrain_push(m, o, m.status, None) == (True, False, '')


def _blocks_round_the_corner():
    """Course 3 (V31): the arc's end tile (1, 1), the blocks, stood on but never classified."""
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (1, 1): 'unknown', (1, 2): 'flat',
             (1, 3): 'flat'}
    tm = tile_map(kinds)
    tm.tiles[(1, 1)] = TileInfo(kind='unknown', visited=True)
    tm.modules = {(1, 0): ('ladder', 'v'), (1, 1): ('blocks', None)}
    tm.stood_flat = {(0, 0)}
    return tm


def test_a_module_stood_on_unclassified_is_no_flat_floor():
    # Finding 2: the tile under the robot is never classified (visited only); the planner's
    # 'visited, so flat' came before the identifier's module kinds, and _ground_flat counted
    # it: a WALK off the blocks in the flat gait, the goal's finish (flat gait) on them.
    tm = _blocks_round_the_corner()
    kind, _ = from_tile_map(tm)
    assert kind((1, 1)) == 'uneven', 'the identifier says blocks'
    tm.modules.pop((1, 1))
    assert kind((1, 1)) == 'flat', 'nothing says module: visited, as before'
    tm.modules[(1, 1)] = ('blocks', None)
    o = ExecObs(5.0, 1.0, 1.0, math.pi / 2, RATES, node_state='CROSSING', tilt_deg=3.0)
    ex = Executor(tm, (1, 1), 1, (1, 1), ExecParams(), keep_rugged=False)
    assert not ex._ground_flat(o)
    ex.step(o)
    assert not ex.finish_request, ex.log
    # Unknown + visited without the identifier: flat floor only for the start tile.
    tm.modules.pop((1, 1))
    assert not ex._ground_flat(o), 'stood on unclassified: not floor'
    start = tile_map({(0, 0): 'unknown'})
    start.tiles[(0, 0)].visited = True
    ex0 = Executor(start, (0, 0), 0, (0, 0), ExecParams())
    assert ex0._ground_flat(ExecObs(0.0, 0.0, 0.0, 0.0, RATES)), 'the start tile, before a map'


def test_after_the_arc_onto_an_unclassified_tile_the_rugged_gait_stays():
    # Finding 2, the V31 guard: kind() reads the visited tile 'flat', so 'not mapped yet'
    # never fired after the first map update. The map's own 'unknown' now.
    tm = _blocks_round_the_corner()
    tm.modules.pop((1, 1))                         # the identifier has nothing yet either
    ex = Executor(tm, (1, 1), 1, (1, 2), ExecParams(), keep_rugged=False)
    ex.after_side = True
    ex.step(ExecObs(5.0, 1.0, 1.0, math.pi / 2, RATES, node_state='RUGGED_HOLD', tilt_deg=3.0))
    assert ex.keep_rugged and isinstance(ex.routine, Cross), ex.log
    assert any('not mapped yet (after the ladder)' in m for m in ex.log), ex.log


def _frozen_flat_on_blocks():
    """V48: robot on the blocks (1, 0), map 'uneven', identifier frozen 'flat'; a turn next."""
    tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven', (1, 1): 'flat', (1, 2): 'flat'})
    tm.edges[edge_key((1, 0), (2, 0))] = EdgeInfo('wall')
    tm.modules = {(1, 0): ('flat', None)}
    return tm


@pytest.mark.parametrize('tilt', [6.0, None])
def test_an_identifier_flat_on_a_tilted_module_is_no_flat_floor(tilt):
    # Finding 3: _turn_on_flat_next took the identifier's 'flat' without the body: the
    # crossing finished (flat gait) on the blocks before the turn. Body tilted 6 deg (or not
    # known): no finish, the turn in the rugged gait (finding 6: in the rugged hold).
    ex = Executor(_frozen_flat_on_blocks(), (1, 0), 0, (1, 2), ExecParams())
    for k in range(60):
        ex.step(ExecObs(5.0 + 0.05 * k, 1.0, 0.0, 0.0, RATES, node_state='CROSSING',
                        tilt_deg=tilt))
        assert not ex.finish_request, ex.log[-3:]
        if ex.routine is not None:
            break
    assert isinstance(ex.routine, Turn) and not ex.finish_request, ex.log
    assert not any('on flat ground' in m for m in ex.log), ex.log


def test_an_identifier_flat_with_the_body_level_still_finishes_the_crossing():
    # (the low tile before the stairs, V41: level there, the flat gait for the turn)
    tm = _frozen_flat_on_blocks()
    p = ExecParams(low_tile_flat=False, level_hint_wait=0.0)
    ex = Executor(tm, (1, 0), 0, (1, 2), p)
    ex.step(ExecObs(5.0, 1.0, 0.0, 0.0, RATES, node_state='CROSSING', tilt_deg=2.0))
    assert ex.finish_request, ex.log
    # ... but not on a tile _low_tile found not level before
    tm.low_not_level = {(1, 0)}
    ex = Executor(tm, (1, 0), 0, (1, 2), p)
    ex.step(ExecObs(5.0, 1.0, 0.0, 0.0, RATES, node_state='CROSSING', tilt_deg=2.0))
    assert not ex.finish_request, ex.log


def _module_room_beside():
    """r2: on the blocks (1, 0); (1, 1) a room-like tile beside it, its edge not read."""
    tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat', (1, 1): 'flat'})
    tm.edges.pop(edge_key((1, 0), (1, 1)))
    for n in ((0, 1), (2, 1), (1, 2)):
        tm.edges[edge_key((1, 1), n)] = EdgeInfo('wall')
    return tm


@pytest.mark.parametrize('case', ['look round', 'face turn'])
def test_a_new_executor_on_a_module_keeps_the_rugged_gait(case):
    # Finding 4: a new executor (every 'explore' / 'goal' command) starts with keep_rugged
    # off; a look round / face turn returned before the keep logic, and the node, held rugged
    # on the module and active then, went SWITCH_TO_FLAT.
    if case == 'look round':
        ex = Executor(_module_room_beside(), (1, 0), 0, (2, 0), ExecParams())
    else:
        ex = Executor(tile_map({(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat'}), (1, 0), 0,
                      (1, 0), ExecParams(), face=1, face_why='junction look')
    o = ExecObs(5.0, 1.0, 0.0, 0.0, RATES, node_state='RUGGED_HOLD', tilt_deg=3.0)
    ex.step(o)
    assert ex.routine is not None and ex.keep_rugged, ex.log
    assert not ex.terrain_wanted(o), 'pass-through: the hold stays'
    assert any('starting on the module (1, 0)' in m for m in ex.log), ex.log


def test_a_new_executor_keeps_nothing_off_a_module_or_in_the_flat_gait():
    tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat'})
    for tile, state in (((0, 0), 'RUGGED_HOLD'), ((1, 0), 'FLAT')):
        ex = Executor(tm, tile, 0, tile, ExecParams(), face=1)
        ex.step(ExecObs(5.0, float(tile[0]), 0.0, 0.0, RATES, node_state=state))
        assert not any('starting on the module' in m for m in ex.log), (tile, state, ex.log)
    tm.modules = {(1, 0): ('flat', None)}                # a low flat tile: as before
    ex = Executor(tm, (1, 0), 0, (1, 0), ExecParams(), face=1)
    ex.step(ExecObs(5.0, 1.0, 0.0, 0.0, RATES, node_state='RUGGED_HOLD'))
    assert not any('starting on the module' in m for m in ex.log), ex.log


def _walk_onto(tilt, module=None, state='FLAT', ticks=10):
    """Walk from the start tile (0, 0) onto (1, 0), map 'flat', the body tilted at x=0.45."""
    tm = tile_map({(0, 0): 'flat', (1, 0): 'flat', (2, 0): 'flat'})
    tm.stood_flat = {(0, 0)}
    if module is not None:
        tm.modules = {(1, 0): module}
    ex = Executor(tm, (0, 0), 0, (2, 0), ExecParams())
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, RATES, node_state=state, tilt_deg=0.0))
    assert type(ex.routine) is Walk, ex.log
    for k in range(ticks):
        ex.step(ExecObs(0.05 * (k + 1), 0.45, 0.0, 0.0, RATES, node_state=state,
                        tilt_deg=tilt))
        if type(ex.routine) is not Walk:
            break                                # stopped: the node goes to the hold next
    return ex, tm


def test_a_walk_in_the_flat_gait_that_tilts_the_body_stops_and_crosses():
    # Finding 5 (V42: from the start tile onto the unseen ladder in the flat gait, pitch
    # +35.5 deg): the WALK stops, the rugged hold there, the tile is planned as a module and
    # the next step onto it is a CROSS.
    ex, tm = _walk_onto(12.0)
    assert ex.routine is None, ex.log
    assert ex.take_rugged_request() and ex.keep_rugged, ex.log
    assert (1, 0) in tm.tilt_marked and (0, 0) not in tm.tilt_marked
    kind, _ = from_tile_map(tm)
    assert kind((1, 0)) == 'uneven' and kind((0, 0)) == 'flat'
    assert any('body tilted 12 deg' in m for m in ex.log), ex.log
    ex.step(ExecObs(1.0, 0.45, 0.0, 0.0, RATES, node_state='RUGGED_HOLD', tilt_deg=12.0))
    assert isinstance(ex.routine, Cross), ex.log[-3:]


def test_a_walk_is_not_stopped_by_a_short_tilt_a_low_tile_or_the_rugged_gait():
    ex, tm = _walk_onto(12.0, ticks=5)                       # 0.25 s: a step, noise
    assert type(ex.routine) is Walk and not ex.take_rugged_request(), ex.log
    ex, tm = _walk_onto(14.0, module=('flat', None))         # onto a low flat tile: a step
    assert type(ex.routine) is Walk, ex.log
    ex, tm = _walk_onto(25.0, module=('flat', None))         # ... but not that much
    assert ex.routine is None and ex.take_rugged_request(), ex.log
    ex, tm = _walk_onto(12.0, state='RUGGED_HOLD')           # held rugged already
    assert type(ex.routine) is Walk and not getattr(tm, 'tilt_marked', ()), ex.log


def test_every_turn_on_a_module_holds_the_rugged_gait_then_crosses_off():
    # Finding 6 (V41): a turn on a module with flat ground next went through the crossing
    # node (capped at 0.24 rad/s, its centring held forward). Now the rugged hold for it, and
    # the step off after it a CROSS (the node's zone exit takes the rugged gait off; a WALK
    # in the hold stayed rugged in pass-through: random course 2, wall contact).
    tm = tile_map({(0, 0): 'uneven', (0, 1): 'flat'})
    ex = Executor(tm, (0, 0), 0, (0, 1), ExecParams())
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, RATES, node_state='CROSSING', node_blocked=True))
    assert isinstance(ex.routine, Turn), ex.log
    assert ex.take_rugged_request() and ex.keep_rugged, ex.log
    assert ex.keep_release is False
    ex.routine, ex.heading = None, 1                         # the turn done, facing (0, 1)
    held = ExecObs(10.0, 0.0, 0.0, math.pi / 2, RATES, node_state='RUGGED_HOLD')
    ex.step(held)
    assert isinstance(ex.routine, Cross), ex.log[-2:]
    assert ex.terrain_wanted(held), 'active: the node crosses off the module'
    ex.step(ExecObs(10.05, 0.0, 0.1, math.pi / 2, RATES, node_state='CROSSING'))
    assert not ex.keep_rugged, 'no module ahead: flat gait after the zone'
    assert ex.status == RUNNING
