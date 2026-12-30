"""The 21 Nov speed-ups and fixes in the executor (review_logic / review_timing findings)."""

import math

from lite3_tiles.executor import BackOff, Climb, ExecObs, ExecParams, Executor, SideParams
from lite3_tiles.routines import FAILED, RUNNING, Turn
from lite3_tiles.tiles import edge_key, EdgeInfo, TileGrid, TileInfo, TileMap


def tile_map(kinds, walls=()):
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    for t, k in kinds.items():
        tm.tiles[t] = TileInfo(kind=k)
    wall = {edge_key(a, b) for a, b in walls}
    for a in kinds:
        for b in kinds:
            if abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1:
                tm.edges[edge_key(a, b)] = EdgeInfo('wall' if edge_key(a, b) in wall else 'open')
    return tm


def still(t, x=0.0, y=0.0, yaw=0.0, **kw):
    return ExecObs(t, x, y, yaw, (0.1, 0.1, 0.1), **kw)


# --- (logic 1, 5; timing 1): the climb's flat gait, the terrain node active for it ----------

def _climb_centre(node_state):
    kinds = {(0, 0): 'flat', (1, 0): 'stairs', (2, 0): 'flat'}
    tm = tile_map(kinds)
    tm.set_stairs((1, 0), 0)
    ex = Executor(tm, (0, 0), 0, (2, 0), ExecParams())
    ex.step(still(0.0, node_state='FLAT', stairs_dist=1.0))
    assert isinstance(ex.routine, Climb), ex.log
    ex.routine.phase, ex.routine.phase_t, ex.routine.request = 'CENTRE', None, None
    return ex


def test_the_terrain_node_is_active_while_the_climb_waits_for_the_flat_gait():
    # V29 / V31: in pass-through the node's state machine never stepped, so SWITCH_TO_FLAT
    # never finished: 8-12 s standing before every climb.
    ex = _climb_centre('CROSSING')
    for state in ('CROSSING', 'RUGGED_HOLD', 'SWITCH_TO_FLAT'):
        assert ex.terrain_wanted(still(1.0, node_state=state)), state
    for state in ('FLAT', 'ABORTED', None):
        assert not ex.terrain_wanted(still(1.0, node_state=state)), state
    ex.routine.phase = 'APPROACH'
    assert not ex.terrain_wanted(still(1.0, node_state='CROSSING')), 'the climb drives'


def test_the_flat_gait_before_a_climb_is_asked_again_after_2_5_s_not_8():
    ex = _climb_centre('CROSSING')
    ex.step(still(10.0, node_state='CROSSING', stairs_dist=1.0))
    assert ex.finish_request
    ex.finish_request = False
    ex.step(still(11.0, node_state='SWITCH_TO_FLAT', stairs_dist=1.0))
    assert not ex.finish_request, 'not at once'
    ex.step(still(12.6, node_state='SWITCH_TO_FLAT', stairs_dist=1.0))
    assert ex.finish_request, 'again after 2.5 s while the switch has not finished'
    ex.finish_request = False
    ex.step(still(15.5, node_state='CROSSING', stairs_dist=1.0))
    assert not ex.finish_request, 'otherwise the 8 s rate limit as before'


# --- (logic 2; timing 4): one stand-still clock for the waits facing one tile --------------

def _bumpy_ahead(**kw):
    # (1, 0) flat, (2, 0) bumpy and unknown kind, its other edges unread; the goal past it
    kinds = {(1, 0): 'flat', (2, 0): 'uneven', (3, 0): 'flat'}
    tm = tile_map(kinds)
    tm.edges.pop(edge_key((2, 0), (3, 0)))
    p = ExecParams(stairs_looks=True, room_looks=True, room_door_look_s=3.0, **kw)
    return tm, Executor(tm, (1, 0), 0, (3, 0), p, use_terrain_node=False)


def test_the_stairs_face_wait_and_the_door_look_share_one_clock():
    # V27 / V28: 6 s of waits one after the other at the first module; now the longest one.
    tm, ex = _bumpy_ahead()
    face_s = ex.p.stairs_look_s + 2.0
    t, crossed = 0.0, None
    while t < 15.0 and crossed is None:
        ex.step(still(t, x=1.0, node_state='FLAT'))
        if ex.routine is not None:              # (no terrain node here: a WALK)
            crossed = t
        t += 0.1
    assert any('look before the CROSS' in m for m in ex.log), ex.log
    assert any('a room full of props?' in m for m in ex.log), ex.log
    assert crossed is not None and crossed <= max(face_s, 3.0) + 0.25, (crossed, ex.log)


def test_the_stand_still_clock_starts_anew_for_another_tile_or_after_a_routine():
    _, ex = _bumpy_ahead()
    assert ex._stand_t0((2, 0), 1.0) == 1.0
    assert ex._stand_t0((2, 0), 4.0) == 1.0
    assert ex._stand_t0((2, 1), 5.0) == 5.0
    ex.stand_at = None
    assert ex._stand_t0((2, 1), 7.0) == 7.0


# --- (logic 4): no stairs face wait for a tile identified as a ladder, ramps or flat --------

def test_no_stairs_face_wait_for_an_identified_ladder_ramps_or_low_tile():
    for kind, waits in (('ladder', False), ('ramps', False), ('flat', False),
                        ('blocks', True), (None, True)):
        tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat'})
        if kind is not None:
            tm.modules[(1, 0)] = (kind, None)
        ex = Executor(tm, (0, 0), 0, (2, 0), ExecParams(stairs_looks=True))
        ex.step(still(0.0, node_state='FLAT'))
        looked = any('look before the CROSS' in m for m in ex.log)
        assert looked == waits, (kind, ex.log)


# --- (logic 6): no look-round before a facing asked for at the goal --------------------------

def _room_beside_map():
    tm = tile_map({(0, 0): 'flat', (1, 0): 'flat', (0, 1): 'flat'})
    tm.tiles[(0, 0)].visited = True
    tm.edges.pop(edge_key((0, 0), (0, 1)))
    tm.edges.pop(edge_key((1, 0), (0, 1)), None)
    for b in ((0, 2), (-1, 1), (1, 1)):
        tm.close_edge((0, 1), b)
    return tm


def test_no_look_round_before_the_facing_asked_for_at_the_goal():
    from lite3_tiles.executor import LookBack
    tm = _room_beside_map()
    ex = Executor(tm, (0, 0), 0, (0, 0), ExecParams(), use_terrain_node=False, face=3,
                  face_why='stairs look')
    ex.step(still(0.0))
    assert not isinstance(ex.routine, LookBack), ex.log
    assert isinstance(ex.routine, Turn) and any('TURN to face' in m for m in ex.log), ex.log
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(), use_terrain_node=False)
    ex.step(still(0.0))
    assert isinstance(ex.routine, LookBack), 'not at the goal: the look-round as before'


# --- (timing 2, 6; logic 10): a turn ends once what it was for is settled --------------------

def test_the_stairs_look_turn_ends_once_the_stairs_are_marked_and_faced():
    tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven'})
    ex = Executor(tm, (0, 0), 1, (0, 0), ExecParams(), use_terrain_node=False, face=0,
                  face_why='stairs look')
    ex.step(still(0.0, yaw=math.pi / 2))
    assert isinstance(ex.routine, Turn), ex.log
    ex.step(still(0.1, yaw=math.radians(30.0)))
    assert ex.routine is not None and ex.routine.status == RUNNING, 'no stairs yet'
    tm.set_stairs((1, 0), 0)
    ex.step(still(0.2, yaw=math.radians(30.0)))
    assert ex.routine is not None and ex.routine.status == RUNNING, '30 deg off: on'
    ex.step(still(0.3, yaw=math.radians(6.0)))
    assert ex.heading == 0 and ex.routine is None, ex.log
    assert any('stairs (1, 0) marked, facing them' in m for m in ex.log), ex.log


def test_a_plan_turn_ends_when_the_way_it_turned_for_reads_as_a_wall():
    # V31: a turn towards (0, 1), then 'no way' and the turn back: 8.6 s.
    tm = tile_map({(0, 0): 'flat', (1, 0): 'flat', (0, 1): 'flat', (1, 1): 'flat'})
    ex = Executor(tm, (0, 0), 0, (0, 1), ExecParams(), use_terrain_node=False)
    ex.step(still(0.0))
    assert isinstance(ex.routine, Turn) and ex.turn_toward == (0, 1), ex.log
    ex.step(still(0.1, yaw=0.3))
    assert ex.routine is not None
    tm.close_edge((0, 0), (0, 1))
    ex.step(still(0.2, yaw=0.5))
    assert any('reads as a wall now' in m for m in ex.log), ex.log
    assert ex.heading == 0 and ex.done_steps, 'from the heading reached (29 deg: east)'
    ex.step(still(0.3, yaw=0.5))
    assert ex.routine is not None and ex.after.heading == 0, ex.log[-3:]
    assert not any('no way' in m for m in ex.log), ex.log


# --- (timing 5, 10): module turns settle 0.8 s, re-centre only when far, not before a climb

def test_a_turn_before_the_stairs_has_no_re_centring_after_its_last_phase():
    kinds = {(0, 0): 'uneven', (0, 1): 'stairs', (0, 2): 'flat'}
    tm = tile_map(kinds)
    tm.set_stairs((0, 1), 1)
    tm.tiles[(0, 0)].visited = True
    ex = Executor(tm, (0, 0), 0, (0, 2), ExecParams())
    ex.step(still(0.0, node_state='RUGGED_HOLD', stairs_dist=1.0))
    assert isinstance(ex.routine, Turn), ex.log
    assert not ex.routine.p.recentre_last, ex.log


# --- (logic 13): a failed back-off stops, no turn on the slats -------------------------------

def _ladder_then_blocks_map():
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (1, 1): 'uneven'}
    tm = tile_map(kinds)
    tm.tiles[(0, 0)].visited = tm.tiles[(1, 0)].visited = True
    for a, b in (((1, 0), (2, 0)), ((1, 0), (1, -1)), ((0, 0), (0, 1)), ((0, 0), (0, -1)),
                 ((1, 1), (2, 1)), ((1, 1), (0, 1))):
        tm.close_edge(a, b)
    tm.modules[(1, 0)] = ('ladder', 'v')
    tm.modules[(1, 1)] = ('blocks', None)
    return tm


def test_a_back_off_that_fails_stops_and_is_not_marked_done():
    tm = _ladder_then_blocks_map()
    ex = Executor(tm, (1, 0), 0, (1, 1), ExecParams(side_cross=True), use_terrain_node=True)
    ex.step(still(0.0, x=1.0, node_state='RUGGED_HOLD', tilt_deg=3.0))
    assert isinstance(ex.routine, BackOff), ex.log
    assert (1, 0) not in getattr(tm, 'backed_off', set())
    st, t = RUNNING, 0.0
    while st == RUNNING and t < 40.0:            # the robot never moves: the 25 s timeout
        t += 0.5
        _, st = ex.step(still(t, x=1.0, node_state='RUGGED_HOLD', tilt_deg=3.0))
    assert st == FAILED and ex.fail_reason == 'ladder', ex.log
    assert (1, 0) not in getattr(tm, 'backed_off', set())
    assert not any('turning on the slats' in m for m in ex.log), ex.log


def test_the_mission_stops_when_the_back_off_fails():
    from lite3_tiles.mission import Mission
    import inspect
    src = inspect.getsource(Mission._step)        # (Mission.step: the robot-down watch first)
    assert "fail_reason == 'ladder'" in src and 'could not get off the ladder' in src


# --- (timing 11): the sidestep settle ----------------------------------------------------------

def test_the_sidestep_settles_at_most_1_2_s():
    assert SideParams().settle_max == 1.2
