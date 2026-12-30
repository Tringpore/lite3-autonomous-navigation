"""Mission (goal / explore) on the fake robot with hand-made tile maps."""

import math

from lite3_tiles.executor import ARRIVED, ExecParams
from lite3_tiles.fake_robot import FakeRobot
from lite3_tiles.mission import EXITED, EXPLORED, Mission
from lite3_tiles.routines import FAILED, RUNNING
from lite3_tiles.tiles import (ClassGrid, edge_key, EdgeInfo, FLAT, OBSTACLE, TileGrid,
                               TileInfo, TileMap)
import numpy as np

from test_executor import obs, tile_map


def drive(m, r, limit=600.0):
    st = RUNNING
    while r.t < limit and st == RUNNING:
        cmd, st = m.step(obs(r))
        r.step(cmd)
    return st


def enclosed(kinds):
    """Make a tile map whose outside edges are all closed walls."""
    tm = tile_map(kinds)
    for (i, j) in kinds:
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if (i + di, j + dj) not in kinds:
                tm.close_edge((i, j), (i + di, j + dj))
    return tm


def test_explore_stops_when_the_map_never_sees_what_it_walks_into():
    """Three seen tiles in a row, open into unseen ground the fake robot never sees."""
    kinds = {(0, 0): 'flat', (1, 0): 'flat', (2, 0): 'flat'}
    tm = enclosed(kinds)
    for t in [(2, 0)]:                       # open the far end into 2 unseen tiles
        tm.edges.pop(((2, 0), (3, 0)), None)
    m = Mission(tm, (0, 0), 0, use_terrain_node=False)
    st = drive(m, FakeRobot(seed=2))
    # The unseen tiles never get classified (no sensors): it walks in blind, and after 2 blind
    # steps in a row (carried over between goals) gives up on each further one.
    assert st == FAILED and 'not updating' in m.log[-1], m.log[-3:]
    assert m.goals[0][0] == (3, 0)
    assert r_x_max(m) <= 5 and len(m.goals) <= 4, m.goals


def test_explore_with_nothing_unseen_is_explored_at_once():
    tm = enclosed({(0, 0): 'flat', (1, 0): 'flat'})
    m = Mission(tm, (0, 0), 0, use_terrain_node=False)
    assert m.status == EXPLORED


def test_goal_mode_reports_the_executor_result():
    tm = enclosed({(0, 0): 'flat', (1, 0): 'flat'})
    m = Mission(tm, (0, 0), 0, goal=(5, 5), use_terrain_node=False)
    assert drive(m, FakeRobot()) == FAILED


def test_explore_loop_guard():
    tm = enclosed({(0, 0): 'flat'})
    tm.edges.pop(((0, 0), (1, 0)), None)
    m = Mission(tm, (0, 0), 0, use_terrain_node=False, max_goals=1)
    st = drive(m, FakeRobot(seed=3))
    assert st in (FAILED, EXPLORED) and len(m.goals) <= 1


def r_x_max(m):
    """Return the furthest tile index ahead that the mission reached."""
    return max([g[0][0] for g in m.goals if g[1] == 'ARRIVED'] + [0])


def test_explore_exit_stops_once_out_of_the_maze():
    """'explore exit': open floor with no walls round the robot, after one goal: EXITED."""
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    tm.tiles[(0, 0)] = TileInfo(kind='flat', visited=True)
    m = Mission(tm, (0, 0), 0, None, exit_mode=True)
    open_floor = ClassGrid(np.full((150, 150), FLAT), (-3.0, -3.0), 0.04)
    m.goals.append(((1, 0), 'ARRIVED'))
    m.note_map(open_floor, (0.0, 0.0))
    assert not m.outside, 'once is not enough'
    m.note_map(open_floor, (0.0, 0.0))
    assert m.outside
    m._new(None)
    assert m.status == EXITED


def test_explore_exit_not_while_walls_are_round_the_robot():
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    tm.tiles[(0, 0)] = TileInfo(kind='flat', visited=True)
    m = Mission(tm, (0, 0), 0, None, exit_mode=True)
    data = np.full((150, 150), FLAT)
    data[60:90, 87] = OBSTACLE                       # a wall 0.5 m to the side
    m.goals.append(((1, 0), 'ARRIVED'))
    for _ in range(3):
        m.note_map(ClassGrid(data, (-3.0, -3.0), 0.04), (0.0, 0.0))
    assert not m.outside


def _side_seen_module():
    """(0,0) flat, (0,1) a module to its left, never crossed (stairs seen from the side)."""
    tm = enclosed({(0, 0): 'flat', (0, 1): 'uneven'})
    return tm, ExecParams(stairs_looks=True)


def test_explore_faces_a_tile_only_seen_from_the_side_before_it_ends():
    # 13 Nov L1b: the stairs, to the robot's left at the end, read as a module from the
    # side; exploring ended with 'nothing left' and never faced them.
    tm, p = _side_seen_module()
    m = Mission(tm, (0, 0), 0, None, p, use_terrain_node=False)
    assert m.stairs_looking == (0, 1) and m.ex.face == 1, m.log
    r = FakeRobot()
    st, held = RUNNING, False
    while r.t < 120 and st == RUNNING:
        cmd, st = m.step(obs(r))
        r.step(cmd)
        if m.hold_until is not None:
            held = True
            assert abs(cmd.vx) + abs(cmd.wz) < 1e-9, 'still while looking'
    assert held and st == EXPLORED
    assert any('stairs look at (0, 1): no stairs seen' in x for x in m.log), m.log[-4:]
    assert abs(r.yaw - math.pi / 2) < 0.1, 'it faced the module'
    assert tm.faced[(0, 1)] == {1}, 'that way in only'
    # Nothing else left and no stairs found: one costly second look, never a third.
    assert m.n_looks == 2 and m.looked[((0, 1), 1)] == 2, m.log


def test_stairs_look_through_a_solid_wall_but_not_a_fixed_one():
    # A wall seen solid may be risers (the simulator's do; skipping them cost 10 of 100 random
    # courses); a fixed wall (the start room) is never stairs.
    from lite3_tiles.tiles import EdgeInfo, edge_key
    for fixed, looks in ((False, True), (True, False)):
        tm, p = _side_seen_module()
        tm.edges[edge_key((0, 0), (0, 1))] = EdgeInfo(state='wall', solid=True, fixed=fixed)
        m = Mission(tm, (0, 0), 0, None, p, use_terrain_node=False)
        assert (m.stairs_looking == (0, 1)) == looks, (fixed, m.log)


def test_a_stairs_look_that_finds_stairs_ends_early_and_explores_on():
    tm, p = _side_seen_module()
    m = Mission(tm, (0, 0), 0, None, p, use_terrain_node=False)
    r = FakeRobot()
    st, t_hold = RUNNING, None
    while r.t < 120 and st == RUNNING:
        cmd, st = m.step(obs(r))
        r.step(cmd)
        if m.hold_until is not None and t_hold is None:
            t_hold = r.t
            tm.set_stairs((0, 1), 1, 1)         # the node marks them (3 risers in a row)
    assert any('stairs look at (0, 1): stairs' in x for x in m.log), m.log[-4:]
    assert r.t - t_hold < 1.0 or st != RUNNING
    assert not any('stairs look:' in x for x in m.log[m.log.index(
        '[MISSION] stairs look at (0, 1): stairs') + 1:]), 'no more looks once stairs are found'


def test_no_stairs_looks_unless_asked():
    tm, _ = _side_seen_module()
    m = Mission(tm, (0, 0), 0, None, use_terrain_node=False)
    assert m.status == EXPLORED


def test_a_stairs_look_from_the_uneven_tile_the_robot_stands_on(monkeypatch):
    # 13 Nov L1b: the robot ended on (1, 2), read 'uneven' (a low flat tile?), with the
    # stairs on (0, 2) beside it; (0, 2) also read 'uneven' from the side. 17 Nov: only if
    # the identifier says that tile is flat (before and after the stairs: always flat).
    # (21 Nov V50: the last resort before the end, below, aside.)
    monkeypatch.setattr(Mission, 'LAST_RESORT_LOOKS', 0)
    for here, look in ((('flat', None), True), (('ramps', None), False), (None, False)):
        tm = enclosed({(0, 0): 'uneven', (0, 1): 'uneven'})
        tm.tiles[(0, 0)].visited = True
        if here:
            tm.modules[(0, 0)] = here
        m = Mission(tm, (0, 0), 0, None, ExecParams(stairs_looks=True), use_terrain_node=False)
        if look:
            assert m.stairs_looking == (0, 1) and m.ex.goal == (0, 0) and m.ex.face == 1, m.log
        else:
            assert m.stairs_looking is None, (here, m.log)
            assert any('skipped (not a flat tile)' in x for x in m.log), m.log
    # 21 Nov V50: with nothing else left and no stairs found, the last resort looks from the
    # module walked over at a dead end all the same.
    monkeypatch.setattr(Mission, 'LAST_RESORT_LOOKS', 3)
    tm = enclosed({(0, 0): 'uneven', (0, 1): 'uneven'})
    tm.tiles[(0, 0)].visited = True
    tm.modules[(0, 0)] = ('ramps', None)
    m = Mission(tm, (0, 0), 0, None, ExecParams(stairs_looks=True), use_terrain_node=False)
    assert m.stairs_looking == (0, 1), m.log
    assert any('last-resort stairs look at (0, 1) (uneven) from (0, 0) (a module walked over)'
               in x for x in m.log), m.log


def test_a_module_seen_head_on_on_the_way_needs_no_look():
    tm, p = _side_seen_module()
    tm.faced[(0, 1)] = {1}                   # faced from (0, 0) already, e.g. passing by
    m = Mission(tm, (0, 0), 0, None, p, use_terrain_node=False)
    assert m.status == EXPLORED and m.n_looks == 0


def test_a_blocked_tile_behind_a_wall_that_is_not_fixed_gets_a_look():
    # 13 Nov random courses: the stairs' risers read as walls on every edge of their tile,
    # so it was never looked at.
    tm = enclosed({(0, 0): 'flat', (0, 1): 'blocked'})
    tm.edges[edge_key((0, 0), (0, 1))] = EdgeInfo('wall')
    m = Mission(tm, (0, 0), 0, None, ExecParams(stairs_looks=True), use_terrain_node=False)
    assert m.stairs_looking == (0, 1), m.log


def test_blocked_tiles_are_looked_at_before_modules():
    tm = enclosed({(0, 0): 'flat', (0, 1): 'uneven', (0, -1): 'blocked'})
    m = Mission(tm, (0, 0), 0, None, ExecParams(stairs_looks=True), use_terrain_node=False)
    assert m.stairs_looking == (0, -1), m.log


def test_stairs_looks_only_over_flat_ground():
    # 13 Nov L4: after the way on closed, a look sent the robot back over the ladder.
    tm = enclosed({(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat', (2, 1): 'blocked'})
    tm.faced[(1, 0)] = {0, 1}
    m = Mission(tm, (0, 0), 0, None, ExecParams(stairs_looks=True), use_terrain_node=False)
    assert m.stairs_looking is None, m.log          # (2, 1) only by crossing the module


def test_a_stairs_look_from_a_dead_end_module_next_door():
    # 14 Nov L4s2: on (1, 1) after the ladder, (1, 2) a module (or a low flat tile) never
    # stood on, a dead end with the stairs (0, 2) beside it: go onto it and look.
    kinds = {(0, 0): 'uneven', (0, 1): 'uneven', (-1, 1): 'blocked', (0, 2): 'blocked'}
    tm = enclosed(kinds)
    tm.tiles[(0, 0)].visited = True
    tm.faced[(0, 1)] = {0, 1}
    tm.faced[(0, 2)] = {0, 1}
    tm.modules[(0, 1)] = ('flat', None)        # the low flat tile (17 Nov: only from flat)
    m = Mission(tm, (0, 0), 0, None, ExecParams(stairs_looks=True), use_terrain_node=False)
    assert m.stairs_looking == (-1, 1) and m.ex.goal == (0, 1) and m.ex.face == 2, m.log


def test_no_stairs_look_from_a_module_c2():
    # 17 Nov C2: on the slope (a dead end besides the way back), a look at the ladder beside
    # it turned the robot on the slope. The tiles before and after the stairs are flat.
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (1, 1): 'uneven'}
    tm = enclosed(kinds)
    tm.tiles[(0, 0)].visited = tm.tiles[(1, 0)].visited = True
    tm.modules[(1, 0)] = ('ramps', None)
    tm.modules[(1, 1)] = ('ladder', 'u')
    m = Mission(tm, (1, 0), 0, None, ExecParams(stairs_looks=True), use_terrain_node=False)
    assert m.stairs_looking is None, m.log
    m.kind_votes[(1, 0)] = {'flat': 1, 'ramps': 40}   # one flat reading among many: not flat
    assert not m._flat_tile((1, 0))
    m.kind_votes[(1, 0)] = {'flat': 40, 'ramps': 2}   # mostly flat (course 2's low tile)
    assert m._flat_tile((1, 0))


def test_explore_climbs_to_a_landing_that_read_blocked_from_afar():
    # 14 Nov L4n: the tile past course 2's stairs read blocked from the start tile; after the
    # stairs were marked, explore said "nothing left to explore" instead of climbing.
    kinds = {(0, 0): 'flat', (1, 0): 'blocked', (2, 0): 'blocked'}
    tm = enclosed(kinds)
    tm.set_stairs((1, 0), 0)
    tm.faced[(1, 0)] = {0, 1}
    m = Mission(tm, (0, 0), 0, None, ExecParams(stairs_looks=True), use_terrain_node=False)
    assert m.ex is not None and m.ex.goal == (2, 0), m.log
    tm.tiles[(2, 0)].visited = True
    m = Mission(tm, (0, 0), 0, None, ExecParams(stairs_looks=True), use_terrain_node=False)
    assert m.ex is None or m.ex.goal != (2, 0), 'been there: its own reading counts'


def test_no_stairs_look_by_turning_on_a_module_with_two_ways_out():
    # 14 Nov L4n: on (1, 1), a module with two ways out, it turned to look at a wall behind it.
    kinds = {(0, 0): 'uneven', (1, 0): 'flat', (-1, 0): 'flat', (0, 1): 'blocked'}
    tm = enclosed(kinds)
    tm.tiles[(0, 0)].visited = True
    tm.faced[(1, 0)] = {0, 1}
    tm.faced[(-1, 0)] = {0, 1}
    m = Mission(tm, (0, 0), 0, None, ExecParams(stairs_looks=True), use_terrain_node=False)
    assert m.stairs_looking is None or m.ex.goal != (0, 0), m.log


def test_no_stairs_look_from_a_module_with_two_ways_out():
    # The ladder: in from (0, 0), out to (2, 0); not a place to stand and look from.
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat', (1, 1): 'blocked'}
    tm = enclosed(kinds)
    tm.faced[(1, 0)] = {0, 1}
    m = Mission(tm, (0, 0), 0, None, ExecParams(stairs_looks=True), use_terrain_node=False)
    assert m.stairs_looking is None, m.log


def test_no_stairs_look_along_a_line_with_a_module_on_the_far_side(monkeypatch):
    # The stairs always have flat ground before and after them.
    tm = enclosed({(0, 0): 'flat', (0, 1): 'blocked', (0, 2): 'uneven'})
    tm.faced[(0, 2)] = {0, 1}
    m = Mission(tm, (0, 0), 0, None, ExecParams(stairs_looks=True), use_terrain_node=False)
    assert m.stairs_looking == (0, 1) and any('last-resort' in x for x in m.log), \
        'only as the last resort (21 Nov: after FAST-LIO trouble the far side may misread)'
    monkeypatch.setattr(Mission, 'LAST_RESORT_LOOKS', 0)
    tm = enclosed({(0, 0): 'flat', (0, 1): 'blocked', (0, 2): 'uneven'})
    tm.faced[(0, 2)] = {0, 1}
    m = Mission(tm, (0, 0), 0, None, ExecParams(stairs_looks=True), use_terrain_node=False)
    assert m.stairs_looking is None, m.log
    tm = enclosed({(0, 0): 'flat', (0, 1): 'blocked', (0, 2): 'blocked'})   # landing read blocked
    tm.faced[(0, 2)] = {0, 1}
    m = Mission(tm, (0, 0), 0, None, ExecParams(stairs_looks=True), use_terrain_node=False)
    assert m.stairs_looking == (0, 1), m.log


def test_nothing_left_right_after_a_map_change_waits_and_plans_again_once():
    # 14 Nov L4v: a glitchy map closed the way on and the run ended at once.
    tm = enclosed({(0, 0): 'flat'})
    tm.tiles[(0, 0)].visited = True
    m = Mission(tm, (0, 0), 0, None, ExecParams(), use_terrain_node=False)
    assert m.status == EXPLORED, 'nothing to do from the start (no change seen yet)'
    m = Mission(tm, (0, 0), 0, None, ExecParams(), use_terrain_node=False)
    m.status, m.last_t = 'RUNNING', 10.0
    tm.last_change_t = 9.5
    m._new(None)
    assert m.status == 'RUNNING' and any('wait 3 s' in x for x in m.log), m.log
    assert m.wait_until == 13.0
    m.wait_until, m.last_t = None, 13.1             # waited: plan again
    m._new(None)
    assert m.status == EXPLORED, 'planned again once, then done'
    m.status, m.last_t = 'RUNNING', 13.2
    m._new(None)
    assert m.status == EXPLORED, 'once per map change'


def test_explore_looks_past_an_identified_ladder_with_side_cross():
    # 15 Nov, course-2 replica: explore picked the ladder itself as the next unseen tile,
    # walked onto it and turned there; with side_cross it now looks past it (and SideCross
    # takes the turn on the flat tile). Not before the ladder is known (ladder_detect), and
    # never without side_cross.
    from lite3_tiles.executor import ExecObs, SideParams

    def first_log(side_cross, cases, module):
        kinds = {(0, 0): 'flat', (1, 0): 'uneven', (1, 1): 'unknown'}
        tm = enclosed(kinds)
        tm.tiles[(0, 0)].visited = True
        tm.tiles.pop((1, 1))                       # unseen past the module
        tm.edges.pop(edge_key((1, 0), (1, 1)), None)
        if module is not None:
            tm.modules[(1, 0)] = module
        p = ExecParams(side_cross=side_cross, side=SideParams(cases=cases, kind_wait_s=0.0))
        m = Mission(tm, (0, 0), 0, p=p, use_terrain_node=True)
        m.ex.goal = (1, 0)                         # as frontier_goal picked it (unseen then)
        m.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
        return m.log
    past = '(1, 0) is a module, look past it instead'
    assert any(past in s for s in first_log(True, 'C', ('ladder', 'v')))
    assert any(past in s for s in first_log(True, '', None))           # any module
    assert not any(past in s for s in first_log(True, 'C', None))      # not known yet
    assert not any(past in s for s in first_log(True, 'C', ('blocks', None)))
    assert not any(past in s for s in first_log(False, '', None))


def test_explore_looks_past_an_identified_ladder_from_a_module_tile_too():
    # 20 Nov V14 / V15 (course 2): from the ramp tile the explore goal was the ladder beside it;
    # the robot stopped on it and turned on the slats. With side_from_module (the default)
    # explore looks past it from a module tile too; only past an identified ladder.
    from lite3_tiles.executor import ExecObs, SideParams

    def first_log(module, from_module=True):
        kinds = {(0, 0): 'flat', (1, 0): 'uneven', (1, 1): 'uneven', (0, 1): 'unknown'}
        tm = enclosed(kinds)
        tm.tiles[(0, 0)].visited = tm.tiles[(1, 0)].visited = True
        tm.tiles.pop((0, 1))
        if module is not None:
            tm.modules[(1, 1)] = module
        p = ExecParams(side_cross=True, side_from_module=from_module,
                       side=SideParams(cases='CD', kind_wait_s=0.0))
        m = Mission(tm, (1, 0), 1, p=p, use_terrain_node=True)
        m.ex.goal = (1, 1)                         # as frontier_goal picked it (unseen then)
        m.step(ExecObs(0.0, 1.0, 0.0, math.pi / 2, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD'))
        return m.log
    past = '(1, 1) is a module, look past it instead'
    assert any(past in s for s in first_log(('ladder', 'u')))
    assert not any(past in s for s in first_log(('ramps', None)))
    assert not any(past in s for s in first_log(None))
    # 21 Nov V58: past an identified ladder from a module tile without side_from_module too
    # (the arc from the module, or SideOff off the ladder: never a stop on the slats).
    assert any(past in s for s in first_log(('ladder', 'u'), from_module=False))


def _fresh_start(start_room):
    """
    Make the map at the start: (1, 0) ahead flat, a module and a blocked tile beside it.

    What the robot sees from the start room (16 Nov K2/B1): tiles beyond the room's side walls,
    over walls not read solid, so they look like stairs seen from the side.
    """
    tm = tile_map({(0, 0): 'flat', (1, 0): 'flat', (0, 1): 'blocked', (0, -1): 'uneven'})
    tm.tiles[(0, 0)].visited = True
    tm.close_start(start_room)
    return tm


def test_start_room_first_step_goes_ahead_with_no_look_or_turn():
    tm = _fresh_start(start_room=True)
    m = Mission(tm, (0, 0), 0, None, ExecParams(stairs_looks=True), use_terrain_node=False)
    assert m.stairs_looking is None and m.n_looks == 0, m.log
    assert m.ex is not None and m.ex.face is None, m.log
    r = FakeRobot(seed=1)
    st = RUNNING
    while r.t < 60 and st == RUNNING and not m.ex.done_steps:
        cmd, st = m.step(obs(r))
        r.step(cmd)
        assert abs(r.yaw) < math.radians(20), 'no turn at the start'
    assert m.ex.done_steps and m.ex.done_steps[0].endswith('->(1, 0)'), (m.ex.done_steps, m.log)
    assert m.ex.done_steps[0].startswith('WALK'), m.ex.done_steps
    assert m.n_looks == 0 and abs(r.x - 1.0) < 0.3, (r.x, m.log)


def test_without_start_room_the_start_turns_to_look_sideways():
    # The old behaviour (start_room:=false close_behind:=true): the sides are open to looks.
    tm = _fresh_start(start_room=False)
    m = Mission(tm, (0, 0), 0, None, ExecParams(stairs_looks=True), use_terrain_node=False)
    assert m.stairs_looking in ((0, 1), (0, -1)), m.log


def _room_course(door_kind='flat'):
    """(0,0) start, (1,0) ahead, the room (1,1) left of (1,0), its only way in from (1,0)."""
    tm = enclosed({(0, 0): 'flat', (1, 0): door_kind, (1, 1): 'flat'})
    tm.close_edge((0, 0), (0, 1))
    tm.rooms[(1, 1)] = (1, 0)
    return tm


def test_room_photos_facing_its_back_wall_then_30_left_and_right():
    tm = _room_course()
    m = Mission(tm, (0, 0), 0, None, ExecParams(), use_terrain_node=False)
    r = FakeRobot()
    shots = []
    st = RUNNING
    while r.t < 200 and st == RUNNING:
        n = len(m.triggers)
        cmd, st = m.step(obs(r))
        r.step(cmd)
        if len(m.triggers) > n:
            shots.append((m.triggers[-1]['view'], math.degrees(r.yaw), r.x, r.y))
            assert cmd.is_zero()
    assert st == EXPLORED, m.log[-5:]
    # 18 Nov: no turn to face the room first on flat either: arrived on (1, 0) facing ahead
    # (0 deg), the room on the left (+90): the near side (60), the back wall (90), the far
    # side (120), and no turn back (19 Nov: side views 30 deg off, were 45).
    assert [s[0] for s in shots] == ['right', 'centre', 'left'], m.log
    assert all(t['room'] == [1, 1] and t['tile'] == [1, 0] and t['reason'] == 'room_entered'
               for t in m.triggers)
    for (view, yaw, x, y), want in zip(shots, (60.0, 90.0, 120.0)):
        assert abs(yaw - want) < 6.0, (view, yaw)
        assert abs(x - 1.0) < 0.15 and abs(y) < 0.15, (view, x, y)
    assert any('room (1, 1): photos done' in x for x in m.log)
    assert not any('TURN to face' in x for x in m.log), m.log


def test_room_photos_from_a_module_way_in():
    # 16 Nov, the user: the way in may be terrain (course 2's room opens onto the blocks).
    tm = _room_course('uneven')
    m = Mission(tm, (0, 0), 0, None, ExecParams(), use_terrain_node=False)
    assert m.room_look is not None and m.room_look['module']
    assert any('photos from (1, 0) (terrain: rugged gait)' in x for x in m.log), m.log
    r = FakeRobot()
    shots, turned, yaw0 = [], 0.0, r.yaw
    st = RUNNING
    while r.t < 300 and st == RUNNING:
        n = len(m.triggers)
        cmd, st = m.step(obs(r))
        r.step(cmd)
        if m.room_look is not None or len(m.triggers) > n:
            turned += abs(math.atan2(math.sin(r.yaw - yaw0), math.cos(r.yaw - yaw0)))
        yaw0 = r.yaw
        if len(m.triggers) > n:
            shots.append((m.triggers[-1]['view'], math.degrees(r.yaw)))
    assert st == EXPLORED, m.log[-5:]
    # 17 Nov F3: arrived side-on (facing ahead, the room on the left), no turn to face it
    # first: the near side (right of the room, 60 deg), the centre, the far side, back.
    assert [s[0] for s in shots] == ['right', 'centre', 'left'], m.log
    for (view, yaw), want in zip(shots, (60.0, 90.0, 120.0)):
        assert abs(yaw - want) < 6.0, (view, yaw)
    assert math.degrees(turned) < 200.0, math.degrees(turned)   # was ~270


def test_no_room_photos_from_stairs_or_a_blocked_tile():
    for how in ('stairs', 'blocked'):
        tm = _room_course('uneven' if how == 'stairs' else 'blocked')
        if how == 'stairs':
            tm.stairs[(1, 0)] = 0
        m = Mission(tm, (0, 0), 0, None, ExecParams(), use_terrain_node=False)
        assert m.room_look is None and not m.triggers
        assert any(f'room (1, 1): no photos (its way in, (1, 0), is {how})' in x
                   for x in m.log), m.log


def test_room_photos_once_and_not_when_off():
    tm = _room_course()
    m = Mission(tm, (0, 0), 0, None, ExecParams(room_looks=False), use_terrain_node=False)
    assert m.room_look is None
    m = Mission(tm, (0, 0), 0, None, ExecParams(), use_terrain_node=False)
    drive(m, FakeRobot(), 200)
    assert len(m.triggers) == 3
    assert sum('photos from' in x for x in m.log) == 1


def test_stairs_side_edges_become_fixed_walls():
    tm = enclosed({(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat'})
    tm.set_stairs((1, 0), 0, 1)
    for n in ((1, 1), (1, -1)):
        e = tm.edges[edge_key((1, 0), n)]
        assert e.state == 'wall' and e.fixed
    assert tm.edges[edge_key((0, 0), (1, 0))].state == 'open'
    assert tm.edges[edge_key((1, 0), (2, 0))].state == 'open'


def test_room_photos_on_the_way_when_the_room_turns_up_mid_route():
    # 16 Nov R2: the room was found while the robot was on its way past the way in; the
    # photos must be taken there, not after the next goal (back from the dead end).
    tm = enclosed({(0, 0): 'flat', (1, 0): 'flat', (2, 0): 'flat', (3, 0): 'flat',
                   (2, 1): 'flat'})
    tm.close_edge((0, 0), (0, 1))
    for b in ((3, 1), (2, 2), (1, 1)):
        tm.close_edge((2, 1), b)
    del tm.tiles[(3, 0)]                      # unseen: the explore goal, past the way in (2, 0)
    m = Mission(tm, (0, 0), 0, None, ExecParams(), use_terrain_node=False)
    r = FakeRobot()
    first_shot = None
    st = RUNNING
    while r.t < 200 and st == RUNNING:
        if m.tile == (1, 0) and (2, 1) not in tm.rooms:
            tm.rooms[(2, 1)] = (2, 0)          # found on the way
        cmd, st = m.step(obs(r))
        r.step(cmd)
        if m.triggers and first_shot is None:
            first_shot = (r.x, r.y)
        if r.x > 2.6 and first_shot is None:
            break
    assert first_shot is not None, m.log[-8:]
    assert abs(first_shot[0] - 2.0) < 0.15 and abs(first_shot[1]) < 0.15, first_shot


def test_room_photos_found_during_a_stairs_look_are_taken():
    # 16 Nov F1: the room behind the blocks turned up while the robot crossed onto them for a
    # stairs look; the arrival after the turn to the room was taken for the stairs look's and
    # the photos were never taken.
    tm = enclosed({(0, 0): 'flat', (1, 0): 'flat', (2, 0): 'flat', (3, 0): 'uneven',
                   (2, 1): 'flat'})
    tm.close_edge((0, 0), (0, 1))
    for b in ((3, 1), (2, 2), (1, 1)):
        tm.close_edge((2, 1), b)
    m = Mission(tm, (0, 0), 0, None, ExecParams(stairs_looks=True), use_terrain_node=False)
    assert m.stairs_looking == (3, 0), m.log      # going to (2, 0) to face (3, 0)
    r = FakeRobot()
    st = RUNNING
    while r.t < 200 and st == RUNNING:
        if m.tile == (1, 0) and (2, 1) not in tm.rooms:
            tm.rooms[(2, 1)] = (2, 0)          # found on the way, mid stairs look
        cmd, st = m.step(obs(r))
        r.step(cmd)
    # arrived on (2, 0) facing ahead, the room on the left: near side first (18 Nov), but
    # with stairs looks on, a room not seen head-on yet is faced first (19 Nov V2)
    assert [t['view'] for t in m.triggers] == ['centre', 'left', 'right'], m.log[-12:]
    assert any('room (2, 1): not seen head-on yet' in x for x in m.log), m.log
    assert any('put off for the room photos' in x for x in m.log)


def test_room_views_from_the_nearest_turning_one_way():
    m = Mission(_room_course(), (0, 0), 0, None, ExecParams(room_looks=False),
                use_terrain_node=False)
    base = math.radians(90)
    names = lambda v: [x[0] for x in v]                       # noqa: E731
    # 18 Nov: no turn back to the centre after the last photo
    assert names(m._room_views(base, base, False)) == ['centre', 'left', 'right']
    assert names(m._room_views(base, 0.0, False)) == ['right', 'centre', 'left']
    assert names(m._room_views(base, math.radians(180), False)) == ['left', 'centre', 'right']
    assert names(m._room_views(base, 0.0, True)) == ['centre', 'left', 'right']


def test_a_room_once_called_stairs_is_faced_first_and_dropped_if_stairs():
    # 17 Nov F3: course 2's stairs (0, 2) read as a room from the dead end until the step
    # detector saw them; the robot set off to photograph them.
    for stairs in (True, False):
        tm = _room_course()
        tm.modules[(1, 1)] = ('stairs', None)
        m = Mission(tm, (0, 0), 0, None, ExecParams(), use_terrain_node=False)
        r = FakeRobot()
        st = RUNNING
        while r.t < 200 and st == RUNNING:
            cmd, st = m.step(obs(r))
            r.step(cmd)
            if stairs and any('for the step detector first' in x for x in m.log) \
                    and (1, 1) not in tm.stairs:
                tm.stairs[(1, 1)] = 1                      # the step detector sees them
                del tm.rooms[(1, 1)]                        # RoomFinder revokes the room
        assert any('called stairs before' in x for x in m.log), m.log
        if stairs:
            assert not m.triggers, m.triggers
            assert any('room (1, 1): photos not taken (stairs)' in x for x in m.log), m.log
        else:
            assert [t['view'] for t in m.triggers] == ['centre', 'left', 'right'], m.log


def test_room_photos_on_a_module_centre_first_when_stopped_short():
    # 17 Nov F4: stopped on the blocks 0.44 m short of the way in's centre; on a module there
    # is no turn to face the room first, so nothing centred it and the photos missed the room.
    from lite3_tiles.routines import DONE
    m = Mission(_room_course('uneven'), (0, 0), 0, None, ExecParams(), use_terrain_node=False)
    rl = m.room_look
    rl['base'] = math.radians(90)
    r = FakeRobot()
    r.x, r.y, r.yaw = 1.0, -0.40, 0.0               # on (1, 0), 0.40 m off its centre
    m._room_next(obs(r))
    assert rl['turn'] is not None and rl['turn'].centre == (1.0, 0.0), m.log
    assert any('0.40 m off the centre of (1, 0): centre first' in x for x in m.log), m.log
    st = RUNNING
    while r.t < 60 and st == RUNNING:
        cmd, st = rl['turn'].step(obs(r))
        r.step(cmd)
    assert st == DONE and math.hypot(r.x - 1.0, r.y) < 0.1, (r.x, r.y)
    # Within room_centre_m (5 cm, 20 Nov): no centring; 8 cm off: centring.
    for off, centred in ((-0.03, False), (-0.08, True)):
        m2 = Mission(_room_course('uneven'), (0, 0), 0, None, ExecParams(),
                     use_terrain_node=False)
        m2.room_look['base'] = math.radians(90)
        r2 = FakeRobot()
        r2.x, r2.y = 1.0, off
        m2._room_next(obs(r2))
        t = m2.room_look['turn']
        assert t is not None and (t.centre is not None) == centred, (off, m2.log)


def test_room_photos_on_flat_centre_to_within_5cm():
    # 20 Nov, the user: centred before the photos unless already within 5 cm.
    from lite3_tiles.routines import DONE
    m = Mission(_room_course('flat'), (0, 0), 0, None, ExecParams(), use_terrain_node=False)
    rl = m.room_look
    rl['base'] = math.radians(90)
    r = FakeRobot()
    r.x, r.y, r.yaw = 1.0, -0.12, 0.0               # on (1, 0), 12 cm off its centre
    m._room_next(obs(r))
    assert rl['turn'] is not None and rl['turn'].centre == (1.0, 0.0), m.log
    assert rl['turn'].p.centre_tol <= 0.04, rl['turn'].p
    st = RUNNING
    while r.t < 60 and st == RUNNING:
        cmd, st = rl['turn'].step(obs(r))
        r.step(cmd)
    assert st == DONE and math.hypot(r.x - 1.0, r.y) <= 0.05, (r.x, r.y)


def test_no_stairs_look_from_a_ladder():
    # 17 Nov C1: stopped on the ladder's edge, a look at (0, 1) from it turned the robot on
    # the slats; FAST-LIO was lost. The same layout as the L1b look from the tile stood on
    # (test above), with the tile stood on identified as a ladder: no look.
    tm = enclosed({(0, 0): 'uneven', (0, 1): 'uneven'})
    tm.tiles[(0, 0)].visited = True
    tm.modules[(0, 0)] = ('ladder', 'v')
    m = Mission(tm, (0, 0), 0, None, ExecParams(stairs_looks=True), use_terrain_node=False)
    assert m.stairs_looking is None, m.log
    assert any('stairs look at (0, 1) from (0, 0): skipped (no turns on a ladder)' in x
               for x in m.log), m.log


def test_no_stairs_look_that_turns_on_a_ladder_on_the_way():
    # The look's own tile is flat, but getting there means turning on the ladder stood on.
    kinds = {(0, 0): 'uneven', (0, 1): 'flat', (1, 1): 'blocked'}
    tm = enclosed(kinds)
    tm.tiles[(0, 0)].visited = True
    tm.faced[(0, 0)] = {0, 1}
    look = Mission(tm, (0, 0), 0, None, ExecParams(stairs_looks=True), use_terrain_node=False)
    assert look.stairs_looking == (1, 1), look.log           # not a ladder: the look is made
    tm.modules[(0, 0)] = ('ladder', 'u')
    m = Mission(tm, (0, 0), 0, None, ExecParams(stairs_looks=True), use_terrain_node=False)
    assert m.stairs_looking is None, m.log
    assert any('turning on (0, 0) to get to (0, 1): skipped' in x for x in m.log), m.log


def _curtain_course():
    """Start (0, 0), (1, 0) ahead, the floor tile (1, 1) left of it, a curtain beyond it."""
    tm = enclosed({(0, 0): 'flat', (1, 0): 'flat', (1, 1): 'flat'})
    tm.close_edge((0, 0), (0, 1))
    return tm


def test_exit_curtain_last_after_exploring_then_stop_beyond():
    # 17 Nov, the user: walk through the curtain (named by hand until the detector is in)
    # once the rest is done, and stop there (never explore the lab beyond).
    tm = _curtain_course()
    key = ((1, 1), (1, 2))
    m = Mission(tm, (0, 0), 0, None, ExecParams(curtain_last=(key,)), use_terrain_node=False)
    # All seen already: the curtain opens at once (a fixed wall until then).
    assert m.exit_beyond == (1, 2) and m.ex.goal == (1, 2), m.log
    r = FakeRobot()
    st = RUNNING
    while r.t < 200 and st == RUNNING:
        cmd, st = m.step(obs(r))
        r.step(cmd)
    assert st == EXITED, m.log[-6:]
    assert m.tile == (1, 2) and tm.edge(*key).state == 'curtain', (m.tile, m.log[-6:])
    assert any('through the exit curtain ((1, 1), (1, 2)) (curtain_last) from (1, 1) to (1, 2)'
               in x for x in m.log), m.log
    assert any('through the exit curtain, on (1, 2): stop' in x for x in m.log), m.log
    assert abs(r.x - 1.0) < 0.3 and r.y > 1.5, (r.x, r.y)


def test_exit_curtain_last_off_and_unreachable():
    tm = _curtain_course()
    m = Mission(tm, (0, 0), 0, None, ExecParams(), use_terrain_node=False)
    assert m.status == EXPLORED
    tm = _curtain_course()
    key = ((3, 3), (3, 4))                          # nowhere near: neither side reachable
    m = Mission(tm, (0, 0), 0, None, ExecParams(curtain_last=(key,)), use_terrain_node=False)
    assert m.status == EXPLORED and any('neither side reachable' in x for x in m.log), m.log


def test_exit_curtain_is_a_wall_while_exploring():
    tm = _curtain_course()
    del tm.tiles[(1, 0)]                            # unseen: explore goes there first
    key = ((1, 1), (1, 2))
    m = Mission(tm, (0, 0), 0, None, ExecParams(curtain_last=(key,)), use_terrain_node=False)
    assert m.exit_beyond is None and m.ex.goal == (1, 0), m.log
    e = tm.edge(*key)
    assert e.state == 'wall' and e.fixed


def test_exit_curtain_last_trusts_the_hint_over_the_map():
    # 17 Nov C6: the lab's floor tile read 'uneven' on the map and the curtain was refused.
    tm = _curtain_course()
    tm.tiles[(1, 1)].kind = 'uneven'
    key = ((1, 1), (1, 2))
    m = Mission(tm, (0, 0), 0, None, ExecParams(curtain_last=(key,)), use_terrain_node=False)
    assert m.exit_beyond == (1, 2), m.log
    assert any('the map reads (1, 1) as uneven; named by hand: going through' in x
               for x in m.log), m.log


def test_exit_curtain_reachable_as_the_planner_sees_it():
    # The way to the curtain's near side may run through an edge the map has not read yet
    # (C5 490 s: the ladder - floor-tile edge flickered open / wall / open). The executor plans
    # through unseen edges; the exit curtain went by open edges only, and gave up.
    tm = _curtain_course()
    tm.edges.pop(edge_key((1, 0), (1, 1)), None)          # unseen: neither open nor wall
    key = ((1, 1), (1, 2))
    m = Mission(tm, (0, 0), 0, None, ExecParams(curtain_last=(key,)), use_terrain_node=False)
    assert m.exit_beyond == (1, 2) and m.ex.goal == (1, 2), m.log


def test_no_curtain_check_from_a_module_with_flat_only_never_from_a_ladder():
    # 17 Nov, the user: the tiles each side of a curtain are always flat; curtains.py checks only
    # walls between flat tiles. The mission's own 'no way on' check went to a module to face a
    # wall there (a turn on the module for nothing). 22 Nov, the user: not always flat
    # (flat_only off by default): from blocks too; never from a ladder (curtain_detect C15).
    for kind, mod, flat_only, check in (('uneven', 'blocks', True, False),
                                        ('flat', None, True, True),
                                        ('uneven', 'blocks', False, True),
                                        ('uneven', 'ladder', False, False)):
        tm = enclosed({(0, 0): 'flat', (1, 0): kind})
        tm.edges[edge_key((1, 0), (2, 0))] = EdgeInfo('wall')     # not fixed, unchecked
        if mod:
            tm.modules[(1, 0)] = (mod, 'v')
        p = ExecParams(curtain_checks=True)
        p.curtain.flat_only = flat_only
        m = Mission(tm, (0, 0), 0, None, p, use_terrain_node=False)
        assert m.looking == check, (kind, m.log)
        assert any('check wall' in x for x in m.log) == check, (kind, m.log)


def test_the_nearest_room_is_photographed_first():
    # Rooms went by tile coordinates (sorted), not by where the robot is: with two rooms found,
    # it could walk off to the far one while standing at the other's way in.
    kinds = {(0, 0): 'flat', (1, 0): 'flat', (2, 0): 'flat', (3, 0): 'flat',
             (0, 1): 'flat', (3, 1): 'flat'}
    tm = enclosed(kinds)
    tm.rooms[(0, 1)] = (0, 0)                       # first by coordinates, 3 tiles away
    tm.rooms[(3, 1)] = (3, 0)                       # the robot stands at its way in
    m = Mission(tm, (3, 0), 0, None, ExecParams(), use_terrain_node=False)
    assert m.room_look is not None and m.room_look['room'] == (3, 1), m.log


def test_no_look_skip_noise_for_tiles_nobody_has_seen():
    # 17 Nov C6 (738 s): ~18 'stairs look ... skipped (not a flat tile)' lines at once, mostly
    # 'from' tiles outside the course that were never seen (they can't be flat floor).
    tm = enclosed({(0, 0): 'flat', (1, 0): 'flat'})
    tm.tiles[(5, 5)] = TileInfo(kind='blocked')     # seen beyond the walls, all round unseen
    m = Mission(tm, (0, 0), 0, None, ExecParams(stairs_looks=True), use_terrain_node=False)
    assert not any('(5, 5)' in x and 'skipped' in x for x in m.log), m.log


def test_room_photos_on_a_module_end_with_the_mission_facing_the_room():
    # 17 Nov F5 (932 s): photos from the blocks (no turn to face the room first); the look ended
    # facing the room (behind), but the mission kept the arrival heading (left): the next CROSS
    # hid a 90 deg turn in its pre-crossing centring (timed out after 6 s). After the look the
    # mission's heading is the one the robot faces.
    tm = _room_course('uneven')
    m = Mission(tm, (0, 0), 0, None, ExecParams(), use_terrain_node=False)
    r = FakeRobot()
    st = RUNNING
    while r.t < 300 and st == RUNNING and not any('photos done' in x for x in m.log):
        cmd, st = m.step(obs(r))
        r.step(cmd)
    assert any('photos done' in x for x in m.log), m.log[-5:]
    # 18 Nov: the look ends on its last view (the far side, 120 deg), no turn back; the mission
    # plans on as if facing the room (left, 1), as it did after the old turn back, so the next
    # goal is chosen as before; the first step turns from the real yaw or squares up.
    yaw = math.degrees(r.yaw)
    assert abs(yaw - 120.0) < 8.0, yaw
    assert m.heading == 1, (m.heading, m.log[-4:])
    assert m.ex is None or m.status != RUNNING or m.ex.heading == 1


def _turned_deg(m, r, limit, stop):
    """Drive until stop(m); return (total yaw swept in deg, status)."""
    st, turned, yaw0 = RUNNING, 0.0, r.yaw
    while r.t < limit and st == RUNNING and not stop(m):
        cmd, st = m.step(obs(r))
        r.step(cmd)
        turned += abs(math.atan2(math.sin(r.yaw - yaw0), math.cos(r.yaw - yaw0)))
        yaw0 = r.yaw
    return math.degrees(turned), st


def test_flat_room_look_sweeps_90_deg_no_face_turn_no_turn_back():
    # 18 Nov timing review: flat room looks turned to face the room (90), then centre, left,
    # right, back (180): 270 deg. Now the near side, centre, far side: 135 deg (90 since the
    # side views are 30 deg off, 19 Nov).
    tm = _room_course()
    m = Mission(tm, (0, 0), 0, None, ExecParams(), use_terrain_node=False)
    r = FakeRobot()
    _, st = _turned_deg(m, r, 200, lambda m: m.room_look is not None and m.room_look['k'] >= 0)
    turned, st = _turned_deg(m, r, 200, lambda m: any('photos done' in x for x in m.log))
    assert any('photos done' in x for x in m.log), m.log[-6:]
    assert turned < 140.0, turned                       # was ~270 with the face turn and back


def test_a_forward_step_far_off_the_heading_squares_up_first():
    from lite3_tiles.executor import Executor
    from lite3_tiles.routines import Turn
    tm = enclosed({(0, 0): 'flat', (1, 0): 'flat'})
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(), use_terrain_node=False)
    r = FakeRobot()
    r.yaw = math.radians(30)                            # left on the last side view
    ex.step(obs(r))
    assert isinstance(ex.routine, Turn), ex.log
    assert any('TURN square first' in x for x in ex.log), ex.log
    r2 = FakeRobot()
    r2.yaw = math.radians(10)                           # small: no square-up
    ex2 = Executor(enclosed({(0, 0): 'flat', (1, 0): 'flat'}), (0, 0), 0, (1, 0), ExecParams(),
                   use_terrain_node=False)
    ex2.step(obs(r2))
    assert not any('TURN square first' in x for x in ex2.log), ex2.log


def _candidate_course():
    tm = enclosed({(0, 0): 'flat', (1, 0): 'flat', (2, 0): 'flat', (3, 0): 'flat',
                   (2, 1): 'flat'})
    tm.close_edge((0, 0), (0, 1))
    for b in ((3, 1), (2, 2), (1, 1)):
        tm.close_edge((2, 1), b)
    del tm.tiles[(3, 0)]                      # unseen: the explore goal, past the way in (2, 0)
    return tm


def test_a_candidate_room_on_the_way_waits_on_its_way_in_then_photos():
    # 18 Nov timing review: a room confirms after reading as one for 3 s; at terrain_speed 1.6
    # the robot went past its way in first and came back. A candidate's way in now holds the
    # robot until the room is confirmed (or not).
    tm = _candidate_course()
    m = Mission(tm, (0, 0), 0, None, ExecParams(), use_terrain_node=False)
    r = FakeRobot()
    first_shot, max_x, st = None, 0.0, RUNNING
    while r.t < 200 and st == RUNNING:
        if m.tile == (1, 0) and not getattr(tm, 'room_candidates', None) and not tm.rooms:
            tm.room_candidates, tm.room_hold_s = {(2, 1): ((2, 0), r.t)}, 3.0
            t_cand = r.t
        if m.room_wait is not None and r.t > t_cand + 3.0 and (2, 1) not in tm.rooms:
            tm.rooms[(2, 1)] = (2, 0)          # confirmed while the robot waits
            tm.room_candidates = {}
        cmd, st = m.step(obs(r))
        r.step(cmd)
        if first_shot is None:
            max_x = max(max_x, r.x)
        if m.triggers and first_shot is None:
            first_shot = (r.x, r.y)
    assert any('waiting up to' in x for x in m.log), m.log[-12:]
    assert any('confirmed while waiting' in x for x in m.log), m.log[-12:]
    assert first_shot is not None and abs(first_shot[0] - 2.0) < 0.2, (first_shot, m.log[-8:])
    assert max_x < 2.4, max_x                 # never went past the way in first


def test_a_candidate_room_not_confirmed_lets_the_robot_carry_on():
    tm = _candidate_course()
    m = Mission(tm, (0, 0), 0, None, ExecParams(), use_terrain_node=False)
    r = FakeRobot()
    st, t_wait = RUNNING, None
    while r.t < 200 and st == RUNNING:
        if m.tile == (1, 0) and not getattr(tm, 'room_candidates', None):
            tm.room_candidates, tm.room_hold_s = {(2, 1): ((2, 0), r.t)}, 3.0
        cmd, st = m.step(obs(r))
        r.step(cmd)
        if m.room_wait is not None and t_wait is None:
            t_wait = r.t
    assert any('not confirmed on (2, 0): carry on' in x for x in m.log), m.log[-10:]
    assert not m.triggers
    assert st == EXPLORED, m.log[-5:]


def test_room_photos_check_the_walls_in_view_for_curtains():
    # 18 Nov: with no face turn the executor's CHECK at its end never saw the room's walls; the
    # mission went back later to check one (random course 5, +79 s). The photo holds check the
    # walls in view now (the robot stands still for the photo anyway).
    tm = _room_course()
    back = edge_key((1, 1), (1, 2))
    tm.edges[back] = EdgeInfo('wall')                  # a wall the camera has not checked
    # the way in as the map measures it (a free run along the edge: the camera sees past it)
    tm.edges[edge_key((1, 0), (1, 1))] = EdgeInfo('open', gap=1.0, gap_xy=(1.0, 0.5))
    m = Mission(tm, (0, 0), 0, None, ExecParams(curtain_checks=True), use_terrain_node=False)
    r = FakeRobot()
    asked, st = [], RUNNING
    while r.t < 200 and st == RUNNING and not any('photos done' in x for x in m.log):
        cmd, st = m.step(obs(r))
        r.step(cmd)
        req = m.curtain_request
        if req is not None:
            asked.append((m.room_look is not None, sorted(req)))
            m.curtain_result([])                        # no curtain seen
    # 21 Nov review: the tile before a curtain often reads as a room (its side walls and the
    # curtain): the photos ask about the room's walls; a free photo that sees nothing marks
    # nothing checked (a targeted check from the doorway may still come).
    assert any(in_look and back in walls for in_look, walls in asked), (asked, m.log[-10:])
    assert not tm.edge(*back).checked and tm.edge(*back).state == 'wall'


def _stairs_room_course():
    """
    Course 2's stairs on a dead end (19 Nov V2): they read as a room.

    (0,0) start, (1,0) ahead, (1,1) the stairs on its left, three walls (the risers read as one
    at the top, not fixed), (1,2) the landing past them, seen blocked from afar.
    """
    tm = enclosed({(0, 0): 'flat', (1, 0): 'flat', (1, 1): 'blocked', (1, 2): 'blocked'})
    tm.close_edge((0, 0), (0, 1))
    tm.edges[edge_key((1, 1), (1, 2))] = EdgeInfo(state='wall')
    tm.rooms[(1, 1)] = (1, 0)
    return tm


def _room_look_run(m, r, limit=200.0, on_check=None):
    """Drive the mission; [(t, view, yaw deg)] of the photos, and when the stairs check began."""
    shots, check_t, st = [], None, RUNNING
    while r.t < limit and st == RUNNING:
        n = len(m.triggers)
        cmd, st = m.step(obs(r))
        r.step(cmd)
        if check_t is None and any('for the step detector first' in x for x in m.log):
            check_t = r.t
            if on_check is not None:
                on_check()
        if check_t is not None and m.room_look is not None \
                and m.room_look.get('check_until') is not None:
            assert cmd.is_zero(), 'still while the step detector looks'
        if len(m.triggers) > n:
            shots.append((r.t, m.triggers[-1]['view'], math.degrees(r.yaw)))
    return shots, check_t, st


def test_a_room_not_ruled_out_as_stairs_is_faced_still_before_the_centre_photo():
    # 19 Nov V2: course 2's stairs read as a room and got three 1 s photos from the dead end;
    # nothing marked them and exploring ended. A room tile not seen head-on yet: facing it
    # still for stairs_look_s first, the centre view first.
    p = ExecParams(stairs_looks=True)
    m = Mission(_stairs_room_course(), (0, 0), 0, None, p, use_terrain_node=False)
    r = FakeRobot()
    shots, check_t, st = _room_look_run(m, r, 120.0)
    assert any('room (1, 1): not seen head-on yet, may be stairs: facing it 2 s' in x
               for x in m.log), m.log
    assert [s[1] for s in shots] == ['centre', 'left', 'right'], m.log
    assert shots[0][0] - check_t >= p.stairs_look_s - 0.05, (shots[0][0], check_t)
    assert abs(shots[0][2] - 90.0) < 6.0, shots
    assert 1 in m.tm.faced[(1, 1)], 'faced along this way: no stairs look at it later'
    assert not any('stairs look:' in x for x in m.log), m.log


def test_stairs_found_while_facing_a_room_no_photos_and_the_mission_climbs():
    tm = _stairs_room_course()
    m = Mission(tm, (0, 0), 0, None, ExecParams(stairs_looks=True), use_terrain_node=False)
    r = FakeRobot()

    def seen():
        tm.set_stairs((1, 1), 1)                 # the node marks them (3 views in a row)
    shots, check_t, st = _room_look_run(m, r, 60.0, on_check=seen)
    assert check_t is not None and not shots and not m.triggers, m.log
    assert tm.stairs == {(1, 1): 1}
    assert any('room (1, 1): photos not taken (stairs)' in x for x in m.log), m.log
    i = [k for k, x in enumerate(m.log) if 'photos not taken (stairs)' in x][0]
    after = m.log[i:]
    assert any('next unseen tile (1, 2)' in x for x in after), after[:6]
    assert any('CLIMB' in x for x in after), after[:8]


def test_no_stairs_wait_for_a_room_already_faced_or_once_stairs_are_found():
    for how in ('faced', 'stairs elsewhere', 'stairs looks off'):
        tm = _room_course()
        if how == 'faced':
            tm.faced[(1, 1)] = {1}               # seen head-on from (1, 0) (a stairs look)
        elif how == 'stairs elsewhere':
            tm.tiles[(5, 5)] = TileInfo(kind='blocked')
            tm.stairs[(5, 5)] = 0                # one stairs per course
        p = ExecParams(stairs_looks=how != 'stairs looks off')
        m = Mission(tm, (0, 0), 0, None, p, use_terrain_node=False)
        shots, check_t, st = _room_look_run(m, FakeRobot(), 200.0)
        assert check_t is None, (how, m.log)
        assert [s[1] for s in shots] == ['right', 'centre', 'left'], (how, m.log)


def test_a_known_stairs_tile_is_never_photographed_as_a_room():
    tm = _stairs_room_course()
    tm.set_stairs((1, 1), 1)
    tm.rooms[(1, 1)] = (1, 0)                    # (until RoomFinder's next update drops it)
    m = Mission(tm, (0, 0), 0, None, ExecParams(stairs_looks=True), use_terrain_node=False)
    assert m.room_look is None
    assert any('room (1, 1): no photos (it is the stairs)' in x for x in m.log), m.log
    m.room_done.clear()
    assert m._pending_room((1, 0)) is None
    tm.room_candidates = {(1, 1): ((1, 0), 0.0)}
    del tm.rooms[(1, 1)]
    assert m._pending_candidate((1, 0)) is None
    shots, _, _ = _room_look_run(m, FakeRobot(), 30.0)
    assert not shots and not m.triggers, m.log


def test_bumpy_tile_with_three_walls_is_photographed_from_its_way_in():
    # 20 Nov M8: a scene room full of props read as blocks; the robot crossed into it before its
    # walls read, and once stood on it was terrain, not a room: no photos. Now the executor stands
    # in the way in first (room_door_look_s); the tile reads as a room there, the photos are taken
    # from the way in and the robot never goes in.
    from lite3_tiles.rooms import RoomFinder, RoomParams
    tm = enclosed({(0, 0): 'flat', (1, 0): 'flat', (1, 1): 'uneven'})
    tm.close_edge((0, 0), (0, 1))
    tm.tiles[(0, 0)].visited = True
    far = [((1, 1), (2, 1)), ((1, 1), (1, 2)), ((0, 1), (1, 1))]
    for a, b in far:                         # its walls not read yet (props in the way)
        tm.edges.pop(edge_key(a, b), None)
    m = Mission(tm, (0, 0), 0, None, ExecParams(room_door_look_s=3.0), use_terrain_node=False)
    rf = RoomFinder(RoomParams(arena=(0, 0)))
    r = FakeRobot()
    st = RUNNING
    while r.t < 120 and st == RUNNING:
        if getattr(m.ex, 'door_wait', None) is not None:
            for a, b in far:                 # read while standing in the way in
                tm.close_edge(a, b)
        rf.update(tm, r.t)
        cmd, st = m.step(obs(r))
        r.step(cmd)
        tm.tiles[m.tile].visited = True
    log = '\n'.join(m.log)
    assert 'a room full of props?' in log, log
    assert 'room (1, 1): photos from (1, 0)' in log, log
    assert [t['view'] for t in m.triggers] == ['centre', 'left', 'right'], log
    assert not tm.tiles[(1, 1)].visited, log


def test_bumpy_tile_with_a_way_on_is_crossed_after_the_door_look():
    # The same wait before a real blocks module whose far edge isn't read yet: not a room,
    # CROSS. (Not from the start tile, 21 Nov: the robot starts on (1, 0) here.)
    tm = enclosed({(0, 0): 'flat', (1, 0): 'flat', (2, 0): 'uneven', (3, 0): 'flat'})
    tm.tiles[(0, 0)].visited = tm.tiles[(1, 0)].visited = True
    tm.edges.pop(edge_key((2, 0), (3, 0)))           # the far edge not read yet
    m = Mission(tm, (1, 0), 0, (3, 0), ExecParams(room_door_look_s=3.0),
                use_terrain_node=False)
    r = FakeRobot(x=1.0)
    st = RUNNING
    while r.t < 120 and st == RUNNING:
        cmd, st = m.step(obs(r))
        r.step(cmd)
    log = '\n'.join(m.log)
    assert '(2, 0): not a room, CROSS' in log, log
    assert st == ARRIVED, (st, log)


def test_no_door_look_with_a_way_on_read_from_the_start_or_on_a_flat_tile():
    # 21 Nov review: a tile with an open edge besides the way in has no three walls (not a
    # room); from the start tile; a tile the identifier calls flat (a low tile, V31): no wait.
    for case in ('open', 'start', 'flat'):
        tm = enclosed({(0, 0): 'flat', (1, 0): 'flat', (2, 0): 'uneven', (3, 0): 'flat'})
        tm.tiles[(0, 0)].visited = tm.tiles[(1, 0)].visited = True
        start = (0, 0) if case == 'start' else (1, 0)
        if case != 'open':
            tm.edges.pop(edge_key((2, 0), (3, 0)))
        if case == 'flat':
            tm.modules[(2, 0)] = ('flat', None)
        if case == 'start':
            tm.tiles[(1, 0)].kind = 'uneven'
        m = Mission(tm, start, 0, (3, 0), ExecParams(room_door_look_s=3.0),
                    use_terrain_node=False)
        r = FakeRobot(x=float(start[0]))
        for _ in range(5):
            cmd, st = m.step(obs(r))
            r.step(cmd)
        assert not any('a room full of props?' in x for x in m.log), (case, m.log)


def test_a_stairs_look_from_a_low_tile_stood_on_level(monkeypatch):
    # 20 Nov V24, course 3: the low tile (1, 2) before the stairs (0, 2) read 'uneven' and the
    # identifier never classified it: the look was refused, the stairs never found. A tile the
    # robot stood on level for 1.5 s counts as flat for the look.
    monkeypatch.setattr(Mission, 'LAST_RESORT_LOOKS', 0)     # (not the 21 Nov last resort)
    tm = enclosed({(0, 0): 'uneven', (0, 1): 'uneven'})
    tm.tiles[(0, 0)].visited = True
    m = Mission(tm, (0, 0), 0, None, ExecParams(stairs_looks=True), use_terrain_node=False)
    assert m.stairs_looking is None and not m._flat_tile((0, 0)), m.log
    r = FakeRobot()
    for k in range(40):                       # standing level on it for 2 s
        o = obs(r)
        o.tilt_deg = 1.0
        m._note_level(o)
        r.t += 0.05
    assert (0, 0) in m.level_tiles and m._flat_tile((0, 0))
    m.status = RUNNING
    m._new(None)
    assert m.stairs_looking == (0, 1) and m.ex.face == 1, m.log


def test_a_tilted_tile_is_not_flat_for_a_stairs_look():
    # A slope (C2) tilts the body: never 'level', no look from it.
    tm = enclosed({(0, 0): 'uneven', (0, 1): 'uneven'})
    tm.tiles[(0, 0)].visited = True
    m = Mission(tm, (0, 0), 0, None, ExecParams(stairs_looks=True), use_terrain_node=False)
    r = FakeRobot()
    for k in range(60):
        o = obs(r)
        o.tilt_deg = 9.0
        m._note_level(o)
        r.t += 0.05
    assert not m.level_tiles and not m._flat_tile((0, 0))


def test_a_stairs_look_reached_over_blocks_already_crossed_not_a_ladder():
    # 20 Nov, course 3 copy: in the room (0, 1) after a look through its wall, the look from
    # (1, 2), the tile before the stairs (0, 2), was behind the blocks (1, 1) the robot had
    # crossed: refused (over flat ground only), the stairs never climbed. Now blocks already
    # walked over may be crossed again for a look; a ladder never.
    for mod, look in ((('blocks', None), True), (('ladder', 'u'), False)):
        kinds = {(0, 1): 'flat', (1, 1): 'uneven', (1, 2): 'flat', (0, 2): 'blocked'}
        tm = enclosed(kinds)
        for a, b in (((0, 1), (1, 1)), ((1, 1), (1, 2))):
            tm.edges[edge_key(a, b)] = EdgeInfo('open')
        tm.tiles[(0, 1)].visited = tm.tiles[(1, 1)].visited = True
        tm.tiles[(1, 2)].visited = True
        tm.modules[(1, 1)] = mod
        tm.modules[(1, 2)] = ('flat', None)
        tm.faced[(0, 2)] = {1}                       # looked at from (0, 1) already
        m = Mission(tm, (0, 1), 0, None, ExecParams(stairs_looks=True), use_terrain_node=False)
        if look:
            assert m.stairs_looking == (0, 2) and m.ex.goal == (1, 2), (mod, m.log)
        else:
            assert m.stairs_looking is None, (mod, m.log)


def _junction_map():
    """Start (0, 0), the junction (1, 0): unread ways left (1, 1), right (1, -1), ahead (2, 0)."""
    tm = tile_map({(0, 0): 'flat', (1, 0): 'flat'})
    tm.close_edge((0, 0), (0, 1))
    tm.close_edge((0, 0), (0, -1))
    tm.close_edge((0, 0), (-1, 0))
    tm.tiles[(0, 0)].visited = tm.tiles[(1, 0)].visited = True
    return tm


def test_junction_look_faces_each_unread_way_before_choosing():
    # 20 Nov (the user): T / Y junctions. junction_look on: at a tile with two or more unread
    # ways into tiles not visited, face each (nearest turn first), then choose.
    m = Mission(_junction_map(), (1, 0), 0, None, ExecParams(junction_look=True),
                use_terrain_node=False)
    assert m.junction is not None, m.log
    assert any('[MISSION] junction at (1, 0): 3 ways not read yet' in x for x in m.log), m.log
    assert m.ex.face == 0 and m.ex.goal == (1, 0), (m.ex.face, m.log)   # ahead first, no turn
    assert m.junction['dirs'] in ([1, 3], [3, 1]), m.junction
    # once per tile
    m.junction = None
    m._new(None)
    assert m.junction is None
    # off: as before, straight to the goal choice
    m = Mission(_junction_map(), (1, 0), 0, None, ExecParams(), use_terrain_node=False)
    assert m.junction is None and not any('junction at' in x for x in m.log), m.log


def test_junction_look_then_the_goal_choice():
    tm = _junction_map()
    m = Mission(tm, (1, 0), 0, None, ExecParams(junction_look=True), use_terrain_node=False)
    r = FakeRobot()
    r.x = 1.0
    st, n = RUNNING, 0
    while r.t < 60 and m.junction is not None:
        cmd, st = m.step(obs(r))
        r.step(cmd)
        n += 1
    assert m.junction is None and m.status == RUNNING, m.log
    assert any('explore: next unseen tile' in x for x in m.log), m.log


def _finish_map():
    """Course: start (0, 0), (1, 0); (1, 1) inside, not seen; the robot out at (2, 0)."""
    tm = tile_map({(0, 0): 'flat', (1, 0): 'flat', (2, 0): 'flat'})
    tm.close_edge((0, 0), (0, 1))
    tm.close_edge((0, 0), (0, -1))
    tm.close_edge((0, 0), (-1, 0))
    tm.close_edge((1, 0), (1, -1))
    for t in ((0, 0), (1, 0), (2, 0)):
        tm.tiles[t].visited = True
    return tm


def _out_at(m, tile):
    m.tile, m.tile_path = tile, [(0, 0), (1, 0), tile]
    m.open_streak, m.goals, m.status = 2, [((2, 0), 'ARRIVED')], RUNNING


def test_finish_inside_goes_back_in_before_exiting():
    # 20 Nov (the user): out of the maze with (1, 1) inside the 2 x 2 arena unexplored:
    # back in first; flag off: EXITED at once, as before.
    p = ExecParams(finish_inside=True, arena=(2, 2))
    m = Mission(_finish_map(), (2, 0), 0, None, p, use_terrain_node=False, exit_mode=True)
    _out_at(m, (2, 0))
    m._new(None)
    assert m.status == RUNNING and m.ex.goal == (1, 1), (m.status, m.log)
    assert any('back in first (finish_inside' in x for x in m.log), m.log
    m = Mission(_finish_map(), (2, 0), 0, None, ExecParams(arena=(2, 2)),
                use_terrain_node=False, exit_mode=True)
    _out_at(m, (2, 0))
    m._new(None)
    assert m.status == EXITED, m.log


def test_finish_inside_exits_once_the_inside_is_done():
    tm = _finish_map()
    tm.tiles[(1, 1)] = TileInfo(kind='flat')
    tm.tiles[(1, 1)].visited = True
    tm.close_edge((1, 1), (1, 2))
    tm.close_edge((1, 1), (0, 1))
    tm.close_edge((1, 1), (2, 1))
    p = ExecParams(finish_inside=True, arena=(2, 2))
    m = Mission(tm, (2, 0), 0, None, p, use_terrain_node=False, exit_mode=True)
    _out_at(m, (2, 0))
    m._new(None)
    assert m.status == EXITED, m.log


def test_an_outside_frontier_tile_comes_last():
    # Before ever being out: a frontier tile that cannot fit the arena with the course is
    # left for last; the inside one is chosen first.
    tm = tile_map({(0, 0): 'flat', (1, 0): 'flat'})
    tm.close_edge((0, 0), (0, 1))
    tm.close_edge((0, 0), (0, -1))
    tm.close_edge((0, 0), (-1, 0))
    tm.close_edge((1, 0), (1, -1))
    tm.tiles[(0, 0)].visited = tm.tiles[(1, 0)].visited = True
    p = ExecParams(finish_inside=True, arena=(2, 2))
    m = Mission(tm, (1, 0), 0, None, p, use_terrain_node=False, exit_mode=True)
    assert m.ex.goal == (1, 1), m.log                 # not (2, 0): outside the 2 x 2 arena
    m = Mission(tm, (1, 0), 0, None, ExecParams(), use_terrain_node=False, exit_mode=True)
    assert m.ex.goal == (2, 0), m.log                 # off: the cheapest, straight on


def test_junction_look_stops_a_walk_through_a_junction():
    # 21 Nov (the junction suite): the lidar reads a junction's openings from afar, and a
    # plan walks through it without stopping. junction_look: the walk stops there to look
    # when something down two or more ways is still unread.
    tm = tile_map({(0, 0): 'flat', (1, 0): 'flat', (1, 1): 'flat', (1, -1): 'flat'})
    for n in ((0, 1), (0, -1), (-1, 0)):
        tm.close_edge((0, 0), n)
    tm.tiles[(0, 0)].visited = True
    m = Mission(tm, (0, 0), 0, None, ExecParams(junction_look=True), use_terrain_node=False)
    assert m.junction is None and m.ex.goal != (1, 0), m.log
    r = FakeRobot()
    while r.t < 60 and m.junction is None and m.status == RUNNING:
        cmd, _ = m.step(obs(r))
        r.step(cmd)
    assert any('(1, 0) on the way to' in x and 'is a junction: stop and look' in x
               for x in m.log), m.log
    assert any('[MISSION] junction at (1, 0): 3 ways not read yet' in x for x in m.log), m.log
    # off: straight through
    tm2 = tile_map({(0, 0): 'flat', (1, 0): 'flat', (1, 1): 'flat', (1, -1): 'flat'})
    for n in ((0, 1), (0, -1), (-1, 0)):
        tm2.close_edge((0, 0), n)
    m = Mission(tm2, (0, 0), 0, None, ExecParams(), use_terrain_node=False)
    r = FakeRobot()
    while r.t < 30 and m.status == RUNNING:
        cmd, _ = m.step(obs(r))
        r.step(cmd)
    assert not any('junction' in x for x in m.log), m.log


def test_floor_walked_outside_the_exit_does_not_fill_the_arena():
    # 21 Nov (the junction suite, cross_*): out through the exit at (1, -2) and along the
    # course's outer wall; only tiles with two or more walls count as the course, so the far
    # side (2, 2) is still inside the 3 x 5 arena; the floor outside the exit is open floor.
    kinds = {t: 'flat' for t in ((0, 0), (1, 0), (2, 0), (1, 1), (2, 1), (1, -1), (1, -2),
                                 (1, -3), (0, -3), (2, -3), (1, -4))}
    tm = tile_map(kinds)
    for a, b in (((0, 0), (0, 1)), ((0, 0), (0, -1)), ((0, 0), (-1, 0)),     # start room
                 ((2, 0), (3, 0)), ((2, 0), (2, -1)), ((2, 0), (2, 1)),      # room (2, 0)
                 ((1, 1), (0, 1)), ((1, 1), (1, 2)), ((2, 1), (3, 1)),
                 ((1, -1), (0, -1)), ((1, -1), (2, -1)), ((1, -2), (0, -2)),
                 ((1, -2), (2, -2)), ((0, -3), (0, -2)), ((2, -3), (2, -2))):
        tm.close_edge(a, b)
    for t in ((0, 0), (1, 0), (1, -1), (1, -2), (1, -3), (0, -3)):
        tm.tiles[t].visited = True
    p = ExecParams(finish_inside=True, arena=(3, 5))
    m = Mission(tm, (0, -3), 0, None, p, use_terrain_node=False, exit_mode=True)
    m.start_tile, m.tile_path = (0, 0), [(0, 0), (1, 0), (1, -1), (1, -2), (1, -3), (0, -3)]
    assert not m._is_outside((2, 2)), sorted(m._course())
    assert (1, -3) not in m._course() and (0, -3) not in m._course()


def test_room_photos_from_a_ladder_way_in_unless_switched_off():
    # 21 Nov (all-modules course): a room whose way in is identified as a ladder (or props
    # called one): photos all the same by default (the user), none with the flag off.
    # 21 Nov V58: with the flag on, never onto the ladder just for the photos (they meant
    # turns on the slats): only standing on it already (the view ahead, test_v58).
    for on in (True, False):
        tm = _room_course('uneven')
        tm.modules[(1, 0)] = ('ladder', 'v')
        m = Mission(tm, (0, 0), 0, None, ExecParams(room_photos_on_ladder=on),
                    use_terrain_node=False)
        assert m.room_look is None, (on, m.log)
        skipped = any('room (1, 1): no photos (its way in, (1, 0), is a ladder' in x
                      for x in m.log)
        later = any('room (1, 1): no photos from here (its way in, (1, 0), is a ladder: not '
                    'onto the slats' in x for x in m.log)
        assert skipped != on and later == on, m.log
        tm.tiles[(1, 0)].visited = True       # standing on the ladder facing the room (left)
        m = Mission(tm, (1, 0), 1, None, ExecParams(room_photos_on_ladder=on),
                    use_terrain_node=False)
        assert (m.room_look is not None) == on, (on, m.log)


def test_no_look_past_a_module_during_the_room_photos():
    # 21 Nov (all-modules course seed 1): the room photos' goal, a module, was dropped by the
    # look past it while the room look stayed set; the photos came 4 m away.
    from lite3_tiles.executor import SideParams
    tm = _room_course('uneven')
    p = ExecParams(side_cross=True, side=SideParams(cases='', kind_wait_s=0.0))
    m = Mission(tm, (0, 0), 0, None, p, use_terrain_node=False)
    assert m.room_look is not None and m.ex.goal == (1, 0)
    assert not m._past_module()
    m.room_look = None
    assert m._past_module()                    # (as before, with no room photos under way)


def test_room_photos_never_from_another_tile():
    tm = _room_course()
    m = Mission(tm, (0, 0), 0, None, ExecParams(), use_terrain_node=False)
    assert m.room_look is not None and m.room_look['door'] == (1, 0)
    m._executor((0, 0), why='room photos')     # (a goal swapped under the look: arrives here)
    r = FakeRobot()
    for _ in range(5):
        cmd, _ = m.step(obs(r))
        r.step(cmd)
    assert any('arrived on (0, 0), not its way in (1, 0): no photos from here' in x
               for x in m.log), m.log
    assert not m.triggers
    assert m.room_look is not None and m.ex.goal == (1, 0), m.log[-3:]    # once more


def test_outside_tiles_strong_and_weak():
    tm = enclosed({(0, 0): 'flat', (1, 0): 'flat'})
    m = Mission(tm, (0, 0), 0, None, ExecParams(finish_inside=True), use_terrain_node=False,
                exit_mode=True)
    m.outside_tiles.add((5, 5))
    assert m._known_outside((5, 5)) and not m._known_outside((0, 0))
    tm.tiles[(3, 3)] = TileInfo(kind='flat')             # seen, no walls anywhere near
    for n in ((2, 3), (4, 3), (3, 2), (3, 4)):
        tm.edges[edge_key((3, 3), n)] = EdgeInfo(state='open')
    assert m._known_outside((3, 3), weak=True) and not m._known_outside((3, 3))
    off = Mission(tm, (0, 0), 0, None, ExecParams(finish_inside=False), use_terrain_node=False)
    off.outside_tiles.add((5, 5))
    assert not off._known_outside((5, 5))


def test_stairs_found_but_never_climbed_are_climbed_once():
    # 21 Nov (all-modules course): both ends of the stairs were seen another way, so no
    # explore goal went over them; climb_found_stairs takes them once before the end.
    def mission(on):
        tm = enclosed({(0, 0): 'flat', (0, 1): 'uneven', (0, 2): 'flat'})
        tm.set_stairs((0, 1), 1, 1)
        return Mission(tm, (0, 0), 0, None, ExecParams(climb_found_stairs=on),
                       use_terrain_node=False)
    m = mission(True)
    assert any('stairs (0, 1) found, not climbed yet: over them to (0, 2)' in x
               for x in m.log), m.log
    assert m.ex.goal == (0, 2)
    assert mission(False).status == EXPLORED


def test_room_photos_on_a_module_re_centre_before_each_view_v48():
    # 21 Nov V48: on the blocks the photos were taken 13-17 cm off the centre: the centring
    # only before the first view (and forward dropped, the props ahead read blocked), the
    # rugged gait crept meanwhile. Now before every view, to 5 cm, forward up to 15 cm even
    # with the way ahead blocked.
    m = Mission(_room_course('uneven'), (0, 0), 0, None, ExecParams(), use_terrain_node=False)
    rl = m.room_look
    rl['base'] = math.radians(90)
    r = FakeRobot()
    r.x, r.y, r.yaw = 1.0, -0.10, math.radians(90)  # facing the room, 10 cm short of centre
    o = obs(r)
    o.node_blocked = True
    m._room_next(o)
    t = rl['turn']
    assert t is not None and t.centre == (1.0, 0.0), m.log
    assert t.p.blocked_forward_max >= 0.15 and t.p.centre_tol <= 0.04, t.p
    t.start(o)
    cmd = t._centre_cmd(o)
    assert cmd is not None and cmd.vx > 0.0, cmd           # forward, the way ahead 'blocked'
    rl['turn'], rl['hold'] = None, None
    r.x, r.y = 1.0, 0.09                                   # crept 9 cm before the next view
    m._room_next(obs(r))
    assert rl['turn'] is not None and rl['turn'].centre == (1.0, 0.0), m.log
    assert any('centre first (before the' in x for x in m.log), m.log[-3:]


def _v50_end():
    """
    Course 3 as V50 ended: on the blocks (1, 1), the low tile (1, 2) beside it, stairs (0, 2).

    (1, 2) reads 'uneven' and the identifier never saw it (blocked while the robot was near,
    after FAST-LIO's jumps); the stairs (0, 2) read blocked; the landing (-1, 2) 'uneven'.
    """
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (1, 1): 'uneven', (1, 2): 'uneven',
             (0, 2): 'blocked', (-1, 2): 'uneven', (0, 1): 'uneven'}
    tm = enclosed(kinds)
    for t in ((0, 0), (1, 0), (1, 1)):
        tm.tiles[t].visited = True
    for a, b in (((0, 0), (0, 1)), ((1, 0), (1, -1)), ((0, 1), (0, 2)), ((0, 1), (1, 1))):
        tm.close_edge(a, b)
    tm.edges[edge_key((1, 0), (0, 0))] = EdgeInfo('open')
    tm.modules[(1, 0)] = ('ladder', 'v')
    tm.modules[(1, 1)] = ('blocks', None)
    tm.faced[(1, 2)] = {1}                          # seen head-on from (1, 1)
    tm.faced[(-1, 2)] = {0, 1}
    return tm


def test_a_last_resort_stairs_look_from_a_low_tile_never_identified_v50():
    # 21 Nov V50: every stairs look skipped ('not a flat tile'), then 'nothing left to
    # explore' on the blocks (1, 1); the stairs (0, 2), from the low tile (1, 2), never seen.
    tm = _v50_end()
    m = Mission(tm, (1, 1), 1, None, ExecParams(stairs_looks=True), use_terrain_node=False)
    assert any('skipped (not a flat tile)' in x for x in m.log), m.log
    assert m.stairs_looking == (0, 2) and m.ex.goal == (1, 2) and m.ex.face == 2, m.log
    assert any('last-resort stairs look at (0, 2) (blocked) from (1, 2) (never identified'
               in x for x in m.log), m.log
    m._end_stairs_look()                            # no stairs seen: the next, or the end
    assert m.status == EXPLORED or m.last_resort_n <= m.LAST_RESORT_LOOKS
    for _ in range(4):
        if m.stairs_looking is None:
            break
        m._end_stairs_look()
    assert m.status == EXPLORED and m.last_resort_n <= m.LAST_RESORT_LOOKS, m.log
    assert not any('last-resort' in x and 'from (1, 0)' in x for x in m.log), 'not a ladder'


def test_a_last_resort_look_with_the_landing_misread_as_a_module():
    # Course-2 fault sim at 35 s: after the re-anchoring the landing (-1, 2) read 'uneven',
    # so the look at the stairs (0, 2) from the flat (1, 2) was left out (the far-side rule).
    tm = _v50_end()
    tm.tiles[(1, 2)].kind = 'flat'
    tm.tiles[(0, 2)].kind = 'uneven'
    m = Mission(tm, (1, 1), 1, None, ExecParams(stairs_looks=True), use_terrain_node=False)
    assert m.stairs_looking == (0, 2) and m.ex.goal == (1, 2), m.log
    assert any('last-resort stairs look at (0, 2) (uneven) from (1, 2) (flat)' in x
               for x in m.log), m.log


def test_no_last_resort_look_once_the_stairs_are_found_or_climbed():
    tm = _v50_end()
    tm.stairs[(5, 5)] = 0                           # found elsewhere
    m = Mission(tm, (1, 1), 1, None, ExecParams(stairs_looks=True), use_terrain_node=False)
    assert m.stairs_looking is None and not any('last-resort' in x for x in m.log), m.log
    tm = _v50_end()
    m = Mission(tm, (1, 1), 1, None, ExecParams(), use_terrain_node=False)
    assert m.status == EXPLORED, 'no stairs looks asked for: none'
    tm = _v50_end()
    m = Mission(tm, (1, 1), 1, None, ExecParams(stairs_looks=True), use_terrain_node=False)
    m.status, m.stairs_looking, m.done_steps = 'RUNNING', None, ['CLIMB->(0, 2)']
    m._new(None)
    assert m.status == EXPLORED, m.log[-2:]


def test_walls_read_in_fastlio_trouble_are_read_again_once_before_the_end_v50():
    # 21 Nov V50: right after the clear that followed the jumps, the map read (1, 1)-(1, 2) as
    # a wall and (1, 2) blocked; the way to the tile before the stairs was closed.
    tm = enclosed({(0, 0): 'flat', (0, 1): 'blocked'})
    tm.tiles[(0, 0)].visited = True
    key = edge_key((0, 0), (0, 1))
    tm.edges[key] = EdgeInfo('wall')
    tm._note_doubt(key, 10.0, tm.wall_t, tm.doubt_edges)
    tm._note_doubt((0, 1), 10.0, tm.blocked_t, tm.doubt_tiles)
    assert not tm.doubt_edges and not tm.doubt_tiles, 'read in quiet times: no doubt'
    tm.doubt(9.0, 14.0)                             # a jump at 12 s: 3 s either side
    assert tm.doubt_edges == {key} and tm.doubt_tiles == {(0, 1)}
    tm._note_doubt(edge_key((0, 0), (1, 0)), 13.5, tm.wall_t, tm.doubt_edges)
    assert edge_key((0, 0), (1, 0)) in tm.doubt_edges, 'read until 3 s after it: doubted'
    tm.doubt_edges.discard(edge_key((0, 0), (1, 0)))
    m = Mission(tm, (0, 0), 0, None, ExecParams(), use_terrain_node=False)
    assert m.status == 'RUNNING' and m.wait_until is not None, m.log
    assert any('read during FAST-LIO trouble: read again once' in x for x in m.log), m.log
    assert key not in tm.edges and (0, 1) not in tm.tiles
    m.wait_until = None
    m._new(None)
    assert any('explore: next unseen tile (0, 1)' in x for x in m.log), m.log[-2:]
    tm.edges[key] = EdgeInfo('wall')                # read wall again (quiet): believed
    tm.doubt_edges.add(key)
    m.status = 'RUNNING'
    m._new(None)
    assert m.status == EXPLORED, 'each once only'


def test_a_tile_stood_on_level_with_flat_votes_stays_flat_v50():
    # 21 Nov V50: the low tile's flat knowledge must survive the jumps and clears; a module kind
    # read later from a shifted map must not outvote it.
    tm = _v50_end()
    m = Mission(tm, (1, 1), 1, None, ExecParams(), use_terrain_node=False)
    m.kind_votes[(1, 2)] = {'flat': 20, 'ramps': 60}
    tm.tiles[(1, 2)].visited = True
    assert not m._flat_tile((1, 2))
    m.level_tiles.add((1, 2))
    assert m._flat_tile((1, 2))


def test_a_room_candidate_wait_lasts_long_enough_v52():
    # 21 Nov V52: the wait was 1.7 s and the room confirmed 1.2 s after it ended.
    m = Mission(_room_course(), (0, 0), 0, None, ExecParams(), use_terrain_node=False)
    hold = getattr(m.tm, 'room_hold_s', 3.0)
    assert m._room_wait_until(10.0, 10.0) == 10.0 + hold + 3.0
    assert m._room_wait_until(0.0, 10.0) == 13.0             # at least 3 s from now


def test_no_exit_through_the_curtain_while_a_room_is_not_confirmed_yet_v59():
    # 21 Nov V59: the arc onto the floor tile read the room's third wall 0.4 s before the
    # mission found nothing left and went through the exit curtain: no photos. Now it waits
    # (still) for the candidate first, once; not confirmed, the exit as before.
    tm = _curtain_course()
    del tm.tiles[(1, 0)]                            # unseen: explore goes there first
    key = ((1, 1), (1, 2))
    m = Mission(tm, (0, 0), 0, None, ExecParams(curtain_last=(key,)), use_terrain_node=False)
    tm.room_candidates = {(2, 1): ((1, 1), 0.0)}    # read as a room since t = 0, not for 3 s
    tm.room_hold_s = 3.0
    r = FakeRobot()
    st, left_t, waited_t = RUNNING, None, None
    while r.t < 300 and st == RUNNING:
        if waited_t is None and any('reads as a room' in x for x in m.log):
            waited_t = r.t
        if left_t is None and m.exit_beyond is not None:
            left_t = r.t
        cmd, st = m.step(obs(r))
        if waited_t is not None and left_t is None:
            assert cmd.vx == 0 and cmd.vy == 0 and cmd.wz == 0   # stands still meanwhile
        r.step(cmd)
    assert st == EXITED, m.log[-6:]
    assert sum('(2, 1) reads as a room (way in (1, 1)), not confirmed yet' in x
               for x in m.log) == 1, m.log
    assert waited_t is not None and left_t is not None and left_t - waited_t >= 2.9, \
        (waited_t, left_t)


def test_a_room_confirmed_during_the_wait_gets_its_photos_before_the_exit_v59():
    tm = _curtain_course()
    del tm.tiles[(1, 0)]
    key = ((1, 1), (1, 2))
    m = Mission(tm, (0, 0), 0, None, ExecParams(curtain_last=(key,)), use_terrain_node=False)
    tm.room_candidates = {(2, 1): ((1, 1), 0.0)}
    tm.room_hold_s = 3.0
    r = FakeRobot()
    st = RUNNING
    while r.t < 300 and st == RUNNING:
        if any('reads as a room' in x for x in m.log) and (2, 1) not in tm.rooms:
            tm.rooms[(2, 1)] = (1, 1)               # the room finder confirms it
            tm.room_candidates = {}
        cmd, st = m.step(obs(r))
        r.step(cmd)
    photos = next(i for i, x in enumerate(m.log) if 'room (2, 1): photos' in x)
    leave = next(i for i, x in enumerate(m.log) if 'through the exit curtain ((1, 1)' in x)
    assert photos < leave, m.log


def test_a_blocked_tile_never_stood_on_is_not_a_course_tile_for_the_arena():
    """22 Nov F8 (5 x 3): (2, -1), solid, two walls read, put (2, 2) outside the course."""
    from lite3_tiles.tiles import EdgeInfo
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'uneven', (2, 1): 'flat',
             (2, -1): 'blocked', (2, 2): 'flat'}
    tm = tile_map(kinds)
    for a, b in (((2, -1), (2, 0)), ((2, -2), (2, -1)), ((2, -1), (3, -1)),
                 ((1, 1), (2, 1)), ((2, 1), (3, 1))):
        tm.edges[edge_key(a, b)] = EdgeInfo('wall')
    m = Mission(tm, (0, 0), 0, None, ExecParams(arena=(5, 3)), use_terrain_node=False)
    m.tile_path = [(0, 0), (1, 0), (2, 0), (2, 1)]
    assert (2, -1) not in m._course(), m._course()
    assert not m._is_outside((2, 2))
    tm.tiles[(2, -1)].kind = 'flat'                 # a real course tile with two walls ...
    assert (2, -1) not in m._course(), 'F25: only seen, behind a wall from the path: nothing'
    tm.edges[edge_key((2, -1), (2, 0))] = EdgeInfo('open')
    assert (2, -1) in m._course(), '... opening onto a tile stood on: counts'


def test_an_explore_goal_over_the_stairs_waits_for_this_sides_curtains_f27():
    """22 Nov F27: over the stairs to (4, -1), then back over them for the curtain checks."""
    from types import SimpleNamespace
    from lite3_tiles.planner import Plan, Step
    tm = tile_map({(0, 0): 'flat', (1, 0): 'flat', (2, 0): 'flat'})
    tm.stairs[(2, 0)] = 0
    m = Mission(tm, (0, 0), 0, None, ExecParams(), use_terrain_node=False)
    calls = []
    m._room_candidate_before_leaving = lambda: calls.append('room') or False
    m._open_pending = lambda pinned_only=False: calls.append('pending') or False
    m._look_for_curtain = lambda no_stairs=False: calls.append('curtain') or True
    steps = [Step('forward', (1, 0), 0, 'flat'), Step('forward', (2, 0), 0, 'stairs')]
    over = ((3, 0), Plan(steps, 9.0))
    assert m._this_side_first(over) and calls == ['room', 'pending', 'curtain']
    assert any('over the stairs: this side first' in x for x in m.log)
    calls.clear()
    here = ((1, 1), Plan([Step('forward', (1, 0), 0, 'flat')], 1.0))
    assert not m._this_side_first(here) and not calls, 'not over the stairs: as before'
    assert m._explore_plan_params().tile_cost['stairs'] == 40.0
    _ = SimpleNamespace


def test_the_tile_ahead_of_the_start_is_never_open_floor_and_no_turns_on_the_start_f28():
    """22 Nov F28: (1, 0), open all round, 'open floor outside': checks turning on the start."""
    from lite3_tiles.tiles import EdgeInfo
    tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'uneven'})
    tm.tiles[(0, 0)].visited = True
    for b in ((1, 1), (1, -1), (2, 0)):
        tm.edges[edge_key((1, 0), b)] = EdgeInfo('open')
    tm.edges[edge_key((0, 0), (0, 1))] = EdgeInfo('wall')
    tm.edges[edge_key((0, 0), (0, -1))] = EdgeInfo('wall')
    tm.close_start(start_room=False, close_behind=True, edge_row=4)
    m = Mission(tm, (0, 0), 0, None, ExecParams(arena=(5, 3), finish_inside=True,
                                                curtain_checks=True), use_terrain_node=False)
    assert not m._open_floor((1, 0))
    assert m._curtain_sides(edge_key((0, 0), (0, 1))) is None, 'the start: never a curtain'
    from lite3_tiles.planner import from_tile_map
    kind, edge = from_tile_map(tm)
    assert m._viewpoints((0, 0), (0, 1), kind, edge, {}) == []


def test_this_side_first_never_sends_a_curtain_check_over_the_stairs_f31():
    """22 Nov F31: 'this side first' went to check a wall from (2, 2), over the stairs."""
    from lite3_tiles.tiles import EdgeInfo
    tm = tile_map({(0, 0): 'flat', (1, 0): 'flat', (2, 0): 'flat', (3, 0): 'flat'})
    tm.stairs[(2, 0)] = 0
    for i in range(4):                               # a corridor: no way round the stairs
        for j in (1, -1):
            tm.edges[edge_key((i, 0), (i, j))] = EdgeInfo('wall')
    tm.edges[edge_key((0, 0), (-1, 0))] = EdgeInfo('wall')
    tm.edges[edge_key((3, 0), (4, 0))] = EdgeInfo('wall')
    m = Mission(tm, (0, 0), 0, None, ExecParams(), use_terrain_node=False)
    assert m._reached_without_stairs((1, 0))
    assert not m._reached_without_stairs((3, 0))


def test_once_climbed_no_curtain_check_goes_back_over_the_stairs_f33():
    # 23 Nov F33: on the landing, read walled on three sides, the check of a wall on the
    # start's side went back down the stairs; the climb down stalled and the body pitched.
    from lite3_tiles.tiles import EdgeInfo
    tm = tile_map({(0, 0): 'flat', (1, 0): 'flat', (2, 0): 'flat', (3, 0): 'flat'})
    tm.stairs[(2, 0)] = 0
    for i in range(4):
        for j in (1, -1):
            tm.edges[edge_key((i, 0), (i, j))] = EdgeInfo('wall')
    tm.edges[edge_key((0, 0), (-1, 0))] = EdgeInfo('wall')
    tm.edges[edge_key((3, 0), (4, 0))] = EdgeInfo('wall')
    m = Mission(tm, (3, 0), 0, None, ExecParams(), use_terrain_node=False)
    m.p.curtain_checks = True
    key = edge_key((1, 0), (1, 1))
    m._curtain_targets = lambda inside=True: [(5.0, key, [((1, 0), 1)], (1, 1))]
    m._placements = lambda: None
    goals = []
    m._curtain_goal = lambda *a, **k: goals.append(a)
    assert m._look_for_curtain(), 'not climbed yet: the check is fine'
    goals.clear()
    m.done_steps = ['CLIMB->(3, 0)']
    assert not m._look_for_curtain() and not goals, 'climbed: not back over the stairs'


def test_after_the_climb_the_landing_looks_left_and_right_first_f33():
    # 23 Nov F33 (the user: after the stairs check all sides but behind): the way on, on the
    # left, read 'wall' from across the stairs; it read open only after the goal choice.
    tm = tile_map({(1, 0): 'flat', (2, 0): 'flat', (3, 0): 'flat'})
    tm.stairs[(2, 0)] = 0
    m = Mission(tm, (3, 0), 0, None, ExecParams(), use_terrain_node=False)
    m.done_steps = ['CLIMB->(3, 0)']
    tm.__dict__['climb_end_t'] = 10.0
    faced = []
    m._executor = lambda goal, face=None, why='': faced.append((goal, face, why))
    assert m._start_landing_look()
    assert [f[1] for f in faced] == [1], faced          # left first (nearest turn), then right
    assert m.junction['dirs'] == [3]
    assert 2 not in m.junction['dirs'], 'never behind (the stairs)'
    assert not m._start_landing_look(), 'once per climb'


def test_a_room_whose_way_in_reads_blocked_is_asked_again_later_f36():
    # 23 Nov F36: (1, -1) read 'blocked' at first; the room (0, -1) was given up for good.
    tm = tile_map({(1, 0): 'flat', (1, -1): 'blocked', (0, -1): 'flat'})
    m = Mission(tm, (1, 0), 0, None, ExecParams(), use_terrain_node=False)
    tm.rooms = {(0, -1): (1, -1)}
    assert not m._look_at_room()
    assert (0, -1) not in m.room_done
    n = len(m.log)
    assert not m._look_at_room() and len(m.log) == n, 'said once'
    tm.tiles[(1, -1)].kind = 'flat'
    assert m._look_at_room() and m.room_look['room'] == (0, -1), m.log[-2:]


def test_no_stairs_look_at_a_tile_beside_or_behind_the_start():
    # 23 Nov, the user: the start's sides and back are never the stairs.
    tm = tile_map({(0, 0): 'flat', (1, 0): 'flat', (0, -1): 'blocked', (1, -1): 'blocked'})
    m = Mission(tm, (0, 0), 0, None, ExecParams(), use_terrain_node=False)
    m._arena = lambda: (5, 3)
    assert m._beside_start((0, -1)) and m._beside_start((0, 1)) and m._beside_start((-1, 0))
    assert not m._beside_start((1, 0)), 'ahead: the way out'
    assert m._beside_start((1, -1)) and m._beside_start((1, 1)), 'beside the tile ahead too'
    assert not m._beside_start((2, -1)) and not m._beside_start((2, 0))
