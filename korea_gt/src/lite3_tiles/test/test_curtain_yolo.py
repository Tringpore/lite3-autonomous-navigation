"""Curtains found by the camera (21 Nov, the YOLO model): candidates, checks, proof, exit."""

import math

from lite3_tiles.curtains import candidate_walls, CheckCurtain, curtain_sides
from lite3_tiles.executor import CurtainWalk, ExecObs, ExecParams, Executor
from lite3_tiles.mission import Mission
from lite3_tiles.routines import DONE, FAILED, RUNNING
from lite3_tiles.tiles import ClassGrid, edge_key, EdgeInfo, TileGrid, TileInfo, TileMap
import numpy as np


def o(t, x=0.0, y=0.0, yaw=0.0, state='FLAT'):
    return ExecObs(t, x, y, yaw, (0.5, 0.5, 0.2), node_state=state)


def grid_map(seen, walls=(), visited=((0, 0),), kinds=None, start_room=False):
    """Tiles `seen` (flat unless in kinds), edges between them open except `walls`."""
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    kinds = kinds or {}
    for t in seen:
        tm.tiles[t] = TileInfo(kind=kinds.get(t, 'flat'), known=1.0, visited=t in visited)
    wk = {edge_key(*w) for w in walls}
    for a in seen:
        for di, dj in ((1, 0), (0, 1)):
            b = (a[0] + di, a[1] + dj)
            if b in seen:
                tm.edges[edge_key(a, b)] = EdgeInfo('wall' if edge_key(a, b) in wk else 'open')
    for w in walls:
        tm.edges.setdefault(edge_key(*w), EdgeInfo('wall'))
    if start_room:
        tm.close_start(True)
    return tm


def run_check(c, answers, t0=0.0, x=0.0):
    """Step a CheckCurtain to the end, answering each frame from `answers` in turn."""
    t, k = t0, 0
    c.start(o(t, x=x))
    st = RUNNING
    while st == RUNNING and t < t0 + 30.0:
        if c.request is not None:
            c.give(answers[min(k, len(answers) - 1)])
            k += 1
        _, st = c.step(o(t, x=x))
        t += 0.05
    return k


# -- 1. the candidate rules -----------------------------------------------------------------


def test_candidates_floor_both_sides_or_far_unseen_never_module_room_or_start_wall():
    tm = grid_map([(0, 0), (1, 0), (2, 0), (1, 1)], start_room=True,
                  walls=[((1, 0), (2, 0)), ((1, 0), (1, 1)), ((1, 0), (1, -1))],
                  visited=((0, 0), (1, 0)))
    assert curtain_sides(tm, edge_key((1, 0), (2, 0))) == ((1, 0), (2, 0)), 'flat both sides'
    assert curtain_sides(tm, edge_key((1, 0), (1, -1))) == ((1, 0), (1, -1)), 'far unseen'
    tm.modules[(1, 1)] = ('blocks', None)
    assert curtain_sides(tm, edge_key((1, 0), (1, 1))) is None, 'a module behind: no'
    tm.modules.pop((1, 1))
    tm.rooms[(1, 1)] = (1, 0)
    assert curtain_sides(tm, edge_key((1, 0), (1, 1))) is None, "a room's wall: no"
    for k in (((0, 0), (0, 1)), ((0, 0), (0, -1)), ((-1, 0), (0, 0))):
        assert curtain_sides(tm, edge_key(*k)) is None, "the start room's virtual walls"
    tm.tiles[(2, 0)].kind = 'uneven'
    assert curtain_sides(tm, edge_key((1, 0), (2, 0))) is None, "the map's uneven behind: no"


def test_robot_side_must_be_floor_identified_or_stood_on_level_not_the_map_alone():
    tm = grid_map([(0, 0), (1, 0)], walls=[((1, 0), (2, 0))], visited=((0, 0),),
                  kinds={(1, 0): 'uneven'})
    tm.tiles[(1, 0)].visited = True
    m = Mission(tm, (0, 0), 0, None, ExecParams(curtain_checks=True))
    key = edge_key((1, 0), (2, 0))
    assert m._curtain_sides(key) == ((1, 0), (2, 0)), \
        '22 Nov: the near side may be terrain (flat_only off)'
    m.p.curtain.flat_only = True
    assert m._curtain_sides(key) is None, 'a low tile read uneven, not identified: no'
    m.level_tiles.add((1, 0))
    assert m._curtain_sides(key) == ((1, 0), (2, 0)), 'stood on level: floor'
    m.level_tiles.clear()
    m.kind_votes[(1, 0)] = {'flat': 5, 'ladder': 1}
    assert m._curtain_sides(key) == ((1, 0), (2, 0)), 'identified flat: floor'
    m.kind_votes[(1, 0)] = {'flat': 1, 'ramps': 4}
    assert m._curtain_sides(key) is None, 'identified a module: no'


def course_3x5(rows=3, cols=4):
    """Make tiles i 0..rows-1, j 0..cols-1 stood on, walls round them, arena 3 x 5."""
    seen = [(i, j) for i in range(rows) for j in range(cols)]
    walls = [((i, j), (i + di, j + dj)) for i, j in seen
             for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1))
             if (i + di, j + dj) not in seen]
    tm = grid_map(seen, walls=walls, visited=seen)
    m = Mission(tm, (0, 0), 0, None, ExecParams(curtain_checks=True, arena=(3, 5)))
    m.tile_path = list(seen)
    return tm, m


def test_boundary_wall_drops_out_once_the_extent_is_known():
    tm, m = course_3x5()
    # i 0..2 and j 0..3 known: the 3 x 5 box lies along j, rows i 0..2 only
    assert m._curtain_sides(edge_key((2, 0), (3, 0))) is None, 'i = 3: the boundary'
    assert m._curtain_sides(edge_key((-1, 1), (0, 1))) is None, 'i = -1: the boundary'
    assert m._curtain_sides(edge_key((2, 3), (2, 4))) == ((2, 3), (2, 4)), \
        'j = 4 may still be inside'
    assert m._curtain_sides(edge_key((1, -1), (1, 0))) == ((1, 0), (1, -1)), \
        'j = -1 too (the box j -1..3 or 0..4)'
    assert m._curtain_sides(edge_key((2, 0), (3, 0)), inside=False) == ((2, 0), (3, 0)), \
        'kept for the exit search'


def test_wall_to_a_possible_inside_tile_is_kept_while_the_extent_is_open():
    tm, m = course_3x5(rows=1, cols=3)             # a 1 x 3 strip: either way round
    assert m._curtain_sides(edge_key((0, 0), (1, 0))) == ((0, 0), (1, 0))
    assert m._curtain_sides(edge_key((-1, 1), (0, 1))) == ((0, 1), (-1, 1))


# -- 2. checks: free / targeted, confirming frames -------------------------------------------


def test_free_check_one_pinned_call_and_a_miss_never_marks_checked():
    tm = grid_map([(0, 0), (1, 0)], walls=[((0, 0), (1, 0))])
    key = edge_key((0, 0), (1, 0))

    def sides(k):
        return curtain_sides(tm, k)
    c = CheckCurtain([key], confirm=True, tm=tm)
    run_check(c, [[]])
    c.apply(tm, 1.0)
    assert not tm.curtain_free_asks.get(key), 'from 0.25 m of the lens: says nothing'
    for k in range(2):
        assert candidate_walls(tm, -0.4, 0.0, 0.0, sides=sides) == [key]
        c = CheckCurtain([key], confirm=True, tm=tm)
        assert run_check(c, [[]], x=-0.4) == 1
        c.apply(tm, 2.0 + k)
    assert not tm.edges[key].checked and tm.curtain_free_asks[key] == 2
    assert candidate_walls(tm, -0.4, 0.0, 0.0, sides=sides) == [], \
        'two free misses: left for a targeted check'
    c = CheckCurtain([], confirm=True, targeted=[key], tm=tm)
    assert run_check(c, [[(0.0, 0.9, 0.5)]]) == 1
    c.apply(tm, 5.0)
    assert tm.edges[key].state == 'curtain', 'the detector votes within a call: one is enough'


def test_a_detection_at_another_range_is_not_it_and_not_a_miss():
    # C14: from (0, 0) the curtain was 1.4 m away, the wall asked about 0.5 m
    tm = grid_map([(0, 0)], walls=[((0, 0), (1, 0))])
    key = edge_key((0, 0), (1, 0))
    c = CheckCurtain([], confirm=True, targeted=[key], tm=tm)
    run_check(c, [[(math.radians(-12), 0.9, 1.39), (math.radians(7), 0.9, 1.43)]])
    notes = c.apply(tm, 1.0)
    assert tm.edges[key].state == 'wall' and not tm.edges[key].checked, notes
    assert any('not it' in n for n in notes)
    assert tm.curtain_unpinned[key], 'a curtain further on: the next stop is closer'


def test_the_two_halves_of_one_curtain_pin_one_wall_only():
    # C11-C16: every call gave two detections 15-25 deg apart at one range (its two halves)
    tm = grid_map([(0, 0), (0, 1)], walls=[((0, 0), (1, 0)), ((0, 1), (1, 1))],
                  visited=((0, 0), (0, 1)))
    key, side = edge_key((0, 0), (1, 0)), edge_key((0, 1), (1, 1))
    c = CheckCurtain([key, side], confirm=True, tm=tm)
    run_check(c, [[(math.radians(-8.5), 0.9, 0.55), (math.radians(60), 0.8, 0.6)]])
    c.apply(tm, 1.0)
    assert tm.edges[key].state == 'curtain'
    assert tm.edges[side].state == 'wall' and not tm.curtain_free_asks.get(side), \
        'the other half: not a curtain of its own, not a miss either'


def test_targeted_check_curtain_far_tile_drawn_flat_and_kept_flat():
    tm = grid_map([(0, 0)], walls=[((0, 0), (1, 0))])
    key = edge_key((0, 0), (1, 0))
    c = CheckCurtain([], confirm=True, targeted=[key], tm=tm)
    assert run_check(c, [[(0.01, 0.9)]]) == 1
    c.apply(tm, 1.0)
    assert tm.edges[key].state == 'curtain' and key in tm.camera_curtains
    assert tm.tiles[(1, 0)].kind == 'flat' and not tm.tiles[(1, 0)].visited
    blind = ClassGrid(np.full((80, 80), -1, dtype=int), (-2.0, -2.0), 0.05)
    tm.update(blind, 2.0, (0.0, 0.0))
    assert tm.tiles[(1, 0)].kind == 'flat', 'the curtain hides it: kept flat'
    tm.update(blind, 3.0, (1.0, 0.0))
    assert (1, 0) not in tm.curtain_flat, 'stood on: the map has it now'


def test_targeted_check_leaves_checking_to_the_caller():
    tm = grid_map([(0, 0)], walls=[((0, 0), (1, 0))])
    key = edge_key((0, 0), (1, 0))
    c = CheckCurtain([], confirm=True, targeted=[key], tm=tm)
    assert run_check(c, [[]]) == 1
    c.apply(tm, 1.0)
    assert tm.edges[key].state == 'wall' and not tm.edges[key].checked
    assert not tm.curtain_unpinned[key], 'nothing seen: no closer stop'
    c = CheckCurtain([], confirm=True, targeted=[key], tm=tm, check_after=True)
    run_check(c, [[]])
    c.apply(tm, 2.0)
    assert tm.edges[key].checked, "the LOOK's photo: checked"


# -- 3. the targeted check when an inside tile is unreachable --------------------------------


def test_targeted_check_when_an_inside_tile_is_unreachable_never_the_boundary():
    walls = [((1, 0), (1, 1)), ((1, 0), (1, -1)), ((2, 0), (3, 0)), ((2, 0), (2, -1)),
             ((2, 0), (2, 1))]
    tm = grid_map([(0, 0), (1, 0), (2, 0)], walls=walls, visited=((0, 0), (1, 0), (2, 0)),
                  start_room=True)
    m = Mission(tm, (0, 0), 0, None, ExecParams(curtain_checks=True, arena=(3, 2)))
    assert m.status == RUNNING and m.looking, m.log
    assert m.ex.curtain_target in (edge_key((1, 0), (1, 1)), edge_key((1, 0), (1, -1))), m.log
    assert m.ex.goal == (1, 0) and m.ex.face in (1, 3)
    targets = [k for _, k, _, _ in m._curtain_targets(inside=True)]
    assert edge_key((2, 0), (3, 0)) not in targets, 'the boundary: not an inside check'
    assert edge_key((2, 0), (2, 1)) in targets
    assert not any(tm.edges[edge_key(*k)].virtual for k in targets)


def test_executor_takes_two_frames_facing_the_targeted_wall():
    tm = grid_map([(0, 0)], walls=[((0, 0), (1, 0))])
    key = edge_key((0, 0), (1, 0))
    ex = Executor(tm, (0, 0), 0, (0, 0), ExecParams(curtain_checks=True), face=0)
    ex.curtain_sides = lambda k: curtain_sides(tm, k)
    ex.curtain_target = key
    ex.step(o(0.0))
    assert ex.routine.name == 'STANDBACK', 'a step back first: the camera sees more of it'
    t, x, names, xmin = 0.05, 0.0, set(), 0.0
    while ex.status == RUNNING and t < 20.0:
        if ex.curtain_request is not None:
            assert key in ex.routine.targeted
            ex.curtain_result([(0.0, 0.9)])
        cmd, _ = ex.step(o(t, x=x))
        names.add(ex.routine.name if ex.routine else None)
        x += cmd.vx * 0.05
        xmin = min(xmin, x)
        t += 0.05
    assert 'CHECK' in names and xmin < -0.08
    assert tm.edges[key].state == 'curtain' and tm.tiles[(1, 0)].kind == 'flat'


# -- 4. the crossing proves it ---------------------------------------------------------------


def test_push_backs_off_from_a_false_detection_and_the_edge_is_a_wall_again():
    tm = grid_map([(0, 0)], walls=[((0, 0), (1, 0))])
    key = edge_key((0, 0), (1, 0))
    c = CheckCurtain([], confirm=True, targeted=[key], tm=tm)
    run_check(c, [[(0.0, 0.9)]])
    c.apply(tm, 0.0)
    assert tm.tiles[(1, 0)].kind == 'flat'
    x, t = 0.0, 0.0
    for attempt in range(2):
        ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(curtain_checks=True))
        walks = set()
        while ex.status == RUNNING and t < 120.0:
            cmd, _ = ex.step(o(t, x=x))
            if ex.routine is not None:
                walks.add(type(ex.routine).__name__)
            x = min(0.12, x + cmd.vx * 0.05)        # a real wall 0.12 m ahead of the body
            t += 0.05
        assert 'CurtainWalk' in walks
        assert ex.status == FAILED and ex.fail_reason == 'not curtain', ex.log
        assert x < 0.05, 'backed off towards where it started'
        assert any('NOT A CURTAIN' in ln for ln in ex.log)
        if attempt == 0:
            assert tm.edges[key].state == 'curtain', 'one stall: tried once more'
    e = tm.edges[key]
    assert e.state == 'wall' and not e.fixed and key in tm.not_curtains, \
        'a wall again, not for good (the camera saw it): asked once more at the end'
    assert (1, 0) not in tm.tiles, 'the flat drawing taken back'
    assert not tm.curtain_hits.get(key), 'new frames needed'


def test_a_real_curtain_is_walked_through():
    w = CurtainWalk((1.0, 0.0), 0.0)
    x, t, st = 0.0, 0.0, RUNNING
    w.start(o(0.0))
    while st == RUNNING and t < 30.0:
        cmd, st = w.step(o(t, x=x))
        x += cmd.vx * 0.05
        t += 0.05
    assert st == DONE and w.proven and not w.not_curtain


def test_onto_a_tile_maybe_terrain_the_walk_stops_at_the_curtain_line_23nov():
    # 23 Nov layouts 1017 / 1408 (the user: through a curtain the tile behind may be the
    # roller): the WALK hands over where its proof would start, before the pipe.
    w = CurtainWalk((1.0, 0.0), 0.0)
    w.handover = True
    x, t, st = 0.0, 0.0, RUNNING
    w.start(o(0.0))
    while st == RUNNING and t < 30.0:
        cmd, st = w.step(o(t, x=x))
        x += cmd.vx * 0.05
        t += 0.05
    assert st == DONE and w.handed and not w.proven
    cp = w.cp
    assert x <= 0.5 - cp.body_front_m - cp.prove_lead_m + 0.05, x


def test_the_dash_push_past_a_curtain_stands_then_goes_straight_at_dash_v_23nov():
    from lite3_tiles.executor import Cross
    c = Cross((1.0, 0.0), 0.0)
    c.maybe_roller, c.pushing = True, True
    c.dash_v, c.dash_pause, c.dash_m = 0.45, 1.0, 0.70
    x, t = 0.3, 0.0
    cmd, st = c._dash_push(o(t, x=x), 0.7)
    assert st == RUNNING and cmd.vx == 0.0
    t = 1.05
    cmd, st = c._dash_push(o(t, x=x), 0.7)
    assert st == RUNNING and abs(cmd.vx - 0.45) < 1e-6 and cmd.wz == 0.0
    assert c._dash_push(o(t, x=x + 0.71), 0.0) is None
    assert not c.pushing and not c.maybe_roller


def test_a_crossing_that_pitches_the_body_is_not_a_curtain():
    w = CurtainWalk((1.0, 0.0), 0.0, tilt_deg=10.0, tilt_s=0.3)
    x, t, st = 0.0, 0.0, RUNNING
    w.start(o(0.0))
    while st == RUNNING and t < 30.0:
        ob = o(t, x=x)
        ob.tilt_deg = 15.0 if x > 0.1 else 2.0
        cmd, st = w.step(ob)
        x += cmd.vx * 0.05
        t += 0.05
    assert st == FAILED and w.not_curtain and 'pitched' in w.why


# -- 5. the exit curtain: only at the end ----------------------------------------------------

def course2_like(open_exit=False):
    """Course 2's tiles (2 x 3 arena), all seen and stood on; the exit (0, 1)-(-1, 1)."""
    seen = [(0, 0), (1, 0), (1, 1), (0, 1), (0, 2)]
    ways = (((0, 0), (1, 0)), ((1, 0), (1, 1)), ((1, 1), (0, 1)), ((0, 1), (0, 2)))
    opened = {edge_key(*k) for k in ways}
    walls = [((i, j), (i + di, j + dj)) for i, j in seen
             for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1))
             if edge_key((i, j), (i + di, j + dj)) not in opened]
    tm = grid_map(seen, walls=walls, visited=seen, start_room=True)
    for t in ((1, 2), (1, 3)):                      # the rest of the box: blocked, seen
        tm.tiles[t] = TileInfo(kind='blocked', known=1.0)
    if open_exit:
        tm.edges[edge_key((0, 1), (-1, 1))] = EdgeInfo('open')
    return tm


def test_exit_search_only_when_inside_done_and_no_way_out_known():
    tm = course2_like()
    m = Mission(tm, (0, 0), 0, None, ExecParams(curtain_checks=True, arena=(2, 3)))
    m.tile_path = [(0, 0), (1, 0), (1, 1), (0, 1), (0, 2)]
    m.tile, m.heading = (0, 1), 1
    assert not m._curtain_targets(inside=True), 'nothing inside left'
    assert m._exit_search(), m.log
    assert m.looking and m.ex.goal in m.tile_path
    key = m.ex.curtain_target
    assert key not in {edge_key(*k) for k in (((0, 0), (0, 1)), ((0, 0), (0, -1)),
                                              ((-1, 0), (0, 0)))}, 'never the start room'
    near = m.curtain_round['stops'][-1][0]
    assert any(t not in m.tile_path for t in key) and near in key
    tm2 = course2_like(open_exit=True)
    m2 = Mission(tm2, (0, 0), 0, None, ExecParams(curtain_checks=True, arena=(2, 3)))
    m2.tile_path = list(m.tile_path)
    assert m2._way_out_known() and not m2._exit_search(), 'an open way out: no search'


def test_an_exit_curtain_found_is_a_wall_until_nothing_else_is_left():
    tm = course2_like()
    tm.edges.pop(edge_key((0, 2), (0, 3)))           # (0, 3): inside, unseen, behind (0, 2)
    tm.edges[edge_key((0, 2), (0, 3))] = EdgeInfo('wall')
    m = Mission(tm, (0, 0), 0, None, ExecParams(curtain_checks=True, arena=(2, 4)))
    m.tile_path = [(0, 0), (1, 0), (1, 1), (0, 1), (0, 2)]
    notes = []
    m._curtain_found(edge_key((0, 1), (-1, 1)), (-1, 1), notes)
    e = tm.edges[edge_key((0, 1), (-1, 1))]
    assert e.state == 'wall' and e.fixed and e.virtual == 'curtain', notes
    assert edge_key((0, 1), (-1, 1)) in m.exit_curtains
    assert (-1, 1) not in tm.tiles, 'not drawn: nothing planned through it yet'
    m.tile, m.heading = (0, 1), 1
    m._new(None)
    asked = []
    while m.looking and m.exit_beyond is None and len(asked) < 10:
        asked.append(m.ex.curtain_target)       # the inside first: no curtain there
        tm.edges[m.ex.curtain_target].checked = True
        m.looking, m.curtain_round = False, None
        m._new(None)
    assert edge_key((0, 2), (0, 3)) in asked, (asked, m.log)
    assert m.exit_beyond == (-1, 1) and tm.edge((0, 1), (-1, 1)).state == 'curtain', m.log
    assert edge_key((0, 1), (-1, 1)) in tm.camera_curtains, 'crossed with the proof'


def test_free_checks_ask_inside_walls_only_with_the_arena():
    tm, m = course_3x5()
    walls = candidate_walls(tm, 2.0, 1.0, 0.0, sides=m._curtain_sides)
    assert edge_key((2, 1), (3, 1)) not in walls, 'the boundary straight ahead'
    walls = candidate_walls(tm, 1.0, 3.0, math.pi / 2, sides=m._curtain_sides)
    assert edge_key((1, 3), (1, 4)) in walls


# -- the rooms behind a curtain (the 3 x 5 curtain course) -----------------------------------


def test_unread_edge_out_of_the_arena_is_a_room_wall():
    from lite3_tiles.rooms import reachable, RoomFinder, RoomParams
    seen = [(i, j) for i in range(3) for j in range(4)]
    tm = grid_map(seen + [(0, 3)], visited=[t for t in seen if t != (0, 3)],
                  walls=[((0, 3), (0, 2)), ((0, 3), (0, 4))])
    tm.edges.pop(edge_key((0, 3), (-1, 3)), None)     # its back wall: never read
    r = reachable(tm)
    assert RoomFinder(RoomParams(arena=(0, 0))).candidate(tm, (0, 3), r) is None
    assert RoomFinder(RoomParams(arena=(3, 5))).candidate(tm, (0, 3), r) == (1, 3), \
        '(-1, 3) cannot be in the 3 x 5 arena: the back wall is the boundary'


def test_a_long_crossing_marks_every_edge_it_went_through():
    from lite3_tiles.executor import Cross
    from lite3_tiles.planner import Step
    from lite3_tiles.routines import Cmd

    class Done(Cross):
        def step(self, ob):
            return Cmd(), DONE
    tm = grid_map([(0, 0), (1, 0), (2, 0)], kinds={(1, 0): 'uneven'})
    tm.edges.pop(edge_key((0, 0), (1, 0)))
    ex = Executor(tm, (0, 0), 0, (2, 0), ExecParams())
    ex.routine, ex.after = Done((1.0, 0.0), 0.0), Step('forward', (1, 0), 0, 'uneven')
    ex.step(o(0.0, x=2.0))                 # the terrain node carried it on to (2, 0)
    assert ex.tile == (2, 0)
    assert edge_key((0, 0), (1, 0)) in tm.passed and edge_key((1, 0), (2, 0)) in tm.passed


# -- the review (21 Nov): rooms before a curtain, two distances, rounds, no detector ---------

def corridor_to(walls_end, room=False):
    """(0, 0) - (1, 0) - (2, 0) stood on (or (2, 0) a room seen from (1, 0)), walled round."""
    seen = [(0, 0), (1, 0), (2, 0)]
    tm = grid_map(seen, walls=[walls_end],
                  visited=[(0, 0), (1, 0)] if room else seen, start_room=True)
    for i in (1, 2):
        for s in (1, -1):
            tm.close_edge((i, 0), (i, s))           # the side walls: no curtains there
    if room:
        tm.rooms = {(2, 0): (1, 0)}
    return tm


def test_a_rooms_back_wall_is_checked_from_its_doorway():
    key = edge_key((2, 0), (3, 0))
    tm = corridor_to(((2, 0), (3, 0)), room=True)
    assert curtain_sides(tm, key) is None, 'not a free candidate on its own'
    assert curtain_sides(tm, key, rooms_ok=True) == ((2, 0), (3, 0))
    m = Mission(tm, (0, 0), 0, None, ExecParams(curtain_checks=True, room_looks=False))
    assert m.looking and m.ex.curtain_target == key, m.log
    assert m.curtain_round['stops'] == [((1, 0), 0)], 'from the doorway, never inside'


def test_targeted_round_from_the_tile_before_then_closer():
    key = edge_key((2, 0), (3, 0))
    m = Mission(corridor_to(((2, 0), (3, 0))), (0, 0), 0, None, ExecParams(curtain_checks=True))
    assert m.ex.curtain_target == key and m.curtain_round['stops'] == [((1, 0), 0), ((2, 0), 0)]


def test_a_wall_without_a_curtain_is_asked_once_more_at_the_end_then_checked():
    key = edge_key((2, 0), (3, 0))
    tm = corridor_to(((2, 0), (3, 0)))
    # (with the arena known: (3, 0) may be inside a 4 x 1 course; without one, no final round)
    m = Mission(tm, (0, 0), 0, None, ExecParams(curtain_checks=True, arena=(4, 1)))
    for rnd in range(2):
        assert m.looking and m.ex.curtain_target == key, (rnd, m.log)
        while m.curtain_round is not None:
            m.looking = False
            tm.curtain_frames[key] = tm.curtain_frames.get(key, 0) + 1    # a frame, no hit
            if not m._curtain_round_next():
                break
        assert tm.edges[key].checked == (rnd == 1), (rnd, m.log)
        m._new(None)
    assert not m.looking and m.status == 'EXPLORED', m.log


def test_a_targeted_round_without_a_frame_answered_is_not_counted_r3():
    """23 Nov curtain review (R3): no photo taken, or the detector silent, says nothing."""
    key = edge_key((2, 0), (3, 0))
    tm = corridor_to(((2, 0), (3, 0)))
    m = Mission(tm, (0, 0), 0, None, ExecParams(curtain_checks=True, arena=(4, 1)))
    assert m.looking and m.ex.curtain_target == key, m.log
    while m.curtain_round is not None:
        m.looking = False
        if not m._curtain_round_next():
            break
    assert not m.curtain_rounds.get(key) and not tm.edges[key].checked, m.log
    assert any('no frame answered in this round: not counted' in ln for ln in m.log), m.log
    m._new(None)
    assert m.looking and m.ex.curtain_target == key, 'asked again in the final round'


def test_a_kept_curtain_opens_once_the_placements_pin_it_inside():
    tm, m = course_3x5(rows=3, cols=3)
    key = edge_key((2, 2), (2, 3))
    notes = []
    m._curtain_found(key, (2, 3), notes)
    assert tm.edges[key].virtual == 'curtain_pending', notes
    m.tile_path += [(0, 3), (0, 4)]                 # more known: j 0..4, the box is pinned
    tm.tiles[(0, 3)] = TileInfo(kind='flat', known=1.0, visited=True)
    tm.tiles[(0, 4)] = TileInfo(kind='flat', known=1.0, visited=True)
    for n in ((-1, 4), (0, 5)):                     # a corner: two walls read
        tm.edges[edge_key((0, 4), n)] = EdgeInfo('wall')
    m._open_pending(pinned_only=True)
    assert tm.edges[key].state == 'curtain' and tm.tiles[(2, 3)].kind == 'flat'


def test_no_detector_answers_nothing_at_once():
    tm = grid_map([(0, 0)], walls=[((0, 0), (1, 0))])
    key = edge_key((0, 0), (1, 0))
    c = CheckCurtain([], confirm=True, targeted=[key], tm=tm)
    c.start(o(0.0))
    c.step(o(0.6))
    c.give(None)
    _, st = c.step(o(0.65))
    assert st == DONE
    c.apply(tm, 0.7)
    assert not tm.edges[key].checked and not tm.curtain_frames


def test_unseen_or_narrow_open_edges_may_be_curtains():
    tm = grid_map([(0, 0)], walls=[])
    key = edge_key((0, 0), (1, 0))
    tm.edges[key] = EdgeInfo('unknown', blocked=0.5)
    assert curtain_sides(tm, key) == ((0, 0), (1, 0))
    tm.edges[key] = EdgeInfo('open', gap=0.30)
    assert curtain_sides(tm, key) == ((0, 0), (1, 0)), 'a curtain drawn part way'
    tm.edges[key] = EdgeInfo('open', gap=0.90)
    assert curtain_sides(tm, key) is None


def test_no_curtain_check_standing_on_a_module():
    # curtain_detect C15 / C16: slipped on the ladder standing still for the photo
    tm = grid_map([(0, 0), (1, 0)], walls=[((1, 0), (2, 0))], kinds={(1, 0): 'uneven'},
                  visited=((0, 0), (1, 0)))
    tm.modules[(1, 0)] = ('ladder', 'u')
    ex = Executor(tm, (1, 0), 0, (1, 0), ExecParams(curtain_checks=True))
    ex.curtain_sides = lambda k: curtain_sides(tm, k, rooms_ok=True)
    assert not ex._check_curtains(o(0.0, x=1.0))
    m = Mission(corridor_to(((2, 0), (3, 0))), (0, 0), 0, None, ExecParams(curtain_checks=True))
    m.tm.modules[(1, 0)] = ('ladder', 'u')
    m.kind_votes[(1, 0)] = {'ladder': 5}
    from lite3_tiles.planner import from_tile_map
    kind, edge = from_tile_map(m.tm)
    stops = m._viewpoints((2, 0), (3, 0), kind, edge, {})
    assert stops == [((2, 0), 0)], 'never a vantage on the ladder'


# -- 6. terrain each side (22 Nov, the user: the tiles each side are not always flat) -------


def _curtain_found_ahead():
    """(0, 0) flat, the camera's curtain to (1, 0) behind it, drawn flat (never seen)."""
    tm = grid_map([(0, 0)], walls=[((0, 0), (1, 0))])
    c = CheckCurtain([], confirm=True, targeted=[edge_key((0, 0), (1, 0))], tm=tm)
    run_check(c, [[(0.0, 0.9)]])
    c.apply(tm, 0.0)
    assert (1, 0) in tm.curtain_flat
    return tm


def _step_until_routine(ex, t, state, t_end):
    while ex.routine is None and t < t_end:
        ex.step(o(t, state=state))
        t += 0.05
    return t


def test_through_a_curtain_onto_an_unseen_tile_in_the_rugged_hold():
    tm = _curtain_found_ahead()
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(curtain_checks=True))
    t = _step_until_routine(ex, 0.0, 'FLAT', 0.5)
    assert ex.routine is None and ex.take_rugged_request(), ex.log
    assert any('rugged hold first' in ln and 'maybe terrain' in ln for ln in ex.log), ex.log
    assert ex.keep_rugged and ex.hold_tile == (1, 0)
    t0 = t
    t = _step_until_routine(ex, t, 'RUGGED_HOLD', t + 5.0)
    assert t - t0 >= ex.p.curtain.rugged_settle_s - 0.1, 'the gait settles first'
    assert isinstance(ex.routine, CurtainWalk) and ex.routine.tilt_deg == 90.0, ex.log
    assert not ex.terrain_wanted(o(t, state='RUGGED_HOLD')), 'pass-through in the hold'
    assert ex.keep_rugged, 'kept until the CROSS off the far tile'


def test_through_a_curtain_between_two_known_flat_tiles_as_before():
    tm = grid_map([(0, 0), (1, 0)], walls=[((0, 0), (1, 0))])
    c = CheckCurtain([], confirm=True, targeted=[edge_key((0, 0), (1, 0))], tm=tm)
    run_check(c, [[(0.0, 0.9)]])
    c.apply(tm, 0.0)
    tm.modules = {(1, 0): ('flat', None)}           # (the identifier: flat, 23 Nov class E)
    from dataclasses import replace as dreplace
    from lite3_tiles.curtains import CurtainParams as CP
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(
        curtain_checks=True, curtain=dreplace(CP(), rugged_always=False)))
    _step_until_routine(ex, 0.0, 'FLAT', 1.0)
    assert isinstance(ex.routine, CurtainWalk) and ex.routine.tilt_deg == 10.0, ex.log
    assert not ex.take_rugged_request()
    assert not any('rugged hold first' in ln for ln in ex.log)
    # (23 Nov, the user: by default always the rugged hold first, both sides flat too)
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(curtain_checks=True))
    _step_until_routine(ex, 0.0, 'FLAT', 0.3)
    assert any('always rugged through a curtain' in ln for ln in ex.log), ex.log
    _step_until_routine(ex, 0.3, 'RUGGED_HOLD', 5.0)
    assert isinstance(ex.routine, CurtainWalk), ex.log


def test_a_tile_read_flat_behind_a_curtain_but_not_identified_is_not_known_flat_class_e():
    """23 Nov layout 19: the ladder behind the curtain read flat from afar, walked in flat."""
    tm = grid_map([(0, 0), (1, 0)], walls=[((0, 0), (1, 0))])
    c = CheckCurtain([], confirm=True, targeted=[edge_key((0, 0), (1, 0))], tm=tm)
    run_check(c, [[(0.0, 0.9)]])
    c.apply(tm, 0.0)
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(curtain_checks=True))
    assert ex._curtain_flat_both((1, 0)), 'no identifier in the run: the map alone'
    tm.modules = {(0, 0): ('flat', None)}
    assert not ex._curtain_flat_both((1, 0)), 'the identifier on, (1, 0) not identified'
    tm.modules = {(1, 0): ('ladder', 'u')}
    assert not ex._curtain_flat_both((1, 0))
    tm.modules = {(1, 0): ('flat', None)}
    assert ex._curtain_flat_both((1, 0))


def test_through_a_curtain_from_a_low_tile_the_proof_is_the_distance_only_class_d():
    """23 Nov layout study, class D: a low tile beside the curtain pitched the body (12-16 deg)."""
    tm = grid_map([(0, 0), (1, 0), (0, 1), (0, -1)], walls=[((0, 0), (1, 0))])
    c = CheckCurtain([], confirm=True, targeted=[edge_key((0, 0), (1, 0))], tm=tm)
    run_check(c, [[(0.0, 0.9)]])
    c.apply(tm, 0.0)
    tm.modules = {t: ('flat', None) for t in ((0, 0), (1, 0), (0, 1), (0, -1))}
    tm.levels = {(0, 0): -0.13, (0, 1): 0.0, (0, -1): 0.0}     # (1, 0): never seen
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(curtain_checks=True))
    _step_until_routine(ex, 0.0, 'RUGGED_HOLD', 5.0)
    assert isinstance(ex.routine, CurtainWalk) and ex.routine.tilt_deg == 90.0, ex.log


def test_the_curtain_hold_gives_up_after_its_wait_and_goes_as_before():
    tm = _curtain_found_ahead()
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(curtain_checks=True))
    t = _step_until_routine(ex, 0.0, 'FLAT', 20.0)
    assert t >= ex.p.curtain.rugged_wait_max_s and isinstance(ex.routine, CurtainWalk)
    assert any('not settled in RUGGED_HOLD: through as it is' in ln for ln in ex.log), ex.log


def test_a_curtain_may_have_a_module_on_either_side_never_a_ladder_or_stairs():
    tm = grid_map([(0, 0), (1, 0)], walls=[((0, 0), (1, 0))], kinds={(1, 0): 'uneven'})
    key = edge_key((0, 0), (1, 0))
    tm.modules[(1, 0)] = ('blocks', None)
    assert curtain_sides(tm, key) is None, 'flat_only rule (terrain_ok off): no'
    assert curtain_sides(tm, key, terrain_ok=True) == ((0, 0), (1, 0)), 'blocks behind'
    tm.modules[(1, 0)] = ('stairs', 'v')
    assert curtain_sides(tm, key, terrain_ok=True) is None, 'never the stairs'
    # the robot's side a module (blocks: yes; a ladder: never)
    tm = grid_map([(0, 0), (1, 0)], walls=[((1, 0), (2, 0))], kinds={(1, 0): 'uneven'},
                  visited=((0, 0), (1, 0)))
    key = edge_key((1, 0), (2, 0))
    tm.modules[(1, 0)] = ('blocks', None)
    assert curtain_sides(tm, key, terrain_ok=True) == ((1, 0), (2, 0))
    tm.modules[(1, 0)] = ('ladder', 'v')
    assert curtain_sides(tm, key, terrain_ok=True) is None


def test_the_curtain_hold_onto_an_unseen_tile_is_not_counted_as_blind_steps():
    """22 Nov sim_random35 seeds 1 / 3 / 7 / 11: each tick of the wait was a 'blind step'."""
    tm = grid_map([(0, 0)], walls=[((0, 0), (1, 0))])
    key = edge_key((0, 0), (1, 0))
    tm.set_curtain(key)                             # the exit curtain: (1, 0) never seen
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(curtain_checks=True))
    t = 0.0
    while t < 1.0:
        ex.step(o(t, state='FLAT'))
        t += 0.05
    assert ex.status == RUNNING and ex.routine is None, ex.log[-3:]
    assert any('rugged hold first' in ln for ln in ex.log), ex.log
    t = _step_until_routine(ex, t, 'RUGGED_HOLD', t + 5.0)
    assert ex.status == RUNNING and ex.routine is not None, ex.log[-3:]


def test_a_curtain_photo_on_any_terrain_in_the_rugged_hold():
    """22 Nov F4: the checks from the blocks took '0 frame(s)'; the user: any terrain."""
    tm = grid_map([(0, 0), (1, 0)], kinds={(1, 0): 'uneven'}, visited=((0, 0), (1, 0)))
    ex = Executor(tm, (1, 0), 0, (1, 0), ExecParams(curtain_checks=True))
    for mod, state, ok in ((('blocks', None), 'RUGGED_HOLD', True),
                           (('ramps', None), 'RUGGED_HOLD', True),
                           (('ladder', 'v'), 'RUGGED_HOLD', True),
                           (('roller', 'v'), 'RUGGED_HOLD', True),
                           (('blocks', None), 'CROSSING', False)):
        tm.modules[(1, 0)] = mod
        assert ex._check_floor(o(0.0, x=1.0, state=state)) == ok, (mod, state)
    ex.p.curtain.flat_only = True
    tm.modules[(1, 0)] = ('blocks', None)
    assert not ex._check_floor(o(0.0, x=1.0, state='RUGGED_HOLD')), 'flat_only: as before'


def test_the_exit_search_goes_back_over_the_stairs_only_as_a_last_resort(monkeypatch):
    """22 Nov F12, the user: the stairs almost always lead to the exit."""
    from dataclasses import replace as dc_replace
    import lite3_tiles.mission as mission_mod
    real = mission_mod.plan

    def over_stairs(kind, edge, start, heading, goal, **kw):
        pl = real(kind, edge, start, heading, goal, **kw)
        if pl is not None and goal in ((0, 1), (0, 2)) and pl.steps:   # (as if over stairs)
            pl.steps[0] = dc_replace(pl.steps[0], kind='stairs')
        return pl
    tm = course2_like()
    m = Mission(tm, (0, 0), 0, None, ExecParams(curtain_checks=True, arena=(2, 3)))
    m.tile_path = [(0, 0), (1, 0), (1, 1), (0, 1), (0, 2)]
    m.tile, m.heading = (0, 0), 0
    monkeypatch.setattr(mission_mod, 'plan', over_stairs)
    out = m._curtain_targets(inside=False)
    assert out and out[0][0][0] == 0, out
    assert all(o[0][0] == 1 for o in out if o[2][0][0] in ((0, 1), (0, 2))), out
    assert out[-1][0][0] == 1, 'over the stairs: last'


def test_nothing_left_right_after_a_climb_waits_for_the_map_round_the_landing():
    """22 Nov F12: 'inside explored' 0.05 s after the climb, the map round it just cleared."""
    tm = course2_like()
    m = Mission(tm, (0, 0), 0, None, ExecParams(curtain_checks=True, arena=(2, 3)))
    m.tile_path = [(0, 0), (1, 0), (1, 1), (0, 1), (0, 2)]
    m.tile, m.heading = (0, 1), 1
    tm.climb_end_t, m.last_t = 100.0, 100.05
    m._new(None)
    assert m.wait_until == 104.0 and any('right after the stairs' in ln for ln in m.log), m.log
    m.wait_until = None
    m._new(None)
    assert m.wait_until is None or m.wait_until != 104.0, 'once per climb'


# -- 7. the CROSS through a camera curtain proves it too (23 Nov curtain review, R0) --------


def _camera_curtain_onto_blocks():
    """(0, 0) flat, a camera curtain to (1, 0), the blocks behind it (a CROSS through it)."""
    tm = grid_map([(0, 0), (1, 0)], walls=[((0, 0), (1, 0))], kinds={(1, 0): 'uneven'})
    tm.modules[(1, 0)] = ('blocks', None)
    key = edge_key((0, 0), (1, 0))
    c = CheckCurtain([], confirm=True, targeted=[key], tm=tm)
    run_check(c, [[(0.0, 0.9)]])
    c.apply(tm, 0.0)
    assert tm.edges[key].state == 'curtain' and key in tm.camera_curtains
    return tm, key


def _run_cross(tm, wall_x=None, t=0.0, t_end=200.0):
    """One executor to (1, 0) in the rugged hold; a solid wall at wall_x (None: a curtain)."""
    from lite3_tiles.executor import Cross
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(curtain_checks=True))
    x, crosses = 0.0, []
    while ex.status == RUNNING and t < t_end:
        cmd, _ = ex.step(o(t, x=x, state='RUGGED_HOLD'))
        if isinstance(ex.routine, Cross) and ex.routine not in crosses:
            crosses.append(ex.routine)
        x += cmd.vx * 0.05
        if wall_x is not None:
            x = min(wall_x, x)
        t += 0.05
    return ex, crosses, t


def test_a_cross_through_a_camera_curtain_into_a_wall_is_not_a_curtain_r0():
    """sim_curtain_course false_wall: the CROSS pushed the wall 90 s a try, to the end."""
    tm, key = _camera_curtain_onto_blocks()
    t = 0.0
    for attempt in range(2):
        t0 = t
        ex, crosses, t = _run_cross(tm, wall_x=0.12, t=t)
        assert crosses and crosses[0].curtain_key == key, ex.log
        assert ex.status == FAILED and ex.fail_reason == 'not curtain', ex.log
        assert t - t0 < 30.0, 'proved in a few s, not the 90 s timeout'
        assert any('NOT A CURTAIN' in ln and 'made good' in ln for ln in ex.log), ex.log
        if attempt == 0:
            assert tm.edges[key].state == 'curtain', 'one stall: tried once more'
    assert tm.edges[key].state == 'wall' and key in tm.not_curtains
    assert key not in tm.camera_curtains


def test_a_cross_through_a_real_camera_curtain_is_proved_r0():
    tm, key = _camera_curtain_onto_blocks()
    ex, crosses, t = _run_cross(tm, t_end=60.0)
    assert crosses and crosses[0].proven and not crosses[0].not_curtain, ex.log
    assert ex.status != FAILED, ex.log
    assert tm.edges[key].state == 'curtain'


def test_a_cross_through_a_camera_curtain_not_through_in_its_time_is_not_a_curtain_r0():
    from lite3_tiles.executor import Cross
    _, key = _camera_curtain_onto_blocks()
    c = Cross((1.0, 0.0), 0.0)
    c.curtain_key, c.curtain_cp = key, ExecParams().curtain
    c.curtain_from, c.tile_size = (0.0, 0.0), 1.0
    t, st = 0.0, RUNNING
    c.start(o(0.0, state='CROSSING'))
    while st == RUNNING and t < 100.0:
        _, st = c.step(o(t, x=0.05, state='CROSSING'))    # the node drives, nowhere
        t += 0.05
    assert st == FAILED and c.not_curtain and c.key == key and 'not through' in c.why
    assert t < c.curtain_cp.cross_prove_s + 10.0


# -- 8. a detection pins the wall at its range (23 Nov curtain review, R1) -------------------


def _row_behind_open_edge(front='open'):
    """(0, 0) stood on, (1, 0) seen flat, the wall (1, 0)-(2, 0) 1.5 m ahead, (2, 0) unseen."""
    tm = grid_map([(0, 0), (1, 0)], walls=[((1, 0), (2, 0))] + (
        [((0, 0), (1, 0))] if front == 'wall' else []))
    return tm, edge_key((1, 0), (2, 0))


def test_a_detection_past_an_edge_not_asked_about_pins_the_wall_at_its_range_r1():
    tm, key = _row_behind_open_edge()
    side = edge_key((0, 0), (0, 1))
    tm.edges[side] = EdgeInfo('wall')
    c = CheckCurtain([side], confirm=True, tm=tm, sides=lambda k: curtain_sides(tm, k))
    run_check(c, [[(0.0, 0.9, 1.5)]])
    c.apply(tm, 0.0)
    assert tm.edges[key].state == 'curtain', c.notes
    assert any('not asked about, at its range' in n for n in c.notes)
    # without the mission's rule (sides): as before, nothing pinned
    tm, key = _row_behind_open_edge()
    tm.edges[side] = EdgeInfo('wall')
    c = CheckCurtain([side], confirm=True, tm=tm)
    run_check(c, [[(0.0, 0.9, 1.5)]])
    c.apply(tm, 0.0)
    assert tm.edges[key].state == 'wall' and c.unpinned


def test_a_detection_at_a_range_behind_a_mapped_wall_or_against_the_rule_pins_nothing_r1():
    tm, key = _row_behind_open_edge(front='wall')
    c = CheckCurtain([], confirm=True, tm=tm, sides=lambda k: curtain_sides(tm, k))
    run_check(c, [[(0.0, 0.9, 1.5)]])
    c.apply(tm, 0.0)
    assert tm.edges[key].state == 'wall', 'the camera cannot see past the wall in front'
    tm, key = _row_behind_open_edge()
    tm.not_curtains.add(key)
    c = CheckCurtain([], confirm=True, tm=tm, sides=lambda k: curtain_sides(tm, k))
    run_check(c, [[(0.0, 0.9, 1.5)]])
    c.apply(tm, 0.0)
    assert tm.edges[key].state == 'wall', 'the rule says no curtain there'


def test_targeted_checks_count_the_turn_to_face_the_wall_r4():
    """23 Nov curtain review (R4): a wall behind ranked as cheap as the one ahead."""
    tm = grid_map([(0, 0), (1, 0), (2, 0)], walls=[((2, 0), (3, 0)), ((2, 0), (2, 1)),
                                                   ((2, 0), (2, -1))],
                  visited=[(0, 0), (1, 0), (2, 0)], start_room=True)
    for s in (1, -1):
        tm.close_edge((1, 0), (1, s))
    m = Mission(tm, (0, 0), 0, None, ExecParams(curtain_checks=True))
    m.tile, m.heading = (2, 0), 1                   # on (2, 0), facing left (+j)
    targets = m._curtain_targets(inside=True)
    keys = [k for _, k, _, _ in targets]
    left, right = edge_key((2, 0), (2, 1)), edge_key((2, 0), (2, -1))
    assert left in keys and right in keys, targets
    assert keys.index(left) < keys.index(right), 'the wall in view first, not the one behind'
    cost = {k: r[3] for r, k, _, _ in targets}
    assert cost[left] == 0.0 and cost[right] == 2 * m.p.plan.turn_cost


def test_a_rooms_back_wall_on_terrain_may_be_a_curtain_never_a_ladders_r7():
    """23 Nov curtain review (R7): a room on the blocks: its back wall checked too."""
    key = edge_key((2, 0), (3, 0))
    tm = corridor_to(((2, 0), (3, 0)), room=True)
    tm.tiles[(2, 0)].kind = 'uneven'
    tm.modules[(2, 0)] = ('blocks', None)
    assert curtain_sides(tm, key, rooms_ok=True) is None, 'terrain_ok off: no'
    assert curtain_sides(tm, key, rooms_ok=True, terrain_ok=True) == ((2, 0), (3, 0))
    assert curtain_sides(tm, key, terrain_ok=True) is None, 'a room only with rooms_ok'
    tm.modules[(2, 0)] = ('ladder', 'u')
    assert curtain_sides(tm, key, rooms_ok=True, terrain_ok=True) is None
    tm.modules[(2, 0)] = ('stairs', 'u')
    assert curtain_sides(tm, key, rooms_ok=True, terrain_ok=True) is None


def test_no_final_round_for_a_wall_faced_head_on_from_close_r8():
    """23 Nov curtain review (R8): the final round from the same stops says no more."""
    key = edge_key((2, 0), (3, 0))
    for answer, again in (([], False), ([(0.0, 0.9, 2.0)], True)):
        tm = corridor_to(((2, 0), (3, 0)))
        m = Mission(tm, (0, 0), 0, None, ExecParams(curtain_checks=True, arena=(4, 1)))
        assert m.looking and m.ex.curtain_target == key, m.log
        c = CheckCurtain([], confirm=True, targeted=[key], tm=tm)
        run_check(c, [answer], x=2.0)               # on (2, 0), facing the wall, 0.25 m
        c.apply(tm, 0.0)
        while m.curtain_round is not None:
            m.looking = False
            if not m._curtain_round_next():
                break
        assert m.curtain_rounds.get(key) == 1, m.log
        m._new(None)
        assert m._faced_well(key) != again
        assert (m.looking and m.ex.curtain_target == key) == again, m.log
        if not again:
            assert any('not again' in ln and 'head-on' in ln for ln in m.log), m.log


def test_the_random_courses_never_hang_a_curtain_next_to_the_stairs():
    """23 Nov, the user: curtains anywhere except before / after the stairs (seed 12)."""
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
    import sim_random35 as R
    for force in ('', 'curtain_terrain'):
        for seed in range(1, 13):
            L = R.layout(seed, force)
            ends = {(s[0] + k * d[0], s[1] + k * d[1]) for s, d in L['stairs'] for k in (1, -1)}
            assert not any(tuple(t) in ends for t in L['curtain']), (force, seed, L['curtain'])


def test_through_a_curtain_with_the_node_still_crossing_the_rugged_hold_first():
    """23 Nov layout study run 8: the node still CROSSING at the curtain: a WALK, no hold."""
    from lite3_tiles.executor import Cross
    tm, key = _camera_curtain_onto_blocks()
    tm.tiles[(0, 0)].kind = 'uneven'                 # on a module before it
    tm.modules[(0, 0)] = ('blocks', None)
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(curtain_checks=True))
    ex.step(o(0.0, state='CROSSING'))
    assert ex.routine is None and ex.take_rugged_request(), ex.log
    assert any('rugged hold first' in ln for ln in ex.log), ex.log
    t = _step_until_routine(ex, 0.05, 'RUGGED_HOLD', 5.0)
    assert t >= ex.p.curtain.rugged_settle_s
    assert isinstance(ex.routine, Cross) and ex.routine.curtain_key == key, ex.log


def test_the_cross_on_through_a_curtain_stops_past_a_flat_tile_once_it_reads_flat_23nov():
    # 23 Nov layout check, class C (116, 214, 246, 1014, 1026): the handover CROSS had no goal
    # stop; onto flat ground the node crossed on and stopped at a wall 1.9 m past the target.
    from lite3_tiles.executor import Cross
    from lite3_tiles.planner import Step
    tm = grid_map([(0, 0), (1, 0)], kinds={(1, 0): 'unknown'})
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams())
    ex.after = Step('forward', (1, 0), 0, 'unknown')
    c = Cross.__new__(Cross)
    c.from_curtain, c.overrun, c.stop_on = True, None, False
    ex._handover_overrun(o(0.0), c)
    assert c.overrun is None, 'the tile behind not read yet: no stop'
    tm.tiles[(1, 0)].kind = 'flat'
    ex._handover_overrun(o(0.1), c)
    assert c.overrun == ex.p.flat_goal_overrun
    c2 = Cross.__new__(Cross)
    c2.from_curtain, c2.overrun, c2.stop_on = False, None, False
    ex._handover_overrun(o(0.2), c2)
    assert c2.overrun is None, 'only the CROSS on through a curtain'
