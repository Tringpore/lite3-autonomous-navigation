"""23 Nov: the 5 x 3 competition layouts (the layout study's failure classes), one test each."""

from lite3_tiles.executor import ExecObs, ExecParams, Executor
from lite3_tiles.mission import Mission
from lite3_tiles.tiles import edge_key, EdgeInfo
import pytest

from test_executor import tile_map


def _arena_course():
    """
    Make a 5 x 3 arena pinned by the course known: rows i 0..4, columns j -1..1, open inside.

    (0, 0) the start; (4, 1) and (4, -1) corners stood on with their two outer walls read, so
    the only placement of the arena is i 0..4, j -1..1. (2, 0) a + junction, open all round.
    """
    kinds = {(i, j): 'flat' for i in range(5) for j in (-1, 0, 1)}
    tm = tile_map(kinds)
    for i in range(5):
        for j in (-1, 0, 1):
            for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (i + d[0], j + d[1])
                if not (0 <= n[0] <= 4 and -1 <= n[1] <= 1):
                    tm.edges[edge_key((i, j), n)] = EdgeInfo('wall')
    for t in ((0, 0), (4, 1), (4, -1)):
        tm.tiles[t].visited = True
    return tm


def test_a_junction_inside_every_placement_is_never_open_floor_outside_layout5():
    """23 Nov layout 5: a + junction inside the arena read 'open floor outside the course'."""
    tm = _arena_course()
    m = Mission(tm, (0, 0), 0, None, ExecParams(arena=(5, 3), finish_inside=True),
                use_terrain_node=False)
    m.tile_path = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (4, 1), (4, 0), (4, -1)]
    assert m._placements() == [(0, 4, -1, 1)]
    assert not m._open_floor_tile((2, 0))
    # no arena: the old rule (at most one walled tile beside it: open floor)
    m2 = Mission(tm, (0, 0), 0, None, ExecParams(finish_inside=True), use_terrain_node=False)
    m2.tile_path = list(m.tile_path)
    assert m2._open_floor_tile((2, 0))


def test_sideways_next_to_a_low_tile_takes_the_module_tilt_limit_layout14():
    """
    23 Nov layouts 14, 18, 1555: sideways onto / off a ladder beside a tile 13 cm down.

    The ladder's own level reads ~10 cm low (its slots): the low tile is told from the floor's
    level (the median of the identified flat tiles), not from the ladder's.
    """
    tm = tile_map({(0, 0): 'flat', (1, 0): 'flat', (1, 1): 'flat', (2, 0): 'flat',
                   (2, 1): 'uneven'})
    tm.modules = {t: ('flat', None) for t in ((0, 0), (1, 0), (1, 1), (2, 0))}
    tm.modules[(2, 1)] = ('ladder', 'u')
    tm.levels = {(0, 0): 0.0, (1, 0): 0.002, (2, 0): 0.001, (1, 1): -0.129, (2, 1): -0.097}
    ex = Executor(tm, (0, 0), 0, (2, 1), ExecParams(), use_terrain_node=True)
    assert ex._level_step((1, 1), (2, 1)), 'from the low tile onto the ladder'
    assert ex._level_step((2, 1), (1, 1)), 'off the ladder onto the low tile'
    assert not ex._level_step((2, 0), (2, 1)), 'floor level: the 20 deg limit kept'
    tm.levels = {}
    assert not ex._level_step((1, 1), (2, 1)), 'no levels: as before'


def test_a_room_behind_a_ladder_is_photographed_from_the_tile_behind_it_class_c():
    """23 Nov class C (17 rooms): a room whose way in is a ladder (or a roller): no photos."""
    tm = tile_map({(0, 0): 'flat', (1, 0): 'flat', (2, 0): 'uneven', (3, 0): 'flat'},
                  walls=[((3, 0), (4, 0))])
    tm.tiles[(0, 0)].visited = tm.tiles[(1, 0)].visited = True
    tm.modules = {(1, 0): ('flat', None), (2, 0): ('ladder', 'u')}
    tm.rooms = {(3, 0): (2, 0)}
    m = Mission(tm, (0, 0), 0, None, ExecParams(room_looks=True), use_terrain_node=False)
    m.tile_path = [(0, 0), (1, 0)]
    m.room_look = None
    m.room_done.discard((3, 0))
    assert m._look_at_room(), m.log
    rl = m.room_look
    assert rl['room'] == (3, 0) and rl['door'] == (1, 0) and rl['d'] == 0, m.log
    assert not rl['ladder'] and not rl['module']
    assert any('photos from (1, 0) behind it' in s for s in m.log), m.log
    # the tile behind not open to the ladder: none (the old rule: skipped)
    tm.edges[edge_key((1, 0), (2, 0))] = EdgeInfo('wall')
    m2 = Mission(tm, (0, 0), 0, None, ExecParams(room_looks=True), use_terrain_node=False)
    assert m2._room_stand_behind((3, 0), (2, 0)) is None


def test_a_ladders_side_wall_is_checked_from_a_floor_tile_beside_it_class_b():
    """23 Nov class B (run 6): a wall beside a ladder / roller was never checked."""
    from lite3_tiles.planner import from_tile_map
    tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven', (1, 1): 'uneven', (0, 1): 'flat',
                   (2, 1): 'flat', (1, 2): 'flat'},
                  walls=[((1, 1), (1, 2)), ((0, 0), (0, 1))])
    tm.modules = {(1, 0): ('ramps', None), (1, 1): ('ladder', 'u'), (0, 1): ('flat', None),
                  (2, 1): ('flat', None)}
    m = Mission(tm, (0, 0), 0, None, ExecParams(), use_terrain_node=False)
    kind, edge = from_tile_map(tm)
    rooms = {(2, 1): (1, 1)}
    vp = m._viewpoints((1, 1), (1, 2), kind, edge, rooms)
    assert vp == [((0, 1), 0)], vp          # from (0, 1) facing ahead (+i), not the room
    # a floor tile in line behind: as before, no side views
    tm.modules[(1, 0)] = ('flat', None)
    tm.tiles[(1, 0)].kind = 'flat'
    kind, edge = from_tile_map(tm)
    assert m._viewpoints((1, 1), (1, 2), kind, edge, rooms) == [((1, 0), 1)]


def _ladder_by_roller(roller=True):
    """(0, 0) start, (1, 0) a ladder (wall ahead), (1, 1) left of it a roller, then (1, 2)."""
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (1, 1): 'uneven', (1, 2): 'flat',
             (0, 1): 'blocked', (0, 2): 'blocked', (2, 0): 'blocked', (2, 1): 'blocked',
             (2, 2): 'blocked', (0, -1): 'blocked', (1, -1): 'blocked'}
    walls = [((1, 0), (2, 0)), ((1, 0), (1, -1)), ((0, 0), (0, 1)), ((0, 0), (0, -1)),
             ((1, 1), (0, 1)), ((1, 1), (2, 1)), ((1, 2), (0, 2)), ((1, 2), (2, 2))]
    tm = tile_map(kinds, walls=walls)
    tm.modules = {(1, 0): ('ladder', 'u'), (1, 1): ('roller', 'v') if roller else ('blocks', None)}
    return tm


def test_no_sideoff_onto_a_roller_planned_from_the_ladder_class_g():
    """23 Nov layout 3: a turn on the ladder whose SideOff is onto the roller (refused)."""
    from lite3_tiles.planner import from_tile_map, plan, PlanParams
    p = PlanParams()
    tm = _ladder_by_roller()
    kind, edge = from_tile_map(tm)
    on = plan(kind, edge, (1, 0), 0, (1, 2), known=list(tm.tiles), p=p)
    assert on is None or not any(
        a.tile == (1, 0) and a.action != 'forward' and b.tile == (1, 1)
        for a, b in zip(on.steps, on.steps[1:])), 'from the ladder it stands on: never'
    before = plan(kind, edge, (0, 0), 0, (1, 2), known=list(tm.tiles), p=p)
    tm2 = _ladder_by_roller(roller=False)
    k2, e2 = from_tile_map(tm2)
    ref = plan(k2, e2, (0, 0), 0, (1, 2), known=list(tm2.tiles), p=p)
    assert before is not None and ref is not None
    # (the arc may take the turn off the slats: a last resort, costed)
    assert abs(before.cost - ref.cost - 2.0 * p.turn_cost_ladder) < 1e-6, (before, ref)


def test_the_climb_over_found_stairs_goes_over_them_in_a_loop_class_h():
    """23 Nov layouts 0, 1564: the stairs in a loop: the way to the top went round the loop."""
    kinds = {(i, j): 'flat' for i in range(4) for j in (0, 1)}
    kinds[(2, 0)] = 'stairs'
    tm = tile_map(kinds, walls=[((2, 0), (2, 1))])
    tm.stairs[(2, 0)] = 0
    m = Mission(tm, (0, 0), 0, None, ExecParams(climb_found_stairs=True),
                use_terrain_node=False)
    m.tile, m.heading = (1, 0), 0                 # at the foot, facing the stairs
    from lite3_tiles.planner import from_tile_map
    kind, edge = from_tile_map(tm)
    m.done_steps, m.ex.done_steps, m.stairs_climbs = [], [], 0
    assert m._climb_found_stairs(kind, edge), m.log
    assert any('over them to (3, 0)' in s for s in m.log), m.log
    m.ex.step(ExecObs(0.0, 1.0, 0.0, 0.0, (0.1, 0.1, 0.1)))
    assert m.ex.last_plan is not None and any(s.tile == (2, 0) for s in m.ex.last_plan.steps), \
        m.ex.log


def test_a_crossing_stopped_at_a_wall_closes_that_edge_for_a_blind_walk_class_j():
    """23 Nov layout 12: the blind WALK went into the wall the terrain node had stopped at."""
    tm = tile_map({(0, 0): 'flat', (1, 0): 'flat'})
    tm.tiles[(0, 0)].visited = True
    tm.wall_stops = {edge_key((0, 0), (1, 0))}
    tm.tiles.pop((1, 0))
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(look_s=0.0, curtain_checks=False),
                  use_terrain_node=True)
    for k in range(3):
        ex.step(ExecObs(0.05 * k, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    e = tm.edge((0, 0), (1, 0))
    assert e.state == 'wall' and e.fixed, ex.log
    assert any('stopped at a wall facing edge' in s for s in ex.log), ex.log


def test_a_roller_with_a_room_or_a_turn_past_it_is_stopped_on_class_k():
    """23 Nov layouts 6, 23, 1559: crossed whole, the node carried the robot into the room."""
    from lite3_tiles.planner import Step
    tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat', (1, 1): 'flat'})
    tm.modules = {(1, 0): ('roller', 'v')}
    ex = Executor(tm, (0, 0), 0, (2, 0), ExecParams(), use_terrain_node=True)
    last = Step('forward', (1, 0), 0, 'uneven')
    assert not ex._roller_into_room(last, Step('forward', (2, 0), 0, 'flat')), 'straight on'
    assert ex._roller_into_room(last, Step('left', (1, 0), 1, 'uneven')), 'a turn, open past'
    tm.rooms = {(2, 0): (1, 0)}
    assert ex._roller_into_room(last, None), 'a room past it'
    tm.edges[edge_key((1, 0), (2, 0))] = EdgeInfo('wall')
    assert not ex._roller_into_room(last, Step('left', (1, 0), 1, 'uneven')), \
        'a wall past it: the node stops there (crossed whole, as before)'


def test_a_sidecross_turn_onto_the_roller_is_not_costed_layout_1559():
    """23 Nov layout 1559: SIDE onto the ladder, facing the roller: the CROSS onto it, no rule."""
    from lite3_tiles.planner import from_tile_map, plan, PlanParams
    p = PlanParams(side_turns=True, side_cases='CD')
    tm = _ladder_by_roller()
    kind, edge = from_tile_map(tm)
    on = plan(kind, edge, (0, 0), 0, (1, 2), known=list(tm.tiles), p=p)
    tm2 = _ladder_by_roller(roller=False)
    k2, e2 = from_tile_map(tm2)
    ref = plan(k2, e2, (0, 0), 0, (1, 2), known=list(tm2.tiles), p=p)
    assert on is not None and ref is not None
    assert abs(on.cost - ref.cost) < 1e-6, (on, ref)
    # (entered from a module, side_from_module off: no SIDE, the turn there is SideOff's)
    for t in (tm, tm2):
        t.tiles[(0, 0)].kind = 'uneven'
        t.modules[(0, 0)] = ('blocks', None)
    kind, edge = from_tile_map(tm)
    k2, e2 = from_tile_map(tm2)
    on = plan(kind, edge, (0, 0), 0, (1, 2), known=list(tm.tiles), p=p)
    ref = plan(k2, e2, (0, 0), 0, (1, 2), known=list(tm2.tiles), p=p)
    assert abs(on.cost - ref.cost - 2.0 * p.turn_cost_ladder) < 1e-6, (on, ref)


def test_from_the_roller_it_stands_on_no_turn_towards_the_pipe_layout_1558():
    """23 Nov layout 1558: on a corner roller (along its pipe), SideOff over the pipe: 31 deg."""
    from lite3_tiles.planner import from_tile_map, plan, PlanParams
    from test_roller import _roller_corner_map, _turns_on
    tm = _roller_corner_map(('roller', 'u'))
    tm.edges[edge_key((1, 0), (2, 0))] = EdgeInfo('wall')
    tm.edges[edge_key((1, -1), (1, 0))] = EdgeInfo('open')
    tm.tiles[(1, -1)] = tm.tiles[(1, 1)].__class__(kind='flat')
    p = PlanParams(roller_strategy='forward')
    for at, left_ok, right_ok in ((0.34, True, False), (0.66, False, True), (None, True, True)):
        tm.roller_at = {} if at is None else {(1, 0): at}
        kind, edge = from_tile_map(tm)
        left = plan(kind, edge, (1, 0), 0, (1, 1), known=list(tm.tiles), p=p)
        right = plan(kind, edge, (1, 0), 0, (1, -1), known=list(tm.tiles), p=p)
        assert (_turns_on(left, (1, 0)) == ['left']) == left_ok, (at, left)
        assert (_turns_on(right, (1, 0)) == ['right']) == right_ok, (at, right)
    # (across the pipe: either way)
    tm.modules[(1, 0)] = ('roller', 'v')
    tm.roller_at = {(1, 0): 0.34}
    kind, edge = from_tile_map(tm)
    assert _turns_on(plan(kind, edge, (1, 0), 0, (1, -1), known=list(tm.tiles), p=p),
                     (1, 0)) == ['right']


def test_a_stop_turn_on_a_roller_only_clear_of_its_pipe_layout_23():
    """23 Nov layouts 6, 23: the roller the start's way out, a way on ahead: a stop clear of it."""
    from lite3_tiles.planner import from_tile_map, plan, PlanParams, roller_stop_spot
    from test_roller import _roller_corner_map, _turns_on
    tm = _roller_corner_map(('roller', 'v'))              # (2, 0) ahead open, (1, 1) left
    p = PlanParams(roller_strategy='forward')
    for at, spot in ((0.66, 0.36), (0.34, 0.64), (0.5, None), (None, None)):
        tm.roller_at = {} if at is None else {(1, 0): at}
        kind, edge = from_tile_map(tm)
        s = roller_stop_spot(edge, (1, 0), 0)
        assert (s is None) == (spot is None) and (s is None or abs(s - spot) < 1e-9), (at, s)
        pl = plan(kind, edge, (0, 0), 0, (1, 1), known=list(tm.tiles), p=p)
        assert bool(_turns_on(pl, (1, 0))) == (spot is not None), (at, pl)
        if spot is not None:
            # (entered the other way the place is measured from the other edge)
            assert abs(roller_stop_spot(edge, (1, 0), 2) - (1.0 - spot)) < 1e-9
    # along the pipe: none (the corner turn alone)
    tm.modules[(1, 0)] = ('roller', 'u')
    tm.roller_at = {(1, 0): 0.34}
    kind, edge = from_tile_map(tm)
    assert roller_stop_spot(edge, (1, 0), 0) is None
    assert not _turns_on(plan(kind, edge, (0, 0), 0, (1, 1), known=list(tm.tiles), p=p),
                         (1, 0))


def _roller_by_a_room(pos):
    """(0, 0) start, the roller (1, 0) (its pipe across, at `pos`), (2, 0) a room, (1, 1)."""
    import os
    import sys
    tools = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools')
    sys.path.insert(0, tools)
    from sim_l_course import add_paths, DEFAULT_PKG
    add_paths(DEFAULT_PKG)
    import numpy as np
    from sim_helpers import FnWorld, roller_field
    from sim_random import add_near_zone
    tiles = ((0, 0), (1, 0), (2, 0), (1, 1))
    opened = {edge_key((0, 0), (1, 0)), edge_key((1, 0), (2, 0)), edge_key((1, 0), (1, 1))}
    edges, segs = {}, []
    for t in tiles:
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (t[0] + di, t[1] + dj)
            k = edge_key(t, n)
            if k in edges:
                continue
            if di:
                x = t[0] + di * 0.5
                a, b = (x, t[1] - 0.5), (x, t[1] + 0.5)
            else:
                y = t[1] + dj * 0.5
                a, b = (t[0] - 0.5, y), (t[0] + 0.5, y)
            edges[k] = 'open' if k in opened else 'wall'
            if k not in opened:
                segs.append((a[0], a[1], b[0], b[1], 0.6))
    w, x0, x1 = roller_field(0.0, pos=pos, walls=False)
    xc = (x0 + x1) / 2.0

    def fn(x, y):
        h = np.zeros(np.broadcast(x, y).shape)
        near = (np.abs(x - 1.0) < 0.5) & (np.abs(y) < 0.5)
        return np.where(near, w.fn(x - 1.0 + xc, y), h) if near.any() else h

    def footprint(x, y):
        near = (np.abs(x - 1.0) < 0.5) & (np.abs(y) < 0.5)
        return near & w.footprint(x - 1.0 + xc, y)
    world = FnWorld(fn, footprint, segs, seed=0, extent=((-1.6, 3.6), (-2.1, 2.1)))
    world.curtains, world.stairs, world.edges = [], [], edges
    add_near_zone(world)
    return world, DEFAULT_PKG


@pytest.mark.parametrize('pos', [0.66, 0.34])
def test_off_the_roller_sideways_clear_of_its_pipe_layout_23(pos):
    """23 Nov layout 23: a stop on the roller clear of the pipe, SideOff along it to (1, 1)."""
    world, pkg = _roller_by_a_room(pos)
    from sim_l_course import simulate
    from test_roller import _with_env
    out = _with_env({'LITE3_ROLLER_DETECT': '1', 'LITE3_ROLLER_STRATEGY': 'forward'},
                    lambda: simulate(world, (0.0, 0.0, 0.0), (1, 1), seed=1, pkg=pkg,
                                     params=ExecParams(curtain_checks=True, stairs_looks=True),
                                     duration=90.0))
    ex = out['ex']
    steps = ex.done_steps
    assert out['status'] == 'ARRIVED' and out['contact'] == 0, (out['status'], steps)
    assert 'TURN->(1, 0)' not in steps and 'SIDEOFF->(1, 1)' in steps, steps
    assert any('the feet clear of the pipe' in ln for ln in ex.log), \
        [ln for ln in ex.log if '[EXEC]' in ln]
    assert not any('on the module: stop' in ln for ln in ex.log)


def test_the_mission_plans_with_the_executors_sidecross_turns_layout_1559():
    """23 Nov layout 1559: the climb to the stairs' foot over the ladder (a SIDE): 'no way'."""
    from lite3_tiles.executor import SideParams
    from lite3_tiles.planner import from_tile_map, plan
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (1, -1): 'flat', (2, 0): 'flat'}
    walls = [((1, -1), (2, -1)), ((1, -1), (0, -1)), ((1, -1), (1, -2)), ((2, 0), (3, 0)),
             ((2, 0), (2, 1)), ((2, 0), (2, -1)), ((1, 0), (1, 1))]
    tm = tile_map(kinds, walls=walls)
    for a, b in walls:
        tm.edges[edge_key(a, b)] = EdgeInfo('wall')
    tm.modules = {(1, 0): ('ladder', 'v')}
    p = ExecParams(side_cross=True, side=SideParams(cases='CD'))
    m = Mission(tm, (2, 0), 2, None, p, use_terrain_node=False)
    ex = Executor(tm, (2, 0), 2, (1, -1), p, use_terrain_node=False)
    assert m.p.plan == ex.p.plan and m.p.plan.side_turns and m.p.plan.side_cases == 'CD'
    kind, edge = from_tile_map(tm)
    pl = plan(kind, edge, (2, 0), 2, (1, -1), known=list(tm.tiles), p=m.p.plan)
    assert pl is not None and [s.action for s in pl.steps] == ['forward', 'left', 'forward'], pl
    # (without the SIDE turns: no way, the ladder's far side open)
    assert plan(kind, edge, (2, 0), 2, (1, -1), known=list(tm.tiles), p=ExecParams().plan) is None


def test_no_inside_goal_planned_round_the_outside_of_the_arena_layout_5():
    """23 Nov layout 5: (1, -1) behind a curtain not found yet, planned out through the exit."""
    from lite3_tiles.planner import from_tile_map
    tm = _arena_course()
    for t in ((1, -1), (0, -1)):
        tm.tiles[t].kind = 'unknown'
    for a, b in (((1, -1), (2, -1)), ((1, -1), (1, 0)), ((0, -1), (0, 0))):
        tm.edges[edge_key(a, b)] = EdgeInfo('wall')
    tm.edges[edge_key((3, -1), (3, -2))] = EdgeInfo('open')          # the exit
    del tm.edges[edge_key((1, -1), (1, -2))]                        # (never read)
    del tm.edges[edge_key((0, -1), (0, -2))]
    for i in range(5):              # the floor outside, seen, (a corridor: nothing else unseen)
        tm.tiles[(i, -2)] = tm.tiles[(0, 0)].__class__(kind='flat')
        tm.edges[edge_key((i, -2), (i, -3))] = EdgeInfo('wall')
        if i < 4:
            tm.edges[edge_key((i, -2), (i + 1, -2))] = EdgeInfo('open')
    tm.edges[edge_key((0, -2), (-1, -2))] = EdgeInfo('wall')
    tm.edges[edge_key((4, -2), (5, -2))] = EdgeInfo('wall')
    for i in range(5):
        for j in (-1, 0, 1):
            if (i, j) not in ((1, -1), (0, -1)):
                tm.tiles[(i, j)].visited = True
    m = Mission(tm, (3, -1), 3, None, ExecParams(arena=(5, 3), finish_inside=True),
                use_terrain_node=False, exit_mode=True)
    m.tile_path = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (4, 1), (4, 0), (4, -1), (3, -1)]
    assert m._placements() == [(0, 4, -1, 1)]
    kind, edge = from_tile_map(tm)
    fr = m._frontier(kind, edge)
    assert fr is None or not any(m._is_outside(s.tile) for s in fr[1].steps), fr
    assert any('round the outside: the curtain checks first' in ln for ln in m.log), m.log


def test_the_ladder_s_slots_decide_never_the_tile_stood_on_23nov():
    """23 Nov, the user: blocks or ramps under the robot, the same; the slots pick the case."""
    import math
    from lite3_tiles.executor import Cross, SideCross, SideParams
    kinds = {(2, 0): 'uneven', (2, -1): 'uneven', (3, -1): 'flat'}
    tm = tile_map(kinds, walls=[((2, 0), (3, 0))])
    for a, b in (((2, -1), (1, -1)), ((2, -1), (2, -2)), ((2, 0), (1, 0)), ((2, 0), (2, 1))):
        tm.edges[edge_key(a, b)] = EdgeInfo('wall')
    p = ExecParams(side_cross=True, ladder_side_always=True, side=SideParams(cases='CD'))
    for slots, sideways in (('v', False), ('u', True)):
        for here in (('blocks', None), ('ramps', None)):
            tm.modules = {(2, -1): ('ladder', slots), (2, 0): here}
            tm.__dict__.pop('ladder_slots', None)
            ex = Executor(tm, (2, 0), 3, (3, -1), p, use_terrain_node=True)
            ex.step(ExecObs(0.0, 2.0, 0.0, -math.pi / 2, (0.1,) * 3, node_state='RUGGED_HOLD'))
            if sideways:
                # case 2: slots across the way, the plan turns left (+u) past it: turn here,
                # sideways onto it, straight off
                assert isinstance(ex.routine, SideCross), (slots, here, ex.log)
                assert any('ladder case 2' in ln for ln in ex.log), ex.log
            else:
                # case 1: slots along the way: straight on to its centre (stop), sideways off
                assert isinstance(ex.routine, Cross), (slots, here, ex.log)
                assert ex.routine.stop_on, ex.log
                assert any('case 1' in ln and 'sideways off to the left' in ln
                           for ln in ex.log), ex.log
            assert not any('no SIDE off it' in ln for ln in ex.log), ex.log


def test_ladder_slots_unknown_stop_and_look_again_23nov():
    """The ladder known but never its slots: hold, look again; never on without them."""
    import math
    from lite3_tiles.executor import SideParams
    kinds = {(2, 0): 'uneven', (2, -1): 'uneven', (3, -1): 'flat'}
    tm = tile_map(kinds, walls=[((2, 0), (3, 0))])
    for a, b in (((2, -1), (1, -1)), ((2, -1), (2, -2)), ((2, 0), (1, 0)), ((2, 0), (2, 1))):
        tm.edges[edge_key(a, b)] = EdgeInfo('wall')
    tm.modules = {(2, -1): ('ladder', None), (2, 0): ('ramps', None)}
    p = ExecParams(side_cross=True, ladder_side_always=True, side=SideParams(cases='CD'))
    ex = Executor(tm, (2, 0), 3, (3, -1), p, use_terrain_node=True)
    for k in range(250):
        cmd, _ = ex.step(ExecObs(0.1 * k, 2.0, 0.0, -math.pi / 2, (0.1,) * 3,
                                 node_state='RUGGED_HOLD'))
        assert ex.routine is None and abs(cmd.vx) + abs(cmd.vy) + abs(cmd.wz) < 1e-9, ex.log
    assert sum('stop and look again' in ln for ln in ex.log) >= 2, ex.log
    tm.modules[(2, -1)] = ('ladder', 'u')
    ex.step(ExecObs(25.0, 2.0, 0.0, -math.pi / 2, (0.1,) * 3, node_state='RUGGED_HOLD'))
    assert ex.routine is not None, ex.log


def test_the_walks_to_the_stairs_foot_count_apart_from_the_climbs_layout_1563():
    """23 Nov layout 1563: two walks to the foot held at a curtain used both climb goals."""
    from lite3_tiles.planner import from_tile_map
    kinds = {(0, 0): 'flat', (1, 0): 'flat', (2, 0): 'uneven', (3, 0): 'flat'}
    tm = tile_map(kinds)
    tm.stairs[(2, 0)] = 0
    m = Mission(tm, (0, 0), 0, None, ExecParams(), use_terrain_node=False)
    kind, edge = from_tile_map(tm)
    for k in range(3):
        assert m._climb_found_stairs(kind, edge), (k, m.log)
        assert m.ex.goal == (1, 0) and m.stairs_climbs == 0
    assert not m._climb_found_stairs(kind, edge)
    assert any('not reached in 3 walks' in ln for ln in m.log), m.log
    # from the foot: the climb, counted as before
    m2 = Mission(tm, (1, 0), 0, None, ExecParams(), use_terrain_node=False)
    assert m2._climb_found_stairs(kind, edge) and m2.ex.goal == (3, 0)
    assert m2.stairs_climbs == 1


def test_no_roller_dash_after_a_level_step_layout_1555():
    """23 Nov layout 1555: from a low tile over the roller, the dash pitched the body 37 deg."""
    from lite3_tiles.executor import Cross, ExecParams, Executor
    from lite3_tiles.planner import Step
    from lite3_tiles.tiles import TileGrid, TileInfo, TileMap
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    for t, k in (((0, 0), 'uneven'), ((1, 0), 'uneven'), ((2, 0), 'flat')):
        tm.tiles[t] = TileInfo(kind=k)
    tm.modules[(0, 0)] = ('flat', None)                # a low tile: identified flat, read uneven
    tm.modules[(1, 0)] = ('roller', 'v')
    ex = Executor(tm, (0, 0), 0, (2, 0), ExecParams(), use_terrain_node=True)
    ex.routine, ex.after = Cross((2.0, 0.0), 0.0), Step('forward', (2, 0), 0, 'flat')
    if ex.roller_speed_now is None:
        return                                          # (no roller speed in this config)
    assert ex.roller_no_dash
    tm.modules[(0, 0)] = None
    del tm.modules[(0, 0)]
    tm.tiles[(0, 0)].kind = 'flat'
    tm.__dict__.pop('low_seen', None)
    assert not ex.roller_no_dash, 'level floor before the roller: the dash as before'
