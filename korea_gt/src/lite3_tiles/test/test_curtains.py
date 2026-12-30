"""Curtain checks, the slow walk through a curtain, map freezes (curtains.py, 8 Nov)."""

import math

from lite3_tiles.curtains import (candidate_walls, CheckCurtain, CurtainParams, MapFreeze,
                                  wall_at_bearing)
from lite3_tiles.executor import ExecObs, ExecParams, Executor
from lite3_tiles.mission import Mission
from lite3_tiles.routines import DONE, RUNNING, Walk
from lite3_tiles.tiles import edge_key, EdgeInfo, TileGrid, TileInfo, TileMap
import pytest


def room(walls=(), kinds=None, visited=((0, 0),)):
    """Tiles (0..2, -1..1) flat, all edges open except `walls`."""
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    kinds = kinds or {(i, j): 'flat' for i in range(3) for j in range(-1, 2)}
    for t, k in kinds.items():
        tm.tiles[t] = TileInfo(kind=k, visited=t in visited)
    for a in kinds:
        for b in kinds:
            if abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1:
                k = edge_key(a, b)
                tm.edges[k] = EdgeInfo('wall' if k in {edge_key(*w) for w in walls} else 'open')
    return tm


def o(t, x=0.0, y=0.0, yaw=0.0, state='FLAT'):
    return ExecObs(t, x, y, yaw, (0.5, 0.5, 0.2), node_state=state)


def test_candidates_are_unchecked_walls_in_view_bordering_unvisited_tiles():
    tm = room(walls=[((0, 0), (1, 0)), ((0, 0), (0, 1)), ((0, -1), (0, 0))])
    assert candidate_walls(tm, 0.0, 0.0, 0.0) == [edge_key((0, 0), (1, 0))], 'ahead only'
    assert edge_key((0, 0), (0, 1)) in candidate_walls(tm, 0.0, 0.0, math.pi / 2)
    tm.edges[edge_key((0, 0), (1, 0))].checked = True
    assert candidate_walls(tm, 0.0, 0.0, 0.0) == []
    tm.tiles[(0, 1)].visited = True
    tm.tiles[(0, 0)].visited = True
    assert candidate_walls(tm, 0.0, 0.0, math.pi / 2) == [], 'both sides visited: no need'


def test_a_wall_behind_another_wall_is_not_in_view():
    tm = room(walls=[((0, 0), (1, 0)), ((1, 0), (2, 0))])
    assert candidate_walls(tm, 0.0, 0.0, 0.0) == [edge_key((0, 0), (1, 0))]


def test_unseen_edge_with_a_wall_in_view_is_a_candidate_too():
    tm = room()
    tm.edges[edge_key((0, 0), (1, 0))] = EdgeInfo('unknown', blocked=0.6)
    assert candidate_walls(tm, 0.0, 0.0, 0.0) == [edge_key((0, 0), (1, 0))]


def test_bearing_hits_the_first_wall():
    tm = room(walls=[((1, 0), (2, 0)), ((1, 1), (2, 1))])
    assert wall_at_bearing(tm, 0.0, 0.0, 0.0, 0.0) == edge_key((1, 0), (2, 0))
    assert wall_at_bearing(tm, 0.0, 0.0, 0.0, math.atan2(1.0, 1.5)) == edge_key((1, 1), (2, 1))
    assert wall_at_bearing(tm, 0.0, 0.0, 0.0, math.pi) is None


def test_detection_never_passes_through_an_unseen_curtain_to_the_wall_behind():
    tm = room(walls=[((1, 0), (2, 0))])
    tm.edges[edge_key((0, 0), (1, 0))] = EdgeInfo('unknown', blocked=0.7)   # the curtain
    c = CheckCurtain([edge_key((1, 0), (2, 0))])
    c.step(o(0.0))
    c.step(o(0.6))
    c.give([(0.0, 0.9)])
    c.step(o(0.7))
    c.apply(tm, 0.7)
    assert tm.edge((1, 0), (2, 0)).state == 'wall', 'the wall behind stays a wall'


def test_a_known_curtain_hides_the_wall_behind_it_even_once_walked_through():
    tm = room(walls=[((1, 0), (2, 0))], visited=((0, 0), (1, 0)))
    tm.set_curtain(edge_key((0, 0), (1, 0)))
    tm.passed.add(edge_key((0, 0), (1, 0)))
    assert candidate_walls(tm, 0.0, 0.0, 0.0) == []
    assert wall_at_bearing(tm, 0.0, 0.0, 0.0, 0.0, first=True) == edge_key((0, 0), (1, 0))


def test_check_asks_once_then_marks_curtain_and_checked_walls():
    tm = room(walls=[((0, 0), (1, 0)), ((1, 1), (2, 1))])
    walls = [edge_key((0, 0), (1, 0)), edge_key((1, 1), (2, 1))]
    c = CheckCurtain(walls)
    _, st = c.step(o(0.0))
    assert st == RUNNING and c.request is None, 'settles before the photo'
    c.step(o(0.6))
    assert c.request == set(walls)
    c.give([(0.0, 0.9)])                                # straight ahead: the first wall
    _, st = c.step(o(0.7))
    assert st == DONE and c.request is None
    notes = c.apply(tm, 0.7)
    assert tm.edge((0, 0), (1, 0)).state == 'curtain' and tm.edge((0, 0), (1, 0)).fixed
    assert tm.edge((1, 1), (2, 1)).state == 'wall' and tm.edge((1, 1), (2, 1)).checked
    assert any('curtain' in n for n in notes)


def _check(tm, walls, detections, pose=(0.0, 0.0, 0.0)):
    """Run one CheckCurtain from `pose` with `detections`; returns its notes."""
    c = CheckCurtain(walls)
    c.step(o(0.0, *pose))
    c.step(o(0.6, *pose))
    c.give(detections)
    c.step(o(0.7, *pose))
    return c.apply(tm, 0.7)


def test_a_curtain_further_off_is_not_pinned_to_a_nearer_wall():
    # 21 Nov C12: the only wall asked about was the unread edge straight ahead (0.5 m); the
    # curtain hung 1.0-1.18 m off to the right, on the side of the tile behind it. The -17 deg
    # ray crosses the near edge first (at 0.52 m): by bearing alone that edge became the
    # 'curtain' and the robot slow-walked an open edge, the real curtain staying a wall.
    near, real = edge_key((0, 0), (1, 0)), edge_key((1, -1), (1, 0))
    tm = room(walls=[((1, -1), (1, 0))])
    tm.edges[near] = EdgeInfo('unknown', blocked=0.6)
    notes = _check(tm, [near], [(math.radians(-17.33), 0.902, 1.18),
                                (math.radians(-23.09), 0.892, 1.00)])
    assert tm.edge((0, 0), (1, 0)).state == 'unknown', 'the near edge is not the curtain'
    assert not tm.edge((0, 0), (1, 0)).checked, 'pointed at, wrong range: may be asked again'
    assert tm.edge((1, -1), (1, 0)).state == 'wall' and not tm.edges[real].checked, \
        'the real curtain was not asked about: checked again from closer'
    assert sum('not it' in n for n in notes) == 2, notes
    # Without a range (an older detector), the first wall as before:
    tm2 = room(walls=[((1, -1), (1, 0))])
    tm2.edges[near] = EdgeInfo('unknown', blocked=0.6)
    _check(tm2, [near], [(math.radians(-17.33), 0.902)])
    assert tm2.edge((0, 0), (1, 0)).state == 'curtain'


def test_a_curtain_at_the_range_of_its_wall_is_pinned_to_it():
    # 21 Nov C11: the curtain on the edge 0.5 m ahead, two panels at -8.5 and +15 deg,
    # 0.58 and 0.61 m (the ray meets the edge at 0.51 and 0.52 m).
    tm = room(walls=[((0, 0), (1, 0))])
    dets = [(math.radians(-8.5), 0.896, 0.58), (math.radians(14.95), 0.847, 0.61)]
    notes = _check(tm, [edge_key((0, 0), (1, 0))], dets)
    assert tm.edge((0, 0), (1, 0)).state == 'curtain', notes
    # A detection much nearer than the wall (1.5 m ahead) is not that wall either:
    tm3 = room(walls=[((1, 0), (2, 0))])
    _check(tm3, [edge_key((1, 0), (2, 0))], [(0.0, 0.9, 0.6)])
    assert tm3.edge((1, 0), (2, 0)).state == 'wall'
    # A range of None (depth gave none) is treated as no range:
    tm4 = room(walls=[((0, 0), (1, 0))])
    _check(tm4, [edge_key((0, 0), (1, 0))], [(0.0, 0.9, None)])
    assert tm4.edge((0, 0), (1, 0)).state == 'curtain'


def test_low_confidence_or_no_answer_changes_nothing():
    tm = room(walls=[((0, 0), (1, 0))])
    c = CheckCurtain([edge_key((0, 0), (1, 0))])
    c.step(o(0.0))
    c.step(o(0.6))
    c.give([(0.0, 0.3)])
    c.step(o(0.7))
    c.apply(tm, 0.7)
    assert tm.edge((0, 0), (1, 0)).state == 'wall'
    c2 = CheckCurtain([edge_key((0, 0), (1, 1))], CurtainParams(timeout_s=1.0))
    c2.step(o(0.0))
    c2.step(o(0.6))
    _, st = c2.step(o(2.0))
    assert st == DONE and not c2.walls, 'timed out: nothing marked checked'


def test_executor_checks_after_a_step_and_walks_slowly_through_a_curtain():
    tm = room(walls=[((0, 0), (1, 0))])
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(curtain_checks=True))
    ex.step(o(0.0))
    assert ex.routine.name == 'CHECK'
    ex.step(o(0.6))
    assert ex.curtain_request == {edge_key((0, 0), (1, 0))}
    ex.curtain_result([(0.0, 0.9)])
    ex.step(o(0.7))
    assert tm.edge((0, 0), (1, 0)).state == 'curtain'
    ex.step(o(0.8))
    # (23 Nov, the user: always in the rugged gait first, both sides flat too)
    assert ex.routine is None and any('always rugged through a curtain' in m
                                      for m in ex.log), ex.log
    t = 0.85
    while ex.routine is None and t < 4.0:
        ex.step(o(t, state='RUGGED_HOLD'))
        t += 0.05
    r = ex.routine
    assert isinstance(r, Walk) and r.p.speed == ex.p.curtain.speed == 0.24 and r.freeze_map
    assert not ex.terrain_wanted(o(t)), 'the terrain node would stop at the curtain'


def test_closed_in_start_goes_to_check_the_walls_before_giving_up():
    tm = room(walls=[((0, 0), (1, 0)), ((0, 0), (0, 1)), ((0, -1), (0, 0))],
              kinds={(0, 0): 'flat', (1, 0): 'flat', (0, 1): 'flat', (0, -1): 'flat'})
    for t in ((1, 0), (0, 1), (0, -1)):
        tm.tiles[t].kind = 'unknown'
    tm.close_edge((0, 0), (-1, 0))                     # the virtual wall behind the start
    m = Mission(tm, (0, 0), 0, None, ExecParams(curtain_checks=True))
    assert m.status == RUNNING and m.looking and m.ex.face is not None, m.log


def test_freeze_for_routines_tilt_and_rocking_then_protects_the_map():
    tm = room()
    f = MapFreeze()
    walk = Walk((1.0, 0.0), 0.0)
    assert not f.update(0.0, 2.0, (5, 5, 5), walk, tm)
    walk.freeze_map, walk.freeze_why = True, 'through a curtain'
    assert f.update(0.1, 2.0, (5, 5, 5), walk, tm)
    assert f.update(1.0, 2.0, (5, 5, 5), None, tm), 'after_s more'
    assert f.update(1.2, 2.0, (5, 5, 5), None, tm) and f.curtain_done, \
        'out from under a curtain: clear the height map, wait for a map made after it'
    assert not f.update(2.3, 2.0, (5, 5, 5), None, tm)
    assert tm.protect_until > 2.3 and (0, 0) in tm.protected[0]
    assert f.update(3.0, 15.0, (5, 5, 5), None, tm), 'tilted'
    assert f.update(5.0, 2.0, (5, 120.0, 5), None, tm), 'rocking'


def test_visited_tile_never_blocked_and_walked_edge_never_a_wall():
    import numpy as np
    from lite3_tiles.tiles import ClassGrid, OBSTACLE
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    tm.tiles[(1, 0)] = TileInfo(kind='flat', visited=True)
    tm.passed.add(edge_key((1, 0), (2, 0)))
    data = np.full((100, 100), OBSTACLE)              # junk everywhere
    tm.update(ClassGrid(data, (-2.0, -2.0), 0.04), 0.0, (0.0, 0.0))
    assert tm.tile((1, 0)).kind == 'uneven'
    assert tm.edge((1, 0), (2, 0)).state != 'wall'


def test_a_wall_seen_through_an_open_doorway_is_in_view():
    tm = room(walls=[((1, 0), (2, 0))])
    tm.edges[edge_key((0, 0), (1, 0))] = EdgeInfo('open', gap=1.0, gap_xy=(0.5, 0.0))
    assert wall_at_bearing(tm, 0.0, 0.0, 0.0, 0.0, first=True) == edge_key((1, 0), (2, 0))
    assert candidate_walls(tm, 0.0, 0.0, 0.0) == [edge_key((1, 0), (2, 0))]
    tm.edges[edge_key((0, 0), (1, 0))].solid = True        # a curtain read open: not past it
    assert wall_at_bearing(tm, 0.0, 0.0, 0.0, 0.0, first=True) == edge_key((0, 0), (1, 0))
    tm.edges[edge_key((0, 0), (1, 0))] = EdgeInfo('open', gap=0.4, gap_xy=(0.5, 0.4))
    assert wall_at_bearing(tm, 0.0, 0.0, 0.0, 0.0, first=True) == edge_key((0, 0), (1, 0)), \
        'the ray misses the gap'


def test_only_walls_between_flat_tiles_are_checked_with_flat_only():
    # 17 Nov, the user: the tiles each side of a curtain are always flat (flat_only). 22 Nov,
    # the user: not necessarily: flat_only off by default, a module's edge is asked too.
    walls = [((0, 0), (1, 0))]
    tm = room(walls=walls)
    flat = CurtainParams(flat_only=True)
    assert candidate_walls(tm, 0.0, 0.0, 0.0, flat) == [edge_key((0, 0), (1, 0))]
    tm.tiles[(1, 0)].kind = 'uneven'
    assert candidate_walls(tm, 0.0, 0.0, 0.0, flat) == [], 'a module beyond: not a curtain'
    assert candidate_walls(tm, 0.0, 0.0, 0.0) == [edge_key((0, 0), (1, 0))], 'default: asked'
    tm.modules[(1, 0)] = ('flat', None)                 # the identifier: a low flat tile
    assert candidate_walls(tm, 0.0, 0.0, 0.0, flat) == [edge_key((0, 0), (1, 0))]
    tm.modules[(0, 0)] = ('ladder', 'v')                # standing on a module: no
    assert candidate_walls(tm, 0.0, 0.0, 0.0, flat) == []
    assert candidate_walls(tm, 0.0, 0.0, 0.0) == [edge_key((0, 0), (1, 0))]


def _run_z(f, tm, zs, dt=0.05, climbing=False):
    """Feed (t, z) at 20 Hz; returns the ticks frozen and when the clear was asked."""
    frozen, cleared_at = [], None
    for k, z in enumerate(zs):
        t = k * dt
        fr = f.update(t, 2.0, (5, 5, 5), None, tm, z=z, climbing=climbing)
        frozen.append(fr)
        if f.curtain_done and cleared_at is None:
            cleared_at = t
    return frozen, cleared_at


def test_an_odometry_height_jump_freezes_then_clears_the_height_map():
    # 17 Nov C2: turning on the slope, FAST-LIO's z rose 43 cm in 1.5 s and fell back.
    tm = room()
    f = MapFreeze()
    # Up 43 cm in 0.75 s (C2: 21 cm in 0.3 s at its fastest), back down in 1.5 s.
    zs = [0.0] * 20 + [0.43 * k / 15 for k in range(15)] + \
        [0.43 - 0.43 * k / 30 for k in range(30)] + [0.0] * 100
    frozen, cleared_at = _run_z(f, tm, zs)
    assert not any(frozen[:20])
    assert all(frozen[28:65]), 'frozen through the jump and the fall back'
    assert cleared_at is not None and f.clear_why == 'an odometry height jump'
    assert cleared_at >= 65 * 0.05 + f.p.z_steady_s * 0.9, 'only once z is steady'
    assert not frozen[-1], 'live again'
    assert any('odometry height jump' in x for x in f.log), f.log
    # 21 Nov V50: walls read in the protect window after that clear are doubted (Mission
    # re-reads them once before the run ends), not after a freeze for rocking.
    live = len(frozen) - 1 - frozen[::-1].index(True) + 1      # the first tick live again
    assert abs(tm.doubt_until - (live * 0.05 + f.p.protect_s)) < 1e-6, tm.doubt_until
    tm2 = room()
    f2 = MapFreeze()
    for k in range(60):
        f2.update(k * 0.05, 2.0, (200 if k < 20 else 5, 5, 5), None, tm2)
    assert tm2.doubt_until == -math.inf, 'a rocking freeze: no doubt'


def test_no_height_freeze_walking_up_a_slope_or_climbing():
    tm = room()
    slope = [0.27 * min(1.0, k / 40) for k in range(80)]       # 0.27 m over 2 s
    slope = [z + 0.03 * (-1) ** k for k, z in enumerate(slope)]  # + the gait's wobble
    frozen, cleared_at = _run_z(MapFreeze(), tm, slope)
    assert not any(frozen) and cleared_at is None
    stairs = [0.17 * k / 10 for k in range(60)]                 # fast rise, but climbing
    frozen, cleared_at = _run_z(MapFreeze(), tm, stairs, climbing=True)
    assert not any(frozen) and cleared_at is None
    frozen, _ = _run_z(MapFreeze(), tm, [None] * 40)            # no odometry z: nothing
    assert not any(frozen)


def _step_down(depth=0.14, bounce=0.04):
    """Return z while stepping down `depth` with the gait's bounce (D1, the low floor)."""
    zs = [0.0] * 40 + [-depth * k / 6 for k in range(6)]
    zs += [-depth - bounce * (-1) ** k for k in range(10)] + [-depth] * 80
    return zs


def test_a_real_step_down_seen_ahead_is_not_a_height_jump():
    # 18 Nov D1: into the ladder's low bed and onto the low floor tile before the curtain,
    # z fell over z_jump_m; each time the height map was cleared within 3 m.
    tm = room()
    f = MapFreeze()
    f.note_step(1.0, -0.14)                    # the step detector: 'down -14 cm at 0.57 m'
    frozen, cleared_at = _run_z(f, tm, _step_down())
    assert not any(frozen) and cleared_at is None, f.log
    assert any('not a height jump' in x for x in f.log), f.log


def test_a_step_down_not_seen_ahead_still_freezes():
    tm = room()
    frozen, cleared_at = _run_z(MapFreeze(), tm, _step_down())
    assert any(frozen) and cleared_at is not None


@pytest.mark.parametrize('why', ['old', 'up', 'size', 'odom_bad'])
def test_a_step_seen_ahead_explains_only_a_matching_change(why):
    tm = room()
    f = MapFreeze()
    t_step = {'old': -9.0}.get(why, 1.0)        # 'old': seen 11 s before the drop
    f.note_step(t_step, {'up': 0.14, 'size': -0.14}.get(why, -0.14))
    f.odom_bad = why == 'odom_bad'
    zs = _step_down(depth=0.45 if why == 'size' else 0.14)   # 'size': a 45 cm 'step'
    frozen, cleared_at = _run_z(f, tm, zs)
    assert any(frozen) and cleared_at is not None, (why, f.log)


def test_fastlio_glitch_after_a_real_step_still_freezes():
    """D1 43.7 s: 1.5 s after the real drop, z swung +40 cm in the slip (FAST-LIO)."""
    tm = room()
    f = MapFreeze()
    f.note_step(1.0, -0.10)
    zs = _step_down(0.12)[:70] + [-0.12 + 0.40 * k / 8 for k in range(8)] + \
        [0.28 - 0.40 * k / 20 for k in range(20)] + [-0.12] * 80
    frozen, cleared_at = _run_z(f, tm, zs)
    assert not any(frozen[:60]), 'the real step: no freeze'
    assert any(frozen[70:100]) and cleared_at is not None, f.log


def test_rocking_after_a_height_jump_still_clears_the_height_map():
    # The clear went by the last freeze reason: rocking (> rate_dps, every step on a module)
    # in the second after the jump settled replaced 'odometry height jump' and the junk drawn
    # too high stayed in the height map.
    tm = room()
    f = MapFreeze()
    zs = [0.0] * 20 + [0.43 * k / 15 for k in range(15)] + \
        [0.43 - 0.43 * k / 30 for k in range(30)] + [0.0] * 100
    cleared_at = None
    for k, z in enumerate(zs):
        t = k * 0.05
        rock = 66 <= k < 100 and k % 6 == 0          # a few rocking ticks after the jump
        f.update(t, 0.0, (120.0 if rock else 5.0, 5.0, 5.0), None, tm, z=z)
        if f.curtain_done and cleared_at is None:
            cleared_at = t
    assert cleared_at is not None and f.clear_why == 'an odometry height jump', f.log


def test_the_start_tiles_walls_are_never_curtains_and_its_room_never_photographed():
    """22 Nov, the user: the start tile's walls no curtains; a room that needs no photos."""
    tm = room(walls=[((0, 0), (0, 1)), ((0, -1), (0, 0))],
              kinds={(0, 0): 'flat', (1, 0): 'flat', (0, 1): 'flat', (0, -1): 'flat'})
    tm.close_start(start_room=False, close_behind=True)
    for n in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        assert edge_key((0, 0), n) in tm.not_curtains
    m = Mission(tm, (0, 0), 0, None, ExecParams(curtain_checks=True))
    assert (0, 0) in m.room_done
    assert m._curtain_sides(edge_key((0, 0), (0, 1))) is None


def test_a_z_jump_standing_still_is_not_the_step_seen_ahead_f2():
    """22 Nov F2 / F19: FAST-LIO z +30 cm with the robot still: 'the step seen ahead', no clear."""
    from lite3_tiles.curtains import MapFreeze
    tm = room()
    f = MapFreeze()
    for k in range(20):                         # still, a 12 cm step seen ahead
        t = 0.1 * k
        f.note_step(t, 0.17)
        f.update(t, 1.0, (1, 1, 1), None, tm, z=0.0, xy=(0.0, 0.0))
    f.update(2.05, 1.0, (1, 1, 1), None, tm, z=0.18, xy=(0.0, 0.0))
    assert f.z_jump, f.log                      # a height jump, not that step
    g = MapFreeze()
    for k in range(20):                         # walking onto it: the same z change is the step
        t = 0.1 * k
        g.note_step(t, 0.17)
        g.update(t, 1.0, (1, 1, 1), None, tm, z=0.0, xy=(0.02 * k, 0.0))
    g.update(2.05, 1.0, (1, 1, 1), None, tm, z=0.18, xy=(0.42, 0.0))
    assert not g.z_jump and any('not a height jump' in m for m in g.log), g.log


def _free_photo(tm, key, x, yaw, answer=()):
    """Take a free photo (confirm) of `key` from (x, 0, yaw), answered with `answer`."""
    c = CheckCurtain([key], confirm=True, tm=tm)
    t, st = 0.0, RUNNING
    c.start(o(t, x=x, yaw=yaw))
    while st == RUNNING and t < 10.0:
        if c.request is not None:
            c.give(list(answer))
        _, st = c.step(o(t, x=x, yaw=yaw))
        t += 0.05
    c.apply(tm, t)
    return c


def test_a_wall_half_in_the_picture_is_in_view_but_its_miss_does_not_count_r2():
    """23 Nov curtain review (R2b): the middle alone was the view test."""
    from lite3_tiles.curtains import view_points
    tm = room(walls=[((0, 0), (1, 0))])
    key = edge_key((0, 0), (1, 0))
    p = CurtainParams()
    yaw = math.radians(-30.0)
    cx, cy = -0.15 + 0.25 * math.cos(yaw), 0.25 * math.sin(yaw)     # the camera
    bearing_mid = math.degrees(math.atan2(-cy, 0.5 - cx)) - math.degrees(yaw)
    assert bearing_mid > p.fov_deg, 'the middle out of the field'
    n = view_points(tm, key, cx, cy, yaw, p)
    assert p.view_min <= n < p.view_miss_min, n
    assert key in candidate_walls(tm, -0.15, 0.0, yaw), 'in view: asked'
    _free_photo(tm, key, -0.15, yaw)
    assert not tm.curtain_free_asks.get(key), 'a corner of it: the miss not counted'
    _free_photo(tm, key, -0.5, 0.0)
    assert tm.curtain_free_asks.get(key) == 1.0, 'straight on: counted'


def test_a_turn_round_on_floor_stops_half_way_for_a_wall_in_view_there_r5():
    """23 Nov curtain review (R5): the 180 deg turn swept past a wall no photo saw."""
    from lite3_tiles.curtains import curtain_sides
    from lite3_tiles.routines import Turn

    def first_turn(walls):
        tm = room(walls=walls, visited=((0, 0), (1, 0)))
        ex = Executor(tm, (1, 0), 0, (0, 0), ExecParams(curtain_checks=True))
        ex.curtain_sides = lambda k: curtain_sides(tm, k)
        ex.step(o(0.0, x=1.0))
        assert isinstance(ex.routine, Turn), ex.log
        return ex, abs(math.degrees(ex.routine.goal))
    ex, deg = first_turn([((1, 0), (1, 1)), ((1, 0), (1, -1))])
    assert any('half way first' in ln for ln in ex.log), ex.log
    assert abs(deg - 90.0) < 1.0, deg
    ex, deg = first_turn([])
    assert not any('half way first' in ln for ln in ex.log), 'no wall there: one turn'
    assert abs(deg - 180.0) < 1.0, deg


def test_a_free_photo_on_arrival_before_the_face_turn_r6():
    """23 Nov curtain review (R6): the walls in view on arrival were never asked."""
    from lite3_tiles.curtains import curtain_sides
    tm = room(walls=[((1, 0), (2, 0))], visited=((0, 0), (1, 0)))
    tm.tiles.pop((2, 0))                            # unseen behind the wall
    ex = Executor(tm, (1, 0), 0, (1, 0), ExecParams(curtain_checks=True), face=2)
    ex.curtain_sides = lambda k: curtain_sides(tm, k)
    ex.step(o(0.0, x=1.0))
    assert ex.routine is not None and ex.routine.name == 'CHECK', ex.log
    assert edge_key((1, 0), (2, 0)) in ex.routine.walls
    t = 0.05
    while ex.routine is not None and ex.routine.name == 'CHECK' and t < 10.0:
        if ex.curtain_request is not None:
            ex.curtain_result([])
        ex.step(o(t, x=1.0))
        t += 0.05
    ex.step(o(t, x=1.0))
    assert ex.routine is not None and ex.routine.name == 'TURN', ex.log


def test_the_half_way_stop_only_on_the_turns_own_way_r5():
    """Layout run 1563: off the grid after the room photos, the 180 deg turn went the other way."""
    from lite3_tiles.curtains import curtain_sides
    tm = room(walls=[((1, 0), (1, 1)), ((1, 0), (1, -1))], visited=((0, 0), (1, 0)))
    ex = Executor(tm, (1, 0), 0, (0, 0), ExecParams(curtain_checks=True))
    ex.curtain_sides = lambda k: curtain_sides(tm, k)
    assert ex._mid_turn_photo(o(0.0, x=1.0, yaw=0.1), 1, 2), 'left, then on to behind'
    assert not ex._mid_turn_photo(o(0.0, x=1.0, yaw=-0.5), 1, 2), \
        'the shorter way to behind is to the right: left is not on the way'
