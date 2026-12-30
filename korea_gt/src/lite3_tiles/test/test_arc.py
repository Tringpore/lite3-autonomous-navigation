"""ArcCross (arc.py, ExecParams.ladder_arc, 19 Nov): geometry, tracking, stops, when it is used."""

import math

from lite3_tiles.arc import (ArcCross, ArcParams, ArcPath, door_offset, mask_clearance,
                             MAX_SPEED, path_clearance, rect_clearance, wall_points)
from lite3_tiles.executor import Cross, ExecObs, ExecParams, Executor, SideCross
from lite3_tiles.fake_robot import FakeRobot
from lite3_tiles.routines import DONE, FAILED, RUNNING
from lite3_tiles.tiles import edge_key, EdgeInfo, TileGrid, TileInfo, TileMap
import numpy as np
import pytest


def tile_map(kinds):
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    for t, k in kinds.items():
        tm.tiles[t] = TileInfo(kind=k)
    for a in kinds:
        for b in kinds:
            if abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1:
                tm.edges[edge_key(a, b)] = EdgeInfo('open')
    return tm


def arc_map(side=1, module=('ladder', 'v'), beyond='flat'):
    """Flat (0, 0), the ladder (1, 0), then (1, side); walls round them (the lab photo)."""
    tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven', (1, side): beyond})
    tm.tiles[(0, 0)].visited = True
    for a, b in (((1, 0), (2, 0)), ((1, 0), (1, -side)), ((0, 0), (0, side)),
                 ((0, 0), (0, -side)), ((0, 0), (-1, 0)), ((1, side), (0, side)),
                 ((1, side), (2, side)), ((1, side), (1, 2 * side))):
        tm.close_edge(a, b)
    if module is not None:
        tm.modules[(1, 0)] = module
    return tm


def obs(r, state='FLAT', **kw):
    o = r.obs()
    return ExecObs(o.t, o.x, o.y, o.yaw, o.rates_dps, node_state=state, **kw)


def run_arc(arc, r, limit=40.0, **kw):
    """Step an ArcCross on the fake robot (the rugged gait's walk-on once asked for)."""
    st, lats = RUNNING, []
    while r.t < limit and st == RUNNING:
        cmd, st = arc.step(obs(r, **kw))
        if arc.rugged_request:
            arc.rugged_request = False
            r.stop_carry = 0.8
        if arc.phase in ('ARC', 'END'):
            lx, ly = arc.path.local(r.x, r.y)
            lats.append(abs(arc.path.nearest(lx, ly)[1]))
        r.step(cmd)
    return st, lats


# ------------------------------------------------------------------ geometry

@pytest.mark.parametrize('side', [1, -1])
def test_the_path_lines_up_inside_and_ends_on_the_next_tiles_line(side):
    p = ArcParams()
    path = ArcPath((0.0, 0.0), 0.0, side, 1.0, p)
    assert path.ok
    x, y, yaw = path.world(*path.point(0.0))               # the line-up point
    assert (x, y, yaw) == pytest.approx((0.0, side * p.offset, 0.0))
    x, y, yaw = path.world(*path.point(path.l1))            # the circle starts ...
    assert x == pytest.approx(1.0 - p.radius) and y == pytest.approx(side * p.offset)
    assert x < 0.5                                          # ... before the ladder's edge
    x, y, yaw = path.world(*path.point(path.end))           # ... and ends on (1, side)'s line
    assert x == pytest.approx(1.0) and y == pytest.approx(side * (p.offset + p.radius))
    assert yaw == pytest.approx(side * math.pi / 2)
    assert 0.5 < abs(y) <= 0.5 + 0.15                       # within the tile hysteresis
    assert path.end == pytest.approx(path.l1 + p.radius * math.pi / 2)


@pytest.mark.parametrize('side', [1, -1])
def test_nearest_is_the_inverse_of_point(side):
    path = ArcPath((0.3, -0.2), math.radians(30), side, 1.0, ArcParams())
    for s in np.linspace(0.0, path.end + 0.2, 23):
        lx, ly, psi = path.point(s)
        s2, lat, psi2, kappa = path.nearest(lx, ly)
        assert s2 == pytest.approx(s, abs=1e-6) and lat == pytest.approx(0.0, abs=1e-6)
        assert psi2 == pytest.approx(psi, abs=1e-6)
        # 3 cm to the turn side of the path: + (local frame, either turn)
        n = (-math.sin(psi), math.cos(psi))
        assert path.nearest(lx + 0.03 * n[0], ly + 0.03 * n[1])[1] == pytest.approx(0.03,
                                                                                    abs=1e-6)
    x, y = path.world(*path.point(0.5)[:2])
    assert path.local(x, y) == pytest.approx(path.point(0.5)[:2])


def test_a_radius_too_large_for_the_tile_is_not_ok():
    assert not ArcPath((0.0, 0.0), 0.0, 1, 1.0, ArcParams(radius=1.2)).ok


@pytest.mark.parametrize('side', [1, -1])
def test_planned_clearance_to_the_inside_corner_post(side):
    tm = arc_map(side)
    way = (edge_key((0, 0), (1, 0)), edge_key((1, 0), (1, side)))
    walls = wall_points(tm, ((0, 0), (1, 0), (1, side)), through=way)
    p = ArcParams()
    clear = path_clearance(ArcPath((0.0, 0.0), 0.0, side, 1.0, p), walls, p)
    assert 0.17 <= clear <= 0.22, clear                     # the post at (0.5, +-0.5)
    # Lined up close to the inside edge, ending on the next tile's centre line: nearer.
    q = ArcParams(offset=0.20, radius=0.45)
    assert path_clearance(ArcPath((0.0, 0.0), 0.0, side, 1.0, q), walls, q) < clear - 0.05


def test_clearance_helpers():
    pts = np.array([[1.0, 0.0], [0.0, 0.5]])
    assert rect_clearance(0.0, 0.0, 0.0, 0.3, 0.2, pts) == pytest.approx(0.3)
    assert rect_clearance(0.0, 0.0, 0.0, 0.3, 0.2, np.zeros((0, 2))) == math.inf
    mask = np.zeros((50, 50), dtype=bool)
    mask[40, 25] = True                                     # a cell at x 1.62, y 1.02
    d = mask_clearance(mask, (0.0, 0.0), 0.04, 1.0, 1.0, 0.0, 0.3, 0.2)
    assert d == pytest.approx(0.32, abs=0.01)
    assert mask_clearance(mask, (0.0, 0.0), 0.04, 0.0, 0.0, 0.0, 0.3, 0.2) is None


def test_an_open_doorway_narrower_than_the_tile_has_no_posts():
    """20 Nov ARC2 / ARC2b: a full-width opening measured 0.68 / 0.44 m; open edges add nothing."""
    tm = arc_map(1)
    e = tm.edge((0, 0), (1, 0))
    e.gap, e.gap_xy = 0.44, (0.5, -0.02)
    pts = wall_points(tm, ((0, 0),))
    on = pts[(np.abs(pts[:, 0] - 0.5) < 1e-6) & (np.abs(pts[:, 1]) < 0.5 - 1e-6)]
    assert len(on) == 0, on


# ------------------------------------------------------------------ the routine

@pytest.mark.parametrize('side', [1, -1])
def test_lines_up_then_rugged_gait_then_follows_the_arc(side):
    path = ArcPath((0.0, 0.0), 0.0, side, 1.0, ArcParams())
    arc = ArcCross(path)
    r = FakeRobot(seed=4)
    gait, lined = 0, None
    st, lats = RUNNING, []
    while r.t < 40.0 and st == RUNNING:
        cmd, st = arc.step(obs(r))
        if arc.phase == 'GAIT' and lined is None:
            lined = (r.x, r.y, r.yaw)
        if arc.rugged_request:
            arc.rugged_request = False
            gait += 1
            r.stop_carry = 0.8
        if arc.phase == 'GAIT':
            assert cmd.is_zero()                            # still for the gait code
        if arc.phase in ('ARC', 'END'):
            lats.append(abs(path.nearest(*path.local(r.x, r.y))[1]))
            assert abs(cmd.vx) <= MAX_SPEED + 1e-9 and abs(cmd.wz) <= arc.p.wz_cap + 1e-9
        r.step(cmd)
    assert st == DONE, arc.log
    assert gait == 1
    assert lined[0] == pytest.approx(0.0, abs=0.08) and lined[1] == pytest.approx(
        side * 0.08, abs=0.035), lined                      # to the turn side, flat gait
    assert max(lats) <= 0.06, max(lats)
    assert abs(math.degrees(r.yaw) - side * 90) <= 8.0
    assert r.x == pytest.approx(1.0, abs=0.06)
    assert any('round in' in m for m in arc.log), arc.log


def test_the_flat_gait_arc_asks_for_the_rugged_gait_at_its_end():
    arc = ArcCross(ArcPath((0.0, 0.0), 0.0, 1, 1.0, ArcParams(gait='flat')))
    r = FakeRobot(seed=1)
    st, asked_at = RUNNING, None
    while r.t < 40.0 and st == RUNNING:
        cmd, st = arc.step(obs(r))
        if arc.rugged_request:
            arc.rugged_request = False
            asked_at = arc.path.nearest(*arc.path.local(r.x, r.y))[0]
        r.step(cmd)
    assert st == DONE and asked_at is not None and asked_at >= arc.path.end - 0.05


def test_the_speed_is_capped_on_the_circle_and_overall():
    arc = ArcCross(ArcPath((0.0, 0.0), 0.0, 1, 1.0, ArcParams(speed=0.6)))
    arc.phase, arc.arc_t0, arc.phase_t, arc.t0 = 'ARC', 0.0, 0.0, 0.0
    cmd, _, _, _ = arc._track(ExecObs(0.0, 0.0, 0.08, 0.0, (0, 0, 0)), min(0.6, MAX_SPEED))
    assert cmd.vx == pytest.approx(MAX_SPEED)
    lx, ly, _ = arc.path.point(arc.path.l1 + 0.2)          # on the circle
    x, y, yaw = arc.path.world(lx, ly, arc.path.point(arc.path.l1 + 0.2)[2])
    cmd, _, _, _ = arc._track(ExecObs(0.0, x, y, yaw, (0, 0, 0)), MAX_SPEED)
    assert cmd.vx == pytest.approx(0.35 * 0.55, abs=1e-6)  # max_wz x radius
    assert cmd.wz == pytest.approx(0.35, abs=1e-6)


def _on_the_arc(s=0.9, side=1, p=None):
    """Return an ArcCross in its ARC phase, and the pose s along its path."""
    arc = ArcCross(ArcPath((0.0, 0.0), 0.0, side, 1.0, p or ArcParams()))
    x, y, yaw = arc.path.world(*arc.path.point(s))
    arc.phase, arc.phase_t, arc.arc_t0, arc.t0 = 'ARC', 0.0, 0.0, 0.0
    return arc, x, y, yaw


def test_a_tilt_that_lasts_does_not_stop_the_arc():
    """20 Nov (the user): once the curve has started, nothing stops it but FAST-LIO jumping."""
    arc, x, y, yaw = _on_the_arc()
    for k in range(20):
        o = ExecObs(1.0 + 0.05 * k, x + 0.01 * k, y, yaw, (0, 0, 0), roll_deg=40.0,
                    pitch_deg=35.0, tilt_deg=45.0)
        cmd, st = arc.step(o)
        assert st == RUNNING and not cmd.is_zero(), arc.log


def test_jumping_odometry_holds_still_instead_of_stopping():
    """20 Nov review: one ignored jump (or FAST-LIO lost) holds the arc, never fails it."""
    arc, x, y, yaw = _on_the_arc()
    o = ExecObs(1.0, x, y, yaw, (0, 0, 0))
    o.odom_bad = True
    cmd, st = arc.step(o)
    assert st == RUNNING and cmd.is_zero() and not arc.fatal, arc.log
    assert any('holding still' in m for m in arc.log)


def test_steady_again_after_a_jump_moves_the_path_with_the_odometry():
    arc, x, y, yaw = _on_the_arc(s=0.6)
    arc.step(ExecObs(1.0, x, y, yaw, (0, 0, 0)))                  # a good pose
    o = ExecObs(1.1, x + 3.0, y - 2.0, yaw, (0, 0, 0))
    o.odom_bad = True
    assert arc.step(o)[0].is_zero()
    # steady again 0.4 m off and 10 deg turned, the robot not having moved: the same spot
    dx, dy, da = 0.4, -0.3, math.radians(10)
    cmd, st = arc.step(ExecObs(1.6, x + dx, y + dy, yaw + da, (0, 0, 0)))
    assert st == RUNNING and any('path moved with it' in m for m in arc.log), arc.log
    lx, ly = arc.path.local(x + dx, y + dy)
    s0, lat, _, _ = arc.path.nearest(lx, ly)
    assert abs(lat) < 0.01 and abs(s0 - 0.6) < 0.02, (s0, lat)  # where it was on the path
    assert abs(cmd.vy) < 0.03, cmd                                 # no lunge sideways


def test_the_time_limit_only_logs_and_a_stuck_arc_hands_over():
    arc, x, y, yaw = _on_the_arc(p=ArcParams(time_s=2.0))
    t, st = 1.0, RUNNING
    while st == RUNNING and t < 30.0:
        cmd, st = arc.step(ExecObs(t, x, y, yaw, (0, 0, 0)))  # stuck where it is
        t += 0.05
    assert any('not round in 2 s' in m and 'carrying on' in m for m in arc.log), arc.log
    assert st == DONE and not arc.fatal, arc.log              # handed over, not stopped
    assert any('no progress for 8 s' in m and 'handing over' in m for m in arc.log), arc.log
    assert t == pytest.approx(1.0 + arc.p.stall_s, abs=0.2)


def test_the_gait_wait_waits_for_calm_at_most_calm_extra_s():
    p = ArcParams()
    arc = ArcCross(ArcPath((0.0, 0.0), 0.0, 1, 1.0, p))
    arc.phase, arc.phase_t, arc.t0 = 'GAIT', 0.0, 0.0
    t = 0.0
    while t < p.gait_s + p.calm_extra_s + 0.5 and arc.phase == 'GAIT':
        arc.step(ExecObs(t, 0.0, 0.0, 0.0, (0.0, 30.0, 0.0)))     # rocking: never calm
        t += 0.05
    most = p.gait_s + p.calm_extra_s
    assert arc.phase == 'ARC' and most - 0.1 <= t <= most + 0.2, t
    arc = ArcCross(ArcPath((0.0, 0.0), 0.0, 1, 1.0, p))
    arc.phase, arc.phase_t, arc.t0 = 'GAIT', 0.0, 0.0
    t = 0.0
    while t < 5.0 and arc.phase == 'GAIT':
        arc.step(ExecObs(t, 0.0, 0.0, 0.0, (0.0, 0.0, 0.0)))      # still: on after gait_s
        t += 0.05
    assert arc.phase == 'ARC' and t <= p.gait_s + 0.15, t


def test_off_the_arc_walls_and_map_obstacles_do_not_stop_the_arc():
    arc, x, y, yaw = _on_the_arc(s=0.1)
    cmd, st = arc.step(ExecObs(1.0, x, y + 0.30, yaw, (0, 0, 0)))
    assert st == RUNNING and cmd.vy < 0, arc.log            # steered back, no stop
    arc, x, y, yaw = _on_the_arc()
    cmd, st = arc.step(ExecObs(1.0, x, y, yaw, (0, 0, 0), wall_m=0.0))
    assert st == RUNNING and not cmd.is_zero(), arc.log     # ARC2c: '0 cm from an obstacle'
    arc, x, y, yaw = _on_the_arc()
    walls = np.array([[x + 0.335 * math.cos(yaw), y + 0.335 * math.sin(yaw)]])
    arc.check = lambda: (False, 'a wall on the way (1-1)', walls)
    arc.walls = walls                                       # a known wall 3 cm off the nose
    cmd, st = arc.step(ExecObs(1.0, x, y, yaw, (0, 0, 0)))
    assert st == RUNNING and not cmd.is_zero(), arc.log


def test_no_slip_pause_on_the_curve():
    arc, x, y, yaw = _on_the_arc()
    arc.slip.slipping = lambda: 'rocking 200 deg/s'
    cmd, st = arc.step(ExecObs(1.0, x, y, yaw, (0, 0, 0)))
    assert st == RUNNING and not cmd.is_zero() and arc.holding_since is None, arc.log


def test_waits_for_the_way_out_to_be_seen_then_gives_up():
    arc = ArcCross(ArcPath((0.0, 0.0), 0.0, 1, 1.0, ArcParams(gait='flat')),
                   check=lambda: (None, 'the way out not seen open yet', np.zeros((0, 2))))
    r = FakeRobot(seed=2)
    st, moved = RUNNING, False
    while r.t < 30.0 and st == RUNNING:
        cmd, st = arc.step(obs(r))
        moved |= arc.phase == 'ARC'
        r.step(cmd)
    assert st == FAILED and not arc.fatal and not moved
    assert 'not seen open yet after' in arc.why, arc.log


# ------------------------------------------------------------------ when the executor uses it

def first_routine(tm, side=1, **kw):
    p = ExecParams(ladder_arc=kw.pop('arc', True), side_cross=kw.pop('side_cross', True),
                   **kw)
    p.side.cases = 'CD'
    ex = Executor(tm, (0, 0), 0, (1, side), p, use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    return ex


@pytest.mark.parametrize('side', [1, -1])
@pytest.mark.parametrize('slots,case', [('v', 'C'), ('u', 'D')])
def test_the_arc_for_an_identified_ladder_of_either_case_and_a_turn(side, slots, case):
    ex = first_routine(arc_map(side, ('ladder', slots)), side)
    assert isinstance(ex.routine, ArcCross), ex.log
    assert ex.routine.path.side == side
    turn = 'left' if side > 0 else 'right'
    assert any(f'ARC over (1, 0) (ladder case {case}) and {turn}' in m for m in ex.log), ex.log
    assert ex.after.tile == (1, 0) and ex.after.heading == (1 if side > 0 else 3)
    assert ex.keep_rugged
    o = ExecObs(0.1, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT')
    assert not ex.terrain_wanted(o)                         # pass-through, as SideCross


@pytest.mark.parametrize('module', [('blocks', None), ('ramps', None), ('flat', None), None])
def test_no_arc_onto_anything_but_an_identified_ladder(module):
    p = ExecParams(ladder_arc=True, side_cross=True)
    p.side.cases = 'CD'
    p.side.kind_wait_s = 0.0
    ex = Executor(arc_map(1, module), (0, 0), 0, (1, 1), p, use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert ex.routine is not None and not isinstance(ex.routine, ArcCross), ex.log


def test_no_arc_off_by_default_or_straight_on():
    ex = first_routine(arc_map(1), 1, arc=False)
    assert isinstance(ex.routine, SideCross), ex.log         # today's behaviour
    ex = first_routine(arc_map(1), 1, arc=False, side_cross=False)
    assert isinstance(ex.routine, Cross), ex.log
    tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat'})
    tm.modules[(1, 0)] = ('ladder', 'v')
    p = ExecParams(ladder_arc=True, side_cross=True, ladder_peek=False)   # (no ladder look)
    ex = Executor(tm, (0, 0), 0, (2, 0), p, use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert isinstance(ex.routine, Cross), ex.log            # straight over: CROSS as before
    assert ExecParams().ladder_arc is False


def test_the_arc_goes_through_an_opening_measured_narrow():
    """ARC2b: the opening onto the ladder measured 0.44 m (0 cm) refused the arc; now it goes."""
    tm = arc_map(1)
    e = tm.edge((0, 0), (1, 0))
    e.gap, e.gap_xy = 0.44, (0.5, -0.02)
    ex = first_routine(tm, 1)
    assert isinstance(ex.routine, ArcCross), ex.log
    assert not any('no ARC over' in m for m in ex.log), ex.log


def test_door_offset_keeps_the_body_inside_the_mapped_gap():
    p = ArcParams()                                       # offset 0.08, body 0.37 m wide
    for side in (1, -1):
        path = ArcPath((0.0, 0.0), 0.0, side, 1.0, p)
        # a 0.56 m doorway 3 cm off the line away from the turn side: its inside post 25 cm
        # in; the body's inside 18.5 cm + 3 cm margin from it: 3.5 cm, not 8
        assert door_offset(path, (0.5, -0.03 * side), 0.56, p) == pytest.approx(0.035)
        assert door_offset(path, (0.5, 0.05 * side), 0.56, p) == pytest.approx(0.08)
        assert door_offset(path, (0.5, -0.02 * side), 0.36, p) == pytest.approx(-0.02)


def test_with_door_lineup_the_arc_lines_up_within_a_doorway():
    """21 Nov sim_random seed 2: the 8 cm line-up into a 0.56 m doorway's post."""
    def offset(gap, on):
        tm = arc_map(1)
        e = tm.edge((0, 0), (1, 0))
        e.gap, e.gap_xy = gap, (0.5, -0.03)
        ex = first_routine(tm, 1)
        if on:
            ex.p.arc.door_lineup = True
            ex = Executor(tm, (0, 0), 0, (1, 1), ex.p, use_terrain_node=True)
            ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
        assert isinstance(ex.routine, ArcCross), ex.log
        return ex.routine.path.off, ex.log
    assert offset(0.56, False)[0] == pytest.approx(0.08)     # off (the default): as before
    off, log = offset(0.56, True)
    assert off == pytest.approx(0.035)
    assert any('arc through a 0.56 m doorway into (1, 0): line up +4 cm' in m for m in log), log
    assert offset(0.9, True)[0] == pytest.approx(0.08)      # not a doorway (door_max_gap)
    assert ArcParams().door_lineup is False


def test_no_arc_into_a_wall_or_without_a_way_on_after_the_turn():
    tm = arc_map(1)
    tm.close_edge((1, 0), (1, 1))
    tm.edges[edge_key((1, 0), (2, 0))] = EdgeInfo('open')  # the plan goes on straight
    tm.tiles[(2, 0)] = TileInfo(kind='flat')
    ex = first_routine(tm, 1)
    assert not isinstance(ex.routine, ArcCross), ex.log


@pytest.mark.parametrize('side', [1, -1])
def test_after_the_arc_the_terrain_node_walks_it_off_forward(side):
    tm = arc_map(side, beyond='uneven')
    p = ExecParams(ladder_arc=True, side_cross=True)
    p.side.cases = 'CD'
    ex = Executor(tm, (0, 0), 0, (1, side), p, use_terrain_node=True)
    r = FakeRobot(seed=3)
    state, gait = 'FLAT', 0
    while r.t < 60.0 and not ex.done_steps:
        o = obs(r, state, tilt_deg=3.0)
        cmd, st = ex.step(o)
        assert not ex.terrain_wanted(o) or not isinstance(ex.routine, ArcCross)
        if ex.take_rugged_request():
            gait += 1
            state = 'RUGGED_HOLD'
            r.stop_carry = 0.8
        r.step(cmd)
    assert gait == 1, ex.log
    assert ex.done_steps == ['ARC->(1, 0)'], (ex.done_steps, ex.log)
    assert ex.tile == (1, 0) and ex.heading == (1 if side > 0 else 3), ex.log
    assert ex.after_side and ex.keep_rugged
    assert tm.tiles[(1, 0)].visited and edge_key((0, 0), (1, 0)) in tm.passed
    ex.step(ExecObs(r.t, r.x, r.y, r.yaw, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD'))
    assert isinstance(ex.routine, Cross) and ex.routine.centring is False, ex.log


def test_an_arc_that_fails_before_the_ladder_is_not_tried_again_from_there():
    tm = arc_map(1)
    ex = first_routine(tm, 1)
    assert isinstance(ex.routine, ArcCross)
    ex.routine.check = lambda: (False, 'a wall on the way ((1, 0)-(1, 1))', np.zeros((0, 2)))
    ex.routine.phase, ex.routine.phase_t, ex.routine.t0 = 'GAIT', -10.0, -10.0
    cmd, st = ex.step(ExecObs(1.0, 0.0, 0.08, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert st == RUNNING and ex.routine is None and ((0, 0), (1, 0)) in ex.arc_refused, ex.log
    ex.step(ExecObs(1.1, 0.0, 0.08, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert isinstance(ex.routine, SideCross), ex.log
    assert any('an arc from here failed before' in m for m in ex.log), ex.log


def test_odometry_jumping_on_the_ladder_holds_the_mission_does_not_stop():
    ex = first_routine(arc_map(1), 1)
    a = ex.routine
    x, y, yaw = a.path.world(*a.path.point(0.9))
    a.phase, a.phase_t, a.arc_t0, a.t0 = 'ARC', 0.0, 0.0, 0.0
    o = ExecObs(1.0, x, y, yaw, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD')
    o.odom_bad = True                                       # 20 Nov review: holds, no stop
    cmd, st = ex.step(o)
    assert st == RUNNING and cmd.is_zero() and ex.status != FAILED, ex.log


def test_the_arc_waits_for_the_ladders_kind_before_choosing():
    tm = arc_map(1, module=None)
    p = ExecParams(ladder_arc=True)                          # side_cross off: still waits
    ex = Executor(tm, (0, 0), 0, (1, 1), p, use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert ex.routine is None and any('kind not known yet' in m for m in ex.log), ex.log
    tm.modules[(1, 0)] = ('ladder', 'u')
    ex.step(ExecObs(0.5, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='FLAT'))
    assert isinstance(ex.routine, ArcCross), ex.log


def test_the_mission_passes_the_arcs_rugged_request_on():
    from lite3_tiles.mission import Mission
    m = Mission(arc_map(1), (0, 0), 0, (1, 1), ExecParams(ladder_arc=True),
                use_terrain_node=True)
    m.ex.routine = ArcCross(ArcPath((0.0, 0.0), 0.0, 1, 1.0, ArcParams()))
    m.ex.routine.rugged_request = True
    assert m.take_rugged_request() is True and m.take_rugged_request() is False


@pytest.mark.parametrize('here, on, arc', [
    (('flat', None), True, True),     # held rugged on a tile identified flat: the arc
    (None, True, False),              # not identified: as before (no arc from a hold)
    (('flat', None), False, False)])  # stop_on_low_goal off: as before
def test_the_arc_from_the_rugged_hold_on_a_low_flat_tile(here, on, arc):
    """21 Nov, the low floor: the CROSS stopped on the low tile before the ladder (rugged)."""
    tm = arc_map(1)
    if here is not None:
        tm.modules[(0, 0)] = here
    p = ExecParams(ladder_arc=True, side_cross=True, stop_on_low_goal=on)
    p.side.cases = 'CD'
    ex = Executor(tm, (0, 0), 0, (1, 1), p, use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD'))
    assert isinstance(ex.routine, ArcCross) is arc, ex.log


@pytest.mark.parametrize('module, flag, state, arc', [
    (('ramps', None), True, 'RUGGED_HOLD', True),    # course 2: the slopes, then the ladder
    (('blocks', None), True, 'CROSSING', True),
    (('ramps', None), False, 'RUGGED_HOLD', False),  # off: no arc from a module
    (('stairs', None), True, 'RUGGED_HOLD', False),  # never from the stairs
    (('ladder', 'v'), True, 'RUGGED_HOLD', False)])  # never from a ladder
def test_the_arc_from_a_module_only_with_arc_from_module(module, flag, state, arc):
    """21 Nov, course 2 (V57): slopes at (1, 0), then the ladder and a turn."""
    tm = arc_map(1)
    tm.tiles[(0, 0)].kind = 'uneven'
    tm.modules[(0, 0)] = module
    p = ExecParams(ladder_arc=True, side_cross=True, arc_from_module=flag)
    p.side.cases = 'CD'
    ex = Executor(tm, (0, 0), 0, (1, 1), p, use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1), node_state=state))
    assert isinstance(ex.routine, ArcCross) is arc, ex.log
    assert any('arc_from_module' in m for m in ex.log) is arc, ex.log
    assert ExecParams().arc_from_module is True          # on by default since 21 Nov
