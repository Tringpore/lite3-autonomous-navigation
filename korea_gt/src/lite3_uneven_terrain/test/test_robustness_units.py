"""
Fast checks of the robustness changes made after the manual_1 bag (6 Nov).

    classifier   region height from the interior, stairs = tread + flat step,
                 floor = level nearest the feet, deep holes are obstacles
    memory       cells under the robot keep their class after the map forgets them
    crossing     walls ahead stop the walk and hand the turn to the planner,
                 stuck and tip-over aborts, the gait settle on roll/pitch rate
    planning     lanes keep off walls, never shift far, are scored as deep as
                 the module
"""

import math

from lite3_uneven_terrain.alignment import plan_entry
from lite3_uneven_terrain.common import (Cmd, FOOT_FLAT, FOOT_ROUGH, FOOT_UNEVEN,
                                         FOOT_UNKNOWN, State, TerrainClass)
from lite3_uneven_terrain.geometry import make_transform
from lite3_uneven_terrain.imu_monitor import ImuMonitor, ImuStats
from lite3_uneven_terrain.map_input import MapSnapshot
from lite3_uneven_terrain.memory import MEM_ELIGIBLE, MEM_STAIRS, TerrainMemory
from lite3_uneven_terrain.params import Params, validate_params
from lite3_uneven_terrain.pipeline import UnevenTerrainPipeline
from lite3_uneven_terrain.terrain_classifier import (corridor_scan, estimate_ground,
                                                     interior_mask, is_step, stairs_platform)
import numpy as np
import pytest
from test_state_machine import drive_to_crossing, Driver, FLAT4, FWD, level_imu, PLAN

from conftest import analyze, box_patch, features_of, make_map, RES  # noqa: I100


# ===================================================================== classifier
def _blocks(x0=1.0, x1=1.8, half=0.42, seed=0):
    tops = np.random.default_rng(seed).uniform(0.01, 0.10, size=(40, 40))

    def fn(x, y):
        i = np.clip(np.floor((x - x0) / 0.12).astype(int), 0, 39)
        j = np.clip(np.floor((y + half) / 0.12).astype(int), 0, 39)
        inside = (x >= x0) & (x < x1) & (np.abs(y) < half)
        return np.where(inside, tops[i, j], 0.0)
    return fn


def test_wall_foot_does_not_make_the_module_too_high():
    """manual_1: a wall the mapper half saw reads 21-25 cm at its foot, next to the module."""
    blocks = _blocks()

    def fn(x, y):
        h = blocks(x, y)
        foot = (np.abs(y - 0.46) < 0.02) & (x > 0.95) & (x < 1.85)   # partly seen wall foot
        wall = (np.abs(y - 0.50) < 0.02) & (x > 0.95) & (x < 1.85)
        return np.where(wall, 0.40, np.where(foot, 0.245, h))
    p = Params()
    a = analyze(make_map(fn, p), 0.0, p)
    hit = corridor_scan(a, make_map(fn, p).geometry, (0.5, 0.0), (1.0, 0.0), 1.2, 0.3)
    assert hit is not None and hit.label in a.eligible
    assert a.region_max_height[hit.label] > 0.2
    assert a.region_height[hit.label] <= 0.12

    p.classifier.region_height_percentile = 100.0          # the old rule
    p.classifier.fringe_cells = 0
    a = analyze(make_map(fn, p), 0.0, p)
    assert not a.eligible


def test_slotted_ladder_below_the_floor_is_rough_ground():
    """Rungs flush with the floor, 17 cm slots 10 cm deep: uneven, eligible, not stairs."""
    def fn(x, y):
        u = x - 1.0
        k = np.floor((u - 0.05) / 0.22)
        slot = (u >= 0.05) & (k >= 0) & (k < 4) & ((u - 0.05) - k * 0.22 < 0.17)
        return np.where(slot & (np.abs(y) < 0.42), -0.10, 0.0)
    a = analyze(make_map(fn))
    assert a.eligible and not a.stairs and not a.too_high
    lbl = max(a.region_sizes, key=a.region_sizes.get)
    assert 0.08 <= a.region_height[lbl] <= 0.12


def test_is_step_tells_a_stair_step_from_rough_modules():
    p = Params()
    cp = p.classifier
    step = make_map(box_patch(1.0, 1.2, -0.45, 0.45, 0.14))
    a = analyze(step)
    sel = a.labels == max(a.region_sizes, key=a.region_sizes.get)
    inter = interior_mask(a.classes, cp.fringe_cells)
    assert is_step(a.features.elev - 0.0, sel, inter, cp)
    for fn in (_blocks(), lambda x, y: np.where((x > 1) & (x < 1.46) & (np.abs(y) < 0.4),
                                                (x - 1.0) * math.tan(math.radians(15)), 0.0)):
        a = analyze(make_map(fn))
        lbl = max(a.region_sizes, key=a.region_sizes.get)
        assert not is_step(a.features.elev, a.labels == lbl,
                           interior_mask(a.classes, cp.fringe_cells), cp)


def test_small_flat_bits_of_wall_are_not_a_tread():
    """A 5 x 5 erosion survivor of a thick wall corner is not a stair tread."""
    p = Params()

    def corner(x, y):                                     # 28 x 28 cm block: 3 x 3 after 5x5
        return np.where((x > 1.5) & (x < 1.78) & (y > 0.3) & (y < 0.58), 0.33, 0.0)

    def tread(x, y):                                      # 0.95 m wide, 24 cm deep tread
        return np.where((x > 1.5) & (x < 1.74) & (np.abs(y) < 0.475), 0.26, 0.0)
    plat = stairs_platform(features_of(make_map(corner), 0.0, p), 0.0, p.classifier)
    assert not plat.any()
    plat = stairs_platform(features_of(make_map(tread), 0.0, p), 0.0, p.classifier)
    assert plat.sum() >= p.classifier.stairs_min_platform_cells


def _ring(x, y, cx=0.0):
    return np.hypot(x - cx, y)


def test_floor_is_the_level_nearest_the_feet():
    """On the course platform, with the lab floor 15 cm lower in view: the platform."""
    p = Params()

    def fn(x, y):
        return np.where(y < -0.6, -0.15, 0.0)              # a wide strip of lower floor
    feat = features_of(make_map(fn, p), 0.0, p)
    g = make_map(fn, p).geometry
    near, _ = estimate_ground(feat, g, (0.0, 0.0), p.classifier, p.ground, feet_z=-0.02)
    low, _ = estimate_ground(feat, g, (0.0, 0.0), p.classifier, p.ground)
    assert near == pytest.approx(0.0, abs=0.02)
    assert low == pytest.approx(-0.15, abs=0.02)


def test_small_module_top_under_the_feet_is_not_the_floor():
    """Standing on a 40 x 40 cm block (node restarted on the terrain): the floor is still 0."""
    p = Params()

    def fn(x, y):
        return np.where((np.abs(x) < 0.2) & (np.abs(y) < 0.2), 0.15, 0.0)
    feat = features_of(make_map(fn, p), 0.0, p)
    g = make_map(fn, p).geometry
    est, _ = estimate_ground(feat, g, (0.0, 0.0), p.classifier, p.ground, feet_z=0.13)
    assert est == pytest.approx(0.0, abs=0.02)


def test_deep_hole_is_an_obstacle_not_unknown():
    p = Params()

    def fn(x, y):
        return np.where((np.abs(x - 1.2) < 0.15) & (np.abs(y) < 0.3), -0.45, 0.0)
    pipe = UnevenTerrainPipeline(p)
    pipe.update_base_pose(0.0, make_transform(np.eye(3), [0.0, 0.0, 0.345]))
    pipe.set_map(0.0, make_map(fn, p))
    pipe.tick(0.0)
    g = pipe.map.geometry
    ix, iy, _ = g.world_to_index(np.array([1.2, 0.0]))
    assert pipe.analysis.classes[int(ix), int(iy)] == TerrainClass.OBSTACLE
    plat = stairs_platform(pipe.analysis.features, pipe.ground_ref, p.classifier)
    assert not plat.any(), 'a hole is not a stair tread'

    p.height_map.deep_is_obstacle = False
    pipe = UnevenTerrainPipeline(p)
    pipe.update_base_pose(0.0, make_transform(np.eye(3), [0.0, 0.0, 0.345]))
    pipe.set_map(0.0, make_map(fn, p))
    pipe.tick(0.0)
    assert pipe.analysis.classes[int(ix), int(iy)] == TerrainClass.UNKNOWN


# ========================================================================= memory
def _flat_analysis(n=40, value=TerrainClass.FLAT):
    from lite3_uneven_terrain.terrain_classifier import TerrainAnalysis
    classes = np.full((n, n), value, dtype=np.int8)
    return TerrainAnalysis(classes=classes, labels=np.zeros((n, n), dtype=np.int32),
                           region_sizes={}, eligible=set(), too_high=set(),
                           region_max_height={}, ground_ref=0.0, features=None)


def test_memory_fills_unknown_cells_and_live_data_wins():
    mem = TerrainMemory(RES, max_age=10.0, size_cells=100)
    a = _flat_analysis()
    a.classes[10:15, 10:15] = TerrainClass.UNEVEN
    a.labels[10:15, 10:15] = 7
    a.region_sizes[7] = 25
    a.eligible.add(7)
    mem.update(a, (0, 0), t=0.0)

    later = _flat_analysis(value=TerrainClass.UNKNOWN)
    later.classes[12, 12] = TerrainClass.FLAT                 # seen again: flat now
    out = mem.fill(later, (0, 0), t=5.0)
    assert out.classes[11, 11] == TerrainClass.UNEVEN and out.labels[11, 11] == MEM_ELIGIBLE
    assert MEM_ELIGIBLE in out.eligible
    assert out.classes[12, 12] == TerrainClass.FLAT, 'live data wins'
    assert out.classes[30, 30] == TerrainClass.FLAT           # remembered flat
    assert later.classes[11, 11] == TerrainClass.UNKNOWN, 'the live analysis is not changed'

    old = mem.fill(later, (0, 0), t=20.0)                     # older than max_age
    assert old.classes[11, 11] == TerrainClass.UNKNOWN


def test_memory_only_fills_near_the_robot_and_follows_the_window():
    mem = TerrainMemory(RES, max_age=60.0, size_cells=100)
    a = _flat_analysis()
    a.classes[:] = TerrainClass.UNEVEN
    a.labels[:] = 3
    a.region_sizes[3] = 1600
    a.stairs.add(3)
    a.too_high.add(3)
    mem.update(a, (0, 0), t=0.0)
    blind = _flat_analysis(value=TerrainClass.UNKNOWN)
    centre = ((20 + 0.5) * RES, (20 + 0.5) * RES)
    out = mem.fill(blind, (0, 0), t=1.0, center=centre, radius=0.2)
    assert out.classes[20, 20] == TerrainClass.UNEVEN and out.labels[20, 20] == MEM_STAIRS
    assert MEM_STAIRS in out.stairs
    assert out.classes[0, 0] == TerrainClass.UNKNOWN, 'outside the radius'
    # The live window moves far: the memory shifts with it and keeps the cells.
    far = _flat_analysis(value=TerrainClass.UNKNOWN)
    mem.update(far, (45, 0), t=2.0)
    out = mem.fill(_flat_analysis(value=TerrainClass.UNKNOWN), (0, 0), t=2.0)
    assert out.classes[20, 20] == TerrainClass.UNEVEN


def test_feet_keep_reading_uneven_when_the_map_forgets_the_cells_under_them():
    """Standing on a module for 20 s: the mapper forgets the cells under the robot."""
    def run(memory_s):
        p = Params()
        p.height_map.memory_s = memory_s
        p.safety.odom_jump_max = 5.0             # the test poses are a metre apart
        pipe = UnevenTerrainPipeline(p)
        pose = make_transform(np.eye(3), [1.2, 0.0, 0.345 + 0.05])
        m = make_map(_blocks(0.6, 1.8, 0.42), p)
        pipe.update_base_pose(0.0, make_transform(np.eye(3), [0.0, 0.0, 0.345]))
        pipe.set_map(0.0, make_map(lambda x, y: np.zeros_like(x), p))
        pipe.tick(0.0)
        pipe.sm.state = State.CROSSING                      # floor frozen, as on the terrain
        pipe.update_base_pose(0.1, pose)
        pipe.set_map(0.1, m)
        assert pipe.tick(0.1).feet_status.count(FOOT_UNEVEN) >= 3
        blind = MapSnapshot(m.height.copy(), m.variance.copy(), m.origin, m.res)
        x, y = np.meshgrid(np.arange(m.n), np.arange(m.n), indexing='ij')
        g = m.geometry
        cx, cy, _ = g.world_to_index(np.array([1.2, 0.0]))
        under = (np.abs(x - cx) <= 12) & (np.abs(y - cy) <= 8)   # +-0.48 x +-0.32 m
        blind.height[under] = np.nan
        blind.variance[under] = np.nan
        pipe.update_base_pose(20.0, pose)
        pipe.set_map(20.0, blind)
        return pipe.tick(20.0).feet_status
    assert run(120.0).count(FOOT_UNEVEN) >= 3
    assert run(0.0).count(FOOT_UNKNOWN) >= 3


# ======================================================================= crossing
ON4 = (FOOT_UNEVEN,) * 4


class _OnTerrain(Driver):
    """Driver in CROSSING, standing on the terrain at the entry unless told otherwise."""

    on = False

    def step(self, n=1, **kw):
        if self.on:
            kw.setdefault('robot_xy', PLAN.staging_xy)
            kw.setdefault('feet', ON4)
        return super().step(n, **kw)


def _crossing(p=None):
    d = _OnTerrain(p)
    drive_to_crossing(d)
    d.on = True
    return d


def test_wall_ahead_without_a_planner_waits_then_aborts():
    d = _crossing()
    res = d.step(planner_cmd=None, wall_ahead=0.1)
    assert res.cmd.is_zero() and res.state == State.CROSSING
    assert any('obstacle' in e for e in d.events())
    d.step(int(d.p.crossing.blocked_timeout / 0.05) + 5, planner_cmd=None, wall_ahead=0.1)
    assert d.sm.state == State.ABORTED and 'obstacle' in d.sm.abort_reason


def test_wall_ahead_hands_the_turn_to_the_planner():
    d = _crossing()
    turn_left = Cmd(0.3, 0.0, 0.6)
    res = d.step(planner_cmd=turn_left, wall_ahead=0.1, robot_yaw=0.3, robot_xy=(1.5, 0.2))
    c = d.p.crossing
    assert res.cmd.vx == 0.0, 'never forward into the obstacle'
    assert res.cmd.wz == pytest.approx(c.planner_max_wz)
    assert d.sm.crossing_heading == pytest.approx(0.3) and d.sm.crossing_origin == (1.5, 0.2)
    # Turned away: the planner keeps steering for the rest of the zone, forward allowed.
    res = d.step(planner_cmd=Cmd(0.15, 0.0, 0.0), wall_ahead=None, robot_yaw=1.5)
    assert res.cmd.vx == pytest.approx(0.15) and d.sm.handed_to_planner
    # Planner goes silent: straight on along the heading it chose.
    res = d.step(planner_cmd=None, wall_ahead=None, robot_yaw=1.5)
    assert res.cmd.vx == pytest.approx(c.straight_speed) and abs(res.cmd.wz) < 1e-6


def test_blocked_passes_the_planners_sideways_and_turn_never_forward():
    """
    Blocked at an obstacle: the planner's sideways and turn pass, never forward.

    lite3_tiles moves sideways while the node holds it there (Cross door step, Turn centring).
    17 Nov review: C6 722-730 s showed 8 s with no motion; the debug topic shows hold_for_data
    (the odometry latch), not the blocked state, dropped the planner's (0.149, -0.081, 0).
    """
    d = _crossing()
    c = d.p.crossing
    res = d.step(planner_cmd=Cmd(0.15, -0.08, 0.2), wall_ahead=0.1)
    assert res.cmd.vx == 0.0
    assert res.cmd.vy == pytest.approx(-min(0.08, c.max_vy))
    assert res.cmd.wz == pytest.approx(min(0.2, c.planner_max_wz))
    res = d.step(3, planner_cmd=Cmd(0.0, 0.06, 0.0), wall_ahead=0.1)
    assert res.cmd.vx == 0.0 and res.cmd.vy == pytest.approx(0.06)


def test_planner_pushing_into_the_wall_aborts_after_the_timeout():
    d = _crossing()
    n = int(d.p.crossing.blocked_timeout / 0.05) + 5
    d.step(n, planner_cmd=Cmd(0.3, 0.0, 0.0), wall_ahead=0.1)
    assert d.sm.state == State.ABORTED


def test_planner_holding_still_at_the_wall_does_not_abort():
    """lite3_tiles stands still facing a wall to look or take a photo (8 Nov)."""
    d = _crossing()
    n = int(d.p.crossing.blocked_timeout / 0.05) + 40
    res = d.step(n, planner_cmd=Cmd(0.0, 0.0, 0.0), wall_ahead=0.1)
    assert d.sm.state == State.CROSSING and res.cmd.is_zero()
    d.step(n, planner_cmd=None, wall_ahead=0.1)          # then nobody: abort as before
    assert d.sm.state == State.ABORTED


def test_wall_stop_has_hysteresis():
    d = _crossing()
    stop = d.p.crossing.wall_stop_distance
    d.step(planner_cmd=None, wall_ahead=stop - 0.01)
    assert d.sm.wall_blocked
    res = d.step(planner_cmd=None, wall_ahead=stop + 0.03)
    assert d.sm.wall_blocked and res.cmd.is_zero()
    d.step(planner_cmd=None, wall_ahead=stop + 0.08)
    assert not d.sm.wall_blocked


def test_stuck_on_the_terrain_aborts():
    d = _crossing()
    n = int(d.p.crossing.stuck_time / 0.05) + 5
    d.step(n, planner_cmd=None, robot_xy=(1.4, 0.0))           # walking, not moving
    assert d.sm.state == State.ABORTED and 'stuck' in d.sm.abort_reason


def test_progress_and_turning_are_not_stuck():
    d = _crossing()
    x = 1.4
    for _ in range(int(2 * d.p.crossing.stuck_time / 0.05)):
        x += 0.15 * 0.05
        d.step(planner_cmd=None, robot_xy=(x, 0.0))
    assert d.sm.state == State.CROSSING, d.sm.abort_reason
    d2 = _crossing()
    n = int(2 * d2.p.crossing.stuck_time / 0.05)
    d2.step(n, planner_cmd=Cmd(0.0, 0.0, 0.5), wall_ahead=0.1, robot_xy=(1.4, 0.0))
    assert d2.sm.state == State.CROSSING, d2.sm.abort_reason


@pytest.mark.parametrize('tilt', [(0.0, 40.0), (35.0, 0.0), (0.0, -40.0)])
def test_tipping_over_aborts_while_driving(tilt):
    d = _crossing()
    res = d.step(tilt_deg=tilt)
    assert res.state == State.ABORTED and 'tipping' in d.sm.abort_reason
    assert res.cmd.is_zero()


def test_tilt_is_not_this_nodes_business_when_it_is_idle():
    """No planner in FLAT: lite3_climb may be climbing the stairs at 25 deg."""
    d = Driver()
    res = d.step(planner_cmd=None, tilt_deg=(0.0, 40.0))
    assert res.state == State.FLAT
    res = d.step(planner_cmd=FWD, tilt_deg=(0.0, 40.0))
    assert res.state == State.ABORTED


def test_normal_module_tilt_does_not_abort():
    d = _crossing()
    res = d.step(20, tilt_deg=(10.0, 18.0))                    # manual_1 peaks
    assert res.state != State.ABORTED


def test_feet_on_too_high_ground_still_force_rugged():
    d = Driver()
    res = d.step(feet=(FOOT_ROUGH, FOOT_FLAT, FOOT_FLAT, FOOT_FLAT))
    assert res.state == State.SWITCH_TO_RUGGED


def test_gait_settle_uses_roll_pitch_rate_not_yaw():
    d = Driver()
    d.step(feet=(FOOT_UNEVEN,) + FLAT4[1:])
    assert d.sm.state == State.SWITCH_TO_RUGGED
    turning = ImuStats(n=50, mean_roll_deg=0.0, mean_pitch_deg=0.0, std_roll_deg=0.3,
                       std_pitch_deg=0.3, max_rate_dps=70.0, last_t=0.0, rp_rate_rms_dps=8.0)
    d.step(int(d.p.gait.settle_time / 0.05) + 2, imu_settle=turning)
    assert d.sm.state == State.CROSSING
    assert any('body rate 8.0' in e for e in d.events())


def test_imu_monitor_rp_rate_leaves_out_yaw():
    mon = ImuMonitor(rate_units='rad')
    for k in range(50):
        mon.add(k * 0.01, 0.0, 0.0, 0.0, 0.0, 1.2)                # turning on the spot
    s = mon.stats(0.5, 0.5)
    assert s.max_rate_dps == pytest.approx(math.degrees(1.2))
    assert s.rp_rate_rms_dps == pytest.approx(0.0) and s.settle_rate() == pytest.approx(0.0)
    assert level_imu().settle_rate() == level_imu().max_rate_dps   # hand-built stats


# ======================================================================= planning
def _plan_in(fn, robot=(0.2, 0.0), p=None, obstacle_fn=None):
    p = p or Params()
    m = make_map(fn, p, obstacle_fn=obstacle_fn)
    a = analyze(m, 0.0, p)
    g = m.geometry
    hit = corridor_scan(a, g, (robot[0] + 0.19, robot[1]), (1.0, 0.0), 1.5, 0.3)
    assert hit is not None
    return plan_entry(a, g, hit.label, hit.xy, robot, (1.0, 0.0), p.robot, p.align), p


def test_lane_keeps_off_a_wall_beside_the_module():
    """Flat-topped module, 0.95 m wide; a wall right along its left edge."""
    p = Params()
    p.align.lateral_weight = 0.0
    p.align.centre_margin = 0.0

    def fn(x, y):
        return np.where((x > 1.0) & (x < 1.9) & (np.abs(y) < 0.475), 0.06, 0.0)
    wall = (lambda x, y: (np.abs(y - 0.50) < 0.02) & (x > 0.9) & (x < 2.0))
    plan, _ = _plan_in(fn, p=p, obstacle_fn=wall)
    assert plan.feasible
    assert plan.staging_xy[1] < 0.0, 'the lane moved away from the wall'


def test_lane_never_shifts_further_than_max_shift():
    """Back-to-back modules joined into one region 2.6 m wide (the L-shaped course)."""
    def fn(x, y):
        return np.where((x > 1.0) & (x < 1.9) & (y > -0.45) & (y < 2.2), 0.06, 0.0)
    plan, p = _plan_in(fn)
    assert abs(plan.staging_xy[1]) <= p.align.max_shift + 1e-6


def test_wall_right_behind_a_short_module_does_not_block_the_plan():
    def fn(x, y):
        return np.where((x > 1.0) & (x < 1.9) & (np.abs(y) < 0.45), 0.06, 0.0)
    wall = (lambda x, y: (np.abs(x - 1.95) < 0.02) & (np.abs(y) < 1.0))
    plan, _ = _plan_in(fn, obstacle_fn=wall)
    assert plan.feasible and plan.lane_worst_step < 0.10


# ===================================================================== parameters
@pytest.mark.parametrize('section, name, value', [
    ('classifier', 'region_height_percentile', 20.0),
    ('classifier', 'stairs_flat_share', 0.0),
    ('height_map', 'memory_radius', 0.0),
    ('crossing', 'wall_stop_distance', 0.9),
    ('crossing', 'stuck_time', 0.0),
    ('safety', 'tilt_window', 0.0),
    ('align', 'max_shift', 0.0),
])
def test_bad_robustness_parameters_are_refused(section, name, value):
    p = Params()
    setattr(getattr(p, section), name, value)
    errors, _ = validate_params(p)
    assert any(name in e for e in errors), errors


def test_defaults_are_valid_and_warn_only_about_live_mode():
    errors, warnings = validate_params(Params())
    assert not errors
    assert not any('memory_s' in w or 'tip-over' in w or 'cannot turn' in w for w in warnings)


def test_plan_keeps_its_old_form():
    """Check the EntryPlan fields the node's markers use are unchanged."""
    assert {'staging_xy', 'heading', 'entry_xy'} <= set(PLAN.__dataclass_fields__)


# ============================================================ walls (manual_2 bag)
def _pipe_facing_x(fn, p=None):
    """Pipeline in CROSSING at x = 1.0 facing +x, over the map fn."""
    p = p or Params()
    pipe = UnevenTerrainPipeline(p)
    pipe.update_base_pose(0.0, make_transform(np.eye(3), [1.0, 0.0, 0.345]))
    pipe.set_map(0.0, make_map(fn, p))
    pipe.tick(0.0)
    return pipe, pipe.map.geometry


FRONT = 1.0 + 0.1745 + 0.02                     # front feet of a robot at x = 1.0


def test_a_wall_ahead_stops_the_walk():
    pipe, g = _pipe_facing_x(lambda x, y: np.where(np.abs(x - (FRONT + 0.15)) < 0.02,
                                                   0.40, 0.0))
    d = pipe._wall_ahead(pipe.analysis, g, 1.0, 0.0, 0.0)
    assert d is not None and d == pytest.approx(0.15, abs=0.04)


@pytest.mark.parametrize('n_cells', [1, 2])
def test_one_or_two_tall_cells_are_not_a_wall(n_cells):
    """A blip, or a leg in view: under crossing.wall_min_cells (3) solid cells."""
    def fn(x, y):
        hot = (np.abs(x - (FRONT + 0.10)) < 0.02) & (y > -0.01) & (y < -0.01 + 0.04 * n_cells)
        return np.where(hot, 0.40, 0.0)
    pipe, g = _pipe_facing_x(fn)
    assert pipe._wall_ahead(pipe.analysis, g, 1.0, 0.0, 0.0) is None


def test_steep_edge_floor_cells_are_not_solid():
    """OBSTACLE only for a steep edge to a neighbour, own height floor: not solid."""
    from lite3_uneven_terrain.terrain_classifier import solid_obstacles, TerrainFeatures
    a = _flat_analysis(n=10)
    raw = np.zeros((10, 10))
    a.features = TerrainFeatures(elev=raw.copy(), step=np.zeros((10, 10)),
                                 rough=np.zeros((10, 10)), slope_deg=np.zeros((10, 10)),
                                 obstacle=np.zeros((10, 10), dtype=bool), raw=raw)
    a.classes[2, 2] = TerrainClass.OBSTACLE           # steep edge only
    a.classes[5, 5] = TerrainClass.OBSTACLE           # tall
    a.features.obstacle[5, 5] = True
    a.classes[7, 7] = TerrainClass.OBSTACLE           # remembered (live map: unknown)
    a.features.raw[7, 7] = np.nan
    solid = solid_obstacles(a)
    assert not solid[2, 2] and solid[5, 5] and solid[7, 7]


def test_relevel_needs_the_level_all_around():
    """Trenches 10 cm down under the feet (the ladder) are not a new floor; a big floor is."""
    p = Params()
    pipe = UnevenTerrainPipeline(p)
    pipe.update_base_pose(0.0, make_transform(np.eye(3), [0.0, 0.0, 0.345]))
    pipe.set_map(0.0, make_map(lambda x, y: np.zeros_like(x), p))
    pipe.tick(0.0)
    feat = features_of(make_map(lambda x, y: np.where(np.mod(x, 0.22) < 0.17, -0.10, 0.0), p),
                       0.0, p)
    g = make_map(lambda x, y: np.zeros_like(x), p).geometry
    assert not pipe._level_around(feat, g, 0.0, 0.0, -0.10)
    feat = features_of(make_map(lambda x, y: np.full_like(x, -0.10), p), -0.10, p)
    assert pipe._level_around(feat, g, 0.0, 0.0, -0.10)


def _relevel_on_terrain(height_fn, base_z, n=14, state=None, hint=False):
    """Floor from a flat map at 0, then n maps of height_fn with the node on the terrain."""
    from lite3_uneven_terrain.state_machine import State
    p = Params()
    pipe = UnevenTerrainPipeline(p)
    pipe.level_hint = hint
    pipe.update_base_pose(0.0, make_transform(np.eye(3), [0.0, 0.0, 0.345]))
    pipe.set_map(0.0, make_map(lambda x, y: np.zeros_like(x), p))
    pipe.tick(0.0)
    assert pipe._ground_from_map and abs(pipe.ground_ref) < 0.01
    pipe.sm.state = state or State.CROSSING
    ev = []
    for k in range(1, n + 1):
        t = 0.5 * k
        pipe.update_base_pose(t, make_transform(np.eye(3), [0.0, 0.0, base_z]))
        pipe.set_map(t, make_map(height_fn, p))
        pipe._classify(t, 0.0, 0.0, base_z, ev)
    return pipe, ev


def test_a_lower_floor_reached_on_the_terrain_becomes_the_floor():
    """18 Nov D1: the floor before the curtain 7.5 cm low, reached from the ladder (CROSSING)."""
    low = -0.075
    pipe, ev = _relevel_on_terrain(lambda x, y: np.full_like(x, low), low + 0.345 - 0.07)
    assert pipe.ground_ref == pytest.approx(low, abs=0.01), ev
    assert any('new level' in e for e in ev)


def test_a_lower_floor_on_the_terrain_relevels_at_either_stance():
    """The simulator's robot keeps the flat-gait height on the terrain; the robot is 7 cm lower."""
    low = -0.14
    pipe, ev = _relevel_on_terrain(lambda x, y: np.full_like(x, low), low + 0.345)
    assert pipe.ground_ref == pytest.approx(low, abs=0.01), ev


def test_ladder_slots_on_the_terrain_are_not_a_new_floor():
    pipe, ev = _relevel_on_terrain(
        lambda x, y: np.where(np.mod(x, 0.22) < 0.17, -0.10, 0.0), -0.10 + 0.345 - 0.07)
    assert abs(pipe.ground_ref) < 0.01, ev


def test_a_small_floor_offset_on_the_terrain_is_left_alone():
    """Under relevel_min_jump: no low-pass while crossing (a module top must not drag it)."""
    pipe, _ = _relevel_on_terrain(lambda x, y: np.full_like(x, -0.03), -0.03 + 0.345 - 0.07)
    assert abs(pipe.ground_ref) < 0.01


# 21 Nov, the low floor: a 1 m tile 13 cm below the start, the higher tile beside it within the
# 0.6 m disc (x > 0.2: 0.67 of the cells on the low level; V24 / K2 / M8: 0.57-0.74)
def _low_tile(x, y):
    return np.where(x < 0.2, -0.13, 0.0)


def test_a_low_tile_with_higher_ground_beside_it_is_refused_without_the_hint():
    pipe, ev = _relevel_on_terrain(_low_tile, -0.13 + 0.345 - 0.07)
    assert abs(pipe.ground_ref) < 0.01, ev


def test_the_level_hint_takes_the_low_tile_as_the_new_floor():
    """lite3_tiles: level near the centre of a tile identified as flat (level_hint)."""
    pipe, ev = _relevel_on_terrain(_low_tile, -0.13 + 0.345 - 0.07, hint=True)
    assert pipe.ground_ref == pytest.approx(-0.13, abs=0.01), ev
    assert any('new level' in e for e in ev)


def test_the_level_hint_still_refuses_the_ladder_slots():
    """The slot bottoms (0.46 of the disc on their level) stay under relevel_share_hint."""
    pipe, ev = _relevel_on_terrain(
        lambda x, y: np.where(np.mod(x, 0.22) < 0.17, -0.10, 0.0), -0.10 + 0.345 - 0.07,
        hint=True)
    assert abs(pipe.ground_ref) < 0.01, ev


def _first_estimate_refused(hint):
    """Start on a small high tile: the first estimate (the low floor) refused, then rugged."""
    from lite3_uneven_terrain.state_machine import State
    p = Params()
    p.ground.max_below_feet = 0.10
    pipe = UnevenTerrainPipeline(p)
    pipe.level_hint = hint
    pipe.update_base_pose(0.0, make_transform(np.eye(3), [0.0, 0.0, 0.345]))
    pipe.set_map(0.0, make_map(lambda x, y: np.full_like(x, -0.13), p))
    pipe.tick(0.0)
    assert not pipe._ground_from_map
    pipe.sm.state = State.CROSSING
    ev = []
    for k in range(1, 4):
        z = -0.13 + 0.345 - 0.07
        pipe.update_base_pose(0.5 * k, make_transform(np.eye(3), [0.0, 0.0, z]))
        pipe.set_map(0.5 * k, make_map(lambda x, y: np.full_like(x, -0.13), p))
        pipe._classify(0.5 * k, 0.0, 0.0, z, ev)
    return pipe, ev


def test_the_level_hint_allows_the_first_map_estimate_on_the_terrain():
    """21 Nov sim_lowcourse course3: no map floor until the flat gait, 60 s in."""
    pipe, ev = _first_estimate_refused(hint=False)
    assert not pipe._ground_from_map, ev
    pipe, ev = _first_estimate_refused(hint=True)
    assert pipe._ground_from_map and pipe.ground_ref == pytest.approx(-0.13, abs=0.01), ev


def test_relevel_on_terrain_can_be_switched_off():
    from lite3_uneven_terrain.state_machine import State
    p = Params()
    p.ground.relevel_on_terrain = False
    pipe = UnevenTerrainPipeline(p)
    pipe.update_base_pose(0.0, make_transform(np.eye(3), [0.0, 0.0, 0.345]))
    pipe.set_map(0.0, make_map(lambda x, y: np.zeros_like(x), p))
    pipe.tick(0.0)
    pipe.sm.state = State.CROSSING
    for k in range(1, 15):
        pipe.update_base_pose(0.5 * k, make_transform(np.eye(3), [0.0, 0.0, 0.20]))
        pipe.set_map(0.5 * k, make_map(lambda x, y: np.full_like(x, -0.075), p))
        pipe._classify(0.5 * k, 0.0, 0.0, 0.20, [])
    assert abs(pipe.ground_ref) < 0.01


# ============================================== approach and doorways (terrain_3/4/5)
def _approaching(step_mode=False):
    d = _OnTerrain(None)
    d.sm.step_mode = step_mode
    d.step(3, uneven_ahead=0.8, plan=PLAN)
    if step_mode:
        d.sm.confirm()
        d.step(1, uneven_ahead=0.8, plan=PLAN)
    assert d.sm.state == State.APPROACH
    return d


def _wobble(d, k, amp):
    """Staging pose plus a sideways wobble of +-amp metres (body sway, FAST-LIO)."""
    sx, sy = PLAN.staging_xy
    return (sx, sy + (amp if k % 20 < 10 else -amp))


def test_step_mode_request_stays_up_while_the_robot_sways():
    d = _approaching(step_mode=True)
    tol = d.p.align.pos_tolerance / math.sqrt(2.0)
    k = 0
    for k in range(40):                                  # settle, request, then sway
        amp = 0.0 if k < 15 else 1.8 * tol               # outside 1.6x, inside 2x
        res = d.step(robot_xy=_wobble(d, k, amp), uneven_ahead=0.4, plan=PLAN)
    assert res.awaiting_confirm and res.cmd.is_zero()
    d.sm.confirm()
    res = d.step(robot_xy=_wobble(d, k + 1, 1.8 * tol), uneven_ahead=0.4, plan=PLAN)
    assert res.state == State.SWITCH_TO_RUGGED


def test_close_enough_for_converge_time_switches():
    """Never inside the tolerance, always inside twice it: switch, do not time out."""
    d = _approaching()
    tol = d.p.align.pos_tolerance / math.sqrt(2.0)
    n = int((d.p.align.converge_time + 0.5) / 0.05)
    for k in range(n):
        d.step(robot_xy=_wobble(d, k, 1.5 * tol), uneven_ahead=0.4, plan=PLAN)
        if d.sm.state != State.APPROACH:
            break
    assert d.sm.state == State.SWITCH_TO_RUGGED
    assert any('close to the staging pose' in e for e in d.events())


def test_far_off_still_times_out():
    p = Params()
    p.align.timeout = 2.0
    d = _OnTerrain(p)
    d.step(3, uneven_ahead=0.8, plan=PLAN)
    d.step(60, robot_xy=(0.0, 0.0), uneven_ahead=0.8, plan=PLAN)    # 1 m short, not moving
    assert d.sm.state == State.ABORTED


def test_posts_beside_the_path_are_not_a_wall_but_a_wall_ahead_is():
    def posts(x, y):
        beside = (x > FRONT) & (x < FRONT + 0.4) & (np.abs(np.abs(y) - 0.22) < 0.02)
        return np.where(beside, 0.40, 0.0)
    pipe, g = _pipe_facing_x(posts)
    assert pipe._wall_ahead(pipe.analysis, g, 1.0, 0.0, 0.0) is None
    left, right = pipe._side_gap(pipe.analysis, g, 1.0, 0.0, 0.0)
    assert 0.0 <= left < 0.05 and 0.0 <= right < 0.05


@pytest.mark.parametrize('gaps, sign', [((0.01, 0.20), -1), ((0.20, 0.01), 1),
                                        ((0.02, 0.025), 0), ((0.30, 0.30), 0)])
def test_side_step_moves_away_from_the_nearer_post(gaps, sign):
    d = _crossing()
    res = d.step(side_gap=gaps)
    assert (res.cmd.vy > 0) - (res.cmd.vy < 0) == sign, res.cmd


def _deck_then_module(deck, edge, wall=None):
    # The robot's feet on a deck `deck` high; from FRONT + 0.10 a 0.15 m module whose front
    # edge strip peaks at `edge`; optionally a `wall` high strip further on.
    def fn(x, y):
        h = np.where(x < FRONT + 0.10, deck, 0.15)
        h = np.where((x >= FRONT + 0.10) & (x < FRONT + 0.16), edge, h)
        if wall is not None:
            h = np.where(np.abs(x - (FRONT + 0.35)) < 0.02, wall, h)
        return h
    return fn


def _raised(h):
    p = Params()
    p.crossing.wall_min_height = h
    return p


def test_with_wall_min_height_raised_the_next_modules_edge_is_a_step():
    # 13 Nov L4 / L4g: off the ladder, the next module's edge (mapped up to 0.28 m above the
    # floor) stopped the walk-off three times; L1b walked over it. Off by default (0.25):
    # at 0.35 the robot walked into 0.30 m blocks in the random courses.
    pipe, g = _pipe_facing_x(_deck_then_module(deck=0.12, edge=0.28), _raised(0.35))
    assert pipe._wall_ahead(pipe.analysis, g, 1.0, 0.0, 0.0) is None
    pipe, g = _pipe_facing_x(_deck_then_module(deck=0.12, edge=0.28))
    assert pipe._wall_ahead(pipe.analysis, g, 1.0, 0.0, 0.0) is not None, 'default: as before'


def test_with_wall_min_height_raised_a_real_wall_is_still_a_wall():
    pipe, g = _pipe_facing_x(_deck_then_module(deck=0.12, edge=0.20, wall=0.45), _raised(0.35))
    d = pipe._wall_ahead(pipe.analysis, g, 1.0, 0.0, 0.0)
    assert d is not None and d == pytest.approx(0.35, abs=0.05)
