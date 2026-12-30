"""Entry planning ('square' heading, lowest first step) and the align controller."""

import math

from conftest import analyze, make_map
from lite3_uneven_terrain.alignment import (align_command, align_error, EntryPlan,
                                            estimate_edge, plan_entry)
from lite3_uneven_terrain.params import Params
from lite3_uneven_terrain.terrain_classifier import corridor_scan
import numpy as np
import pytest


def rotated_patch(cx, cy, yaw, half=0.25, h_fn=None):
    """Square patch rotated by yaw; h_fn(u, v) gives the height inside."""
    c, s = math.cos(yaw), math.sin(yaw)

    def fn(x, y):
        u = c * (x - cx) + s * (y - cy)
        v = -s * (x - cx) + c * (y - cy)
        inside = (np.abs(u) <= half) & (np.abs(v) <= half)
        h = h_fn(u, v) if h_fn else np.full_like(u, 0.15)
        return np.where(inside, h, 0.0)
    return fn


def _plan(fn, robot=(1.0, 0.0), d=(1.0, 0.0), p=None, obstacle_fn=None):
    p = p or Params()
    m = make_map(fn, p, obstacle_fn=obstacle_fn)
    a = analyze(m, p=p)
    g = m.geometry
    feet_lead = np.array(robot) + np.array(d) * p.robot.foot_x
    hit = corridor_scan(a, g, feet_lead, d, 2.0, 0.27)
    assert hit is not None, 'test setup: corridor should hit the patch'
    return plan_entry(a, g, hit.label, hit.xy, robot, d, p.robot, p.align), p


def test_square_patch_ahead_gives_straight_heading():
    plan, p = _plan(rotated_patch(2.25, 0.0, 0.0))
    assert plan.edge_quality in ('snapped', 'line')
    assert math.degrees(plan.heading) == pytest.approx(0.0, abs=1.0)
    # Front feet stop 'standoff' before the detected edge (true edge at x = 2.0).
    front_feet_x = plan.staging_xy[0] + p.robot.foot_x
    assert 2.0 - front_feet_x == pytest.approx(p.align.standoff, abs=0.05)
    assert plan.feasible


@pytest.mark.parametrize('yaw_deg', [10.0, 15.0, 20.0, 25.0, 30.0, -15.0, -25.0])
@pytest.mark.parametrize('offset', [0.0, 0.1, -0.12])
def test_rotated_patch_robot_turns_to_face_it_squarely(yaw_deg, offset):
    # 4 cm cells limit the edge angle accuracy to about +-5 deg.
    plan, _ = _plan(rotated_patch(2.25, offset, math.radians(yaw_deg)))
    assert plan.edge_quality == 'line'
    assert math.degrees(plan.heading) == pytest.approx(yaw_deg, abs=5.0)


def test_small_angle_snaps_to_travel_heading():
    plan, _ = _plan(rotated_patch(2.25, 0.0, math.radians(3.0)))
    assert plan.edge_quality == 'snapped'
    assert plan.heading == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize('offset', [0.0, -0.12, 0.12])
def test_large_angle_is_clamped_toward_the_nearest_square_side(offset):
    plan, p = _plan(rotated_patch(2.25, offset, math.radians(40.0)))
    assert math.degrees(plan.heading) == pytest.approx(p.align.max_edge_angle_deg, abs=0.5)


def test_entry_prefers_lower_first_step():
    """Left half starts low (5 cm), right half starts with a 15 cm block."""
    def h(u, v):
        return np.where(v > 0, 0.05 + (u + 0.4) * 0.1, 0.15)
    p = Params()
    p.align.lateral_search = 0.3
    plan, _ = _plan(rotated_patch(2.4, 0.0, 0.0, half=0.4, h_fn=h), p=p)
    assert plan.staging_xy[1] > 0.05, 'should shift left toward the low side'
    assert plan.entry_step_height < 0.10


def test_corridor_blocked_by_walls_is_infeasible_side():
    p = Params()
    p.align.lateral_search = 0.3

    def walls(x, y):
        return (x > 1.95) & (x < 2.55) & (np.abs(np.abs(y) - 0.27) < 0.02)

    def h(u, v):
        return np.where(v > 0, 0.05, 0.15)
    plan, _ = _plan(rotated_patch(2.25, 0.0, 0.0, h_fn=h), p=p, obstacle_fn=walls)
    assert plan.feasible, 'centre entry fits between the walls'
    assert abs(plan.staging_xy[1]) < 0.06, 'must not shift into the wall'


def test_no_clear_lane_takes_the_one_with_most_room_at_the_entry():
    # 17 Nov C6: the start room's way out is a 44 cm doorway between 42 cm posts, narrower
    # than the body corridor (37 + 2 x 3 cm), right before the slope. No lane was 'feasible',
    # and ranked by steps alone the lane ran 8 cm from the left post: the robot shifted 15 cm
    # onto it, was blocked 0.20 m in and steered back. Now: the doorway's middle.
    p = Params()
    p.align.lateral_search = 0.3

    def posts(x, y):
        return (x > 1.5) & (x < 1.8) & (np.abs(np.abs(y) - 0.24) < 0.02)

    def h(u, v):
        return np.where(v > 0.08, 0.04, 0.15)      # the low lane is on the left
    plan, _ = _plan(rotated_patch(2.4, 0.0, 0.0, half=0.4, h_fn=h), p=p, obstacle_fn=posts)
    assert not plan.feasible, 'test setup: the doorway is narrower than the corridor'
    assert abs(plan.staging_xy[1]) <= 0.04, plan.describe()


def test_estimate_edge_fallback_for_scattered_points():
    rng = np.random.default_rng(3)
    pts = rng.uniform(-0.3, 0.3, (40, 2)) + np.array([2.0, 0.0])
    e = estimate_edge(pts, (2.0, 0.0), (1.0, 0.0), 0.04, Params().align)
    assert e.quality in ('fallback', 'snapped', 'line', 'clamped')
    assert np.isclose(np.linalg.norm(e.facing), 1.0)


def _plan_at(x, y, heading):
    return EntryPlan(staging_xy=(x, y), heading=heading, entry_xy=(x + 0.3, y),
                     normal=(-1.0, 0.0), entry_step_height=0.1, lateral_offset=0.0,
                     edge_quality='line', edge_angle_deg=0.0, feasible=True, label=1)


def test_align_error_frames():
    err = align_error((0.0, 0.0), math.pi / 2, _plan_at(0.0, 1.0, math.pi / 2))
    assert err.ex == pytest.approx(1.0) and err.ey == pytest.approx(0.0, abs=1e-9)
    assert err.eyaw == pytest.approx(0.0)


def test_align_command_signs():
    ap = Params().align
    cmd = align_command(align_error((0.0, 0.0), 0.0, _plan_at(0.5, 0.2, 0.1)), ap)
    assert cmd.vx > 0 and cmd.vy > 0 and cmd.wz > 0
    cmd = align_command(align_error((0.0, 0.0), 0.0, _plan_at(-0.5, -0.2, -0.1)), ap)
    assert cmd.vx < 0 and cmd.vy < 0 and cmd.wz < 0


def test_align_command_limits_and_floor():
    ap = Params().align
    far = align_command(align_error((0.0, 0.0), 0.0, _plan_at(5.0, 0.0, 0.0)), ap)
    assert far.vx == pytest.approx(ap.max_vx)
    near = align_command(align_error((0.0, 0.0), 0.0, _plan_at(0.045, 0.0, 0.0)), ap)
    assert near.vx == pytest.approx(ap.min_lin_cmd)   # floor beats the gait deadband
    done = align_command(align_error((0.0, 0.0), 0.0, _plan_at(0.01, 0.0, 0.0)), ap)
    assert done.is_zero()


def test_rotate_first_when_heading_far_off():
    ap = Params().align
    cmd = align_command(align_error((0.0, 0.0), 0.0, _plan_at(1.0, 0.0, math.radians(60))),
                        ap)
    assert abs(cmd.wz) == pytest.approx(ap.max_wz)
    assert cmd.vx < ap.max_vx


def test_within_uses_per_axis_tolerance():
    err = align_error((0.0, 0.0), 0.0, _plan_at(0.025, 0.0, 0.0))
    assert not err.within(0.03, math.radians(4))   # 2.5 cm > 3/sqrt(2) cm
    err = align_error((0.0, 0.0), 0.0, _plan_at(0.015, 0.015, 0.0))
    assert err.within(0.03, math.radians(4))


# ------------------------------------------------------------------ lane choice
def _module(x0=2.0, length=1.2, half=0.5, top_fn=None):
    """Build a module x0..x0+length, |y| < half; top_fn(u, y) gives heights inside."""
    def fn(x, y):
        inside = (x >= x0) & (x < x0 + length) & (np.abs(y) < half)
        return np.where(inside, top_fn(x - x0, y), 0.0)
    return fn


def _lane_y(plan, p):
    """Lateral position of the chosen lane (heading is +x here)."""
    return plan.staging_xy[1]


def test_uniform_module_uses_the_centre():
    """Ladder-like: slots across the whole width, every lane the same."""
    def top(u, y):
        slot = (np.mod(u, 0.28) > 0.06) & (u < 1.14)
        return np.where(slot, 0.03, 0.10)
    plan, p = _plan(_module(top_fn=top), robot=(1.2, 0.15))
    assert plan.lane == 'centre'
    assert _lane_y(plan, p) == pytest.approx(0.0, abs=0.03)


def test_lane_avoids_tall_blocks_over_the_whole_module():
    """
    Left half: same 6 cm first row, but 18 cm blocks further in. Right half 6 cm.

    A first-row-only rule cannot tell the halves apart; the lane cost can.
    """
    def top(u, y):
        tall = (y > 0.0) & (u > 0.4) & (np.mod(u, 0.34) < 0.17)
        return np.where(tall, 0.18, 0.06)
    plan, p = _plan(_module(top_fn=top), robot=(1.2, 0.0))
    assert plan.lane == 'lane'
    assert _lane_y(plan, p) < -0.15, plan.describe()
    assert plan.lane_worst_step < 0.08          # the 6 cm drop off the far edge


def test_lane_entry_matches_the_current_foot_height():
    """Right side starts at the floor (ramp foot), left side 12 cm up."""
    def top(u, y):
        return np.where(y < 0.0, 0.02 + 0.08 * np.clip(u, 0, 1), 0.12)
    plan, p = _plan(_module(top_fn=top), robot=(1.2, 0.0))
    assert _lane_y(plan, p) < -0.1, plan.describe()
    assert plan.entry_step_height < 0.05


def test_lane_keeps_off_the_walls():
    def top(u, y):
        return np.where(y < 0.0, 0.03, 0.12)      # best lane is hard right...
    wall = lambda x, y: (np.abs(y + 0.55) < 0.02) & (x > 1.9) & (x < 3.3)  # noqa: E731
    plan, p = _plan(_module(top_fn=top), robot=(1.2, 0.0), obstacle_fn=wall)
    assert plan.feasible
    # ...but the body (half width + clearance) must stay clear of the wall at -0.55.
    assert _lane_y(plan, p) - (p.robot.body_width / 2 + p.align.body_clearance) > -0.55


def test_locked_lane_is_kept_when_another_is_barely_better():
    def top(u, y):
        return np.where(y < 0.0, 0.050, 0.060)    # 1 cm apart: within hysteresis
    p = Params()
    m = make_map(_module(top_fn=top), p)
    a = analyze(m, p=p)
    g = m.geometry
    hit = corridor_scan(a, g, (1.2 + p.robot.foot_x, 0.0), (1.0, 0.0), 2.0, 0.27)
    free = plan_entry(a, g, hit.label, hit.xy, (1.2, 0.0), (1.0, 0.0), p.robot, p.align)
    pref = (free.entry_xy[0], 0.2)                 # a lane on the slightly worse side
    kept = plan_entry(a, g, hit.label, hit.xy, (1.2, 0.0), (1.0, 0.0), p.robot, p.align,
                      prefer_xy=pref)
    assert kept.entry_xy[1] == pytest.approx(0.2, abs=0.05) or kept.lane == 'centre'


def test_the_tile_centre_line_is_the_lane_not_the_modules_middle_f29():
    """22 Nov F29: the slope's near edge read 11 cm off; the lane is the tile's centre line."""
    p = Params()

    def top(u, y):
        return np.full_like(u, 0.08)
    p.align.lateral_search = 0.0
    off_module = _module(top_fn=top, half=0.4)           # the module's middle at y = 0

    def shifted(x, y):
        return off_module(x, y - 0.11)                  # ... read 11 cm to the left
    plan, _ = _plan(shifted, robot=(1.2, 0.0), p=p)
    assert abs(_lane_y(plan, p) - 0.11) < 0.03, plan.describe()   # as before: the middle
    p.align.line_xy = (1.2, 0.0)                         # the tile's centre line: y = 0
    plan, _ = _plan(shifted, robot=(1.2, 0.0), p=p)
    assert abs(_lane_y(plan, p)) < 0.02, plan.describe()
