"""
Regression tests for earlier review findings that still apply on korea_gt.

Each test names the finding it covers (C = critical, H = high, M = medium).
Frames, gravity alignment, the own height map and the camera cloud are gone:
korea_gt's /odom and lite3_elevation_mapper do those now (test_integration.py).
"""

import math

from lite3_uneven_terrain.alignment import align_command, AlignError
from lite3_uneven_terrain.common import (Cmd, FOOT_FLAT, FOOT_OBSTACLE, FOOT_ROUGH,
                                         FOOT_UNEVEN, FOOT_UNKNOWN, GAIT_FLAT, GAIT_RUGGED,
                                         State)
from lite3_uneven_terrain.imu_monitor import ImuMonitor
from lite3_uneven_terrain.params import Params, validate_params
from lite3_uneven_terrain.terrain_classifier import feet_report
import numpy as np
import pytest
from sim_helpers import Episode, SimRobot, World
from test_state_machine import drive_to_crossing, Driver, FLAT4, FWD, level_imu, PLAN

from conftest import analyze, box_patch, make_map  # noqa: I100


# ------------------------------------------------------------------ parameters
def test_imu_units_must_be_rad_or_deg():                              # H1
    p = Params()
    p.node.imu_rate_units = 'dps'
    errors, _ = validate_params(p)
    assert any('imu_rate_units' in e for e in errors)


def test_obstacle_height_below_region_height_is_a_warning():
    p = Params()
    p.height_map.obstacle_min_height = 0.20
    p.classifier.max_region_height = 0.22
    errors, warnings = validate_params(p)
    assert not errors
    assert any('stairs check' in w for w in warnings)


def test_slow_commands_warn():                                         # C3
    p = Params()
    p.align.min_lin_cmd, p.align.min_ang_cmd = 0.04, 0.08     # the old values
    _, warnings = validate_params(p)
    assert any('smallest commands' in w and 'align.min_lin_cmd' in w for w in warnings)
    _, warnings = validate_params(Params())
    assert not any('smallest commands' in w for w in warnings)


def test_small_standoff_warns_about_overshoot():                      # H7
    p = Params()
    p.align.standoff = 0.08                       # < 0.02 + 0.06 + 0.03
    _, warnings = validate_params(p)
    assert any('overshoot' in w for w in warnings)
    _, warnings = validate_params(Params())
    assert not any('overshoot' in w for w in warnings)


def test_short_gait_settle_warns():
    p = Params()
    p.gait.settle_time = 1.0                      # codes still going out until 1.0 s
    _, warnings = validate_params(p)
    assert any('settle_time' in w for w in warnings)


# --------------------------------------------------------------------- IMU units
def test_imu_rates_in_degrees_are_not_converted_twice():               # H1
    rad, deg = ImuMonitor(rate_units='rad'), ImuMonitor(rate_units='deg')
    rad.add(0.0, 0.0, 0.0, math.radians(20.0))
    deg.add(0.0, 0.0, 0.0, 20.0)
    assert rad.stats(0.0, 1.0).max_rate_dps == pytest.approx(20.0)
    assert deg.stats(0.0, 1.0).max_rate_dps == pytest.approx(20.0)


# ---------------------------------------------------------------- state machine
def test_reset_while_rugged_sends_the_flat_gait():                     # H2
    d = Driver()
    drive_to_crossing(d)
    assert d.sm.believed_gait == GAIT_RUGGED
    msg = d.sm.reset(d.t)
    assert 'SWITCH_TO_FLAT' in msg
    res = d.step()
    assert res.gait_request == GAIT_FLAT and res.cmd.is_zero()
    d.step(int(d.p.gait.flat_settle_time / 0.05) + 5)
    assert d.sm.state == State.FLAT and d.sm.believed_gait == GAIT_FLAT


def test_reset_while_flat_goes_straight_to_flat():
    d = Driver()
    d.step(3, uneven_ahead=0.8, plan=PLAN)
    assert d.sm.state == State.APPROACH
    d.sm.reset(d.t)
    assert d.sm.state == State.FLAT
    assert d.step().gait_request is None


def test_feet_trigger_respects_the_cooldown():                         # H10
    d = Driver()
    d.sm.last_flat_t = d.t                       # just came back to FLAT
    d.step(feet=(FOOT_UNEVEN, FOOT_FLAT, FOOT_FLAT, FOOT_FLAT))
    assert d.sm.state == State.FLAT
    d.step(int(d.p.trigger.cooldown / 0.05) + 1, feet=FLAT4)
    d.step(feet=(FOOT_UNEVEN, FOOT_FLAT, FOOT_FLAT, FOOT_FLAT))
    assert d.sm.state == State.SWITCH_TO_RUGGED


def test_missing_rugged_code_aborts_before_any_gait_request():          # M2
    d = Driver()
    d.step(3, uneven_ahead=0.8, plan=PLAN, rugged_ready=False)
    d.step(30, robot_xy=PLAN.staging_xy, uneven_ahead=0.1, plan=PLAN, rugged_ready=False)
    assert d.sm.state == State.ABORTED
    assert d.gait_requests() == []
    assert 'rugged gait code' in d.sm.abort_reason


def test_body_tilt_triggers_rugged_on_unmapped_ground():                # C5
    d = Driver()
    unknown = (FOOT_UNKNOWN,) * 4
    d.step(5, feet=unknown, body_tilt_deg=2.0)
    assert d.sm.state == State.FLAT
    d.step(feet=unknown, body_tilt_deg=8.0)
    assert d.sm.state == State.SWITCH_TO_RUGGED
    assert any('body tilted' in e for e in d.events())
    rocking = level_imu(std=3.0)                  # still on the terrain: body not level
    d.step(60, feet=unknown, body_tilt_deg=8.0, imu_exit=rocking)
    assert d.sm.state in (State.CROSSING, State.EXIT_CONFIRM)
    assert d.sm.believed_gait == GAIT_RUGGED
    assert d.sm.touched_terrain               # already on it: no 'never touched' exit
    d.step(40, feet=unknown, body_tilt_deg=0.5)   # level again for > confirm_time
    assert d.sm.state in (State.SWITCH_TO_FLAT, State.FLAT)


def test_body_tilt_needs_planner_motion_and_can_be_disabled():
    d = Driver()
    d.step(3, planner_cmd=Cmd.zero(), body_tilt_deg=9.0)
    assert d.sm.state == State.FLAT
    p = Params()
    p.trigger.imu_tilt_deg = 0.0
    d = Driver(p)
    d.step(3, planner_cmd=FWD, body_tilt_deg=20.0)
    assert d.sm.state == State.FLAT


def test_aligned_hysteresis_keeps_the_settle_timer():                   # M6
    d = Driver()
    d.step(3, uneven_ahead=0.8, plan=PLAN)
    sx, sy = PLAN.staging_xy
    d.step(4, robot_xy=(sx, sy), plan=PLAN, uneven_ahead=0.1)
    since = d.sm.aligned_since
    assert since is not None
    d.step(1, robot_xy=(sx + 0.03, sy), plan=PLAN, uneven_ahead=0.1)   # outside 1x, inside 1.6x
    assert d.sm.aligned_since == since


# -------------------------------------------------------------- classifier, maps
def test_foot_next_to_stairs_is_not_uneven():                           # H11
    """Stairs read 'obstacle' (never forces rugged); other too-high ground reads 'rough'."""
    p = Params()
    p.classifier.max_region_height = 0.10        # make a 15 cm block 'too high'
    m = make_map(box_patch(0.5, 1.0, -0.5, 0.5, 0.15), p)
    a = analyze(m, 0.0, p)
    assert a.too_high and not a.eligible and not a.stairs
    rep = feet_report(a, m.geometry, np.array([[0.5, 0.0]]), 0.06)
    assert rep.status == [FOOT_ROUGH]
    a.stairs = set(a.too_high)                   # the same block, flagged as stairs
    rep = feet_report(a, m.geometry, np.array([[0.5, 0.0]]), 0.06)
    assert rep.status == [FOOT_OBSTACLE]


def test_rotate_first_sends_no_sub_deadband_linear_command():           # A12
    p = Params()
    err = AlignError(ex=0.3, ey=0.1, eyaw=math.radians(40.0), distance=0.32)
    cmd = align_command(err, p.align)
    assert cmd.vx == 0.0 and cmd.vy == 0.0 and abs(cmd.wz) >= p.align.min_ang_cmd


# ------------------------------------------------------------- end to end, blind
def test_sideways_walk_onto_unmapped_patch_goes_rugged():               # C5, S6 in the sim
    p = Params()
    world = World(walls=False)
    robot = SimRobot(2.25, -1.2, 0.0, p)          # beside the patch, walking left onto it
    ep = Episode(world, robot, (2.25, 1.2), p, mode='lateral', sensors_on=False)
    ep.run(duration=30.0)
    assert State.SWITCH_TO_RUGGED in ep.states_visited(), ep.dump()
    flat_ticks = [r for r in ep.log if r['on_patch'] and r['gait'] != GAIT_RUGGED]
    assert len(flat_ticks) < 40, f'{len(flat_ticks)} ticks on the patch in flat gait'
