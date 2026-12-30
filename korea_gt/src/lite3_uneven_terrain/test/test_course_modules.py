"""
The three course modules photographed on 4 Nov, and all three back to back.

    blocks    7 x 6 cubes of 17 cm, tops 0 to 15 cm
    ramps     four OSB slabs in a pinwheel, each tilted another way, 3 to 15 cm
    ladder    10 cm frame with four 3 cm slots across the direction of travel

Every run checks: rugged whenever a foot is on a module, the switch happens
standing still about `standoff` before the edge and square to it, and the
robot ends past the module in FLAT with the flat gait.
"""

import math

from lite3_uneven_terrain.common import GAIT_FLAT, GAIT_RUGGED, State
from lite3_uneven_terrain.params import Params
import pytest
from sim_helpers import course, Episode, ladder_module, ramp_module, SimRobot


def _run(world, x_end, p=None, y0=0.0, duration=110.0, **robot_kw):
    p = p or Params()
    robot = SimRobot(0.0, y0, 0.0, p, **robot_kw)
    return Episode(world, robot, (x_end + 1.6, 0.0), p).run(duration=duration), p


def _assert_safe(ep):
    on_flat = [r for r in ep.log if r['on_patch'] and r['gait'] != GAIT_RUGGED]
    assert not on_flat, f'{len(on_flat)} ticks on a module in the flat gait\n{ep.dump()}'
    assert any(r['on_patch'] for r in ep.log), 'never reached the module'
    assert ep.log[-1]['state'] == State.FLAT, ep.dump()
    assert ep.pipe.sm.believed_gait == GAIT_FLAT
    for r in ep.log:
        if r['state'] in (State.SWITCH_TO_RUGGED, State.SWITCH_TO_FLAT):
            assert r['cmd'].is_zero(), 'gait switches happen standing still'


def _switch_gap(ep, x0, p):
    x, _, yaw, _ = ep.switch_poses['SWITCH_TO_RUGGED']
    return x0 - (x + p.robot.foot_x * math.cos(yaw)), yaw


def _rugged_switches(ep):
    return sum(1 for _, e in ep.events if e.startswith('[') and '-> SWITCH_TO_RUGGED]' in e)


def _no_turns_on_terrain(ep, p):
    turning = [r for r in ep.log if r['on_patch'] and r['state'] == State.CROSSING
               and abs(r['cmd'].wz) > p.crossing.max_wz + 1e-9]
    assert not turning


@pytest.fixture(scope='module')
def ladder_run():
    world, x0, x1 = ladder_module()
    ep, p = _run(world, x1, y0=0.12)
    return ep, p, x0, x1


@pytest.fixture(scope='module')
def ramp_run():
    world, x0, x1 = ramp_module()
    ep, p = _run(world, x1)
    return ep, p, x0, x1


def test_ladder_is_crossed_safely(ladder_run):
    ep, p, x0, _ = ladder_run
    _assert_safe(ep)
    gap, yaw = _switch_gap(ep, x0, p)
    assert p.align.standoff - 0.03 <= gap <= p.align.standoff + 0.09, ep.dump()
    assert abs(math.degrees(yaw)) < 4.0


def test_ladder_has_no_best_lane_so_the_centre_is_used(ladder_run):
    """Slots run across the whole width: every lane scores the same."""
    ep, _, _, _ = ladder_run
    plans = [e for _, e in ep.events if 'SWITCH_TO_RUGGED] at staging pose' in e]
    assert plans, ep.dump()
    y_switch = ep.switch_poses['SWITCH_TO_RUGGED'][1]
    tol = ep.p.align.pos_tolerance        # the switch pose is within the tolerance
    assert abs(y_switch) < tol + 0.01, f'started 12 cm off centre, switched at y={y_switch:+.3f}'
    plan = ep.pipe.sm.locked_plan
    assert plan is None or plan.lane == 'centre'


def test_ladder_exit_waits_for_the_rear_feet(ladder_run):
    ep, p, _, x1 = ladder_run
    x, _, _, _ = ep.switch_poses['SWITCH_TO_FLAT']
    rear = x - p.robot.foot_x - p.robot.foot_radius
    assert rear >= x1, f'rear feet {rear:.3f} m, far edge {x1:.3f} m'


def test_ramps_are_crossed_safely(ramp_run):
    ep, p, x0, _ = ramp_run
    _assert_safe(ep)
    gap, _ = _switch_gap(ep, x0, p)
    assert p.align.standoff - 0.03 <= gap <= p.align.standoff + 0.09, ep.dump()
    _no_turns_on_terrain(ep, p)


def test_ramps_lane_starts_where_the_slabs_are_low(ramp_run):
    """The pinwheel's near edge is low on one side only: the lane goes there."""
    ep, _, _, _ = ramp_run
    switch = [e for _, e in ep.events if 'at staging pose' in e]
    assert switch, ep.dump()
    step_cm = float(switch[0].split('entry step ')[1].split(' cm')[0])
    assert step_cm < 10.0, switch[0]


def test_whole_course_is_one_rugged_zone():
    """Blocks, ramps, ladder back to back: one switch to rugged, one back."""
    world, x0, x_end = course()
    ep, p = _run(world, x_end, duration=150.0)
    _assert_safe(ep)
    assert _rugged_switches(ep) == 1, ep.dump()
    x, _, _, _ = ep.switch_poses['SWITCH_TO_FLAT']
    assert x - p.robot.foot_x - p.robot.foot_radius >= x_end, ep.dump()
    _no_turns_on_terrain(ep, p)


def test_imu_mounting_offset_does_not_block_the_exit():
    """2.5 deg pitch offset: measured against the standing attitude, still level."""
    world, x0, x1 = ladder_module()
    ep, _ = _run(world, x1, imu_offset_deg=(0.0, 2.5))
    _assert_safe(ep)
    exits = [e for _, e in ep.events if '-> SWITCH_TO_FLAT]' in e]
    assert exits and 'body level' in exits[0], ep.dump()


def test_planner_after_mid_takes_over_with_a_capped_turn():
    p = Params()
    p.crossing.planner_after_mid = True
    world, x0, x1 = ladder_module()
    ep, _ = _run(world, x1, p=p)
    _assert_safe(ep)
    assert any('planner steers' in e for _, e in ep.events), ep.dump()
    for r in ep.log:
        if r['state'] == State.CROSSING:
            assert abs(r['cmd'].wz) <= p.crossing.max_wz + 1e-9
