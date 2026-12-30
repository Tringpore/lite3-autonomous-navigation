"""State machine driven by hand-made observations (no map, no sensors)."""

import math

from lite3_uneven_terrain.alignment import EntryPlan
from lite3_uneven_terrain.common import (Cmd, FOOT_FLAT, FOOT_UNEVEN, FOOT_UNKNOWN, GAIT_FLAT,
                                         GAIT_RUGGED, State)
from lite3_uneven_terrain.imu_monitor import ImuStats
from lite3_uneven_terrain.params import Params
from lite3_uneven_terrain.state_machine import Observation, TerrainStateMachine, ZoneInfo
import pytest


FLAT4 = (FOOT_FLAT,) * 4
SETTLE = int(round(Params().gait.settle_time / 0.05)) + 5     # ticks for a gait switch
SETTLE_FLAT = int(round(Params().gait.flat_settle_time / 0.05)) + 5   # ... back to flat
FWD = Cmd(0.3, 0.0, 0.0)
PLAN = EntryPlan(staging_xy=(1.0, 0.0), heading=0.0, entry_xy=(1.25, 0.0),
                 normal=(-1.0, 0.0), entry_step_height=0.15, lateral_offset=0.0,
                 edge_quality='snapped', edge_angle_deg=0.0, feasible=True, label=1)


def level_imu(n=30, rate=5.0, roll=0.2, pitch=-0.3, std=0.4):
    return ImuStats(n=n, mean_roll_deg=roll, mean_pitch_deg=pitch, std_roll_deg=std,
                    std_pitch_deg=std, max_rate_dps=rate, last_t=0.0)


def obs(t, **kw):
    base = {'t': t, 'planner_cmd': FWD, 'robot_xy': (0.0, 0.0), 'robot_yaw': 0.0,
            'feet': FLAT4, 'imu_exit': level_imu(), 'imu_settle': level_imu()}
    base.update(kw)
    return Observation(**base)


class Driver:
    """Steps the machine at 20 Hz and records every result."""

    def __init__(self, p=None, step_mode=False):
        self.p = p or Params()
        self.sm = TerrainStateMachine(self.p, step_mode=step_mode)
        self.t = 0.0
        self.results = []

    def step(self, n=1, **kw):
        res = None
        for _ in range(n):
            res = self.sm.step(obs(self.t, **kw))
            self.results.append(res)
            self.t += 0.05
        return res

    def gait_requests(self):
        return [r.gait_request for r in self.results if r.gait_request]

    def events(self):
        return [e for r in self.results for e in r.events]


def drive_to_crossing(d: Driver):
    d.step(3, uneven_ahead=0.8, plan=PLAN)
    assert d.sm.state == State.APPROACH
    d.step(15, robot_xy=PLAN.staging_xy, uneven_ahead=0.1, plan=PLAN)
    assert d.sm.state == State.SWITCH_TO_RUGGED
    d.step(SETTLE, robot_xy=PLAN.staging_xy)
    assert d.sm.state == State.CROSSING


# --------------------------------------------------------------------- FLAT
def test_flat_passes_planner_through():
    d = Driver()
    res = d.step()
    assert res.state == State.FLAT and res.cmd == FWD


def test_flat_stops_when_planner_stale():
    res = Driver().step(planner_cmd=None)
    assert res.cmd.is_zero()


def test_trigger_needs_debounce():
    d = Driver()
    d.step(2, uneven_ahead=0.8, plan=PLAN)
    assert d.sm.state == State.FLAT
    d.step(1, uneven_ahead=0.8, plan=PLAN)
    assert d.sm.state == State.APPROACH


def test_no_trigger_when_planner_not_moving():
    d = Driver()
    d.step(10, planner_cmd=Cmd(0.0, 0.0, 0.5), uneven_ahead=0.5, plan=PLAN)
    assert d.sm.state == State.FLAT


def test_no_trigger_beyond_lookahead():
    d = Driver()
    d.step(10, uneven_ahead=d.p.trigger.lookahead + 0.1, plan=PLAN)
    assert d.sm.state == State.FLAT


def test_lateral_motion_also_triggers():
    d = Driver()
    d.step(3, planner_cmd=Cmd(0.0, 0.25, 0.0), uneven_ahead=0.6, plan=PLAN)
    assert d.sm.state == State.APPROACH


def test_feet_already_on_terrain_forces_rugged():
    d = Driver()
    res = d.step(feet=(FOOT_UNEVEN, FOOT_FLAT, FOOT_FLAT, FOOT_FLAT))
    assert res.state == State.SWITCH_TO_RUGGED
    assert res.gait_request == GAIT_RUGGED
    assert res.cmd.is_zero()


# ----------------------------------------------------------------- APPROACH
def test_approach_drives_to_staging_then_settles():
    d = Driver()
    d.step(3, uneven_ahead=0.8, plan=PLAN)
    res = d.step(robot_xy=(0.5, 0.0), uneven_ahead=0.4, plan=PLAN)
    assert res.state == State.APPROACH and res.cmd.vx > 0
    d.step(5, robot_xy=PLAN.staging_xy, uneven_ahead=0.1, plan=PLAN)
    assert d.sm.state == State.APPROACH, 'must settle for align.settle_time first'
    d.step(10, robot_xy=PLAN.staging_xy, uneven_ahead=0.1, plan=PLAN)
    assert d.sm.state == State.SWITCH_TO_RUGGED


def test_approach_false_alarm_returns_to_flat():
    d = Driver()
    d.step(3, uneven_ahead=0.8, plan=PLAN)
    d.step(40, robot_xy=(0.5, 0.0))           # terrain no longer seen
    assert d.sm.state == State.FLAT


def test_approach_timeout_aborts():
    p = Params()
    p.align.timeout = 1.0
    d = Driver(p)
    d.step(3, uneven_ahead=0.8, plan=PLAN)
    d.step(30, robot_xy=(0.0, 0.0), uneven_ahead=0.8, plan=PLAN)
    assert d.sm.state == State.ABORTED
    assert 'timed out' in d.sm.abort_reason
    assert d.step(robot_xy=(0.0, 0.0)).cmd.is_zero()


def test_overshoot_during_approach_switches_immediately():
    d = Driver()
    d.step(3, uneven_ahead=0.8, plan=PLAN)
    res = d.step(feet=(FOOT_UNEVEN, FOOT_UNEVEN, FOOT_FLAT, FOOT_FLAT), plan=PLAN)
    assert res.state == State.SWITCH_TO_RUGGED


def test_replan_only_while_far():
    d = Driver()
    d.step(3, uneven_ahead=0.8, plan=PLAN)
    moved = EntryPlan(**{**PLAN.__dict__, 'staging_xy': (1.2, 0.0)})
    d.step(robot_xy=(0.0, 0.0), uneven_ahead=0.8, plan=moved)
    assert d.sm.locked_plan.staging_xy == (1.2, 0.0)
    again = EntryPlan(**{**PLAN.__dict__, 'staging_xy': (1.4, 0.0)})
    d.step(robot_xy=(1.15, 0.0), uneven_ahead=0.2, plan=again)
    assert d.sm.locked_plan.staging_xy == (1.2, 0.0), 'no re-plan when this close'


# ---------------------------------------------------------- SWITCH / CROSS
def test_rugged_code_missing_aborts():
    d = Driver()
    d.step(3, uneven_ahead=0.8, plan=PLAN)
    d.step(15, robot_xy=PLAN.staging_xy, uneven_ahead=0.1, plan=PLAN)
    d.step(robot_xy=PLAN.staging_xy, rugged_ready=False)
    assert d.sm.state == State.ABORTED
    assert 'rugged_code' in d.sm.abort_reason


def test_switch_waits_for_settle_time_and_body_rate():
    d = Driver()
    d.step(3, uneven_ahead=0.8, plan=PLAN)
    d.step(15, robot_xy=PLAN.staging_xy, uneven_ahead=0.1, plan=PLAN)
    d.step(SETTLE, robot_xy=PLAN.staging_xy, imu_settle=level_imu(rate=60.0))
    assert d.sm.state == State.SWITCH_TO_RUGGED, 'settle time passed but body still shaking'
    d.step(2, robot_xy=PLAN.staging_xy, imu_settle=level_imu(rate=5.0))
    assert d.sm.state == State.CROSSING


def test_switch_settle_timeout_continues_with_warning():
    d = Driver()
    d.step(3, uneven_ahead=0.8, plan=PLAN)
    d.step(15, robot_xy=PLAN.staging_xy, uneven_ahead=0.1, plan=PLAN)
    d.step(130, robot_xy=PLAN.staging_xy, imu_settle=level_imu(rate=60.0))
    assert d.sm.state == State.CROSSING
    assert any('[WARN]' in e for e in d.events())


def test_crossing_does_not_exit_before_touching_terrain():
    d = Driver()
    drive_to_crossing(d)
    d.step(20, robot_xy=PLAN.staging_xy, feet=FLAT4, feet_min_dist=0.12)
    assert d.sm.state == State.CROSSING


def test_crossing_ignores_planner_by_default():
    d = Driver()
    drive_to_crossing(d)
    res = d.step(planner_cmd=Cmd(0.8, 0.5, 1.0), feet=(FOOT_UNEVEN,) * 4)
    assert res.cmd == Cmd(d.p.crossing.straight_speed, 0.0, 0.0), 'straight on, no turn'


def test_crossing_fallback_walks_straight_holding_heading():
    d = Driver()
    drive_to_crossing(d)
    res = d.step(planner_cmd=None, robot_yaw=0.1, feet=(FOOT_UNEVEN,) * 4)
    assert res.cmd.vx == pytest.approx(d.p.crossing.straight_speed)
    assert res.cmd.wz < 0, 'turns back toward the entry heading'


def test_crossing_holds_the_lane():
    d = Driver()
    drive_to_crossing(d)
    z = ZoneInfo(base_s=0.3, rear_s=0.1, front_s=0.5, lateral_error=0.06, blocked=True)
    res = d.step(feet=(FOOT_UNEVEN,) * 4, zone=z)
    assert -d.p.crossing.max_vy <= res.cmd.vy < 0, 'left of the lane: step right'
    z = ZoneInfo(base_s=0.3, rear_s=0.1, front_s=0.5, lateral_error=0.01, blocked=True)
    assert d.step(feet=(FOOT_UNEVEN,) * 4, zone=z).cmd.vy == 0.0


def test_crossing_lane_line_is_the_plan_entry():
    d = Driver()
    drive_to_crossing(d)
    assert d.sm.crossing_line() == (PLAN.entry_xy, PLAN.heading)


def test_planner_after_mid_is_gated_and_capped():
    p = Params()
    p.crossing.planner_after_mid = True
    d = Driver(p)
    drive_to_crossing(d)
    wild = Cmd(0.8, 0.5, 1.0)
    before = ZoneInfo(base_s=0.3, rear_s=0.1, front_s=0.5, lateral_error=0.0, blocked=True,
                      run=(0.0, 1.2), past_mid=False)
    assert d.step(planner_cmd=wild, feet=(FOOT_UNEVEN,) * 4, zone=before).cmd.wz == 0.0
    after = ZoneInfo(base_s=0.7, rear_s=0.5, front_s=0.9, lateral_error=0.0, blocked=True,
                     run=(0.0, 1.2), past_mid=True)
    res = d.step(planner_cmd=wild, feet=(FOOT_UNEVEN,) * 4, zone=after)
    c = p.crossing
    assert res.cmd == Cmd(c.max_vx, c.max_vy, c.planner_max_wz)
    assert any('planner steers' in e for e in d.events())
    # Planner silent after the middle: straight on along the heading it chose.
    res = d.step(planner_cmd=None, robot_yaw=0.2, feet=(FOOT_UNEVEN,) * 4, zone=after)
    assert res.cmd.vx == pytest.approx(c.straight_speed)
    assert d.sm.crossing_heading == pytest.approx(0.0)    # yaw when the planner last steered


def test_zone_ahead_blocks_exit():
    """Rear feet clear, but the next module starts within merge_gap: stay rugged."""
    d = Driver()
    drive_to_crossing(d)
    d.step(20, feet=(FOOT_UNEVEN,) * 4, feet_min_dist=0.0)
    z = ZoneInfo(base_s=1.6, rear_s=1.4, front_s=1.8, lateral_error=0.0, blocked=True,
                 why='next module 0.40 m ahead')
    d.step(60, feet=FLAT4, feet_min_dist=0.4, zone=z)
    assert d.sm.state == State.CROSSING
    assert d.sm.believed_gait == GAIT_RUGGED


# --------------------------------------------------------------------- EXIT
def cross_and_clear(d: Driver):
    drive_to_crossing(d)
    d.step(20, feet=(FOOT_UNEVEN,) * 4, feet_min_dist=0.0)
    d.step(1, feet=FLAT4, feet_min_dist=0.15)
    assert d.sm.state == State.EXIT_CONFIRM


def test_full_nominal_cycle_and_gait_requests():
    d = Driver()
    cross_and_clear(d)
    d.step(30, feet=FLAT4, feet_min_dist=0.15)
    assert d.sm.state == State.SWITCH_TO_FLAT
    d.step(SETTLE_FLAT, feet=FLAT4, feet_min_dist=0.5)
    assert d.sm.state == State.FLAT
    assert d.gait_requests() == [GAIT_RUGGED, GAIT_FLAT]
    assert d.sm.believed_gait == GAIT_FLAT


def test_exit_needs_margin_from_terrain():
    d = Driver()
    drive_to_crossing(d)
    d.step(5, feet=(FOOT_UNEVEN,) * 4)
    d.step(10, feet=FLAT4, feet_min_dist=0.02)
    assert d.sm.state == State.CROSSING


def test_exit_needs_level_imu_for_confirm_time():
    d = Driver()
    cross_and_clear(d)
    d.step(20, feet=FLAT4, feet_min_dist=0.15, imu_exit=level_imu(pitch=6.0))
    assert d.sm.state == State.EXIT_CONFIRM, 'pitched body must not switch to flat'
    d.step(26, feet=FLAT4, feet_min_dist=0.15)
    assert d.sm.state == State.SWITCH_TO_FLAT


def test_exit_rocking_body_blocks_until_imu_timeout():
    """The original idea (IMU ~0 deg) is kept as a confirmation, with a timeout."""
    d = Driver()
    cross_and_clear(d)
    rocking = level_imu(std=3.0)
    d.step(60, feet=FLAT4, feet_min_dist=0.15, imu_exit=rocking)
    assert d.sm.state == State.EXIT_CONFIRM
    d.step(30, feet=FLAT4, feet_min_dist=0.15, imu_exit=rocking)
    assert d.sm.state == State.SWITCH_TO_FLAT
    assert any('IMU not level' in e for e in d.events())


def test_exit_reverts_if_foot_back_on_terrain():
    d = Driver()
    cross_and_clear(d)
    back = (FOOT_FLAT, FOOT_FLAT, FOOT_UNEVEN, FOOT_FLAT)
    d.step(2, feet=back, feet_min_dist=0.0)
    assert d.sm.state == State.EXIT_CONFIRM, 'one or two noisy ticks are ignored'
    d.step(1, feet=back, feet_min_dist=0.0)
    assert d.sm.state == State.CROSSING


def test_crossing_state_survives_exit_bounce():
    d = Driver()
    cross_and_clear(d)
    d.step(3, feet=(FOOT_UNEVEN,) * 4, feet_min_dist=0.0)
    assert d.sm.state == State.CROSSING
    assert d.sm.touched_terrain, 'contact must be remembered across the bounce'
    d.step(1, feet=FLAT4, feet_min_dist=0.15)
    assert d.sm.state == State.EXIT_CONFIRM


def test_unknown_feet_close_to_terrain_block_exit():
    d = Driver()
    drive_to_crossing(d)
    d.step(5, feet=(FOOT_UNEVEN,) * 4)
    d.step(10, feet=(FOOT_UNKNOWN, FOOT_UNKNOWN, FOOT_FLAT, FOOT_FLAT), feet_min_dist=0.08)
    assert d.sm.state == State.CROSSING


def test_unknown_feet_far_from_terrain_need_imu_confirmation():
    d = Driver()
    drive_to_crossing(d)
    d.step(5, feet=(FOOT_UNEVEN,) * 4)
    unmapped = (FOOT_UNKNOWN, FOOT_UNKNOWN, FOOT_FLAT, FOOT_FLAT)
    d.step(1, feet=unmapped, feet_min_dist=0.3)
    assert d.sm.state == State.EXIT_CONFIRM
    d.step(120, feet=unmapped, feet_min_dist=0.3, imu_exit=level_imu(std=3.0))
    assert d.sm.state == State.EXIT_CONFIRM, 'no IMU timeout when the map is unsure'
    d.step(30, feet=unmapped, feet_min_dist=0.3)
    assert d.sm.state == State.SWITCH_TO_FLAT


def test_cooldown_after_returning_to_flat():
    d = Driver()
    cross_and_clear(d)
    d.step(30, feet=FLAT4, feet_min_dist=0.15)
    d.step(SETTLE_FLAT, feet=FLAT4, feet_min_dist=0.5)
    assert d.sm.state == State.FLAT
    d.step(5, uneven_ahead=0.5, plan=PLAN)
    assert d.sm.state == State.FLAT, 'cooldown blocks an immediate re-trigger'
    d.step(25, uneven_ahead=0.5, plan=PLAN)
    assert d.sm.state == State.APPROACH


# ------------------------------------------------------------ data / safety
def test_stale_data_freezes_outside_flat():
    d = Driver()
    drive_to_crossing(d)
    res = d.step(data_ok=False, data_issues=('odometry stale',), feet=(FOOT_UNEVEN,) * 4)
    assert res.cmd.is_zero() and res.state == State.CROSSING
    assert res.info['hold_for_data'] is True


def test_stop_if_blind_in_flat():
    p = Params()
    p.safety.stop_if_blind = True
    res = Driver(p).step(data_ok=False)
    assert res.cmd.is_zero()


def test_global_clamp_applies_in_flat():
    res = Driver().step(planner_cmd=Cmd(5.0, -5.0, 9.0))
    s = Params().safety
    assert res.cmd == Cmd(s.max_vx, -s.max_vy, s.max_wz)


def test_reset_from_aborted():
    p = Params()
    p.align.timeout = 0.5
    d = Driver(p)
    d.step(3, uneven_ahead=0.8, plan=PLAN)
    d.step(20, uneven_ahead=0.8, plan=PLAN)
    assert d.sm.state == State.ABORTED
    msg = d.sm.reset(d.t)
    assert d.sm.state == State.FLAT and 'reset' in msg


# ------------------------------------------------------------------ STEP MODE
def test_step_mode_holds_until_confirmed():
    d = Driver(step_mode=True)
    res = d.step(5, uneven_ahead=0.8, plan=PLAN)
    assert res.state == State.FLAT and res.awaiting_confirm and res.cmd.is_zero()
    assert 'APPROACH' in res.pending
    assert 'confirmed' in d.sm.confirm()
    res = d.step(uneven_ahead=0.8, plan=PLAN)
    assert res.state == State.APPROACH and not res.awaiting_confirm


def test_step_mode_pending_cleared_when_condition_disappears():
    d = Driver(step_mode=True)
    d.step(5, uneven_ahead=0.8, plan=PLAN)
    d.step(1)                                   # terrain gone, planner still moving
    assert d.sm.pending is None
    assert 'nothing pending' in d.sm.confirm()


def test_step_mode_holds_still_after_pending_is_withdrawn():
    """terrain_2 bag: a flickering trigger let the planner walk the dog on."""
    d = Driver(step_mode=True)
    d.step(5, uneven_ahead=0.8, plan=PLAN)
    assert d.sm.pending is not None
    res = d.step(1, uneven_ahead=None)           # terrain not seen on this tick
    assert d.sm.state == State.FLAT and res.cmd.is_zero()
    hold = d.p.trigger.pending_hold_s
    for _ in range(int(hold / 0.05) - 3):
        assert d.step(1, uneven_ahead=None).cmd.is_zero()
    d.step(int(hold / 0.05) + 5, uneven_ahead=None)
    assert d.step(1, uneven_ahead=None).cmd == FWD       # hold over: passes through again


def test_no_hold_outside_step_mode():
    d = Driver()
    d.step(3, uneven_ahead=0.8, plan=PLAN)
    d.sm.reset(d.t)
    assert d.step(1).cmd == FWD


def test_trigger_survives_flicker():
    """terrain_2 bag: terrain in view on about half the ticks must still trigger."""
    d = Driver()
    for i in range(6):
        d.step(1, uneven_ahead=0.8 if i % 2 == 0 else None, plan=PLAN)
    assert d.sm.state == State.APPROACH


def test_trigger_count_restarts_after_a_long_gap():
    d = Driver()
    d.step(2, uneven_ahead=0.8, plan=PLAN)
    d.step(d.p.trigger.miss_ticks + 2, uneven_ahead=None)
    assert d.sm.trigger_count == 0
    d.step(2, uneven_ahead=0.8, plan=PLAN)
    assert d.sm.state == State.FLAT


def test_trigger_never_fires_on_a_tick_without_terrain():
    d = Driver()
    d.step(2, uneven_ahead=0.8, plan=PLAN)
    d.step(1, uneven_ahead=None)
    assert d.sm.state == State.FLAT
    d.step(1, uneven_ahead=0.8, plan=PLAN)
    assert d.sm.state == State.APPROACH


def test_step_mode_never_delays_abort():
    p = Params()
    p.align.timeout = 0.5
    d = Driver(p, step_mode=True)
    d.step(5, uneven_ahead=0.8, plan=PLAN)
    d.sm.confirm()
    d.step(1, uneven_ahead=0.8, plan=PLAN)
    assert d.sm.state == State.APPROACH
    d.step(20, uneven_ahead=0.8, plan=PLAN)
    assert d.sm.state == State.ABORTED


def test_events_are_human_readable():
    d = Driver()
    d.step(3, uneven_ahead=0.8, plan=PLAN)
    ev = d.events()
    assert any(e.startswith('[FLAT -> APPROACH]') and '0.80 m' in e for e in ev)


def test_heading_used_for_scan_while_approaching():
    d = Driver()
    assert d.sm.travel_heading() is None
    d.step(3, uneven_ahead=0.8, plan=EntryPlan(**{**PLAN.__dict__, 'heading': 0.3}))
    assert d.sm.travel_heading() == pytest.approx(0.3)
    assert math.isfinite(d.sm.travel_heading())


# ------------------------------------------------------- keep_rugged (8 Nov)
def test_keep_rugged_holds_the_gait_after_a_module():
    d = Driver()
    d.sm.keep_rugged = True
    cross_and_clear(d)
    d.step(30, feet=FLAT4, feet_min_dist=0.15)
    assert d.sm.state == State.RUGGED_HOLD
    assert d.gait_requests() == [GAIT_RUGGED], 'no flat gait code between modules'
    assert d.sm.believed_gait == GAIT_RUGGED
    res = d.step(feet=FLAT4, planner_cmd=Cmd(0.1, 0.05, 0.2))
    assert res.cmd.as_tuple() == pytest.approx((0.1, 0.05, 0.2)), 'planner passes through'


def test_rugged_hold_crosses_the_next_module_without_approach_or_switch():
    d = Driver()
    d.sm.keep_rugged = True
    cross_and_clear(d)
    d.step(30, feet=FLAT4, feet_min_dist=0.15)
    d.step(25, feet=FLAT4)                                     # past the cooldown
    d.step(2, uneven_ahead=0.9, plan=PLAN)
    assert d.sm.state == State.RUGGED_HOLD, 'far away: keep walking with the planner'
    d.step(5, uneven_ahead=0.3, robot_xy=(2.0, 1.0), robot_yaw=0.5)
    assert d.sm.state == State.CROSSING
    assert d.gait_requests() == [GAIT_RUGGED]
    (ox, oy), h = d.sm.crossing_line()
    assert (ox, oy) == (2.0, 1.0) and h == pytest.approx(0.5), 'straight on from where it is'
    assert State.APPROACH not in [r.state for r in d.results[-5:]]


def test_rugged_hold_feet_on_terrain_cross_at_once():
    d = Driver()
    d.sm.keep_rugged = True
    cross_and_clear(d)
    d.step(30, feet=FLAT4, feet_min_dist=0.15)
    d.step(25, feet=FLAT4)
    d.step(feet=(FOOT_UNEVEN, FOOT_UNEVEN, FOOT_FLAT, FOOT_FLAT))
    assert d.sm.state == State.CROSSING


def test_rugged_hold_switches_to_flat_when_cleared():
    d = Driver()
    d.sm.keep_rugged = True
    cross_and_clear(d)
    d.step(30, feet=FLAT4, feet_min_dist=0.15)
    assert d.sm.state == State.RUGGED_HOLD
    d.sm.keep_rugged = False
    res = d.step(feet=FLAT4)
    assert d.sm.state == State.SWITCH_TO_FLAT and res.cmd.is_zero()
    d.step(SETTLE_FLAT, feet=FLAT4)
    assert d.sm.state == State.FLAT
    assert d.gait_requests() == [GAIT_RUGGED, GAIT_FLAT]


def test_rugged_hold_reset_sends_flat():
    d = Driver()
    d.sm.keep_rugged = True
    cross_and_clear(d)
    d.step(30, feet=FLAT4, feet_min_dist=0.15)
    d.sm.reset(d.t)
    assert d.sm.state == State.SWITCH_TO_FLAT


def test_rugged_hold_step_mode_waits_before_crossing():
    d = Driver()
    d.sm.keep_rugged = True
    cross_and_clear(d)
    d.step(30, feet=FLAT4, feet_min_dist=0.15)
    d.step(25, feet=FLAT4)
    d.sm.step_mode = True
    res = d.step(5, uneven_ahead=0.3)
    assert d.sm.state == State.RUGGED_HOLD and res.awaiting_confirm and res.cmd.is_zero()
    d.sm.confirm()
    d.step(uneven_ahead=0.3)
    assert d.sm.state == State.CROSSING


def test_dash_on_to_the_pipe_still_then_dash():
    """22 Nov, the roller: the usual speed to dash_gap before the pipe, still, then dash_speed."""
    p = Params()
    p.crossing.dash, p.crossing.dash_speed = True, 0.45
    d = Driver(p)
    drive_to_crossing(d)
    on = (FOOT_UNEVEN, FOOT_FLAT, FOOT_FLAT, FOOT_FLAT)
    res = d.step(feet=on, robot_xy=(1.1, 0.0), pipe_ahead=0.5)
    assert res.cmd.vx == pytest.approx(p.crossing.straight_speed)
    res = d.step(feet=on, robot_xy=(1.5, 0.0), pipe_ahead=0.08)
    assert res.cmd.is_zero()
    res = d.step(int(p.crossing.dash_pause / 0.05) - 2, feet=on, robot_xy=(1.5, 0.0),
                 pipe_ahead=0.08)
    assert res.cmd.is_zero()
    res = d.step(3, feet=on, robot_xy=(1.5, 0.0), pipe_ahead=0.08)
    assert res.cmd.vx == pytest.approx(0.45)
    res = d.step(feet=on, robot_xy=(1.7, 0.0), pipe_ahead=None)      # over it: on fast
    assert res.cmd.vx == pytest.approx(0.45)
    assert sum('[DASH]' in e for e in d.events()) == 3, d.events()


def test_dash_without_a_pipe_goes_on_at_the_usual_speed_after_max_creep():
    # 23 Nov review: no pipe seen is no reason for the fast, unsteered phase (it may not be a
    # roller): on at straight_speed, and a pipe seen later still gets its stop and dash.
    p = Params()
    p.crossing.dash = True
    d = Driver(p)
    drive_to_crossing(d)
    on = (FOOT_UNEVEN, FOOT_FLAT, FOOT_FLAT, FOOT_FLAT)
    d.step(feet=on, robot_xy=(1.1, 0.0))
    far = 1.1 + p.crossing.dash_max_creep + 0.05
    res = d.step(feet=on, robot_xy=(far, 0.0))
    assert res.cmd.vx == pytest.approx(p.crossing.straight_speed)
    assert d.sm.dash_phase == 'creep'
    assert sum('no pipe' in e for e in d.events()) == 1, d.events()
    d.step(feet=on, robot_xy=(far + 0.1, 0.0))
    assert sum('no pipe' in e for e in d.events()) == 1, 'said once'
    res = d.step(feet=on, robot_xy=(far + 0.2, 0.0), pipe_ahead=0.08)
    assert res.cmd.is_zero() and d.sm.dash_phase == 'pause'


def test_the_dash_ends_after_dash_go_max_with_the_pipe_never_confirmed():
    # 23 Nov review: pipe_cleared needs a confirmed pipe; without it the dash went on at
    # 0.45 m/s, unsteered, to the end of the crossing.
    p = Params()
    p.crossing.dash = True
    d = Driver(p)
    drive_to_crossing(d)
    on = _dash_to_go(d, p)
    res = d.step(feet=on, robot_xy=(1.5 + p.crossing.dash_go_max - 0.05, 0.0), pipe_ahead=None)
    assert res.cmd.vx == pytest.approx(p.crossing.dash_speed)
    res = d.step(feet=on, robot_xy=(1.5 + p.crossing.dash_go_max + 0.05, 0.0), pipe_ahead=None)
    assert d.sm.dash_phase == 'done'
    assert res.cmd.vx == pytest.approx(p.crossing.straight_speed)
    assert any('not confirmed past' in e for e in d.events()), d.events()


def _dash_to_go(d, p):
    on = (FOOT_UNEVEN, FOOT_FLAT, FOOT_FLAT, FOOT_FLAT)
    d.step(feet=on, robot_xy=(1.5, 0.0), pipe_ahead=0.08)
    d.step(int(p.crossing.dash_pause / 0.05) + 2, feet=on, robot_xy=(1.5, 0.0), pipe_ahead=0.08)
    assert d.sm.dash_phase == 'go'
    return on


def test_dash_goes_straight_no_corrections_r6i():
    """22 Nov R6i: heading / lane corrections up to 0.31 rad/s while straddling the pipe."""
    p = Params()
    p.crossing.dash = True
    d = Driver(p)
    drive_to_crossing(d)
    on = _dash_to_go(d, p)
    res = d.step(feet=on, robot_xy=(1.7, 0.12), robot_yaw=0.3, pipe_ahead=None)
    assert res.cmd.vx == pytest.approx(p.crossing.dash_speed)
    assert res.cmd.vy == 0.0 and res.cmd.wz == 0.0


def test_dash_goes_on_through_an_odometry_jump_r6i():
    """22 Nov R6i: an 8 cm odometry jump stopped the robot 0.3-0.5 s on the pipe."""
    ON_PIPE = (0.0, -12.0)        # (on the pipe: the body tilted; the ride-through only there)
    p = Params()
    p.crossing.dash = True
    d = Driver(p)
    drive_to_crossing(d)
    on = _dash_to_go(d, p)
    jump = ('odometry jumped: 1 update(s) ignored',)
    res = d.step(5, feet=on, data_ok=False, data_issues=jump, tilt_deg=ON_PIPE)
    assert res.cmd.vx == pytest.approx(p.crossing.dash_speed) and res.cmd.wz == 0.0
    res = d.step(int(p.crossing.dash_blind_max / 0.05) + 2, feet=on, data_ok=False,
                 data_issues=jump, tilt_deg=ON_PIPE)
    assert res.cmd.is_zero()                          # still jumping after dash_blind_max
    res = d.step(feet=on, robot_xy=(1.7, 0.0))
    assert res.cmd.vx == pytest.approx(p.crossing.dash_speed)
    ev = d.events()
    assert any('straight on' in e for e in ev) and any('steady again' in e for e in ev), ev
    # FAST-LIO lost ('keeps jumping', R6w): on too, within dash_blind_max
    d3 = Driver(p)
    drive_to_crossing(d3)
    _dash_to_go(d3, p)
    lost = ('odometry keeps jumping (FAST-LIO lost?): restart the stack with the robot '
            'standing still, then call ~/reset',)
    res = d3.step(5, feet=on, data_ok=False, data_issues=lost, tilt_deg=ON_PIPE)
    assert res.cmd.vx == pytest.approx(p.crossing.dash_speed)
    res = d3.step(int(p.crossing.dash_blind_max / 0.05) + 2, feet=on, data_ok=False,
                  data_issues=lost, tilt_deg=ON_PIPE)
    assert res.cmd.is_zero()
    # another data issue (the IMU, the map): held still as before
    d2 = Driver(p)
    drive_to_crossing(d2)
    _dash_to_go(d2, p)
    res = d2.step(feet=on, data_ok=False, data_issues=('elevation map stale',))
    assert res.cmd.is_zero()


def test_dash_ride_through_only_on_the_pipe_and_never_into_a_wall():
    """22 Nov review: level (not on the pipe), a wall ahead, or after the pipe: held still."""
    p = Params()
    p.crossing.dash = True
    jump = ('odometry jumped: 1 update(s) ignored',)
    for kw in ({'tilt_deg': (0.0, 1.0)},                                   # level
               {'tilt_deg': (0.0, -12.0), 'wall_ahead': 0.2}):              # a wall in the way
        d = Driver(p)
        drive_to_crossing(d)
        on = _dash_to_go(d, p)
        res = d.step(3, feet=on, data_ok=False, data_issues=jump, **kw)
        assert res.cmd.is_zero(), kw
        assert d.sm.progress_ref is None                  # (no 'stuck' count over a hold)


def test_dash_ends_once_the_rear_feet_are_past_the_pipe():
    """22 Nov review: 0.45 m/s straight to the end of the crossing, over a next module too."""
    p = Params()
    p.crossing.dash = True
    d = Driver(p)
    drive_to_crossing(d)
    on = _dash_to_go(d, p)
    res = d.step(feet=on, robot_xy=(1.7, 0.1), robot_yaw=0.2, pipe_ahead=None)
    assert res.cmd.vx == pytest.approx(p.crossing.dash_speed) and res.cmd.wz == 0.0
    res = d.step(feet=on, robot_xy=(2.2, 0.1), robot_yaw=0.2, pipe_cleared=True)
    assert d.sm.dash_phase == 'done'
    assert res.cmd.vx == pytest.approx(p.crossing.straight_speed) and res.cmd.wz != 0.0
    assert any('rear feet past the pipe' in e for e in d.events())
