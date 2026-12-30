"""
Supervisor state machine. Pure logic: every input arrives in an Observation.

    FLAT ──(uneven terrain ahead, debounced)──> APPROACH
    FLAT ──(a foot already on uneven cells)───> SWITCH_TO_RUGGED
    APPROACH ──(square + on the lane, standoff 0.35 m, settled)──> SWITCH_TO_RUGGED
    APPROACH ──(terrain disappeared)──────────> FLAT            (false alarm)
    APPROACH ──(timeout / no feasible plan)───> ABORTED
    SWITCH_TO_RUGGED ──(gait settled)─────────> CROSSING
    CROSSING ──(rear feet past the zone, no module within merge_gap)──> EXIT_CONFIRM
    EXIT_CONFIRM ──(still clear + IMU level vs standing for confirm_time)──> SWITCH_TO_FLAT
    EXIT_CONFIRM ──(terrain under / ahead of the feet again)──> CROSSING
    SWITCH_TO_FLAT ──(gait settled)───────────> FLAT
    EXIT_CONFIRM ──(as above, but keep_rugged set)──> RUGGED_HOLD   (no gait switch)
    RUGGED_HOLD ──(terrain ahead / under the feet)──> CROSSING      (no approach, no switch)
    RUGGED_HOLD ──(keep_rugged cleared)───────> SWITCH_TO_FLAT
    CROSSING ──(stuck, or blocked with nothing turning)──> ABORTED
    any, while driving ──(body tipping over)──> ABORTED
    any ──(fatal problem)─────────────────────> ABORTED (only ~/reset leaves it)

CROSSING walks in from the switch pose and over the terrain at straight_speed,
holding the entry heading and the chosen lane (sideways correction only, to
stay off the walls). The planner is ignored there, unless
crossing.planner_after_mid: then, with all four feet past the entry edge and
the body past the middle of the zone, a fresh planner command passes through
with its turn rate capped. Back-to-back modules (gap < merge_gap) are one zone:
the robot stays rugged between them. An obstacle within wall_stop_distance of
the front feet stops the forward motion; with planner_when_blocked the planner
then steers (capped, never forward into it) for the rest of the zone.

keep_rugged is set by whoever plans the route (lite3_tiles: another module comes within two
tiles). Then the robot stays in the rugged gait between modules instead of switching to flat
and back (about 10-15 s per module saved: exit check, two gait switches, the approach).
RUGGED_HOLD passes the planner through like FLAT, in the rugged gait, and crosses the next
module straight from where it is: the planner has already put the robot square on the tile.
It is False by default, so on its own this node behaves exactly as before.

In step mode every transition except ABORTED waits for confirm(). While it
waits the robot is commanded to stand still.

FLAT only ever leaves when a planner is driving THROUGH this node (a fresh
command on topics.cmd_in). Without one, someone else has the robot (for
example lite3_climb's climb_routine on the stairs, which publishes /cmd_vel
itself), and this node must not take over.
"""

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple

from .alignment import align_command, align_error, EntryPlan
from .common import (Cmd, FOOT_FLAT, FOOT_ROUGH, FOOT_UNEVEN, FOOT_UNKNOWN, GAIT_FLAT,
                     GAIT_RUGGED, State)
from .geometry import wrap_angle
from .imu_monitor import ImuStats
from .params import Params


def _feet_on_terrain(feet) -> int:
    """Feet on uneven ground: eligible regions, or too high ones that are not stairs."""
    return sum(1 for f in feet if f in (FOOT_UNEVEN, FOOT_ROUGH))


@dataclass
class ZoneInfo:
    """Where the robot is on the crossing line (distances along the entry heading)."""

    base_s: float                      # base_link from the entry point
    rear_s: float                      # rear feet (incl. foot radius)
    front_s: float                     # front feet (incl. foot radius)
    lateral_error: float               # base_link left of the lane line (+)
    blocked: bool                      # uneven lane cells from the rear feet to merge_gap
    why: str = ''
    run: Optional[Tuple[float, float]] = None   # module the robot is on (start, end)
    past_mid: bool = False             # all feet past the entry and base past the middle
    passed_end: Optional[float] = None  # far edge of the zone just left behind


@dataclass
class Observation:
    t: float
    data_ok: bool = True
    data_issues: Tuple[str, ...] = ()
    planner_cmd: Optional[Cmd] = None              # None when stale
    robot_xy: Tuple[float, float] = (0.0, 0.0)
    robot_yaw: float = 0.0
    uneven_ahead: Optional[float] = None           # metres from the leading feet
    plan: Optional[EntryPlan] = None
    feet: Tuple[str, ...] = (FOOT_UNKNOWN,) * 4
    feet_min_dist: Optional[float] = None          # feet to nearest uneven cell
    imu_exit: Optional[ImuStats] = None            # window = exit.imu_window
    imu_settle: Optional[ImuStats] = None          # short window for body rate
    rugged_ready: bool = True                      # rugged gait code usable
    body_tilt_deg: Optional[float] = None          # |roll| or |pitch| change from standing
    zone: Optional[ZoneInfo] = None                # CROSSING / EXIT_CONFIRM only
    wall_ahead: Optional[float] = None             # front feet to an obstacle cell (m)
    side_gap: Optional[Tuple[float, float]] = None   # (left, right) body side to obstacle (m)
    tilt_deg: Optional[Tuple[float, float]] = None   # (roll, pitch) vs standing, short mean
    pipe_ahead: Optional[float] = None             # front feet to the roller's pipe (dash)
    pipe_cleared: bool = False                     # ... the rear feet past it (dash ends)


@dataclass
class StepResult:
    state: State
    cmd: Cmd
    gait_request: Optional[str] = None
    events: List[str] = field(default_factory=list)
    awaiting_confirm: bool = False
    pending: Optional[str] = None
    info: Dict[str, object] = field(default_factory=dict)


class TerrainStateMachine:

    def __init__(self, p: Params, step_mode: bool = False):
        self.p = p
        self.step_mode = step_mode
        self.state = State.FLAT
        self.enter_t: Optional[float] = None
        self.believed_gait = GAIT_FLAT
        self.abort_reason = ''
        self.locked_plan: Optional[EntryPlan] = None
        self.crossing_heading: Optional[float] = None
        self.crossing_origin: Optional[Tuple[float, float]] = None
        self.handed_to_planner = False
        self.last_flat_t = -math.inf
        self._reset_state_vars()
        self._start_crossing(None)
        self.pending: Optional[Tuple[State, str]] = None
        self._confirm = False
        self._gait_out: Optional[str] = None
        self._halt_events: List[str] = []  # from halt(), reported on the next step
        self._requested = False
        self._last_t = 0.0
        self._reset_gait_flat = False      # reset() while rugged: send flat on next step
        self._blind_entry = False          # rugged entered on body tilt, not on the map
        self._hold_until = -math.inf       # step mode: stay still in FLAT until then
        self.keep_rugged = False           # set by the route planner: see the module doc

    # ----------------------------------------------------------------- control
    def halt(self, t: float, reason: str) -> str:
        """
        Operator / supervisor stop: ABORTED now (zero speed; the node sends manual mode).

        On the terrain the node walks on its own and a planner's zero speed is ignored there,
        so this is the only software stop once off FLAT. In FLAT the planner drives and its own
        zero speed is the stop: nothing to do. Like every ABORTED, only ~/reset leaves it.
        Ported from the teammate's terrain_tuning branch (a8e90aa) into the pinned copy.
        """
        if self.state in (State.FLAT, State.ABORTED):
            return f'nothing to halt (state {self.state.value}): the planner stops the robot'
        old = self.state
        self.state = State.ABORTED
        self.enter_t = t
        self.pending = None
        self._confirm = False
        self.abort_reason = f'halt requested: {reason}'
        self._reset_state_vars()
        self._halt_events.append(f'[{old.value} -> ABORTED] {self.abort_reason}')
        return f'halted in {old.value}: ABORTED (zero speed, manual mode); ~/reset to go on'

    def confirm(self) -> str:
        """Step mode: allow the pending transition on the next tick."""
        if self.pending is None:
            return f'nothing pending (state {self.state.value})'
        self._confirm = True
        return f'confirmed {self.state.value} -> {self.pending[0].value}: {self.pending[1]}'

    def reset(self, t: float) -> str:
        """
        Return to FLAT, via SWITCH_TO_FLAT if the rugged gait may be active.

        The flat gait code is then sent before planner commands pass through again.
        """
        old = self.state
        self.abort_reason = ''
        self.locked_plan = None
        self.crossing_heading = None
        self.crossing_origin = None
        self.pending = None
        self._confirm = False
        self._blind_entry = False
        self._reset_state_vars()
        self._start_crossing(None)
        self.enter_t = t
        if self.believed_gait == GAIT_RUGGED:
            self.state = State.SWITCH_TO_FLAT
            self.believed_gait = GAIT_FLAT
            self._reset_gait_flat = True
            return (f'reset {old.value} -> SWITCH_TO_FLAT: sending the flat gait code, '
                    'then FLAT after the settle time')
        self.state = State.FLAT
        self.last_flat_t = t
        return f'reset {old.value} -> FLAT (gait already flat)'

    def crossing_line(self) -> Optional[Tuple[Tuple[float, float], float]]:
        """(origin, heading) of the lane line while crossing, else None."""
        if (self.state in (State.CROSSING, State.EXIT_CONFIRM)
                and self.crossing_origin is not None and self.crossing_heading is not None):
            return self.crossing_origin, self.crossing_heading
        return None

    def travel_heading(self) -> Optional[float]:
        """Direction the corridor scan should use while a plan is locked."""
        if self.state == State.APPROACH and self.locked_plan is not None:
            return self.locked_plan.heading
        return None

    # -------------------------------------------------------------------- step
    def step(self, obs: Observation) -> StepResult:
        events: List[str] = self._halt_events
        self._halt_events = []
        self._last_t = obs.t
        if self.enter_t is None:
            self.enter_t = obs.t
        self._gait_out = None
        if self._reset_gait_flat:
            self._reset_gait_flat = False
            self._gait_out = GAIT_FLAT
            events.append('[GAIT] reset: requesting FLAT gait, holding still while it settles')

        tipping = self._tipping(obs)
        if tipping:
            self._go(State.ABORTED, tipping, obs, events)
            return self._result(Cmd.zero(), events, obs)

        c = self.p.crossing
        tl = obs.tilt_deg
        on_pipe = tl is not None and max(abs(tl[0]), abs(tl[1])) > c.dash_wall_tilt_deg
        wall = obs.wall_ahead is not None and obs.wall_ahead < c.wall_stop_distance
        if (not obs.data_ok and c.dash and self.state == State.CROSSING
                and getattr(self, 'dash_phase', None) == 'go' and obs.data_issues
                and all(i.startswith(('odometry jumped', 'odometry keeps jumping'))
                        for i in obs.data_issues)
                and (self.dash_blind_since is not None or on_pipe)
                and not wall and not self.wall_blocked and not self.steer_after_block):
            # (R6w: FAST-LIO lost - 'keeps jumping' - on the way down off the pipe: held still
            # 14 s straddling it, nose down 14 deg. dash_blind_max covers that too.)
            # The roller's dash: never a stop on the pipe for an odometry jump (crossing.
            # dash_blind_max): straight on, decisions frozen until the odometry is steady.
            # Only on the pipe (the body tilted), in CROSSING, with no wall in the way and not
            # held at one (22 Nov review: it drove on into a wall it had stopped at).
            if self.dash_blind_since is None:
                self.dash_blind_since = obs.t
                events.append(f'[DASH] odometry jumped: straight on at {c.dash_speed:.2f} m/s, '
                              'no stop on the pipe (decisions frozen until it is steady)')
            if obs.t - self.dash_blind_since <= c.dash_blind_max:
                last = getattr(self, 'blind_last_t', None)
                if last is not None and 0.0 < obs.t - last < 0.5:
                    self.blind_log.append((obs.t, c.dash_speed * (obs.t - last)))
                self.blind_last_t = obs.t
                self.progress_ref = None
                return self._result(Cmd(c.dash_speed, 0.0, 0.0), events, obs, hold=True)
            if not self.dash_blind_said:
                self.dash_blind_said = True
                events.append(f'[DASH] odometry still jumping after {c.dash_blind_max:.1f} s: '
                              'holding still')
        if obs.data_ok or getattr(self, 'dash_blind_since', None) is None:
            self.blind_last_t = None
        if obs.data_ok and getattr(self, 'dash_blind_since', None) is not None:
            events.append(f'[DASH] odometry steady again after '
                          f'{obs.t - self.dash_blind_since:.1f} s: on')
            self.dash_blind_since, self.dash_blind_said = None, False

        if not obs.data_ok and self.state not in (State.FLAT, State.ABORTED):
            # Never act on stale data outside FLAT: freeze in place. (22 Nov review: and no
            # 'stuck' count over the hold: after R6w's 14 s hold the first step on would have
            # aborted as 'moved less than 8 cm in 14 s of walking'.)
            self.progress_ref = None
            return self._result(Cmd.zero(), events, obs, hold=True)

        handler = {
            State.FLAT: self._flat,
            State.APPROACH: self._approach,
            State.SWITCH_TO_RUGGED: self._switch_rugged,
            State.CROSSING: self._crossing,
            State.EXIT_CONFIRM: self._exit_confirm,
            State.SWITCH_TO_FLAT: self._switch_flat,
            State.RUGGED_HOLD: self._rugged_hold,
            State.ABORTED: self._aborted,
        }[self.state]
        self._requested = False
        state_before = self.state
        cmd = handler(obs, events)
        if self.state != state_before and self.state in (
                State.SWITCH_TO_RUGGED, State.SWITCH_TO_FLAT, State.ABORTED):
            cmd = Cmd.zero()        # stop on the same tick the switch starts
        if self.pending is not None and not self._requested:
            events.append(f'[STEP MODE] pending {self.pending[0].value} no longer requested '
                          '(conditions changed); cleared')
            self.pending = None
            self._confirm = False
            # The trigger flickered away. In FLAT the planner would pass straight
            # through, so keep still a moment: step mode promises the robot holds.
            self._hold_until = obs.t + self.p.trigger.pending_hold_s
        if self.pending is None:
            self._confirm = False
        else:
            cmd = Cmd.zero()
        if (self.step_mode and self.state == State.FLAT and obs.t < self._hold_until
                and not cmd.is_zero()):
            cmd = Cmd.zero()
        if self.state in (State.CROSSING, State.EXIT_CONFIRM) and self._stuck(obs, cmd, events):
            cmd = Cmd.zero()
        s = self.p.safety
        return self._result(cmd.clamped(s.max_vx, s.max_vy, s.max_wz), events, obs)

    # ------------------------------------------------------------- transitions
    def _go(self, new: State, reason: str, obs: Observation, events: List[str]) -> bool:
        if new == State.SWITCH_TO_RUGGED and not obs.rugged_ready:
            # Checked before the switch, so no gait request goes out.
            new = State.ABORTED
            reason = ('rugged gait code is not configured (gait.rugged_code is 0x0; RUG general '
                      'is 0x21010401). Wanted to switch because: ' + reason)
        if new != State.ABORTED and self.step_mode and not self._confirm:
            self._requested = True
            if self.pending is None or self.pending[0] != new:
                events.append(f'[STEP MODE] holding still. Next: {self.state.value} -> '
                              f'{new.value}: {reason}. Call ~/continue to proceed.')
            self.pending = (new, reason)
            return False
        old = self.state
        events.append(f'[{old.value} -> {new.value}] {reason}')
        self.state = new
        self.enter_t = obs.t
        self.pending = None
        self._confirm = False
        self._reset_state_vars()
        if new == State.SWITCH_TO_RUGGED:
            self._gait_out = GAIT_RUGGED
            self.believed_gait = GAIT_RUGGED
            events.append('[GAIT] requesting RUGGED gait, holding still while it settles')
        elif new == State.SWITCH_TO_FLAT:
            self._gait_out = GAIT_FLAT
            self.believed_gait = GAIT_FLAT
            events.append('[GAIT] requesting FLAT gait, holding still while it settles')
        elif new == State.CROSSING and old in (State.SWITCH_TO_RUGGED, State.RUGGED_HOLD):
            if self.locked_plan is not None:
                self.crossing_heading = self.locked_plan.heading
                self.crossing_origin = self.locked_plan.entry_xy
            else:                            # feet / tilt trigger, RUGGED_HOLD: no plan
                line = self._tile_line(obs)
                if line is not None:         # the tile centre line (lite3_tiles)
                    self.crossing_origin, self.crossing_heading = line
                else:                        # straight on from here
                    self.crossing_heading = obs.robot_yaw
                    self.crossing_origin = obs.robot_xy
            self.handed_to_planner = False
            self._start_crossing(obs)
            if self._blind_entry:            # tilt trigger: already on the terrain
                self.touched_terrain = True
                self._blind_entry = False
        elif new in (State.FLAT, State.RUGGED_HOLD):
            self.locked_plan = None
            self.crossing_heading = None
            self.crossing_origin = None
            self.last_flat_t = obs.t
            self._blind_entry = False
        elif new == State.ABORTED:
            self.abort_reason = reason
        return True

    def _reset_state_vars(self):
        self.trigger_count = 0
        self.miss_count = 0
        self.aligned_since: Optional[float] = None
        self.near_since: Optional[float] = None
        self.exit_since: Optional[float] = None
        self.last_seen_t: Optional[float] = None
        self.warned_infeasible = False
        self.revert_count = 0

    def _start_crossing(self, obs: Optional[Observation]):
        """Crossing bookkeeping survives CROSSING <-> EXIT_CONFIRM bounces."""
        self.touched_terrain = False
        self.warned_long = False
        self.crossing_start = obs.robot_xy if obs else None
        self.crossing_enter_t = obs.t if obs else None
        self.wall_blocked = False          # an obstacle is within wall_stop_distance
        self.steer_after_block = False     # the planner steers for the rest of the zone
        self.blocked_since: Optional[float] = None
        self.progress_ref: Optional[Tuple[float, Tuple[float, float]]] = None   # stuck check
        self.dash_phase: Optional[str] = None   # crossing.dash: 'creep', 'pause', 'go'
        self.dash_blind_since: Optional[float] = None   # ... going on through odometry jumps
        self.dash_blind_said = False
        self.blind_log: List[Tuple[float, float]] = []   # (t, m driven blind), this crossing
        self.blind_last_t: Optional[float] = None
        self.dash_from = self.crossing_start
        self.dash_t: Optional[float] = None
        self.dash_go_from: Optional[Tuple[float, float]] = None   # where 'go' began
        self.dash_creep_said = False
        self.centre_first: Optional[bool] = None    # None: not decided yet (needs a zone)
        self.centre_first_t = 0.0

    def _tile_line(self, obs: Observation):
        """(origin, heading) of the tile centre line abreast of the robot, or None."""
        ap, c = self.p.align, self.p.crossing
        xy, h = getattr(ap, 'line_xy', None), getattr(ap, 'line_heading', None)
        if xy is None or h is None:
            return None
        if abs(wrap_angle(h - obs.robot_yaw)) > math.radians(c.line_max_yaw_deg):
            return None
        dx, dy = obs.robot_xy[0] - xy[0], obs.robot_xy[1] - xy[1]
        ch, sh = math.cos(h), math.sin(h)
        if abs(-sh * dx + ch * dy) > ap.max_shift:
            return None
        along = ch * dx + sh * dy
        return (xy[0] + along * ch, xy[1] + along * sh), h

    def _elapsed(self, obs: Observation) -> float:
        return obs.t - (self.enter_t if self.enter_t is not None else obs.t)

    # ---------------------------------------------------------------- handlers
    def _flat(self, obs: Observation, events: List[str]) -> Cmd:
        tp = self.p.trigger
        # The cooldown also guards the feet trigger: right after SWITCH_TO_FLAT a
        # noisy cell under a foot must not bounce the robot straight back.
        cooled = obs.t - self.last_flat_t >= tp.cooldown
        moving = (obs.planner_cmd is not None
                  and obs.planner_cmd.linear_speed() >= tp.min_travel_speed)
        on_terrain = _feet_on_terrain(obs.feet)
        driving = obs.planner_cmd is not None
        if cooled and driving and on_terrain >= tp.feet_on_uneven_min:
            self._go(State.SWITCH_TO_RUGGED,
                     f'{on_terrain} foot/feet already on uneven terrain ({",".join(obs.feet)})',
                     obs, events)
            return Cmd.zero()
        if (cooled and moving and tp.imu_tilt_deg > 0.0 and obs.body_tilt_deg is not None
                and obs.body_tilt_deg >= tp.imu_tilt_deg):
            # Ground the map never saw (sideways or backwards travel): trust the body.
            self._blind_entry = True
            if not self._go(State.SWITCH_TO_RUGGED,
                            f'body tilted {obs.body_tilt_deg:.1f} deg on ground the sensors '
                            f'have not mapped (feet {",".join(obs.feet)})', obs, events):
                self._blind_entry = False
            return Cmd.zero()

        cmd = obs.planner_cmd if obs.planner_cmd is not None else Cmd.zero()
        if not obs.data_ok and self.p.safety.stop_if_blind:
            cmd = Cmd.zero()
        seen = (moving and cooled and obs.uneven_ahead is not None
                and obs.uneven_ahead <= tp.lookahead)
        if seen:
            self.trigger_count += 1
            self.miss_count = 0
        else:
            # Tolerate short gaps: the classification flickers from map to map.
            self.miss_count += 1
            if not (moving and cooled) or self.miss_count > tp.miss_ticks:
                self.trigger_count = 0

        # Needs terrain in view on this very tick (the reason and the plan use it).
        if seen and self.trigger_count >= tp.debounce_ticks:
            reason = f'uneven terrain {obs.uneven_ahead:.2f} m ahead of the leading feet'
            if obs.plan is not None:
                reason += '; plan ' + obs.plan.describe()
            else:
                reason += '; no entry plan yet'
            if self._go(State.APPROACH, reason, obs, events):
                self.locked_plan = obs.plan
                self.last_seen_t = obs.t
            return Cmd.zero()
        return cmd

    def _approach(self, obs: Observation, events: List[str]) -> Cmd:
        ap = self.p.align
        if _feet_on_terrain(obs.feet) >= self.p.trigger.feet_on_uneven_min:
            self._go(State.SWITCH_TO_RUGGED,
                     'a foot touched uneven terrain during the approach (overshoot)',
                     obs, events)
            return Cmd.zero()
        if self._elapsed(obs) > ap.timeout:
            self._go(State.ABORTED, f'approach timed out after {ap.timeout:.0f} s', obs, events)
            return Cmd.zero()

        if obs.plan is not None or obs.uneven_ahead is not None:
            self.last_seen_t = obs.t
        if obs.plan is not None:
            if self.locked_plan is None:
                self.locked_plan = obs.plan
                events.append('[APPROACH] plan locked: ' + obs.plan.describe())
            else:
                shift = math.hypot(obs.plan.staging_xy[0] - self.locked_plan.staging_xy[0],
                                   obs.plan.staging_xy[1] - self.locked_plan.staging_xy[1])
                dist = align_error(obs.robot_xy, obs.robot_yaw, self.locked_plan).distance
                if shift > ap.replan_threshold and dist > ap.replan_min_distance:
                    if shift > 0.08:
                        events.append(f'[APPROACH] re-planned (target moved {shift:.2f} m): '
                                      + obs.plan.describe())
                    self.locked_plan = obs.plan

        lost_for = obs.t - (self.last_seen_t if self.last_seen_t is not None
                            else self.enter_t)
        if lost_for > ap.plan_lost_timeout:
            self._go(State.FLAT, f'false alarm: terrain not seen for {lost_for:.1f} s',
                     obs, events)
            return Cmd.zero()
        if self.locked_plan is None:
            if self._elapsed(obs) > ap.plan_lost_timeout:
                self._go(State.ABORTED, 'terrain detected but no entry plan could be made',
                         obs, events)
            return Cmd.zero()
        if not self.locked_plan.feasible and not self.warned_infeasible:
            self.warned_infeasible = True
            events.append('[WARN] best entry corridor touches obstacle cells; '
                          'approaching anyway, watch the robot')

        err = align_error(obs.robot_xy, obs.robot_yaw, self.locked_plan)
        f = ap.converge_factor
        near = err.within(f * ap.pos_tolerance, math.radians(f * ap.yaw_tolerance_deg))
        # Step mode: a requested switch stays requested (robot holding still) while it
        # is near the staging pose. On terrain_4 / terrain_5 (6 Nov) it was withdrawn
        # whenever the standing robot swayed out of the tolerance, and up again 2 s
        # later, so ~/continue (1 to 2 s to start from the shell) kept missing it.
        if (self.pending is not None and self.pending[0] == State.SWITCH_TO_RUGGED
                and near):
            self._go(State.SWITCH_TO_RUGGED, self.pending[1], obs, events)
            return Cmd.zero()
        # Hysteresis: once aligned, allow 1.6x the tolerance before restarting the
        # settle timer, so one noisy pose does not reset it.
        k = 1.6 if self.aligned_since is not None else 1.0
        if err.within(k * ap.pos_tolerance, math.radians(k * ap.yaw_tolerance_deg)):
            if self.aligned_since is None:
                self.aligned_since = obs.t
                events.append(f'[APPROACH] aligned (pos err {err.distance * 100:.1f} cm, '
                              f'yaw err {math.degrees(err.eyaw):+.1f} deg), settling')
            if obs.t - self.aligned_since >= ap.settle_time:
                self._go(State.SWITCH_TO_RUGGED,
                         f'at staging pose: pos err {err.distance * 100:.1f} cm, '
                         f'yaw err {math.degrees(err.eyaw):+.1f} deg, entry step '
                         f'{self.locked_plan.entry_step_height * 100:.1f} cm',
                         obs, events)
            return Cmd.zero()
        self.aligned_since = None
        # Close enough for converge_time, still not settled: switch rather than hunt.
        if near:
            if self.near_since is None:
                self.near_since = obs.t
            elif obs.t - self.near_since >= ap.converge_time:
                self._go(State.SWITCH_TO_RUGGED,
                         f'close to the staging pose for {obs.t - self.near_since:.1f} s: '
                         f'pos err {err.distance * 100:.1f} cm, yaw err '
                         f'{math.degrees(err.eyaw):+.1f} deg, entry step '
                         f'{self.locked_plan.entry_step_height * 100:.1f} cm',
                         obs, events)
                return Cmd.zero()
        else:
            self.near_since = None
        return align_command(err, ap)

    def _switch_rugged(self, obs: Observation, events: List[str]) -> Cmd:
        g = self.p.gait
        if not obs.rugged_ready:
            self._go(State.ABORTED, 'rugged gait code is not configured (gait.rugged_code '
                     'is 0x0; RUG general is 0x21010401)', obs, events)
            return Cmd.zero()
        el = self._elapsed(obs)
        if el < g.settle_time:
            return Cmd.zero()
        rate = obs.imu_settle.settle_rate() if obs.imu_settle else None
        if rate is not None and rate <= g.settle_max_rate_dps:
            self._go(State.CROSSING, f'rugged gait settled after {el:.1f} s '
                     f'(body rate {rate:.1f} dps)', obs, events)
        elif rate is None:
            self._go(State.CROSSING, f'rugged gait settle time {el:.1f} s elapsed '
                     '(no IMU data to confirm)', obs, events)
        elif el > g.settle_timeout:
            self._go(State.CROSSING, f'[WARN] body rate still {rate:.1f} dps after '
                     f'{el:.1f} s; continuing at crossing speed', obs, events)
        return Cmd.zero()

    def _crossing(self, obs: Observation, events: List[str]) -> Cmd:
        cmd = self._crossing_cmd(obs, events)
        if self.crossing_start is None:          # e.g. after reset() mid-crossing
            self._start_crossing(obs)
        if not self.touched_terrain and _feet_on_terrain(obs.feet) > 0:
            self.touched_terrain = True
            events.append(f'[CROSSING] first foot contact with the terrain ({",".join(obs.feet)})')
        if obs.t - self.crossing_enter_t > self.p.crossing.max_time and not self.warned_long:
            self.warned_long = True
            events.append(f'[WARN] still on uneven terrain after '
                          f'{self.p.crossing.max_time:.0f} s; staying in rugged gait')
        status, why = self._exit_geometry(obs)
        if status != 'blocked' and not self.touched_terrain:
            moved = math.hypot(obs.robot_xy[0] - self.crossing_start[0],
                               obs.robot_xy[1] - self.crossing_start[1])
            if moved < self.p.crossing.no_contact_distance:
                return cmd      # still walking toward the terrain
            why += f' (never touched terrain, moved {moved:.2f} m)'
        if status != 'blocked':
            self._go(State.EXIT_CONFIRM, why, obs, events)
        return cmd

    def _exit_confirm(self, obs: Observation, events: List[str]) -> Cmd:
        ep = self.p.exit_check
        cmd = self._crossing_cmd(obs, events)
        status, why = self._exit_geometry(obs)
        if status == 'blocked':
            # Debounce: one noisy cell must not bounce the robot back.
            self.revert_count += 1
            if self.revert_count >= 3:
                self._go(State.CROSSING, 'terrain under the feet is not clear any more: '
                         + why, obs, events)
            self.exit_since = None
            return cmd
        self.revert_count = 0
        imu = obs.imu_exit
        imu_ok = (imu is not None and imu.n >= ep.min_imu_samples
                  and imu.level(ep.imu_mean_tol_deg, ep.imu_std_tol_deg))
        if imu_ok:
            if self.exit_since is None:
                self.exit_since = obs.t
        else:
            self.exit_since = None
        el = self._elapsed(obs)
        after = State.RUGGED_HOLD if self.keep_rugged else State.SWITCH_TO_FLAT
        if self.exit_since is not None and obs.t - self.exit_since >= ep.confirm_time:
            self._go(after, f'feet clear and body level for '
                     f'{obs.t - self.exit_since:.1f} s ({imu.describe()}); {why}',
                     obs, events)
        elif status == 'clear' and not imu_ok and el >= max(ep.imu_timeout, ep.confirm_time):
            desc = imu.describe() if imu else 'no IMU data'
            self._go(after, f'[WARN] feet clear for {el:.1f} s but IMU not '
                     f'level ({desc}); leaving the zone anyway', obs, events)
        return cmd

    def _switch_flat(self, obs: Observation, events: List[str]) -> Cmd:
        g = self.p.gait
        el = self._elapsed(obs)
        if el < g.flat_settle_time:
            return Cmd.zero()
        # 20 Nov: shorter (1.5 s, from the bags), so the rugged switch's rate check too
        rate = obs.imu_settle.settle_rate() if obs.imu_settle else None
        if rate is None or rate <= g.settle_max_rate_dps or el > g.settle_timeout:
            self._go(State.FLAT, f'flat gait settled after {el:.1f} s, handing control back '
                     'to the planner', obs, events)
        return Cmd.zero()

    def _rugged_hold(self, obs: Observation, events: List[str]) -> Cmd:
        """Between modules in the rugged gait: planner passes, the next module is crossed."""
        if not self.keep_rugged:
            self._go(State.SWITCH_TO_FLAT, 'no more terrain on the route (keep_rugged off)',
                     obs, events)
            return Cmd.zero()
        tp = self.p.trigger
        cooled = obs.t - self.last_flat_t >= tp.cooldown
        driving = obs.planner_cmd is not None
        moving = driving and obs.planner_cmd.linear_speed() >= tp.min_travel_speed
        on_terrain = _feet_on_terrain(obs.feet)
        if cooled and driving and on_terrain >= tp.feet_on_uneven_min:
            self._go(State.CROSSING, f'rugged gait kept; {on_terrain} foot/feet on uneven '
                     f'terrain ({",".join(obs.feet)})', obs, events)
            return Cmd.zero()
        seen = (moving and cooled and obs.uneven_ahead is not None
                and obs.uneven_ahead <= self.p.align.standoff)
        if seen:
            self.trigger_count += 1
        else:
            self.trigger_count = 0
        if seen and self.trigger_count >= tp.debounce_ticks:
            self._go(State.CROSSING, f'rugged gait kept; uneven terrain '
                     f'{obs.uneven_ahead:.2f} m ahead, crossing straight on', obs, events)
            return Cmd.zero()
        cmd = obs.planner_cmd if obs.planner_cmd is not None else Cmd.zero()
        if not obs.data_ok and self.p.safety.stop_if_blind:
            cmd = Cmd.zero()
        return cmd

    def _aborted(self, obs: Observation, events: List[str]) -> Cmd:
        return Cmd.zero()

    # ----------------------------------------------------------------- helpers
    def _tipping(self, obs: Observation) -> str:
        """Reason to abort for tilt ('' if fine). Only while this node drives the robot."""
        s = self.p.safety
        if obs.tilt_deg is None or self.state == State.ABORTED:
            return ''
        driving = self.state != State.FLAT or obs.planner_cmd is not None
        if not driving:
            return ''          # someone else (lite3_climb) has the robot
        roll, pitch = obs.tilt_deg
        if s.max_roll_deg > 0.0 and abs(roll) > s.max_roll_deg:
            return (f'body roll {roll:+.1f} deg (limit {s.max_roll_deg:.0f}): tipping over, '
                    'stopping')
        if s.max_pitch_deg > 0.0 and abs(pitch) > s.max_pitch_deg:
            return (f'body pitch {pitch:+.1f} deg (limit {s.max_pitch_deg:.0f}): tipping over, '
                    'stopping')
        return ''

    def _stuck(self, obs: Observation, cmd: Cmd, events: List[str]) -> bool:
        """Abort when walking forward on the terrain makes no progress (True: aborted)."""
        c = self.p.crossing
        walking = cmd.linear_speed() >= 0.5 * self.p.align.min_lin_cmd
        if not walking or self.progress_ref is None:
            self.progress_ref = (obs.t, obs.robot_xy) if walking else None
            return False
        t0, xy0 = self.progress_ref
        if math.hypot(obs.robot_xy[0] - xy0[0], obs.robot_xy[1] - xy0[1]) >= c.stuck_distance:
            self.progress_ref = (obs.t, obs.robot_xy)
            return False
        if obs.t - t0 >= c.stuck_time:
            self._go(State.ABORTED, f'stuck on the terrain: moved less than '
                     f'{c.stuck_distance * 100:.0f} cm in {obs.t - t0:.0f} s of walking',
                     obs, events)
            return True
        return False

    def _crossing_cmd(self, obs: Observation, events: List[str]) -> Cmd:
        """Command on the terrain; blocked and not moving for blocked_timeout -> ABORTED."""
        c = self.p.crossing
        cmd = self._terrain_cmd(obs, events)
        planner = obs.planner_cmd
        # A planner that commands a stop has the robot (lite3_tiles stands still to look or
        # take a photo, 8 Nov: that aborted here after 10 s): only abort without a planner, or
        # with one that only pushes into the obstacle.
        unattended = planner is None or planner.vx > 0.01
        if (self.wall_blocked and unattended and cmd.vx <= 0.01 and abs(cmd.vy) < 0.02
                and abs(cmd.wz) < 0.05):
            # Waiting at an obstacle: no planner, or one that only pushes into it.
            if self.blocked_since is None:
                self.blocked_since = obs.t
            elif obs.t - self.blocked_since > c.blocked_timeout:
                self._go(State.ABORTED, f'obstacle ahead on the terrain for '
                         f'{obs.t - self.blocked_since:.0f} s and nothing turning away from it',
                         obs, events)
                return Cmd.zero()
        else:
            self.blocked_since = None
        return cmd

    def _terrain_cmd(self, obs: Observation, events: List[str]) -> Cmd:
        """Straight on at straight_speed, holding heading and lane; see the module doc."""
        c = self.p.crossing
        z = obs.zone
        # 5 cm of hysteresis, so turning away does not flick the stop on and off.
        stop = c.wall_stop_distance + (0.05 if self.wall_blocked else 0.0)
        blocked = obs.wall_ahead is not None and obs.wall_ahead < stop
        planner = obs.planner_cmd
        if blocked:
            if not self.wall_blocked:
                events.append(f'[CROSSING] obstacle {obs.wall_ahead:.2f} m ahead of the front '
                              'feet: no further forward'
                              + ('; planner steers' if planner is not None and
                                 c.planner_when_blocked else '; waiting for the planner'))
            self.wall_blocked = True
            if planner is not None and c.planner_when_blocked:
                self.steer_after_block = True
        else:
            self.wall_blocked = False
        steer = planner is not None and (
            (c.planner_after_mid and z is not None and z.past_mid)
            or (c.planner_when_blocked and self.steer_after_block))
        if steer:
            if not self.handed_to_planner:
                self.handed_to_planner = True
                why = ('blocked ahead' if self.steer_after_block
                       else 'past the middle with all feet on the terrain')
                events.append(f'[CROSSING] {why}: planner steers (turn rate capped at '
                              f'{c.planner_max_wz} rad/s)')
            # If the planner goes quiet later, go straight on along the heading it chose,
            # from where the robot is: the lane line moves with it.
            self.crossing_heading = obs.robot_yaw
            self.crossing_origin = obs.robot_xy
            cmd = planner.clamped(c.max_vx, c.max_vy, c.planner_max_wz)
            if blocked and cmd.vx > 0.0:
                cmd = Cmd(0.0, cmd.vy, cmd.wz)
            return cmd
        if blocked:
            return Cmd.zero()
        if self.crossing_heading is None:
            return Cmd.zero()
        wz = c.heading_kp * wrap_angle(self.crossing_heading - obs.robot_yaw)
        wz = max(-c.max_wz, min(c.max_wz, wz))
        vy = 0.0
        if (z is not None and not self.handed_to_planner
                and abs(z.lateral_error) > c.lateral_tolerance):
            vy = -c.lateral_kp * z.lateral_error
            vy = math.copysign(max(abs(vy), self.p.align.min_lin_cmd), vy)
            vy = max(-c.max_vy, min(c.max_vy, vy))
        away = self._side_step(obs)
        if (away and z is not None and c.side_step_max > 0.0
                and away * z.lateral_error > 0.0 and abs(z.lateral_error) >= c.side_step_max):
            away = 0.0                 # never further than side_step_max off the line
        if away:
            vy = away
        if self.centre_first is None and z is not None:
            self.centre_first = (c.centre_first_tol > 0.0
                                 and getattr(self.p.align, 'centre_first_ok', True)
                                 and c.centre_first_tol < abs(z.lateral_error)
                                 <= c.centre_first_max)
            self.centre_first_t = obs.t
            if self.centre_first:
                events.append(f'[CROSSING] {100 * z.lateral_error:+.0f} cm off the crossing '
                              'line: sideways onto it first')
        if self.centre_first:
            eyaw = abs(wrap_angle(self.crossing_heading - obs.robot_yaw))
            done = abs(z.lateral_error) <= c.lateral_tolerance and eyaw <= math.radians(3.0)
            late = obs.t - self.centre_first_t > c.centre_first_time
            if done or late or away or z is None:
                self.centre_first = False
                events.append(f'[CROSSING] {"on the line" if done else "centring stopped"} '
                              f'({100 * z.lateral_error:+.0f} cm off, '
                              f'{obs.t - self.centre_first_t:.1f} s): on')
            else:
                if vy == 0.0:
                    vy = math.copysign(self.p.align.min_lin_cmd, -z.lateral_error)
                return Cmd(0.0, vy, wz)
        speed = self._dash_speed(obs, events) if c.dash else c.straight_speed
        if speed <= 0.0:
            return Cmd.zero()          # (the dash's pause: still, no corrections)
        if c.dash and self.dash_phase == 'go':
            return Cmd(speed, 0.0, 0.0)   # (the dash: straight on, no corrections; R6i)
        return Cmd(speed, vy, wz)

    def blind_travel_since(self, t0: float) -> float:
        """Metres the dash drove on through odometry trouble after t0 (this crossing)."""
        return sum(d for t, d in getattr(self, 'blind_log', ()) if t > t0)

    def _dash_speed(self, obs: Observation, events: List[str]) -> float:
        """Forward speed for crossing.dash: on to the pipe, stand still, then dash over."""
        c = self.p.crossing
        gap = obs.pipe_ahead
        seen = 'not seen yet' if gap is None else f'{gap:.2f} m ahead of the front feet'
        if self.dash_phase is None:
            self.dash_phase, self.dash_from = 'creep', obs.robot_xy
            events.append(f'[DASH] on at {c.straight_speed:.2f} m/s to '
                          f'{100 * c.dash_gap:.0f} cm before the pipe ({seen})')
        if self.dash_phase == 'creep':
            if gap is not None and gap <= c.dash_gap:
                self.dash_phase, self.dash_t = 'pause', obs.t
                events.append(f'[DASH] front feet {100 * gap:.0f} cm from the pipe: stand still '
                              f'{c.dash_pause:.1f} s')
                return 0.0
            moved = math.hypot(obs.robot_xy[0] - self.dash_from[0],
                               obs.robot_xy[1] - self.dash_from[1])
            if moved > c.dash_max_creep and not self.dash_creep_said:
                # (23 Nov review: no pipe seen is no reason for the fast, unsteered phase; it may
                # not be a roller. On at straight_speed with the usual corrections; a pipe seen
                # later still gets its stop and dash.)
                self.dash_creep_said = True
                events.append(f'[DASH] no pipe within {100 * c.dash_gap:.0f} cm after '
                              f'{moved:.2f} m walking in ({seen}): on at '
                              f'{c.straight_speed:.2f} m/s, no dash')
            return c.straight_speed
        if self.dash_phase == 'pause':
            if obs.t - self.dash_t < c.dash_pause:
                return 0.0
            self.dash_phase, self.dash_go_from = 'go', obs.robot_xy
            events.append(f'[DASH] go: {c.dash_speed:.2f} m/s over the pipe ({seen})')
        if self.dash_phase == 'go' and obs.pipe_cleared:
            self.dash_phase = 'done'
            events.append(f'[DASH] the rear feet past the pipe: on at {c.straight_speed:.2f} '
                          'm/s, as any crossing')
        if self.dash_phase == 'go' and c.dash_go_max > 0 and self.dash_go_from is not None:
            gone = math.hypot(obs.robot_xy[0] - self.dash_go_from[0],
                              obs.robot_xy[1] - self.dash_go_from[1])
            if gone > c.dash_go_max:
                # (23 Nov review: the pipe never confirmed, so pipe_cleared never came; the
                # fast phase went on to the end of the crossing)
                self.dash_phase = 'done'
                events.append(f'[DASH] {gone:.2f} m of dash with the pipe not confirmed past: '
                              f'on at {c.straight_speed:.2f} m/s, as any crossing')
        if self.dash_phase == 'done':
            return c.straight_speed
        return c.dash_speed

    def _side_step(self, obs: Observation) -> float:
        """Sideways speed away from a post or wall too close beside the body (0: none)."""
        c = self.p.crossing
        if obs.side_gap is None or c.side_clearance <= 0.0:
            return 0.0
        left, right = obs.side_gap
        step = max(self.p.align.min_lin_cmd, 0.5 * c.max_vy)
        # Towards the side with 2 cm more room: also centres the robot between two
        # posts that are both close (the terrain_3 doorway maps 1.6 cm narrower
        # than the body; the dog walks through it).
        if left < c.side_clearance and right > left + 0.02:
            return -step                    # post on the left: move right
        if right < c.side_clearance and left > right + 0.02:
            return step
        return 0.0

    def _exit_geometry(self, obs: Observation) -> Tuple[str, str]:
        """'clear', 'weak' (map unsure, IMU must confirm) or 'blocked'."""
        feet = obs.feet
        n_uneven = feet.count(FOOT_UNEVEN)
        n_unknown = feet.count(FOOT_UNKNOWN)
        n_flat = feet.count(FOOT_FLAT)
        margin = self.p.crossing.exit_margin
        d = obs.feet_min_dist
        if n_uneven:
            return 'blocked', f'{n_uneven} foot/feet on uneven cells'
        if obs.zone is not None and obs.zone.blocked:
            return 'blocked', obs.zone.why
        if n_flat + n_unknown < len(feet):
            return 'blocked', f'feet status {",".join(feet)}'
        if d is not None and d < margin:
            return 'blocked', f'feet only {d * 100:.1f} cm from uneven cells'
        dist = 'no uneven cells nearby' if d is None else f'{d * 100:.1f} cm from uneven cells'
        if n_unknown > self.p.crossing.max_unknown_feet:
            if d is None or d >= 2.0 * margin:
                return 'weak', (f'{n_unknown} feet over unmapped cells, {dist}; '
                                'IMU must confirm')
            return 'blocked', f'{n_unknown} feet over unmapped cells, {dist}'
        past = ''
        if obs.zone is not None and obs.zone.passed_end is not None:
            past = (f', rear feet {obs.zone.rear_s - obs.zone.passed_end:.2f} m past the '
                    'zone far edge')
        return 'clear', f'all feet on flat ground ({",".join(feet)}), {dist}{past}'

    def _result(self, cmd: Cmd, events: List[str], obs: Observation,
                hold: bool = False) -> StepResult:
        info = {
            'state': self.state.value,
            'time_in_state': round(self._elapsed(obs), 2),
            'believed_gait': self.believed_gait,
            'trigger_count': self.trigger_count,
            'plan': self.locked_plan.describe() if self.locked_plan else None,
            'crossing_line': (None if self.crossing_origin is None else
                              [round(self.crossing_origin[0], 3),
                               round(self.crossing_origin[1], 3),
                               round(math.degrees(self.crossing_heading or 0.0), 1)]),
            'planner_steering': self.handed_to_planner,
            'abort_reason': self.abort_reason or None,
            'hold_for_data': hold,
        }
        return StepResult(state=self.state, cmd=cmd, gait_request=self._gait_out,
                          events=events, awaiting_confirm=self.pending is not None,
                          pending=(f'{self.state.value} -> {self.pending[0].value}: '
                                   f'{self.pending[1]}' if self.pending else None),
                          info=info)
