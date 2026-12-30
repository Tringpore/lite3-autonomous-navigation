"""
Tile routines WALK and TURN, as step-by-step controllers (no ROS).

The executor calls start(obs) once, then step(obs) at ~20 Hz and sends the returned Cmd,
until the status is DONE or FAILED.

Obs: map pose (x, y, yaw; yaw from the IMU heading, which agreed with the gyro while
FAST-LIO's odometry jumped in ladder_6) and body rates (deg/s, the IMU's angular velocity).

Common to both:
- Slips (SlipMonitor): 0.2 s mean body rates over 80 deg/s yaw or 110 deg/s roll / pitch
  (ladder_6: walking in the rugged gait reaches 37 / 67, the slip at the turn 200 / 143) ->
  stop stepping, hold at least slip_hold s and until the body has stopped moving (tilted is
  fine), then carry on.
- Commands respect the gait's deadband: 0.05 m/s and 0.2 rad/s are the smallest the robot
  obeys, so smaller corrections are rounded up or left out.

WALK: from where the robot is to a target point (the next tile centre) along a heading (the
tile axis): forward with the heading held and sideways corrections onto the tile line, stopping
early by the distance the robot walks on after a stop (~2 cm in the flat gait at 0.15 m/s,
ladder_1 odometry), then settle and nudge until within tolerance.

TURN: to an absolute heading in 1-3 phases: optional sidestep first, then per phase: turn,
settle (heading fixed), correct if more than tol off, optional sidestep towards the turn side
(away from the wall on the outside of the turn, ladder_6).
"""

from collections import deque
from dataclasses import dataclass, field, replace
import math
from typing import List, Optional, Tuple

RUNNING, DONE, FAILED = 'RUNNING', 'DONE', 'FAILED'


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


@dataclass
class Cmd:
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0

    def is_zero(self) -> bool:
        return self.vx == 0.0 and self.vy == 0.0 and self.wz == 0.0


@dataclass
class Obs:
    t: float
    x: float
    y: float
    yaw: float                                   # rad, map frame
    rates_dps: Tuple[float, float, float]        # |roll|, |pitch|, |yaw| rate, deg/s


@dataclass
class SlipParams:
    yaw_dps: float = 80.0
    rp_dps: float = 110.0
    window: float = 0.2
    hold: float = 2.0
    calm_yaw_dps: float = 3.0
    calm_rp_dps: float = 10.0
    calm_s: float = 0.8
    # A settle waits at most this long for 'still', then goes on with the heading it reads.
    # The terrain simulator's IMU never reads still on the modules (~9 dps noise); the rugged
    # gait may march on the spot; and the terrain node aborts after 10 s standing at a wall.
    # 12 Nov (T9): the rugged gait never reads still, so every turn phase on a module waited
    # the whole 3.0 s here (6 phases: 18 s). Slips are caught separately (hold above).
    settle_max: float = 1.5


class SlipMonitor:
    """Body-rate window: slips, and 'stopped moving' (calm)."""

    def __init__(self, p: SlipParams):
        self.p = p
        self.rates = deque()
        self.calm_since: Optional[float] = None

    def add(self, o: Obs):
        self.rates.append((o.t,) + tuple(o.rates_dps))
        while self.rates and self.rates[0][0] < o.t - self.p.window:
            self.rates.popleft()
        if self._mean(3) <= self.p.calm_yaw_dps and max(self._mean(1), self._mean(2)) \
                <= self.p.calm_rp_dps:
            self.calm_since = o.t if self.calm_since is None else self.calm_since
        else:
            self.calm_since = None

    def _mean(self, k: int) -> float:
        return sum(r[k] for r in self.rates) / len(self.rates) if self.rates else 0.0

    def slipping(self) -> Optional[str]:
        if len(self.rates) < 3:
            return None
        yaw, roll, pitch = self._mean(3), self._mean(1), self._mean(2)
        if yaw > self.p.yaw_dps or max(roll, pitch) > self.p.rp_dps:
            return f'yaw {yaw:.0f} dps, roll {roll:.0f}, pitch {pitch:.0f}'
        return None

    def calm(self, t: float) -> bool:
        return self.calm_since is not None and t - self.calm_since >= self.p.calm_s


def _floor(v: float, lim: float, floor: float, tol: float, err: float) -> float:
    """Clamp v to +-lim; 0 inside tol of the error; else at least the deadband floor."""
    if abs(err) <= tol:
        return 0.0
    v = max(-lim, min(lim, v))
    return math.copysign(max(abs(v), floor), v)


def odom_hold(o) -> bool:
    """Tell whether to hold still for the odometry (Obs.odom_hold, else odom_bad)."""
    h = getattr(o, 'odom_hold', None)
    return bool(getattr(o, 'odom_bad', False) if h is None else h)


class Routine:
    """Shared slip handling and log; subclasses implement _run(o) -> (Cmd, status)."""

    name = 'routine'
    # Hold still while the odometry jumps (Obs.odom_bad: the terrain node ignores FAST-LIO's
    # updates). 20 Nov V17: a module turn (terrain node in pass-through, so its own hold never
    # applied) went on correcting and sidestepping on the ladder with FAST-LIO lost. Off for
    # the routines with their own handling (Climb: on by pitch; ArcCross; Cross: the terrain
    # node drives, its push-through holds itself).
    hold_on_odom = True

    def __init__(self, slip: Optional[SlipParams] = None):
        self.slip = SlipMonitor(slip or SlipParams())
        self.log: List[str] = []
        self.status = RUNNING
        self.holding_since: Optional[float] = None
        self.slips = 0
        self.t0: Optional[float] = None
        self.odom_hold_since: Optional[float] = None

    def say(self, t: float, text: str):
        self.log.append(f'{t:7.2f} [{self.name}] {text}')

    def start(self, o: Obs):
        self.t0 = o.t

    def step(self, o: Obs) -> Tuple[Cmd, str]:
        if self.t0 is None:
            self.start(o)
        self.slip.add(o)
        if self.status != RUNNING:
            return Cmd(), self.status
        if self.hold_on_odom and odom_hold(o):
            if self.odom_hold_since is None:
                self.odom_hold_since = o.t
                self.say(o.t, 'odometry jumping (FAST-LIO): holding still')
            return Cmd(), RUNNING
        if self.odom_hold_since is not None:
            held = o.t - self.odom_hold_since
            self.say(o.t, f'odometry steady again after {held:.1f} s: carry on')
            self.odom_hold_since = None
            # 21 Nov review: the routine's own clocks kept running through the hold (a long
            # latch then timed a SideOff out, fatal on the ladder). Shift them by the hold.
            self.shift_clocks(held)
        why = self.slip.slipping() if self.slip_watch(o) else None
        if why and self.holding_since is None:
            self.slips += 1
            self.holding_since = o.t
            self.say(o.t, f'SLIP ({why}): stop and wait until the body stops moving')
        if self.holding_since is not None:
            if o.t - self.holding_since >= self.slip.p.hold and self.slip.calm(o.t):
                self.say(o.t, f'still again after {o.t - self.holding_since:.1f} s: carry on')
                self.holding_since = None
                self.after_slip(o)
            return Cmd(), RUNNING
        cmd, self.status = self._run(o)
        return cmd, self.status

    def after_slip(self, o: Obs):
        pass

    def slip_watch(self, o=None) -> bool:
        """Tell whether a slip stops the routine now (AIStairs: not while the AI gait walks)."""
        return True

    # the time stamps (s) a routine measures its phases and time-outs from
    CLOCKS = ('t0', 'phase_t', 'settle_t', 'held_t', 'centre_t', 'ok_t', 'walk_t0', 'arc_t0',
              'square_t', 'wait_t', 'back_t', 'finish_t')

    def shift_clocks(self, dt: float):
        """Move the routine's clocks (and those of routines inside it) on by dt seconds."""
        for name in self.CLOCKS:
            v = getattr(self, name, None)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                setattr(self, name, v + dt)
        for v in vars(self).values():
            if isinstance(v, Routine) and v is not self:
                v.shift_clocks(dt)

    def _run(self, o: Obs) -> Tuple[Cmd, str]:
        raise NotImplementedError


@dataclass
class WalkParams:
    speed: float = 0.15            # m/s forward
    min_lin: float = 0.05          # gait deadband
    min_ang: float = 0.2
    kp_lat: float = 1.0
    max_vy: float = 0.08
    kp_yaw: float = 1.5
    max_wz: float = 0.3
    # m per m/s the robot walks on after a stop. WALK runs on flat tiles in the flat gait:
    # ~2 cm at 0.15 m/s there (odometry, ladder_1). In the rugged gait on the modules it is
    # 8-16 cm (ladder_4/5/6), but the terrain node does that walking (CROSS), not WALK.
    carry: float = 0.15
    pos_tol: float = 0.08          # m along the walk at the end
    lat_tol: float = 0.05          # m sideways
    yaw_tol_deg: float = 4.0
    nudge_speed: float = 0.06      # m/s for the final corrections
    wall_short: float = 0.3        # m: done this close if the terrain node is held by a wall
    door_max: float = 0.2          # m: largest doorway offset followed
    door_pass: float = 0.15        # m before the target: past the doorway, back to the tile line
    timeout: float = 30.0
    # 22 Nov F24: on the landing after the stairs, 7 cm past the centre, the nudge backed at
    # nudge_speed for 22 s and the robot never moved (odometry 3.07-3.08 m); the WALK only
    # checked 'at the target' after a settle, which the nudge never reached. Now: within the
    # tolerances in NUDGE, done; and a nudge that moves the robot under 1 cm in
    # nudge_stall_s, within nudge_close (m, along and sideways) of the target: close enough.
    nudge_stall_s: float = 3.0
    nudge_close: float = 0.15


class Walk(Routine):
    """Walk to `target` (map xy) along `heading` (rad): tile centre to tile centre."""

    name = 'WALK'

    def __init__(self, target, heading: float, p: Optional[WalkParams] = None,
                 slip: Optional[SlipParams] = None, door_xy=None):
        super().__init__(slip)
        self.target = (float(target[0]), float(target[1]))
        self.heading = float(heading)
        self.p = p or WalkParams()
        self.phase = 'WALK'
        self.settle_t = 0.0
        self.nudge_ref = None          # (t, x, y): where the nudge stood still since
        # Through a doorway off the tile line, aim at the gap's middle until past it (random
        # courses, 7 Nov: doorways up to 10 cm off-centre clipped the robot's side).
        self.door_off = 0.0
        if door_xy is not None:
            c, s = math.cos(self.heading), math.sin(self.heading)
            off = -s * (door_xy[0] - self.target[0]) + c * (door_xy[1] - self.target[1])
            self.door_off = max(-self.p.door_max, min(self.p.door_max, off))

    def errors(self, o: Obs):
        dx, dy = self.target[0] - o.x, self.target[1] - o.y
        c, s = math.cos(self.heading), math.sin(self.heading)
        along = c * dx + s * dy                  # still to go along the tile axis
        lat = -s * dx + c * dy                   # the line is to the robot's left (+)
        eyaw = wrap(self.heading - o.yaw)
        return along, lat, eyaw

    def _body(self, o: Obs, vx_axis: float, vy_axis: float) -> Tuple[float, float]:
        """Axis-frame velocity -> body frame (the robot may not face the axis exactly)."""
        d = wrap(self.heading - o.yaw)
        c, s = math.cos(d), math.sin(d)
        return c * vx_axis - s * vy_axis, s * vx_axis + c * vy_axis

    def _run(self, o: Obs) -> Tuple[Cmd, str]:
        p = self.p
        along, lat, eyaw = self.errors(o)
        if o.t - self.t0 > p.timeout:
            self.say(o.t, f'timed out {along:+.2f} m short')
            return Cmd(), FAILED
        if getattr(o, 'node_blocked', False) and abs(along) <= p.wall_short:
            # The terrain node won't go nearer a wall than 0.4 m: a tile centre right before
            # a wall can't be reached on the terrain. Close enough (random courses, 7 Nov).
            self.say(o.t, f'wall ahead holds the robot {along * 100:+.0f} cm from the target: '
                          'done')
            return Cmd(), DONE
        yaw_tol = math.radians(p.yaw_tol_deg)
        wz = _floor(p.kp_yaw * eyaw, p.max_wz, p.min_ang, yaw_tol, eyaw)
        if self.door_off and along > p.door_pass:
            lat = lat + self.door_off          # follow the line through the doorway's middle
        vy_axis = _floor(p.kp_lat * lat, p.max_vy, p.min_lin, p.lat_tol, lat)
        if self.phase == 'WALK':
            if along <= p.carry * p.speed + p.pos_tol / 2.0:
                self.phase, self.settle_t = 'SETTLE', o.t
                self.say(o.t, f'stop {along:.2f} m before the target (walk-on after a stop)')
                return Cmd(), RUNNING
            vx, vy = self._body(o, p.speed, vy_axis)
            return Cmd(vx, vy, wz), RUNNING
        if self.phase == 'SETTLE':
            if not self.slip.calm(o.t) and o.t - self.settle_t < self.slip.p.settle_max:
                return Cmd(), RUNNING
            if abs(along) <= p.pos_tol and abs(lat) <= p.lat_tol and abs(eyaw) <= yaw_tol:
                self.say(o.t, f'at the target: {along * 100:+.0f} cm along, {lat * 100:+.0f} cm'
                              f' sideways, {math.degrees(eyaw):+.1f} deg')
                return Cmd(), DONE
            self.phase = 'NUDGE'
            self.say(o.t, f'nudge: {along * 100:+.0f} cm along, {lat * 100:+.0f} cm sideways, '
                          f'{math.degrees(eyaw):+.1f} deg')
        # NUDGE: slow corrections on every axis, then settle again
        if abs(along) <= p.pos_tol and abs(lat) <= p.lat_tol and abs(eyaw) <= yaw_tol:
            self.say(o.t, f'at the target: {along * 100:+.0f} cm along, {lat * 100:+.0f} cm'
                          f' sideways, {math.degrees(eyaw):+.1f} deg')
            return Cmd(), DONE
        ref = self.nudge_ref
        if ref is None or math.hypot(o.x - ref[1], o.y - ref[2]) >= 0.01:
            self.nudge_ref = (o.t, o.x, o.y)
        elif (p.nudge_stall_s > 0 and o.t - ref[0] >= p.nudge_stall_s
              and abs(along) <= p.nudge_close and abs(lat) <= p.nudge_close):
            self.say(o.t, f'the nudge does not move the robot ({p.nudge_stall_s:.0f} s): close '
                          f'enough, {along * 100:+.0f} cm along, {lat * 100:+.0f} cm sideways')
            return Cmd(), DONE
        vx_axis = _floor(p.kp_lat * along, p.nudge_speed, p.min_lin, p.pos_tol / 2.0, along)
        if vx_axis == 0.0 and vy_axis == 0.0 and wz == 0.0:
            self.phase, self.settle_t = 'SETTLE', o.t
            return Cmd(), RUNNING
        vx, vy = self._body(o, vx_axis, vy_axis)
        return Cmd(vx, vy, wz), RUNNING


@dataclass
class TurnParams:
    phases: int = 3
    rate: float = 0.3              # rad/s requested (the terrain node caps it at 0.15)
    min_ang: float = 0.2
    # Slow down over the last slow_deg of each phase, from rate to min_ang (0: full rate up
    # to the target). A fast turn coasts on after the stop; at 0.3 rad/s it coasted ~2.5 deg.
    slow_deg: float = 0.0
    tol_deg: float = 5.0
    # Turn and centre at once: while turning, also move towards the centre point (body frame,
    # recomputed every tick); what is left is centred after the last phase as before. Off:
    # centre first, then turn (modules: the slats).
    combine: bool = False
    # ... only this close to the centre point; further: centre first, then turn (14 Nov L4s:
    # 33 cm short of course 2's (1, 2), turning swung the rear 18 cm over the blocks tile).
    combine_max: float = 0.10
    pre_side: float = 0.0          # m sideways towards the turn side before turning (fixed,
    side: float = 0.0              # ... and after each phase; superseded by centring)
    side_speed: float = 0.08
    # Centring (when the Turn has a centre): before turning and after each phase, move back to
    # the tile centre (sideways and fore/aft). Random courses, 7 Nov: fixed 8 cm sidesteps
    # towards the turn side pushed a centred robot into the inside wall; centring covers both
    # that and ladder_6 (too near the outside wall).
    centre_tol: float = 0.06       # m: close enough to the centre
    centre_speed: float = 0.08     # m/s (the terrain node caps sideways at 0.08)
    centre_kp: float = 0.8
    centre_time: float = 6.0       # s at most per centring
    # A centre further than this is not the tile the robot stands on (half a 1.02 m tile's
    # diagonal is 0.72 m): the pose jumped. No centring then (17 Nov C1 803.3 s: FAST-LIO lost,
    # 'centring first: -559 cm ahead, +563 cm left'; robot logs: 92 of 94 centrings under 40 cm).
    centre_max: float = 0.75
    # ... and this (0: off) on a module right after the arc / a sidestep (the executor sets it,
    # ExecParams.module_centre_max): never centred further in one go. 21 Nov V51: after a 53 cm
    # FAST-LIO jump during the arc, the look-back's centring read '-46 cm left' and walked
    # sideways over the blocks; V49: centring on the blocks right after the arc, the robot fell.
    # Further: no centring (turn on the spot). Not for every module turn: a CROSS held at a wall
    # stops 30-36 cm off the centre (R3 / F1 / L4x), and that turn needs its centring.
    centre_max_module: float = 0.0
    # Forward centring allowed up to this far (m) while the terrain node reports the way ahead
    # blocked (else none: sideways only). 0 by default; the room photos set 0.15 (21 Nov V48:
    # 8 cm short towards the room, its props 0.4 m ahead read blocked, no centring at all).
    blocked_forward_max: float = 0.0
    min_lin: float = 0.05          # gait deadband
    timeout: float = 90.0
    # 21 Nov timing review (27 module turns on the robot, 216 s): the settle never reads calm in
    # the rugged gait (always the full SlipParams.settle_max, 1.5 s), and the re-centring after
    # each phase often ran its whole centre_time. None: as before (settle_max: SlipParams;
    # recentre_*: centre_tol / centre_time). recentre_last False: no re-centring after the last
    # phase (the next routine lines up itself: the climb).
    settle_max: Optional[float] = None
    recentre_tol: Optional[float] = None
    recentre_time: Optional[float] = None
    recentre_last: bool = True
    # 23 Nov F37 (the user: two phases on all rough terrain): a turn over this many degrees in
    # one phase is split into enough phases of at most this (each settled and re-centred);
    # the slope (1, 1)'s 151 deg turn in one phase slid the robot 0.4 m down it. None: off.
    phase_max_deg: Optional[float] = None


class Turn(Routine):
    """Turn on the spot to `heading` (rad, map) in phases, settling on the IMU after each."""

    name = 'TURN'

    def __init__(self, heading: float, p: Optional[TurnParams] = None,
                 slip: Optional[SlipParams] = None, centre=None):
        super().__init__(slip)
        self.goal = float(heading)
        self.p = p or TurnParams()
        self.centre = None if centre is None else (float(centre[0]), float(centre[1]))
        self.start_yaw = None
        self.k = 0
        self.phase = None
        self.phase_t = 0.0

    def start(self, o: Obs):
        super().start(o)
        self.start_yaw = o.yaw
        total = wrap(self.goal - o.yaw)
        self.sign = 1.0 if total >= 0.0 else -1.0
        self.total = abs(total)
        if self.p.phase_max_deg and self.p.phase_max_deg > 0:
            need = math.ceil(math.degrees(self.total) / self.p.phase_max_deg - 1e-6)
            if need > self.p.phases:
                self.p = replace(self.p, phases=need)
        self.say(o.t, f'{math.degrees(total):+.0f} deg in {self.p.phases} phase(s)')
        if self.centre and math.hypot(self.centre[0] - o.x, self.centre[1] - o.y) \
                > self.p.centre_max:
            far = math.hypot(self.centre[0] - o.x, self.centre[1] - o.y)
            self.say(o.t, f'tile centre {far:.2f} m away: not on this tile (odometry?), no '
                          'centring')
            self.centre = None
        if self.centre and self.p.centre_max_module > 0.0:
            far = math.hypot(self.centre[0] - o.x, self.centre[1] - o.y)
            if far > self.p.centre_max_module:
                self.say(o.t, f'tile centre {100 * far:.0f} cm away on a module (more than '
                              f'{100 * self.p.centre_max_module:.0f} cm in one go: a pose jump?): '
                              'no centring, turning on the spot')
                self.centre = None
        first = 'CENTRE' if self.centre else 'PRESTEP' if self.p.pre_side > 0.0 else 'TURN'
        if self.centre and self.p.combine and \
                math.hypot(self.centre[0] - o.x, self.centre[1] - o.y) <= self.p.combine_max:
            first = 'TURN'
        if self.centre:
            dx, dy = self.centre[0] - o.x, self.centre[1] - o.y
            c, s = math.cos(o.yaw), math.sin(o.yaw)
            self.say(o.t, f'centring first: {100 * (c * dx + s * dy):+.0f} cm ahead, '
                          f'{100 * (-s * dx + c * dy):+.0f} cm left')
        self._go(o, first, 1)

    def _go(self, o: Obs, phase: str, k: Optional[int] = None):
        self.phase, self.phase_t = phase, o.t
        if k is not None:
            self.k = k

    def target(self) -> float:
        """Return this phase's heading (rad, map)."""
        return wrap(self.start_yaw + self.sign * self.total * self.k / self.p.phases)

    def after_slip(self, o: Obs):
        if self.phase in ('TURN', 'SETTLE'):
            self._go(o, 'SETTLE')               # re-check the heading before turning on

    def _centre_cmd(self, o: Obs, tol_m: Optional[float] = None) -> Optional[Cmd]:
        """Speed towards the tile centre in the body frame; None when close enough."""
        p = self.p
        tol_m = p.centre_tol if tol_m is None else tol_m
        dx, dy = self.centre[0] - o.x, self.centre[1] - o.y
        if math.hypot(dx, dy) <= tol_m:
            return None
        if 0.0 < p.centre_max_module < math.hypot(dx, dy):
            # (the re-centring after a phase too: never more than this on a module, 21 Nov V51)
            self.say(o.t, f'tile centre {100 * math.hypot(dx, dy):.0f} cm away on a module (more '
                          f'than {100 * p.centre_max_module:.0f} cm in one go): no more centring')
            self.centre = None
            return None
        c, s = math.cos(o.yaw), math.sin(o.yaw)
        ex, ey = c * dx + s * dy, -s * dx + c * dy
        tol = tol_m / math.sqrt(2.0)
        if getattr(o, 'node_blocked', False) and ex > p.blocked_forward_max:
            # The terrain node holds the robot short of a wall ahead (0.4 m) and passes no
            # forward motion: asking for it waited up to centre_time per phase (12 Nov, T9:
            # ~8 s per turn on a module). Centre sideways only.
            ex = 0.0
            if abs(ey) <= tol:
                return None
        vx = _floor(p.centre_kp * ex, p.centre_speed, p.min_lin, tol, ex)
        vy = _floor(p.centre_kp * ey, p.centre_speed, p.min_lin, tol, ey)
        return Cmd(vx, vy, 0.0) if (vx or vy) else None

    def _run(self, o: Obs) -> Tuple[Cmd, str]:
        p = self.p
        if o.t - self.t0 > p.timeout:
            self.say(o.t, 'timed out')
            return Cmd(), FAILED
        err = wrap(self.target() - o.yaw)
        tol = math.radians(p.tol_deg)
        if self.phase in ('CENTRE', 'RECENTRE'):
            re = self.phase == 'RECENTRE'
            tol_m = p.recentre_tol if re and p.recentre_tol is not None else None
            limit = p.recentre_time if re and p.recentre_time is not None else p.centre_time
            cmd = self._centre_cmd(o, tol_m)
            if cmd is not None and o.t - self.phase_t < limit:
                return cmd, RUNNING
            if self.phase == 'RECENTRE' and self.k >= p.phases:
                self.say(o.t, f'done at {math.degrees(wrap(o.yaw - self.goal)):+.1f} deg off')
                return Cmd(), DONE
            self._go(o, 'TURN', self.k + 1 if self.phase == 'RECENTRE' else self.k)
            err = wrap(self.target() - o.yaw)
        if self.phase in ('PRESTEP', 'SIDESTEP'):
            dist = p.pre_side if self.phase == 'PRESTEP' else p.side
            if o.t - self.phase_t < dist / p.side_speed:
                return Cmd(vy=self.sign * p.side_speed), RUNNING
            if self.phase == 'SIDESTEP' and self.k >= p.phases:
                self.say(o.t, f'done at {math.degrees(wrap(o.yaw - self.goal)):+.1f} deg off')
                return Cmd(), DONE
            self._go(o, 'TURN', self.k + 1 if self.phase == 'SIDESTEP' else self.k)
            err = wrap(self.target() - o.yaw)          # the new phase's target
        if self.phase == 'TURN':
            if abs(err) <= tol / 2.0:
                self._go(o, 'SETTLE')
                return Cmd(), RUNNING
            rate = max(p.rate, p.min_ang)
            if p.slow_deg > 0.0 and abs(err) < math.radians(p.slow_deg):
                rate = max(p.min_ang, rate * abs(err) / math.radians(p.slow_deg))
            move = self._centre_cmd(o) if (p.combine and self.centre) else None
            if move is not None:
                return Cmd(move.vx, move.vy, math.copysign(rate, err)), RUNNING
            return Cmd(wz=math.copysign(rate, err)), RUNNING
        if self.phase == 'SETTLE':
            settle = self.slip.p.settle_max if p.settle_max is None else p.settle_max
            if not self.slip.calm(o.t) and o.t - self.phase_t < settle:
                return Cmd(), RUNNING
            if abs(err) > tol:
                self.say(o.t, f'phase {self.k}: settled {math.degrees(err):+.0f} deg off: correct')
                self._go(o, 'TURN')
                return Cmd(), RUNNING
            self.say(o.t, f'phase {self.k}/{p.phases}: heading fixed, '
                          f'{math.degrees(err):+.1f} deg off')
            if self.centre and (self.k < p.phases or p.recentre_last):
                self._go(o, 'RECENTRE')
                return Cmd(), RUNNING
            if p.side > 0.0:
                self._go(o, 'SIDESTEP')
                return Cmd(), RUNNING
            if self.k >= p.phases:
                self.say(o.t, f'done at {math.degrees(wrap(o.yaw - self.goal)):+.1f} deg off')
                return Cmd(), DONE
            self._go(o, 'TURN', self.k + 1)
        return Cmd(), RUNNING


@dataclass
class Trace:
    """What happened when a routine ran on the fake robot (tests, replay)."""

    status: str
    t: float
    log: List[str] = field(default_factory=list)
    cmds: List[Cmd] = field(default_factory=list)


def run(routine: Routine, robot, dt: float = 0.05, limit: float = 120.0) -> Trace:
    """Run a routine against something with obs() and step(cmd, dt) until done (or limit s)."""
    cmds = []
    status = RUNNING
    t_end = robot.t + limit
    while robot.t < t_end:
        cmd, status = routine.step(robot.obs())
        cmds.append(cmd)
        if status != RUNNING:
            break
        robot.step(cmd, dt)
    for _ in range(int(1.5 / dt)):              # let it come to rest (walk-on after the stop)
        robot.step(Cmd(), dt)
    return Trace(status, robot.t, routine.log, cmds)
