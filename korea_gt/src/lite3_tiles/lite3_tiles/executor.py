"""
Tile executor core (no ROS): go to a goal tile, one planned step at a time.

Every tick the caller gives an ExecObs (pose, IMU rates, and the terrain node's state) and,
when there is a new class map, calls update_map(). step() returns the speed request for the
terrain node's planner input (/cmd_vel_nav) and the executor's status:

  1. Plan from the current tile and heading to the goal (planner.plan), on the tile map.
  2. Look at the first step:
     - the edge into the next tile is unseen but part of a wall is in view along it (>= 10 %)
                                -> 'suspect': it costs a lot, re-plan (the sensors are blind
                                   close in: the simulator's lidar sees nothing nearer than
                                   0.65 m, so corridor walls beside the robot stay unseen);
     - the next tile is unseen  -> LOOK: stand still up to look_s for the map to see it, then
                                   re-plan; an edge still unseen after that is suspect too;
     - forward, flat / unknown  -> WALK;
     - forward, uneven          -> CROSS (below), merged with the forward steps after it while
                                   they stay on uneven tiles: the terrain node crosses a zone
                                   of back-to-back modules in one go;
     - left / right             -> TURN (1 phase on flat; 3 phases + sidesteps on uneven).
     After more than max_blind steps in a row into tiles still unseen, it gives up (FAILED):
     the map isn't seeing anything (class map stale, sensors down), so don't walk on blind.
  3. When the routine is DONE: the robot is on that step's tile, facing its heading. Update the
     tile map, re-plan, repeat. ARRIVED on the goal tile; FAILED if there is no way or a
     routine fails (twice in a row on the same step).

CROSS hands over to the terrain node (uneven_terrain_node). It sends "straight on along the
tile axis" like a planner; the node approaches, squares up, switches gait and walks the zone,
ignoring the planner on the terrain until a wall stops it ('blocked'), after which the planner
steers (and the executor's TURN / WALK commands pass through), or until it is back to FLAT
past the zone. So CROSS is DONE when:
  - the node is blocked by a wall ahead (the course turns here), or
  - the node is back to FLAT after crossing, or
  - the node lets the planner steer (or never left FLAT) and the robot is at the target,
    as WALK.

Rugged gait between modules (keep_rugged, 8 Nov): when the plan reaches another module after
at most rugged_bridge flat tiles, the executor sets the terrain node's keep_rugged. After the
crossing the node then holds the rugged gait (RUGGED_HOLD) instead of switching to flat, WALK
and TURN run in it (WALK with the rugged gait's longer walk-on), and the next CROSS starts
straight away: no approach, no gait switches (about 10-15 s per module saved). With no module
close ahead any more, keep_rugged goes off and the node switches to flat.

The arc (19 Nov, arc.py; ladder_arc, off by default): an identified ladder ahead (either way
its slots run) with a 90 deg turn on it next and a way on beside it: ARC instead of SideCross
(line up to the turn side, rugged gait standing, one curve over the ladder's corner, facing
the way out), then the CROSS off it as after SideCross.

Curtains (8 Nov, curtains.py): with curtain_checks on, after a step the executor first asks
for one camera check (CHECK) when unchecked walls bordering unvisited tiles are in view; a
curtain becomes a passable edge, walked through slowly (WALK, the tile map frozen). A curtain
the camera found (21 Nov) is walked through by CurtainWalk, which proves it on the way.
"""

from dataclasses import dataclass, field, replace
import math
from typing import List, Optional, Tuple

from .arc import ArcCross, ArcParams, ArcPath, door_offset, path_clearance, wall_points
from .curtains import candidate_walls, CheckCurtain, CurtainParams
from .planner import (from_tile_map, is_roller, MODULE_KINDS, plan, PlanParams,
                      roller_stop_spot, Step)
from .rooms import _ways as room_ways
from .routines import (_floor, Cmd, DONE, FAILED, Obs, odom_hold, Routine, RUNNING, SlipMonitor,
                       SlipParams, Turn, Walk, WalkParams, wrap)
from .steps import grid_heading, routine_for, StepParams
from .tiles import ClassGrid, DIRS, edge_key, EdgeInfo, EdgeKey, Tile, TileInfo, TileMap

ARRIVED = 'ARRIVED'

ON_TERRAIN = ('APPROACH', 'SWITCH_TO_RUGGED', 'CROSSING', 'EXIT_CONFIRM', 'SWITCH_TO_FLAT')
RUGGED_STATES = ('SWITCH_TO_RUGGED', 'CROSSING', 'EXIT_CONFIRM', 'RUGGED_HOLD')
DONE_STATES = ('FLAT', 'RUGGED_HOLD')     # the node is past the zone (CROSS is done)


@dataclass
class ExecObs(Obs):
    node_state: Optional[str] = None     # uneven_terrain_node state, None if not running
    node_blocked: bool = False           # its crossing is stopped by a wall ahead
    node_steering: bool = False          # it lets the planner steer (after a wall stop)
    stairs_dist: Optional[float] = None  # m to the first riser ahead (/stairs_status), if any
    stairs_hidden: bool = False          # ... estimated: the riser is in the camera's blind spot
    stairs_centre: Optional[float] = None  # m left of the robot: the stairs' middle (side frames,
    #                                        read square on; median of recent readings)
    tilt_deg: Optional[float] = None     # max(|roll|, |pitch|) of the body, deg, if known
    odom_bad: bool = False               # the terrain node ignores jumping odometry (FAST-LIO)
    # ... latched, or 2+ updates in a row ignored: the routines hold still on this (a single
    # ignored 5-10 cm update is dropped by the filter anyway; 21 Nov review: 3-5 stop-and-go
    # micro-holds per run, V24 / V29-V31). None: use odom_bad.
    odom_hold: Optional[bool] = None
    # The same, apart (a push: Cross), and the base height (odometry z); None if not known.
    roll_deg: Optional[float] = None     # |roll|, deg
    pitch_deg: Optional[float] = None    # |pitch|, deg
    z: Optional[float] = None            # m
    step_down_m: Optional[float] = None  # m to the nearest step down the step detector sees
    step_up_m: Optional[float] = None    # ... the first step up (not stairs), and its height
    step_up_h: Optional[float] = None
    step_wall_m: Optional[float] = None  # ... and the nearest wall it sees ahead (F31)
    # m from the body's outline to the nearest solid obstacle cell (walls, posts) in the
    # terrain node's map, within 0.6 m; None if none or not known (ArcCross's stop, 19 Nov)
    wall_m: Optional[float] = None


@dataclass
class ClimbParams:
    # /climb_stairs refuses a start outside 0.6-2.0 m from the first riser; it walks to 1.0 m
    # itself, squares up and centres (align). From the tile centre right before the stairs
    # the riser is ~0.47 m away: back off to just past 0.6 m (the robot's rear, 0.30 m behind
    # its centre, then stays on that tile).
    min_dist: float = 0.62
    max_dist: float = 1.60
    # lite3_climb's routine walks BACK to 1.0 m itself when the riser is under 0.8 m
    # (backup_trigger). With the tile behind open and flat, line up past that (0.84 m) so it
    # backs onto ground it knows; with no room behind (the start's virtual wall, a wall,
    # unknown), back nowhere and refuse if the riser is too close (13 Nov L1: it backed
    # 0.47 m off the start tile and ended pitched 19 deg).
    room_behind: bool = True
    backup_trigger: float = 0.80
    room_dist: float = 0.84
    # With no room behind, climb from the tile centre (riser ~0.47 m) with the action's
    # wall_behind: it never walks backwards (no approach, no back-off retries) and starts from
    # tight_standoff (13 Nov: course 2's stairs are climbed from a dead-end tile; the first
    # riser is seen clearly from 0.3 m on, 3-5 Nov bags). False: refuse those stairs instead.
    tight_start: bool = True
    tight_standoff: float = 0.40
    # 14 Nov L4i: from the centre of course 2's tile before the stairs the first riser is
    # ~0.56 m ahead, in the camera's blind spot (the detector says HIDDEN, the climb wants it
    # seen clearly). With no room behind, back up within the tile, at most peek_back from its
    # centre (rear 0.305 m + 0.12 m: ~4 cm short of a 0.4675 m wall face), until the riser
    # has been seen clearly for peek_clear_s; then climb from there (or let the climb refuse).
    # 14 Nov: course 2's stairs after its low tile stalled at 0.25 m/s (front up, back legs at
    # the bottom, pitch 25 deg) and climbed at 0.30 m/s (longer strides): levelled at p 0.56 m.
    step_speed: float = 0.30
    top_speed: float = 0.15
    # 14 Nov bags: after the back-up the climb's own snapshot used the estimated first riser
    # anyway (L4o 20/20, L4q 16/16), and the estimate matches the clear readings to ~3 cm. Off.
    # 14 Nov L4y / L4z: ~5-6 cm of room behind on course 2's (1, 2) (the robot touched the wall
    # with 8 cm). Back up at most this far (from the tile centre and from where the back-up
    # starts, whichever is further), stopping early once the first riser (measured from the
    # steps seen) is peek_dist away or the stairs' sides are read; then go on either way.
    peek_back: float = 0.05
    # 14 Nov L4u: with no back-up the robot stood 0.54 m from the first riser and the step
    # detector saw none of the stairs' sides (0 views; 28-82 from 0.60-0.63 m in L3e-L4s):
    # neither our line-up nor the climb could find the middle. Back up (at most peek_back)
    # until the first riser is at least peek_dist away, then read the middle.
    peek_dist: float = 0.60
    # Line up on the stairs' middle (the step detector's side frames) before the climb, in the
    # flat gait, instead of the climb's own sidesteps in H-Step (L4s: 3 align moves, ~9 s).
    stairs_centre: bool = True
    # 14 Nov L4s: course 2's tile before the stairs is a low flat tile that reads 'uneven'; the
    # terrain node stayed in CROSSING (rugged gait) from the ladder to the climb. The tile
    # before the stairs is always flat floor: finish the crossing (flat gait) first.
    flat_first: bool = True
    flat_first_s: float = 12.0
    stairs_centre_wait: float = 2.5    # s standing square for the readings
    stairs_centre_max: float = 0.15    # m sideways at most
    stairs_centre_tol: float = 0.03
    stairs_centre_time: float = 6.0
    peek_clear_s: float = 0.6
    peek_time: float = 8.0
    centre_time: float = 15.0        # s at most to centre and get in range, then try anyway
    lat_tol: float = 0.04
    yaw_tol_deg: float = 3.0
    back_speed: float = 0.06         # m/s backing off when too close
    timeout: float = 240.0           # s for the whole climb (the action's own stops apply)
    descend: bool = True             # over the top and down the far side
    dry_run: bool = False


CLIMB_FATAL = ('ABORTED', 'CLIMBED', 'STOPPED', 'CANCELED')   # the robot may be on the stairs


@dataclass
class AIStairsParams:
    """
    The stairs in the manufacturer's AI gait (17 Nov, the course team).

    Allowed only from 1 cell before the stairs to 1 cell after: entered on the tile before
    them (after lining up there in the flat gait), left on the landing tile. Codes on
    /simple_cmd: Enter AI 0x21010528, Exit AI 0x2101052B (no other AI codes; the usual gait
    codes after). Teleop in AI mode is fast: a slow cmd_vel.
    """

    # s still after Enter AI / Exit AI / the flat gait code. 20 Nov, the joints in ai_AI0, AI1g,
    # AI1i and stairs_S1: the crouch is done ~0.75 s after the first Enter AI (a little settling
    # to ~1.5 s), standing up ~0.75 s after Exit AI (done by ~1.5 s), and the flat code after
    # Exit AI moves nothing (it is flat already). Were 1.5 / 3.0 / 2.0 (AI0: 3.0 / 3.0 / 2.0).
    enter_s: float = 1.0
    exit_s: float = 1.5
    flat_s: float = 0.5
    # ... each then standing until the body is calm, for at most calm_extra_s more: the waits
    # are from the first of the 3 copies of the code; a lost first copy starts the crouch / the
    # stand-up up to 1 s later (20 Nov review), and the walk at 0.6 m/s must not start mid-crouch.
    calm_extra_s: float = 1.0
    # m/s forward over the stairs. 20 Nov (lite3_climb stairs_line, flat floor and S1): in the AI
    # gait /cmd_vel at 0.10 and 0.20 m/s did not move the robot (a dead band); 0.60 walked, and S1
    # crossed the stairs at 0.60 (pitch +27.5 / -19.7 deg, 5 cm off the line, FAST-LIO held); at
    # 1.0 and 1.5 FAST-LIO lost track. Was 0.15. (The terrain node passes up to 0.8 through.)
    speed: float = 0.60
    max_wz: float = 0.3              # rad/s heading hold
    max_vy: float = 0.06             # m/s back onto the line
    kp_lat: float = 0.8
    kp_yaw: float = 1.5
    arrive_tol: float = 0.10         # m from the landing tile's centre along the way
    # body roll / pitch: stop, exit AI (the stairs pitch the body: climbs allow 55 deg, --max-pitch
    # 55 in HANDOFF step 10; the course-2 replica pitched 41 deg on them)
    max_tilt_deg: float = 55.0
    stall_s: float = 12.0            # no progress_m forward in this long: stop, exit AI
    progress_m: float = 0.10
    timeout: float = 90.0            # s from Enter AI to the landing
    # FAST-LIO lost during the walk (20 Nov V29 / V31: each time ~0.5 s after the walk began, at
    # the first riser; the watchdog held the robot and the climb started again from the tile
    # before the stairs, a loop; S1 crossed in the AI gait fine): walk on 'blind', forward at
    # speed, heading from the IMU, no sideways correction from the broken position. On the
    # landing by the body: tilted (blind_tilt_deg or more) at some point, then level (under
    # blind_level_deg) for blind_level_s, once blind_min_frac of the expected walk time (the
    # distance to the landing's centre at the walk's start / speed) has gone. Stopped at
    # blind_max_frac of it (+1 s): the landing if tilted then level now, else a fatal stop.
    blind_tilt_deg: float = 10.0
    blind_level_deg: float = 4.0
    blind_level_s: float = 0.5       # (1.0 walked ~0.4 m past the landing's centre, simulator)
    blind_min_frac: float = 0.7
    blind_max_frac: float = 1.5
    # ... and once tilted, stopped at this much of the expected time all the same (on the
    # landing): 21 Nov V40, the AI gait sways the body 3-5 deg on the level, so 'level' (under
    # 4 deg for 0.5 s) came 5.7 s in (expected 3.4 s, level on the landing ~4.1 s in) and the
    # robot walked a tile past the landing. The user: 70% of V40's walk (5.7 s -> 4.0 s).
    blind_stop_frac: float = 1.17
    # s walked on after the landing is decided by the body or the time (the odometry lost: the
    # way down may not be over), then stop and Exit AI: 21 Nov V44, the robot stood nose-down
    # (pitch +24 deg) on the way down for ~5 s, then dropped off the last step; the user: the
    # descent needs another 0.6 s. Not after the odometry's landing (its centre, see _run).
    landing_walk_s: float = 0.6
    # ... never on past where the landing's centre is reckoned to be + this (m): blind_stop_frac
    # x the expected walk is taken as the centre (V40: 1.2 x on the real stairs). Course 2 copies
    # with FAST-LIO lost in the climb: the full 0.6 s after a landing by the time put the robot
    # 0.31 m past the centre, into the wall behind the landing (229 contact ticks; 21 Nov).
    landing_past_m: float = 0.10
    # FAST-LIO's jump filter during the AI walk: every update ~6 cm on at 0.6 m/s (10 Hz), over
    # the filter's 5 cm; two ignored in a row put the walk on the IMU (V40: FAST-LIO was fine,
    # the climb pitched up and down on the odometry's line). The limit is raised by
    # speed x this (s) while the AI climb walks (tile_executor; 0.6 x 0.15 = +9 cm).
    odom_jump_s: float = 0.15
    centre_time: float = 12.0        # s at most to line up before Enter AI
    lat_tol: float = 0.04
    yaw_tol_deg: float = 3.0
    # ... and when the line-up times out, Enter AI only this close to the line (21 Nov review):
    # further off, no AI gait (the walk would meet the stairs' rails); the climb fails on the
    # floor instead (once more from the tile before them, then that way is closed).
    lineup_max_lat: float = 0.10     # m
    lineup_max_yaw_deg: float = 8.0
    # The odometry's landing (its centre within arrive_tol) is the landing only with the body's
    # word too (21 Nov review): tilted (blind_tilt_deg) during the walk and under odom_exit_deg
    # now (off the steps' slope), or level (under blind_level_deg) for odom_level_s. 22 Nov,
    # the real crossings V46 / V48 / V52 / V53 / V54: at the odometry's landing the body read
    # 8.6-9.8 deg and falling, level for 0.3 s only 0.1-0.7 s later (up to 40 cm further at
    # 0.6 m/s: the wall past the landing); the odometry was right every time. Otherwise on,
    # waiting for the body: once tilted at
    # most to the time the blind walk takes as landing_past_m past the centre (blind_stop_frac
    # x the expected walk + landing_past_m / speed), never tilted at most landing_past_m past
    # the odometry's centre; then a stop, Exit AI, failed (the odometry running ahead put the
    # Exit AI on the stairs). (No tilt reading at all: by the odometry, as before.)
    odom_level_s: float = 0.3
    odom_exit_deg: float = 10.0
    on_stairs_m: float = 0.35        # past this along from the start: may be on the stairs


def odom_jump_limit(base: float, ai_climbing: bool, ai: Optional[AIStairsParams]) -> float:
    """Return FAST-LIO's jump-filter limit (m): raised by the AI walk's step while it climbs."""
    if not ai_climbing or ai is None:
        return base
    return base + ai.speed * max(0.0, ai.odom_jump_s)


ENTER_AI_CODE = 0x21010528
EXIT_AI_CODE = 0x2101052B


class Climb(Routine):
    """
    Stairs: centre on the tile before them, then hand over to lite3_climb's /climb_stairs.

    The caller sends the action goal when `request` is set and gives the result back with
    result(); while the action runs the executor sends no speed (the terrain node, in
    pass-through, goes silent after 1 s), the tile map is frozen.
    """

    name = 'CLIMB'
    hold_on_odom = False         # on over the stairs by pitch once committed (own handling)

    def __init__(self, start_xy, heading: float, landing: Tile, p: Optional[ClimbParams] = None,
                 slip: Optional[SlipParams] = None):
        super().__init__(slip)
        self.start_xy = (float(start_xy[0]), float(start_xy[1]))
        self.heading = float(heading)
        self.landing = landing
        self.p = p or ClimbParams()
        self.phase = 'CENTRE'
        self.phase_t = None
        self.request = None              # goal fields for /climb_stairs, while waiting for it
        self.outcome = None              # its result: CROSSED, GAVE_UP, ...
        self.reason = ''
        self.fatal = False               # failed with the robot possibly on the stairs
        self.blocked_early = False       # refused / gave up on the floor: that way is blocked
        self.freeze_map, self.freeze_why = False, 'stairs'
        self.clear_t = None              # PEEK: since when the first riser is seen clearly
        self.stairs_xy = None            # STAIRS_CENTRE: the point to line up on (odom)
        self.peeked = False              # backed up to peek_dist (or as far as allowed)
        self.flat_t0 = None              # waiting for the terrain node to go FLAT, since
        self.ok_t = None                 # lined up (or out of line-up time) since

    @property
    def climbing(self) -> bool:
        return self.phase in ('REQUEST', 'CLIMBING')

    def result(self, outcome: str, reason: str = ''):
        self.outcome, self.reason = outcome, reason

    def accepted(self):
        if self.phase == 'REQUEST':
            self.phase, self.request = 'CLIMBING', None

    def _centre(self, o: ExecObs) -> Optional[Cmd]:
        p = self.p
        c, s = math.cos(self.heading), math.sin(self.heading)
        dx, dy = self.start_xy[0] - o.x, self.start_xy[1] - o.y
        lat = -s * dx + c * dy
        if self.stairs_xy is not None:           # lined up on the stairs' middle: stay there
            lat = -s * (self.stairs_xy[0] - o.x) + c * (self.stairs_xy[1] - o.y)
        eyaw = wrap(self.heading - o.yaw)
        ytol = math.radians(p.yaw_tol_deg)
        in_range = True
        if self.peeked:
            ex = 0.0                             # backed up to see the stairs: stay there
        elif o.stairs_dist is not None and o.stairs_dist == o.stairs_dist:
            # Keep in the action's start range: back off when the riser is too close (only
            # with room behind; without, the line-up check below refuses instead).
            lo = p.room_dist if p.room_behind else p.min_dist
            in_range = lo <= o.stairs_dist <= p.max_dist
            if o.stairs_dist < lo and not p.room_behind:
                # No backing past the tile centre: centre on it, climb (or refuse) from there.
                in_range, ex = True, c * dx + s * dy
            elif o.stairs_dist < lo:
                ex = -(lo - o.stairs_dist + 0.02)
            elif o.stairs_dist > p.max_dist:
                ex = o.stairs_dist - p.max_dist + 0.03
            else:
                ex = 0.0
        else:
            ex = c * dx + s * dy                 # no riser seen: the tile centre
        ok = (abs(lat) <= p.lat_tol and abs(eyaw) <= ytol and in_range
              and (o.stairs_dist is not None or abs(ex) <= 0.03))
        if ok:
            return None
        vx_a = _floor(ex, p.back_speed, 0.05, 0.005, ex)
        vy_a = _floor(lat, 0.08, 0.05, p.lat_tol / 2, lat)
        wz = _floor(1.5 * eyaw, 0.3, 0.2, ytol / 2, eyaw)
        d = wrap(self.heading - o.yaw)
        cd, sd = math.cos(d), math.sin(d)
        return Cmd(cd * vx_a - sd * vy_a, sd * vx_a + cd * vy_a, wz)

    def _request(self, o: ExecObs, what: str) -> Tuple[Cmd, str]:
        """Hand over to /climb_stairs (or refuse when the riser is too close, no room behind)."""
        p = self.p
        d = o.stairs_dist
        close = d is not None and d == d and d < p.backup_trigger
        if not p.room_behind and close and (not p.tight_start or d < p.tight_standoff):
            # /climb_stairs would walk back to 1.0 m onto ground nobody has seen.
            why = (f'closer than {p.tight_standoff:.2f} m' if p.tight_start else
                   f'the climb backs up under {p.backup_trigger:.2f} m')
            self.say(o.t, f'first riser {d:.2f} m ahead and no room behind to back up '
                          f'({why}): not climbed')
            self.blocked_early = True
            return Cmd(), FAILED
        riser = (f'first riser {d:.2f} m ahead' if d is not None and d == d
                 else 'riser not seen')
        down = ' and descend' if p.descend else ''
        self.say(o.t, f'{what} for the stairs, {riser}: /climb_stairs (climb{down})')
        self.phase, self.phase_t = 'REQUEST', o.t
        self.freeze_map = True
        self.request = {'descend': p.descend, 'align': True, 'dry_run': p.dry_run,
                        'label': 'tiles', 'wall_behind': not p.room_behind,
                        'step_speed': p.step_speed, 'top_speed': p.top_speed,
                        'standoff_min': p.tight_standoff if not p.room_behind else 0.0}
        if not p.room_behind:
            self.say(o.t, 'no room behind: the climb starts from here and never walks '
                          'backwards (wall_behind)')
        return Cmd(), RUNNING

    def _run(self, o: ExecObs) -> Tuple[Cmd, str]:
        p = self.p
        if self.phase_t is None:
            self.phase_t = o.t
        if o.t - self.t0 > p.timeout:
            self.say(o.t, 'timed out')
            self.fatal = self.phase == 'CLIMBING'
            return Cmd(), FAILED
        if self.phase == 'CENTRE':
            cmd = self._centre(o)
            if cmd is not None and o.t - self.phase_t < p.centre_time:
                self.ok_t = None
                return cmd, RUNNING
            # Then still for at most settle_max: it waited for a calm the flat gait rarely reads
            # until centre_time + 1.5 s from the phase's start (13 Nov L1: 'lined up' after
            # 16.5 s).
            if self.ok_t is None:
                self.ok_t = o.t
            if not self.slip.calm(o.t) and o.t - self.ok_t < self.slip.p.settle_max:
                return Cmd(), RUNNING
            if (not p.room_behind and p.peek_back > 0.0 and not self.peeked
                    and o.stairs_dist is not None and o.stairs_dist < p.peek_dist):
                self.phase, self.phase_t, self.clear_t = 'PEEK', o.t, None
                self.say(o.t, f'first riser {o.stairs_dist:.2f} m ahead: backing up at most '
                              f'{100 * p.peek_back:.0f} cm, to {p.peek_dist:.2f} m (to see the '
                              "stairs' sides)")
                return Cmd(), RUNNING
            self.peeked = True
            if p.stairs_centre and self.stairs_xy is None:
                self.phase, self.phase_t = 'STAIRS_CENTRE', o.t
                return Cmd(), RUNNING
            return self._request(o, 'lined up' if cmd is None else 'lining up timed out')
        if self.phase == 'STAIRS_CENTRE':
            c, s = math.cos(self.heading), math.sin(self.heading)
            if self.stairs_xy is None:
                if o.stairs_centre is not None:
                    off = max(-p.stairs_centre_max, min(p.stairs_centre_max, o.stairs_centre))
                    self.stairs_xy = (o.x - s * off, o.y + c * off)
                    self.say(o.t, f"stairs' middle {100 * o.stairs_centre:+.0f} cm left: "
                                  f'lining up on it ({100 * off:+.0f} cm)')
                elif o.t - self.phase_t < p.stairs_centre_wait:
                    return Cmd(), RUNNING
                else:
                    self.stairs_xy = (o.x, o.y)
                    self.say(o.t, "stairs' middle not read: the climb lines up itself")
                self.phase_t = o.t
            lat = -s * (self.stairs_xy[0] - o.x) + c * (self.stairs_xy[1] - o.y)
            eyaw = wrap(self.heading - o.yaw)
            if abs(lat) > p.stairs_centre_tol and o.t - self.phase_t < p.stairs_centre_time:
                vy_a = _floor(lat, 0.08, 0.05, p.stairs_centre_tol / 2, lat)
                wz = _floor(1.5 * eyaw, 0.3, 0.2, math.radians(p.yaw_tol_deg) / 2, eyaw)
                d = eyaw
                return Cmd(-math.sin(d) * vy_a, math.cos(d) * vy_a, wz), RUNNING
            self.phase, self.phase_t = 'CENTRE', o.t     # then on as before (request)
            return Cmd(), RUNNING
        if self.phase == 'PEEK':
            c, s = math.cos(self.heading), math.sin(self.heading)
            if getattr(self, 'peek_from', None) is None:
                self.peek_from = (o.x, o.y)
            back = max(-(c * (o.x - self.start_xy[0]) + s * (o.y - self.start_xy[1])),
                       -(c * (o.x - self.peek_from[0]) + s * (o.y - self.peek_from[1])))
            far = ((o.stairs_dist is not None and o.stairs_dist >= p.peek_dist)
                   or o.stairs_centre is not None)          # or the stairs' sides are read
            self.clear_t = (self.clear_t or o.t) if far else None
            done = self.clear_t is not None and o.t - self.clear_t >= p.peek_clear_s
            if done or back >= p.peek_back or o.t - self.phase_t > p.peek_time:
                d = f'{o.stairs_dist:.2f} m' if o.stairs_dist is not None else 'not seen'
                sides = ", stairs' sides seen" if o.stairs_centre is not None else ''
                self.say(o.t, f'backed {100 * back:.0f} cm, first riser {d}{sides}')
                self.peeked = True
                self.phase, self.phase_t = 'CENTRE', o.t     # then the stairs' middle, request
                return Cmd(), RUNNING
            eyaw = wrap(self.heading - o.yaw)
            return Cmd(-p.back_speed, 0.0, _floor(1.5 * eyaw, 0.3, 0.2,
                                                  math.radians(p.yaw_tol_deg) / 2, eyaw)), RUNNING
        if self.outcome is None:
            if self.phase == 'REQUEST' and o.t - self.phase_t > 10.0:
                self.say(o.t, '/climb_stairs did not take the goal in 10 s (is '
                              'climb_action_server running?)')
                self.blocked_early = True
                self.freeze_map = False
                return Cmd(), FAILED
            return Cmd(), RUNNING
        self.freeze_map = False
        self.say(o.t, f'/climb_stairs: {self.outcome}' + (f' ({self.reason})' if self.reason
                                                          else ''))
        if self.outcome == 'CROSSED':
            return Cmd(), DONE
        self.fatal = self.outcome in CLIMB_FATAL
        self.blocked_early = not self.fatal
        return Cmd(), FAILED


class Cross(Walk):
    """Hand a stretch of uneven tiles to the terrain node; see the module doc."""

    name = 'CROSS'
    hold_on_odom = False         # the terrain node drives (own hold); _push holds itself

    def __init__(self, target, heading: float, p: Optional[WalkParams] = None,
                 slip: Optional[SlipParams] = None, timeout: float = 90.0, door_xy=None):
        super().__init__(target, heading, p, slip)
        self.engaged = False             # the node left FLAT
        self.blocked_early = False       # stopped by something before the target tile
        self.stopped_at_wall = False     # ... or on it, by an obstacle ahead (DONE)
        self.door_xy = door_xy           # middle of the doorway into the first tile, if any
        self.pre_lat = 0.0               # m left of the start tile's centre line to line up on
        self.block_t = None              # when the node first held it short of the target
        self.curtain = False             # the edge into the first tile is a curtain, or one the
        #                                  robot has walked through before (8 Nov) ...
        self.curtain_speed = 0.18
        self.pushing = False             # ... being pushed through: the node in pass-through
        # Push through slowly on the only way on (13 Nov, L4/L4g: off the ladder the node
        # called the edge of the next module a wall at the front feet, three times; L1b
        # walked over the same edge): at most push_max with the node in pass-through (gait
        # unchanged), stopped at once over push_tilt_deg, then back to the node.
        self.force_push = False
        self.push_from = None
        self.push_max = 0.40
        self.push_speed = 0.08
        self.push_odom_hold: Optional[float] = None   # since when a push holds (odom_bad)
        self.push_tilt_deg = 25.0
        self.pushed_m = 0.0              # how far the last push went (the executor's backstop)
        # A push never ends across an edge, not level (18 Nov D1, 80.8-88.6 s: the push off the
        # ladder stopped at its 0.40 m with the robot's centre 0.22 m short of the edge, on the
        # ladder box's end rim, 4-13 cm above where it started, pitched 5-9 deg nose up; the
        # node refused, the edge closed, and the robot, told to stand, tipped off nose down
        # (30 deg, roll 15 deg) and slid into the outer wall). Ended across an edge (the
        # body's centre within push_straddle_m of it) and not level (mean |pitch| over
        # push_level_s above push_level_deg, or the base push_level_dz higher or lower than
        # at the start): finish the step (on, at most push_finish_m more, until the body is
        # past the edge), else walk back to where the push started (the edge counts as
        # blocked, no second push). Roll and pitch apart (with ExecObs.roll_deg / pitch_deg):
        # over push_roll_deg sideways, stop at once (was 25 deg for either; sideways is how it
        # falls over, D1's tip-off rolled 15 deg);
        # over push_tilt_deg pitch, or push_down_deg with a step down seen within
        # push_down_seen_m during the push (stepping off the rim pitched D1's robot 23-30 deg),
        # walk back (walking back, stop beyond push_back_stop_deg). Only tilt_deg known: the
        # stop at push_tilt_deg, as before.
        self.tile_size: Optional[float] = None    # set by the executor: the edges' spacing
        self.push_roll_deg = 20.0
        self.push_down_deg = 35.0
        self.push_down_seen_m = 0.6
        self.push_straddle_m = 0.25
        self.push_level_deg = 5.0
        self.push_level_dz = 0.04
        self.push_level_s = 1.0
        self.push_finish_m = 0.35
        self.push_stall_s = 4.0          # finishing: no 5 cm on in this long, walk back
        self.push_back_speed = 0.06
        self.push_back_tol = 0.03
        self.push_back_stop_deg = 45.0   # walking back: stop at once beyond this pitch
        self.push_phase = 'PUSH'         # 'PUSH', 'FINISH' (on over the edge), 'BACK'
        self.push_edge: Optional[float] = None    # the edge pushed over: m before the target
        self.push_down = False           # a step down seen ahead during this push
        self.push_z0: Optional[float] = None
        self.push_hist: list = []        # (t, |pitch|, z) over the last 2 s
        self.backed_off = False          # the last push walked back to its start
        self.finish_t = self.finish_best = self.back_t = 0.0
        self.seen_free = False           # the node's 'blocked' flag was off at some point
        # The goal tile in goal mode (ExecParams.goal_reach): stopped at a wall further than
        # this from the target, push in once (16 Nov: L5j / L5k counted the goal reached with
        # the body's centre on the tile's edge, 0.50 m short). None: reach as before.
        self.goal_reach: Optional[float] = None
        self.goal_pushed = False
        # Stop on the goal tile, a module (the mission's room photos from the blocks, 16 Nov R1:
        # the node crossed the whole module and stopped at the wall 0.87 m past it): at its
        # centre, ask for the rugged hold (the node holds the robot in the rugged gait, as after
        # SideCross; Executor.take_rugged_request).
        self.stop_on = False
        # ... this far (m) before the target's centre (negative: past it): a roller's place
        # clear of its pipe (Executor._roller_spot); before_pipe: that place short of the pipe
        # (no dash over it)
        self.stop_along = 0.05
        self.before_pipe = False
        self.rugged_request = False
        # The goal tile is flat ground (ExecParams.flat_goal_overrun): the node still CROSSING
        # this far (m) past its centre runs on into what lies beyond; stop there. None: off.
        self.overrun: Optional[float] = None
        # The fast crossing over a roller (ExecParams.roller_overrun): the node still CROSSING
        # or EXIT_CONFIRM this far (m) past the target's centre: stop there, the rugged gait
        # held; with the body level (tilt at most fast_cap_level_deg), or fast_cap_hard_m
        # further on whatever the tilt (not with the rear feet on the pipe). None: off.
        self.fast_cap: Optional[float] = None
        self.fast_cap_level_deg = 8.0
        self.fast_cap_hard_m = 0.30
        self.slip_note_t = -1e9          # the last 'SLIP while the node drives' line
        self.hold_asked = False
        self.p.timeout = timeout
        self.p.reach = 0.5               # 'at the target' if within this along (in its tile)
        # Centre on the tile the crossing starts from, square to the tile axis, before the
        # terrain node takes over (12 Nov, T6b: handed over 10 cm off and 5 deg turned, the
        # node lined up on its own lane and heading). None: no centring (set by Execute).
        self.start_xy = None
        self.centring: Optional[bool] = None   # None: not started, True: moving, False: done
        self.centre_t = 0.0
        self.centre_lat_tol = 0.03       # m sideways
        # m fore / aft (0.06 timed out at 7 cm, T7c; 14 Nov L4s: 12 s at 8 cm, asking 0.06 m/s
        # it never walked at; the terrain node picks its own staging point anyway)
        self.centre_along_tol = 0.15
        self.centre_yaw_tol_deg = 2.0
        self.centre_time = 6.0           # s at most, then hand over as it is (was 12)
        self.centre_ok_t: Optional[float] = None   # within tolerance since (latched)
        # The node's lane: the robot's offset from the tile line when the node starts crossing
        # (its APPROACH put it there); the planner's steering keeps it (17 Nov C6, below).
        self.lane_off: Optional[float] = None
        self.cross_t: Optional[float] = None      # first tick with the node CROSSING
        self.staged = False              # the node staged this crossing (APPROACH / SWITCH)
        self.centre_lane = False         # the node's lane is the tile line (Executor.lane_centre)
        # Through a curtain the camera found (23 Nov curtain review, R0): proved as CurtainWalk
        # by the distance made good of what this step commanded at the curtain line (set by
        # the executor: the edge's key, CurtainParams, the start tile's centre). The ticks the
        # node drives (CROSSING, not steering, no push) don't count either way.
        self.curtain_key = None
        self.curtain_cp: Optional[CurtainParams] = None
        self.maybe_roller = False        # the CROSS on from a curtain walk (_curtain_handover):
        self.dash_v = 0.45               # ... held right past the curtain: stand dash_pause s,
        self.dash_pause = 1.0            # ... then dash_v straight on for at most dash_m
        self.dash_m = 0.70
        self.from_curtain = False        # (the handover CROSS: the rugged hold kept to its end)
        self.dash_t0: Optional[float] = None
        self.dash_from: Optional[Tuple[float, float]] = None
        self.curtain_from = None         # (x, y) the start tile's centre: the line half a tile on
        self.key = None                  # (as CurtainWalk, for Executor._not_a_curtain)
        self.not_curtain = False
        self.proven = False
        self.why = ''
        self.pr_prev = None              # (t, forward speed asked, x, y) of the last own tick
        self.pr_cmd = self.pr_made = 0.0  # m commanded / made good since the proof started
        self.pr_tot = 0.0                # m commanded on own ticks since the start
        self.pr_prog0: Optional[float] = None    # m along from the start tile's centre at start
        self.pr_on = False
        self.pr_back = None              # (x, y, m) the back-off after a failed proof

    def pre_centring(self) -> bool:
        """Tell whether the crossing still has its centring on the start tile to do."""
        return self.start_xy is not None and self.centring is not False

    def _centre(self, o: ExecObs) -> Optional[Cmd]:
        """Centre on the start tile (node in pass-through); None once done."""
        if self.centring is False or self.start_xy is None:
            return None
        if o.node_state not in (None, 'FLAT', 'RUGGED_HOLD'):
            self.centring = False                # on the terrain already: the node leads
            return None
        if self.centring is None:
            self.centring, self.centre_t = True, o.t
            far = math.hypot(self.start_xy[0] - o.x, self.start_xy[1] - o.y)
            if far > 0.75:
                # Not the tile the robot stands on: the pose jumped (as Turn.centre_max).
                self.centring = False
                self.say(o.t, f'start tile centre {far:.2f} m away (odometry?): no centring')
                return None
        p = self.p
        c, s = math.cos(self.heading), math.sin(self.heading)
        dx, dy = self.start_xy[0] - o.x, self.start_xy[1] - o.y
        along = c * dx + s * dy
        lat = -s * dx + c * dy + self.door_off + self.pre_lat   # doorway middle / turn side
        eyaw = wrap(self.heading - o.yaw)
        ytol = math.radians(self.centre_yaw_tol_deg)
        # Sideways and heading only. Fore / aft is the terrain node's: its APPROACH walks to
        # its own staging point anyway (17 Nov C6, 673.2-679.2 s: 6 s of 0.06 m/s nudges for
        # +17 cm along, the robot moved +-3 cm, then the node staged 8 cm further on).
        done = abs(lat) <= self.centre_lat_tol and abs(eyaw) <= ytol
        if done and self.centre_ok_t is None:
            self.centre_ok_t = o.t                # latched: drifting back out doesn't restart it
        ok = self.centre_ok_t is not None
        # Still, or within tolerance for settle_max: the flat gait marching on the spot rarely
        # reads 'calm' (robot logs: 41 of 56 centrings over 2 s, 275 s in all; most ended
        # within tolerance at the 6 s timeout).
        if ok and (self.slip.calm(o.t) or o.t - self.centre_ok_t >= self.slip.p.settle_max) \
                or o.t - self.centre_t > self.centre_time:
            self.centring = False
            what = 'centred' if ok else 'centring timed out'
            self.say(o.t, f'{what} before the crossing: {along * 100:+.0f} cm along, '
                          f'{lat * 100:+.0f} cm sideways, {math.degrees(eyaw):+.1f} deg; '
                          'terrain node on')
            return Cmd()
        if ok:
            return Cmd()
        vy_a = _floor(p.kp_lat * lat, p.max_vy, p.min_lin, self.centre_lat_tol / 2, lat)
        wz = _floor(p.kp_yaw * eyaw, p.max_wz, p.min_ang, ytol / 2, eyaw)
        vx, vy = self._body(o, 0.0, vy_a)
        return Cmd(vx, vy, wz)

    push_line_tol = 0.08     # m off the line (doorway middle) when a push starts: sidestep first

    def _push_v(self, o, speed: float, vy_max: float) -> Tuple[float, float]:
        """
        Forward and sideways speed (along the crossing) for a push or the curtain walk.

        On the tile line, or the doorway's middle; over push_line_tol off it, sideways first
        (18 Nov random courses: a walk through 'a way walked before' started 0.25 m into the
        ladder after a SIDE, at most 0.04-0.05 m/s sideways, and ran into the doorway's post:
        87 contact ticks).
        """
        c, s = math.cos(self.heading), math.sin(self.heading)
        ey = -s * (self.target[0] - o.x) + c * (self.target[1] - o.y) + self.door_off
        if abs(ey) > self.push_line_tol:
            return 0.0, math.copysign(max(min(abs(ey), self.p.max_vy), self.p.min_lin), ey)
        return speed, max(-vy_max, min(vy_max, ey))

    def _push_start(self, o: ExecObs, along: float) -> None:
        """Note what a push starts from: the edge it goes over, the base height."""
        self.push_phase, self.push_down, self.backed_off = 'PUSH', False, False
        self.push_edge = None
        if self.tile_size:
            # Edges sit half a tile either side of the tile centres (the target's at 0): the
            # furthest one not more than 0.10 m behind the body's centre.
            size = float(self.tile_size)
            k = math.floor((along + 0.10) / size - 0.5)
            if k >= 0:
                self.push_edge = (k + 0.5) * size
        self.push_z0 = self._mean_z(o.t)

    def _mean_z(self, t: float) -> Optional[float]:
        zs = [h[2] for h in self.push_hist if h[2] is not None and t - h[0] <= self.push_level_s]
        return sum(zs) / len(zs) if zs else None

    def _not_level(self, o: ExecObs, along: float) -> Optional[str]:
        """Why the robot stands across the pushed edge, not level; None if it does not."""
        if self.push_edge is None or abs(along - self.push_edge) >= self.push_straddle_m:
            return None                  # not across the edge (or no edges known)
        why = []
        ps = [h[1] for h in self.push_hist
              if h[1] is not None and o.t - h[0] <= self.push_level_s]
        if ps and sum(ps) / len(ps) > self.push_level_deg:
            why.append(f'pitched {sum(ps) / len(ps):.0f} deg')
        z = self._mean_z(o.t)
        if z is not None and self.push_z0 is not None \
                and abs(z - self.push_z0) > self.push_level_dz:
            why.append(f'{100 * (z - self.push_z0):+.0f} cm from the start')
        if not why:
            return None
        return (f'across the edge ({100 * (along - self.push_edge):+.0f} cm short of it), '
                + ', '.join(why))

    def _push_end(self, o: ExecObs, pushed: float, what: str) -> Tuple[Cmd, str]:
        self.pushed_m = pushed
        self.pushing = self.freeze_map = False
        self.force_push = False
        self.push_phase = 'PUSH'
        self.seen_free, self.block_t = False, None
        self.say(o.t, f'{what}: terrain node back on')
        return Cmd(), RUNNING

    def _push_back(self, o: ExecObs, why: str) -> Tuple[Cmd, str]:
        self.push_phase, self.back_t = 'BACK', o.t
        self.say(o.t, f'pushing through: {why}: walk back to where the push started')
        return self._push(o, None)

    def _push(self, o: ExecObs, along: Optional[float]) -> Tuple[Cmd, str]:
        """Push through (force_push): on, finish the step over the edge, or walk back."""
        if getattr(o, 'odom_bad', False):
            # 20 Nov V15: the push onto the ladder (terrain node in pass-through) went on while
            # FAST-LIO was lost (jumps of 19-103 cm): its distances meant nothing. Hold still.
            if self.push_odom_hold is None:
                self.push_odom_hold = o.t
                self.say(o.t, 'pushing through: odometry jumping (FAST-LIO): holding still')
            return Cmd(), RUNNING
        if self.push_odom_hold is not None:
            self.say(o.t, f'pushing through: odometry steady again after '
                          f'{o.t - self.push_odom_hold:.1f} s: on')
            self.push_odom_hold = None
        if along is None:
            along = self.errors(o)[0]
        c, s = math.cos(self.heading), math.sin(self.heading)
        pushed = math.hypot(o.x - self.push_from[0], o.y - self.push_from[1])
        roll, pitch = getattr(o, 'roll_deg', None), getattr(o, 'pitch_deg', None)
        down = getattr(o, 'step_down_m', None)
        if down is not None and down <= self.push_down_seen_m:
            self.push_down = True
        split = roll is not None and pitch is not None
        if not split and o.tilt_deg is not None and o.tilt_deg > self.push_tilt_deg:
            self.pushing = self.freeze_map = False
            self.say(o.t, f'pushing through: body tilted {o.tilt_deg:.0f} deg: stop')
            return Cmd(), FAILED
        pitch_max = self.push_down_deg if self.push_down else self.push_tilt_deg
        if split and (roll > self.push_roll_deg
                      or (self.push_phase == 'BACK' and pitch > self.push_back_stop_deg)):
            self.pushing = self.freeze_map = False
            self.say(o.t, f'pushing through: body tilted {max(roll, pitch):.0f} deg '
                          f'(roll {roll:.0f}, pitch {pitch:.0f}): stop')
            return Cmd(), FAILED
        if self.push_phase == 'BACK':
            ahead = c * (o.x - self.push_from[0]) + s * (o.y - self.push_from[1])
            if ahead <= self.push_back_tol or o.t - self.back_t > \
                    (self.push_max + self.push_finish_m) / self.push_back_speed + 4.0:
                self.pushing = self.freeze_map = False
                self.force_push = False
                self.pushed_m, self.backed_off = 0.0, True
                if self.goal_pushed:
                    # The push onto the goal tile started inside its reach: that is the goal.
                    self.say(o.t, f'back where the push started ({100 * ahead:+.0f} cm), '
                                  f'{along:+.2f} m from the target')
                    return Cmd(), DONE
                self.blocked_early = True
                self.say(o.t, f'back where the push started ({100 * ahead:+.0f} cm): that way '
                              'is blocked')
                return Cmd(), FAILED
            ey = -s * (self.push_from[0] - o.x) + c * (self.push_from[1] - o.y)
            vx, vy = self._body(o, -self.push_back_speed, max(-0.04, min(0.04, ey)))
            return Cmd(vx, vy, 0.0), RUNNING
        if split and pitch > pitch_max:
            return self._push_back(o, f'body pitched {pitch:.0f} deg (at most {pitch_max:.0f})')
        if self.push_phase == 'PUSH' and (pushed >= self.push_max or along <= 0.15):
            why = None if along <= 0.15 else self._not_level(o, along)
            if why is None:
                return self._push_end(o, pushed, f'pushed {pushed:.2f} m')
            self.push_phase, self.finish_t, self.finish_best = 'FINISH', o.t, pushed
            self.say(o.t, f'pushed {pushed:.2f} m and stopped {why}: finish the step (at most '
                          f'{self.push_finish_m:.2f} m more)')
        if self.push_phase == 'FINISH':
            if along <= 0.15 or along - self.push_edge <= -self.push_straddle_m:
                return self._push_end(o, pushed, f'pushed {pushed:.2f} m, over the edge')
            if pushed > self.finish_best + 0.05:
                self.finish_best, self.finish_t = pushed, o.t
            if pushed >= self.push_max + self.push_finish_m:
                return self._push_back(o, f'still across the edge {pushed:.2f} m on')
            if o.t - self.finish_t > self.push_stall_s:
                return self._push_back(o, f'no way on over the edge in {self.push_stall_s:.0f} s')
        vx, vy = self._body(o, *self._push_v(o, self.push_speed, 0.04))
        return Cmd(vx, vy, 0.0), RUNNING

    def slip_watch(self, o=None) -> bool:
        """
        Tell whether a slip stops the step: not while the terrain node drives the crossing.

        Driving: CROSSING / EXIT_CONFIRM, not held at something, no push; the node ignores the
        planner's commands then.

        22 Nov R6c: 'SLIP (yaw 99 dps, roll 58, pitch 36): stop and wait' on the roller; /cmd_vel
        stayed at 0.35 m/s through the 5.2 s 'wait' (the node drove on, as it should over the
        pipe: R6b stalled on it at 0.15 m/s), and the wait froze this step's own checks (the
        node's end, the overrun stops) while the robot went on 1.3 m. The slip is logged.
        """
        if o is None or not self.engaged or self.pushing \
                or getattr(o, 'node_state', None) not in ('CROSSING', 'EXIT_CONFIRM') \
                or getattr(o, 'node_blocked', False) or getattr(o, 'node_steering', False):
            return True                 # (steering: this step drives, 22 Nov review)
        why = self.slip.slipping()
        if why and o.t - self.slip_note_t > 3.0:
            self.slips += 1
            self.say(o.t, f'SLIP ({why}) while the terrain node drives the crossing: it drives '
                          'on (no stop)')
        if why:
            self.slip_note_t = o.t
        return False

    def errors(self, o: Obs):
        """As Walk, but sideways from the node's lane once it is crossing (lane_off)."""
        along, lat, eyaw = super().errors(o)
        if self.lane_off is not None:
            lat += self.lane_off
        return along, lat, eyaw

    def _prove_fail(self, o: ExecObs, why: str) -> None:
        """Fail the curtain proof: back off straight (heading kept), then FAILED."""
        self.not_curtain, self.why, self.key = True, why, self.curtain_key
        self.pushing = self.force_push = False
        cp = self.curtain_cp
        self.pr_back = (o.x, o.y, min(cp.back_m, max(0.10, self.pr_made)))
        self.back_t = o.t
        self.say(o.t, f'NOT A CURTAIN: {why}: stop, back off {self.pr_back[2]:.2f} m, the edge '
                      'is a wall')

    def _prove(self, o: ExecObs) -> Optional[Tuple[Cmd, str]]:
        """
        Prove a camera curtain on this crossing (R0); a command while it decides, else None.

        From prove_lead_m before the body's front meets the curtain line (half a tile from the
        start tile's centre), over prove_m commanded on this step's own ticks (the node in
        FLAT / RUGGED_HOLD pass-through, steering, or a push), at least prove_share of it made
        good along the crossing; the body's centre 0.10 m past the line: through. Not through
        in cross_prove_s from the start: not a curtain either. No pitch test (terrain either
        side: CurtainParams.terrain_tilt_deg).
        """
        cp = self.curtain_cp
        c, s = math.cos(self.heading), math.sin(self.heading)
        if self.pr_back is not None:
            bx, by, bm = self.pr_back
            gone = math.hypot(o.x - bx, o.y - by)
            if gone >= bm - 0.02 or o.t - self.back_t > bm / max(cp.back_speed, 0.01) + 4.0:
                self.say(o.t, f'backed off {gone:.2f} m')
                return Cmd(), FAILED
            vx, vy = self._body(o, -cp.back_speed, 0.0)
            return Cmd(vx, vy, 0.0), RUNNING
        if self.proven:
            return None
        half = 0.5 * float(self.tile_size or 1.0)
        fx, fy = self.curtain_from
        prog = c * (o.x - fx) + s * (o.y - fy)
        if prog >= half + 0.10:
            self.proven = True
            self.say(o.t, f'through the curtain line ({prog - half:+.2f} m): a curtain')
            return None
        if self.pr_prog0 is None:
            self.pr_prog0 = prog
        if self.pr_prev is not None:
            t0, v, x0, y0 = self.pr_prev
            dc = max(0.0, v) * max(0.0, o.t - t0)
            self.pr_tot += dc
            if self.pr_on:
                self.pr_cmd += dc
                self.pr_made += c * (o.x - x0) + s * (o.y - y0)
        lead = half - cp.body_front_m - cp.prove_lead_m
        if not self.pr_on and (prog >= lead or self.pr_tot >= lead - self.pr_prog0):
            self.pr_on = True               # (as CurtainWalk: by the distance commanded too)
        if self.pr_on and self.pr_cmd >= cp.prove_m:
            if self.pr_made < cp.prove_share * self.pr_cmd:
                self._prove_fail(o, f'{self.pr_made:.2f} m made good of {self.pr_cmd:.2f} m '
                                    'commanded at the curtain line')
                return Cmd(), RUNNING
            self.proven = True
            self.say(o.t, f'through the curtain line: {self.pr_made:.2f} m made good of '
                          f'{self.pr_cmd:.2f} m commanded: a curtain')
            return None
        if o.t - self.t0 > cp.cross_prove_s:
            self._prove_fail(o, f'not through the curtain line in {cp.cross_prove_s:.0f} s '
                                f'({prog - half:+.2f} m from it)')
            return Cmd(), RUNNING
        return None

    def _run(self, o: ExecObs) -> Tuple[Cmd, str]:
        if self.curtain_key is None:
            return self._run_cross(o)
        r = self._prove(o)
        if r is not None:
            self.pr_prev = None
            return r
        cmd, st = self._run_cross(o)
        own = (o.node_state in (None, 'FLAT', 'RUGGED_HOLD') or self.pushing
               or getattr(o, 'node_steering', False))
        if self.proven or not own:
            self.pr_prev = None
        else:
            d = wrap(self.heading - o.yaw)
            self.pr_prev = (o.t, cmd.vx * math.cos(d) + cmd.vy * math.sin(d), o.x, o.y)
        if st == FAILED and not self.proven and not self.blocked_early:
            # (any other end short of the line through it: the camera's word not proved)
            self.not_curtain, self.key = True, self.curtain_key
            self.why = self.why or 'the crossing did not get through'
        return cmd, st

    def _dash_push(self, o: ExecObs, along: float) -> Optional[Tuple[Cmd, str]]:
        """
        Push through right after a curtain as the roller's dash; None once over (node back on).

        23 Nov layouts 1017 / 1408 (the user: through a curtain the tile behind may be the
        roller; just dash): the pipe ~0.25 m past the curtain line is first seen at 8 cm, as a
        wall; the curtain's slow push walked onto it and the body pitched 38 deg. Stand still
        dash_pause s, then dash_v straight on (no steering, no pitch stop: the pipe pitches the
        body; a roll over push_roll_deg stops it) for at most dash_m, or to 0.15 m from the
        target's centre.
        """
        if self.dash_t0 is None:
            self.dash_t0, self.dash_from = o.t, (o.x, o.y)
            self.say(o.t, f'held right past the curtain (the roller?): stand {self.dash_pause:.1f}'
                          f' s, then {self.dash_v:.2f} m/s straight on (at most '
                          f'{self.dash_m:.2f} m)')
        if o.t - self.dash_t0 < self.dash_pause:
            return Cmd(), RUNNING
        roll = getattr(o, 'roll_deg', None)
        if roll is not None and roll > self.push_roll_deg:
            self.pushing = self.freeze_map = False
            self.say(o.t, f'dash past the curtain: body rolled {roll:.0f} deg: stop')
            return Cmd(), FAILED
        gone = math.hypot(o.x - self.dash_from[0], o.y - self.dash_from[1])
        if gone >= self.dash_m or along <= 0.15:
            self.pushing = self.freeze_map = False
            self.maybe_roller = False
            self.say(o.t, f'dash past the curtain: {gone:.2f} m, terrain node back on')
            return None
        vx, vy = self._body(o, self.dash_v, 0.0)
        return Cmd(vx, vy, 0.0), RUNNING

    def _run_cross(self, o: ExecObs) -> Tuple[Cmd, str]:
        state = o.node_state
        z = getattr(o, 'z', None)
        if getattr(o, 'odom_bad', False):
            z = None                     # FAST-LIO jumping: no height
        self.push_hist = [h for h in self.push_hist if o.t - h[0] <= 2.0]
        self.push_hist.append((o.t, getattr(o, 'pitch_deg', None), z))
        cmd = self._centre(o)
        if cmd is not None:
            return cmd, RUNNING
        if state in ON_TERRAIN:
            if not self.engaged:
                self.say(o.t, f'terrain node took over ({state})')
            self.engaged = True
        if state in ('APPROACH', 'SWITCH_TO_RUGGED'):
            self.staged = True
        if state in ('CROSSING', 'EXIT_CONFIRM') and self.cross_t is None:
            self.cross_t = o.t
            # 17 Nov C6 (685.6-686.5 s): the node staged on its lane, 12 cm to the turn side;
            # when it let the planner steer (blocked ahead), WALK pulled the robot back onto
            # the tile's centre line, undoing the lane. Keep the lane it chose.
            # Only a lane it chose: from the rugged hold (after a SIDE, or the next module)
            # it crosses from wherever the robot stands (18 Nov random courses: 0.25 m into
            # the ladder after a SIDE, kept as the lane; blocked by the next doorway's post the
            # planner stepped away from it, clear it stepped back onto the 'lane', 77 ticks of
            # contact): there the tile line and the doorway's middle, as WALK.
            if self.staged and not self.centre_lane:
                lat0 = super().errors(o)[1]
                self.lane_off = max(-0.25, min(0.25, -lat0))
        along = self.errors(o)[0]
        if self.stop_on and self.engaged and not self.hold_asked and along <= self.stop_along \
                and state not in DONE_STATES:
            self.hold_asked = self.rugged_request = True
            self.say(o.t, f'on the goal tile, {along:+.2f} m from its centre: stop here, the '
                          'rugged gait held')
            return Cmd(), RUNNING
        if self.overrun is not None and self.engaged and not self.hold_asked \
                and not getattr(o, 'odom_bad', False) \
                and state == 'CROSSING' and along <= -self.overrun:
            self.hold_asked = self.rugged_request = True
            self.say(o.t, f'{-along:.2f} m past the centre of the goal tile (flat ground), the '
                          'terrain node still crossing: stop here, the rugged gait held')
            return Cmd(), RUNNING
        if self.fast_cap is not None and self.engaged and not self.hold_asked \
                and not getattr(o, 'odom_bad', False) \
                and state in ('CROSSING', 'EXIT_CONFIRM') and along <= -self.fast_cap:
            tilt = getattr(o, 'tilt_deg', None)
            level = tilt is None or tilt <= self.fast_cap_level_deg
            if level or along <= -(self.fast_cap + self.fast_cap_hard_m):
                self.hold_asked = self.rugged_request = True
                self.say(o.t, f'{-along:.2f} m past the centre of the target, the terrain '
                              f'node still {state} after the fast crossing (body '
                              f'{"level" if level else f"tilted {tilt:.0f} deg"}): stop here, '
                              'the rugged gait held')
                return Cmd(), RUNNING
        if self.engaged and state in DONE_STATES:
            self.say(o.t, f'terrain node back to {state}, {along:+.2f} m from the target')
            return Cmd(), DONE
        if self.pushing and self.force_push:
            return self._push(o, along)
        if self.pushing and self.maybe_roller:
            r = self._dash_push(o, along)
            if r is not None:
                return r
        if self.pushing:
            # Through a curtain the node took for a wall: walk on with the node in pass-through
            # (its gait stays as it is), until 0.35 m past the curtain line (0.15 m before the
            # target's centre), then hand back.
            if along <= 0.15:
                self.pushing = False
                self.freeze_map = False
                self.say(o.t, 'through the curtain: terrain node back on')
            else:
                vx, vy = self._body(o, *self._push_v(o, self.curtain_speed, 0.05))
                return Cmd(vx, vy, 0.0), RUNNING
        # The node's flag can still hold from the step before (it was stopped at a wall, the
        # robot turned): a block counts once the node was seen free in this step, or after 3 s
        # (8 Nov: a CROSS started that way was 'blocked twice' within 0.05 s, then 0.5 s, and
        # the edge closed).
        # Free only counts while the node is crossing: before that its flag is never set (17 Nov
        # C6: seen 'free' in FLAT during the centring, so the first 'blocked' 0.08 s into
        # CROSSING failed the step and re-planned it); the 3 s run from the first CROSSING tick,
        # not from the routine's start (the centring and APPROACH ate them).
        if not o.node_blocked and state in ('CROSSING', 'EXIT_CONFIRM'):
            self.seen_free = True
        since = o.t - (self.cross_t if self.cross_t is not None else o.t)
        blocked = o.node_blocked and (self.seen_free or since >= 3.0)
        if not blocked:
            self.block_t = None
        if self.engaged and blocked and self.force_push and along > self.p.reach:
            self.pushing, self.push_from = True, (o.x, o.y)
            self._push_start(o, along)
            self.freeze_map, self.freeze_why = True, 'pushing through'
            self.say(o.t, f'terrain node holds the robot {along:.2f} m from the target on the '
                          f'only way on: push through at {self.push_speed:.2f} m/s (at most '
                          f'{self.push_max:.2f} m, terrain node in pass-through)')
            return Cmd(), RUNNING
        if self.engaged and blocked and self.curtain and along > 0.15 \
                and along <= 1.0 + self.p.reach:
            self.pushing = True
            self.freeze_map, self.freeze_why = True, 'through a curtain'
            self.say(o.t, f'terrain node held at a curtain or a way walked before, {along:+.2f} m '
                          'from the target: push through with the node in pass-through')
            return Cmd(), RUNNING
        if self.engaged and blocked:
            lad = getattr(self, 'ladder_push', False)
            if self.goal_reach is not None \
                    and self.goal_reach < along <= self.p.reach + (1.0 if lad else 0.0) \
                    and not self.goal_pushed:
                self.goal_pushed = self.pushing = self.force_push = True
                self.push_from = (o.x, o.y)
                if lad:
                    self.push_max = max(self.push_max, along + 0.05)   # (onto its centre)
                self._push_start(o, along)
                self.freeze_map, self.freeze_why = True, 'pushing onto the goal tile'
                self.say(o.t, f'terrain node stopped {along:+.2f} m from the centre of the '
                              + ('ladder: on to it at ' f'{self.push_speed:.2f} m/s'
                                 if lad else 'goal tile (its edge): push in slowly')
                              + f' (at most {self.push_max:.2f} m, terrain node in pass-through)')
                return Cmd(), RUNNING
            if along <= self.p.reach and self.stop_on and not self.hold_asked:
                # 17 Nov F2: on the blocks the node took a tall block for a wall 0.17 m short
                # of the centre. Without the hold it stayed CROSSING (active, 'blocked'): the
                # photo turn could not centre forward and was capped at 0.15 rad/s; it slid
                # back 20 cm and stuck at 136 deg. Held here, the turn centres and turns in
                # pass-through, as after a stop at the centre (R3).
                self.hold_asked = self.rugged_request = True
                self.say(o.t, f'terrain node stopped on the goal tile, {along:+.2f} m from its '
                              'centre: stop here, the rugged gait held (the turn centres)')
                return Cmd(), RUNNING
            if along <= self.p.reach:
                self.say(o.t, f'terrain node stopped at a wall, {along:+.2f} m from the target')
                self.stopped_at_wall = True
                return Cmd(), DONE
            # Held short of a known doorway, off its middle (the node's lane, or coming off
            # the ladder's centre lane): step sideways to the gap's middle first; the node
            # passes sideways moves while it holds the robot (random courses, 7 Nov).
            if self.block_t is None:
                self.block_t = o.t
            if self.door_xy is not None and o.t - self.block_t < 5.0:
                c, s = math.cos(self.heading), math.sin(self.heading)
                ey = -s * (self.door_xy[0] - o.x) + c * (self.door_xy[1] - o.y)
                if abs(ey) > 0.03:
                    vy = math.copysign(max(min(abs(ey), self.p.max_vy), self.p.min_lin), ey)
                    vx, vyb = self._body(o, 0.0, vy)
                    return Cmd(min(vx, 0.0), vyb, 0.0), RUNNING
            # Stopped by something before the target tile: that way is blocked (random
            # courses, 7 Nov: DONE here made the executor re-send the same CROSS until the
            # terrain node aborted after 10 s).
            self.blocked_early = True
            self.say(o.t, f'terrain node blocked {along:.2f} m before the target: way blocked')
            return Cmd(), FAILED
        if self.engaged and state in ('SWITCH_TO_RUGGED', 'SWITCH_TO_FLAT') \
                and not o.node_steering:
            # The node holds still while the gait changes: nothing to ask (WALK's stop / settle
            # restarted every tick here and logged 'stop ... before the target' 20 times a s).
            return Cmd(), RUNNING
        if self.engaged and not o.node_steering and self.phase != 'WALK':
            self.phase = 'WALK'           # on the terrain the node walks; keep asking
        if self.engaged and state in ('CROSSING', 'EXIT_CONFIRM') and not o.node_steering:
            # The node ignores the planner here; keep a steady "straight on" request.
            if o.t - self.t0 > self.p.timeout:
                self.say(o.t, 'timed out on the terrain')
                return Cmd(), FAILED
            return Cmd(self.p.speed, 0.0, 0.0), RUNNING
        return super()._run(o)


@dataclass
class SideParams:
    speed: float = 0.10              # m/s sideways over the module (rugged gait)
    min_lin: float = 0.05            # gait deadband
    min_ang: float = 0.2
    kp: float = 1.0
    kp_yaw: float = 1.5
    max_wz: float = 0.3
    yaw_tol_deg: float = 3.0
    fore_tol: float = 0.05           # m: fore/aft drift corrected beyond this
    carry: float = 0.06              # m the rugged gait walks on after a stop (sideways)
    # s standing still after the rugged gait code. 20 Nov, the IMU in 55 rugged switches of the
    # tile bags: still again ~2.0 s after the first code. Was 3.0. Then until calm, for at most
    # calm_extra_s more (the first of the 3 copies lost: the switch starts up to 1 s later).
    gait_s: float = 2.0
    calm_extra_s: float = 1.0
    tilt_max: float = 20.0           # deg: stop the run beyond this (tipping)
    # ... from a module tile (side_from_module): the ramps under the feet tilt the body by
    # themselves (the simulator's crossed wedges ~21 deg); the terrain node's own abort limit.
    tilt_max_module: float = 30.0
    side_time: float = 25.0          # s at most for the sideways leg
    settle_s: float = 1.0            # s still at least after the sidestep ...
    # ... and at most this long waiting for the body to calm (21 Nov timing review: never calm in
    # the rugged gait, every SIDEOFF waited the whole 1.9-2.0 s; the next CROSS waits for the
    # terrain node's own gait anyway). Was 2.0.
    settle_max: float = 1.2
    # Where the sidestep stops: the body's centre this far past the module's near edge (14 Nov
    # L5f: to the module's centre left 16 cm to correct; the feet are in the ladder's first two
    # ditches at 0.30 m (L5h worked; 0.25 m since), the walk off it starts at once). 0: centre.
    into: float = 0.25
    # Sideways only through an edge whose mapped opening (EdgeInfo.gap) is at least this wide
    # (m). The body's 0.61 m length goes through side-on: in the simulator's 0.56 m doorways
    # (a rigid box) every sideways entry touched (15 Nov: wall contact in 114 of 166 runs that
    # used SideCross, against 15 of 166 without). 0 on the robot: course 2's ladder doorway
    # maps 0.36-0.48 m but the robot went through sideways (L5f-L5i); launch side_min_gap.
    # Since 21 Nov SideOff too (narrower: BackOff and the arc; with no way back, sideways all
    # the same, never a turn on the slats).
    min_gap: float = 0.0
    # Which ladder cases go sideways (ladder_detect on; module_kind.ladder_case): 'C' entering
    # across the slots (course 2, L5f-L5i), 'D' along them (not yet run on the robot). '' =
    # any module, as before (ladder_detect off).
    cases: str = ''
    # ... and before a CROSS onto a module whose kind is not known yet, stand still this long (s)
    # at most for it (the identifier needs ~5 height maps of it in view; 15 Nov simulator: the
    # ladder was known 0.1 s after the CROSS started). Then on without: the turn on the module.
    # (22 Nov F10: 3 s, the ladder not identified in it; then the stop on its slats)
    kind_wait_s: float = 8.0
    kind_closer_s: float = 4.0          # ... then closer, at the ladder look's spot (F15). 0: off


class SideCross(Routine):
    """
    Over one module sideways (14 Nov, course 2's ladder; ExecParams.side_cross).

    TURN at the centre of the flat tile before the module to the heading after the module
    (the way out), rugged gait standing still (the caller sends it: rugged_request), then
    sidestep along the module to its centre with the heading held. The robot then faces the
    way out and never turns on the slots; the next CROSS (from the module, rugged gait kept)
    walks it out forward. The terrain node is in pass-through throughout: it knows nothing
    of tiles and refused to turn before the ladder (S1, no room by its margins).
    """

    name = 'SIDE'
    msg_turned = 'turned at the tile centre: rugged gait, standing still'
    msg_side = 'sideways over the module'
    msg_over = 'over the module'
    msg_done = 'forward off the module, no centring'

    def __init__(self, centre_xy, out_yaw: float, target_xy, turn: Turn,
                 p: Optional[SideParams] = None, slip: Optional[SlipParams] = None):
        super().__init__(slip)
        self.centre_xy = (float(centre_xy[0]), float(centre_xy[1]))
        self.out_yaw = float(out_yaw)
        self.target = (float(target_xy[0]), float(target_xy[1]))
        self.turn = turn
        self.p = p or SideParams()
        self.phase = 'TURN'
        self.phase_t: Optional[float] = None
        self.rugged_request = False      # the caller sends the rugged gait code once
        self.fatal = False
        self.freeze_map, self.freeze_why = False, 'sideways over the module'

    def _to(self, o: Obs, phase: str):
        self.phase, self.phase_t = phase, o.t

    def _run(self, o: Obs) -> Tuple[Cmd, str]:
        p = self.p
        if self.phase_t is None:
            self.phase_t = o.t
        tilt = getattr(o, 'tilt_deg', None)
        if self.phase in ('SIDE', 'SETTLE') and tilt is not None and tilt > p.tilt_max:
            self.fatal = True
            self.say(o.t, f'tilted {tilt:.0f} deg on the module: stop')
            return Cmd(), FAILED
        if self.phase == 'TURN':
            cmd, st = self.turn.step(o)
            self.log += self.turn.log
            self.turn.log = []
            if st == RUNNING:
                return cmd, RUNNING
            if st == FAILED:
                return Cmd(), FAILED
            self.rugged_request = True
            self.say(o.t, self.msg_turned)
            self._to(o, 'GAIT')
            return Cmd(), RUNNING
        if self.phase == 'GAIT':
            if o.t - self.phase_t < p.gait_s:
                return Cmd(), RUNNING
            # ... and calm, for at most calm_extra_s more (a lost first copy of the code starts
            # the switch up to 1 s later; 20 Nov review)
            if not self.slip.calm(o.t) and o.t - self.phase_t < p.gait_s + p.calm_extra_s:
                return Cmd(), RUNNING
            self.freeze_map = True
            self.say(o.t, self.msg_side)
            self._to(o, 'SIDE')
            return Cmd(), RUNNING
        c, s = math.cos(o.yaw), math.sin(o.yaw)
        ex, ey = self.target[0] - o.x, self.target[1] - o.y
        fwd, left = c * ex + s * ey, -s * ex + c * ey          # target in the body frame
        yaw_err = wrap(self.out_yaw - o.yaw)
        if self.phase == 'SIDE':
            if abs(left) <= p.carry:
                self.say(o.t, f'{self.msg_over}: {100 * left:+.0f} cm to its centre, '
                              f'{100 * fwd:+.0f} cm ahead')
                self._to(o, 'SETTLE')
                return Cmd(), RUNNING
            if o.t - self.phase_t > p.side_time:
                self.fatal = True
                self.say(o.t, f'sideways leg not done in {p.side_time:.0f} s '
                              f'({100 * left:+.0f} cm left): stop')
                return Cmd(), FAILED
            vy = math.copysign(min(p.speed, max(p.min_lin, p.kp * abs(left))), left)
            vx = _floor(p.kp * fwd, p.min_lin, p.min_lin, p.fore_tol, fwd)
            wz = _floor(p.kp_yaw * yaw_err, p.max_wz, p.min_ang,
                        math.radians(p.yaw_tol_deg), yaw_err)
            return Cmd(vx, vy, wz), RUNNING
        waited = o.t - self.phase_t
        if waited < p.settle_s or (waited < p.settle_max and not self.slip.calm(o.t)):
            return Cmd(), RUNNING
        self.say(o.t, f'still after {waited:.1f} s: {self.msg_done}')
        return Cmd(), DONE


class SideOff(SideCross):
    """
    Off an identified ladder sideways, heading kept, instead of a 90 deg turn on its slats.

    20 Nov V14 / V17 (course 2): on the ladder the plan turned left on the slats; a foot went
    into a slot (V14: roll -55 deg) and FAST-LIO was lost. SideCross's phases with no turn
    (the Turn only squares the robot to the heading it has): the rugged gait standing still,
    then the sidestep to the next tile's centre, heading held, then still. The executor then
    plans from that tile (a turn there, off the slats, if one is left).
    """

    name = 'SIDEOFF'
    msg_turned = 'square on the ladder: rugged gait, standing still'
    msg_side = 'sideways off the ladder'
    msg_over = 'off the ladder'
    msg_done = 'on from this tile'

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.freeze_why = 'sideways off the ladder'


class LookBack(Routine):
    """
    After the arc: face an edge of the end tile the map has not read, then stand still.

    Turn to it, then look_s still so the map reads it (20 Nov V31, the user: course 3's room
    (0, 1) was behind the robot at the arc's end, its opening never read until 35 s later).
    """

    name = 'LOOK'

    def __init__(self, turn: Turn, look_s: float = 2.5):
        super().__init__()
        self.turn, self.look_s = turn, look_s
        self.held_t: Optional[float] = None

    def _run(self, o: Obs) -> Tuple[Cmd, str]:
        if self.held_t is None:
            cmd, st = self.turn.step(o)
            self.log += self.turn.log
            self.turn.log = []
            if st == RUNNING:
                return cmd, RUNNING
            if st == FAILED:
                return Cmd(), FAILED
            self.held_t = o.t
            self.say(o.t, f'facing it: still {self.look_s:.1f} s for the map')
        if o.t - self.held_t < self.look_s:
            return Cmd(), RUNNING
        return Cmd(), DONE


class SettleWait:
    """
    Stand still until the body is calm (SlipMonitor.calm) before a look or a turn, max_s at most.

    21 Nov V49: the arc over the ladder ended on the blocks (1, 1) with the body still rocking
    (75-93 deg/s), and 0.04 s later the look-back's TURN centred, forward and sideways at once,
    in the rugged gait: 0.4 s later the robot fell (roll -58 deg). Set when ArcCross ends (and
    SideCross / SideOff / BackOff on a module); the next look / turn waits on it. Kept on the
    tile map (TileMap.settle_due): a new executor (the next leg) waits on it too.
    """

    def __init__(self, t: float, why: str, max_s: float = 2.0,
                 slip: Optional[SlipParams] = None):
        self.t0, self.why, self.max_s = t, why, max_s
        self.mon = SlipMonitor(slip or SlipParams())
        self.last_t = -math.inf
        self.started = False

    def add(self, o: Obs):
        """Feed the body rates (once per tick, whoever calls)."""
        if o.t > self.last_t:
            self.mon.add(o)
            self.last_t = o.t

    def done(self, o: Obs) -> Optional[str]:
        """Return the line to log once calm (or after max_s); None while still waiting."""
        self.add(o)
        waited = o.t - self.t0
        if self.mon.calm(o.t):
            return f'{self.why}: body calm after {waited:.1f} s, on'
        if waited >= self.max_s:
            m = self.mon
            return (f'{self.why}: not calm after {waited:.1f} s (roll {m._mean(1):.0f}, pitch '
                    f'{m._mean(2):.0f}, yaw {m._mean(3):.0f} dps), on all the same')
        return None


@dataclass
class DownParams:
    """
    The robot-down watch (Mission.step): stop everything when the body is down or stuck.

    21 Nov V49: the robot fell on the blocks (roll +2 -> -58 deg in 0.37 s) during the look-back
    after the arc and lay there; the TURN went on commanding 0.32 rad/s for 15 s with the IMU
    heading fixed and the gyro reading 0, until the user's stop. Nothing watched for it: only
    Cross and the AI climb check the tilt, and a routine holds after a slip and carries on.
    """

    # |roll| or |pitch| over this for tilt_s: down. The stairs pitch the body 25-28 deg (AI
    # climb, which keeps its own 55 deg limit: no watch while it climbs), the course 2 replica's
    # modules up to ~20 deg; the terrain node's own tip-over abort is at 30 / 35 deg.
    tilt_deg: float = 40.0
    tilt_s: float = 0.3
    # A turn commanding over stuck_wz (rad/s) for stuck_s with the IMU heading moving less than
    # stuck_yaw_deg and the gyro under stuck_dps (mean of its largest axis): lying, not turning
    # (the rugged gait standing reads several deg/s, never calm: SlipParams).
    stuck_wz: float = 0.15
    stuck_s: float = 4.0
    stuck_yaw_deg: float = 3.0
    stuck_dps: float = 1.0
    # 22 Nov (a teammate, C12 / C13 'ROBOT DOWN'): the robot was simply not in auto mode, the
    # commands went nowhere, the body upright. A turn that does not turn is 'down' (lying) only
    # with the body tilted at least this much; level, it is 'not responding' (auto mode off?).
    lying_tilt_deg: float = 20.0
    # 22 Nov F18: the sidestep onto the ladder slipped, the robot lay there (z -0.27 m, level)
    # and SIDE commanded 0.25 m/s sideways for 12 s with the pose frozen and the gyro at 0.
    # A walk / sidestep commanding over stuck_v (m/s) for stuck_s that moves the body less than
    # stuck_move_m with the gyro under stuck_dps: down / not responding, as a turn.
    # 23 Nov F35: a turn's centring (8 cm forward at 0.10 m/s, a 30 cm edge just ahead) did not
    # move the robot in the rugged gait for 4 s: 'not responding', the mission stopped, manual
    # mode, the robot standing fine. Small centring moves (at most 0.10 m/s) are not watched;
    # F18's sidestep was 0.25 m/s.
    stuck_v: float = 0.15
    stuck_move_m: float = 0.03
    # Ticks further apart than this (the mission not stepped: a photo hold, FAST-LIO lost, stale
    # data): both watches start again (a held robot neither turns nor reads a gyro).
    gap_s: float = 0.5


class DownWatch:
    """
    Watch for a fallen (or stuck, lying) robot; update() returns the reason once it is.

    `kind` says which: 'down' (tilted over tilt_deg, or not turning with the body tilted / its
    tilt not known) or 'not responding' (not turning with the body level: auto mode off?).
    """

    def __init__(self, p: Optional[DownParams] = None):
        self.p = p or DownParams()
        self.kind = ''
        self.tilt_since: Optional[float] = None
        self.turning: List[Tuple[float, float, float]] = []   # (t, yaw unwrapped, gyro max)
        self.moving: List[Tuple[float, float, float, float]] = []   # (t, x, y, gyro max)
        self.max_tilt = 0.0                  # largest |roll| / |pitch| watched (simulators)
        self.last_t: Optional[float] = None

    @staticmethod
    def _tilt(o: ExecObs) -> Optional[Tuple[float, float]]:
        r, p = getattr(o, 'roll_deg', None), getattr(o, 'pitch_deg', None)
        if r is not None and p is not None:
            return abs(r), abs(p)
        t = getattr(o, 'tilt_deg', None)
        return None if t is None else (abs(t), abs(t))

    def update(self, o: ExecObs, wz: float, climbing: bool, v: float = 0.0) -> Optional[str]:
        """
        Watch this tick: o the body now, wz the turn rate commanded last tick (rad/s).

        climbing: a stairs climb drives (the AI climb from Enter AI on, /climb_stairs): no
        watch, they have their own limits. Returns why the robot is down, else None.
        """
        p = self.p
        gap = self.last_t is not None and o.t - self.last_t > p.gap_s
        self.last_t = o.t
        if climbing or gap:
            self.tilt_since, self.turning, self.moving = None, [], []
            if climbing:
                return None
        rp = self._tilt(o)
        if rp is not None:
            self.max_tilt = max(self.max_tilt, *rp)
            if max(rp) > p.tilt_deg:
                if self.tilt_since is None:
                    self.tilt_since = o.t
                if o.t - self.tilt_since >= p.tilt_s:
                    self.kind = 'down'
                    return (f'body roll {rp[0]:.0f} deg, pitch {rp[1]:.0f} deg: over '
                            f'{p.tilt_deg:.0f} deg for {o.t - self.tilt_since:.1f} s')
            else:
                self.tilt_since = None
        why = self._linear_stuck(o, v, rp)
        if why is not None:
            return why
        if abs(wz) <= p.stuck_wz or o.node_state not in (None, 'FLAT', 'RUGGED_HOLD'):
            # (only while the terrain node passes the turn on: crossing, or switching the gait,
            # it may hold the robot still whatever the planner asks)
            self.turning = []
            return None
        gyro = max(o.rates_dps)
        yaw = o.yaw
        if self.turning:
            yaw = self.turning[-1][1] + wrap(o.yaw - self.turning[-1][1])
        self.turning.append((o.t, yaw, gyro))
        while len(self.turning) > 1 and self.turning[1][0] <= o.t - p.stuck_s:
            self.turning.pop(0)
        if o.t - self.turning[0][0] < p.stuck_s:
            return None
        yaws = [y for _, y, _ in self.turning]
        moved = math.degrees(max(yaws) - min(yaws))
        mean_gyro = sum(g for _, _, g in self.turning) / len(self.turning)
        if moved < p.stuck_yaw_deg and mean_gyro < p.stuck_dps:
            what = (f'turning at {abs(wz):.2f} rad/s for {o.t - self.turning[0][0]:.1f} s, the '
                    f'heading moved {moved:.1f} deg and the gyro reads {mean_gyro:.1f} deg/s')
            if rp is not None and max(rp) < p.lying_tilt_deg:
                self.kind = 'not responding'
                return (f'{what}, the body level (roll {rp[0]:.0f}, pitch {rp[1]:.0f} deg): '
                        'robot not responding: is auto mode on (lite3_auto)?')
            self.kind = 'down'
            return (f'{what}: lying, not turning'
                    + (f' (body tilted {max(rp):.0f} deg)' if rp is not None else
                       ' (body tilt not known; or not responding: is auto mode on?)'))
        return None

    def _linear_stuck(self, o: ExecObs, v: float, rp) -> Optional[str]:
        """Watch a walk / sidestep commanded with the body not moving, the gyro quiet (F18)."""
        p = self.p
        if p.stuck_v <= 0 or abs(v) <= p.stuck_v \
                or o.node_state not in (None, 'FLAT', 'RUGGED_HOLD') \
                or getattr(o, 'odom_bad', False):
            self.moving = []
            return None
        self.moving.append((o.t, o.x, o.y, max(o.rates_dps)))
        while len(self.moving) > 1 and self.moving[1][0] <= o.t - p.stuck_s:
            self.moving.pop(0)
        if o.t - self.moving[0][0] < p.stuck_s:
            return None
        x0, y0 = self.moving[0][1], self.moving[0][2]
        moved = max(math.hypot(x - x0, y - y0) for _, x, y, _ in self.moving)
        gyro = sum(g for *_, g in self.moving) / len(self.moving)
        if moved >= p.stuck_move_m or gyro >= p.stuck_dps:
            return None
        what = (f'walking at {abs(v):.2f} m/s for {o.t - self.moving[0][0]:.1f} s, the body moved '
                f'{moved * 100:.0f} cm and the gyro reads {gyro:.1f} deg/s')
        if rp is not None and max(rp) < p.lying_tilt_deg:
            self.kind = 'not responding'
            return (f'{what}, the body level: robot not responding (lying level, or auto mode '
                    'off: lite3_auto?)')
        self.kind = 'down'
        return f'{what}: lying or stuck, not walking'


class BackOff(Walk):
    """
    Straight back off an identified ladder to the flat tile the robot came from, heading kept.

    20 Nov (the user): where SideOff cannot go (the tile beside the ladder is a module, or a
    sidestep onto it already failed: the course 2 replica's blocks, seed 2, retried for 250 s),
    walk backwards along the slats' crossing line, no turn, in the rugged gait the robot
    stands in; from the flat tile the arc then takes the ladder and the turn in one curve.
    Stops ~carry short of the tile centre (the rugged gait walks on after a stop), calm.
    """

    name = 'BACKOFF'

    def __init__(self, target, heading: float, speed: float = 0.10, carry: float = 0.12,
                 p: Optional[WalkParams] = None, slip: Optional[SlipParams] = None):
        super().__init__(target, heading, replace(p or WalkParams(), timeout=25.0), slip)
        self.speed, self.carry = speed, carry

    def _run(self, o: Obs) -> Tuple[Cmd, str]:
        p = self.p
        along, lat, eyaw = self.errors(o)           # along < 0: the target is behind
        if o.t - self.t0 > p.timeout:
            self.say(o.t, f'not back off the ladder in {p.timeout:.0f} s ({along:+.2f} m)')
            return Cmd(), FAILED
        wz = _floor(p.kp_yaw * eyaw, p.max_wz, p.min_ang, math.radians(p.yaw_tol_deg), eyaw)
        vy_axis = _floor(p.kp_lat * lat, p.max_vy, p.min_lin, p.lat_tol, lat)
        if self.phase == 'WALK':
            if along >= -self.carry:
                self.phase, self.settle_t = 'SETTLE', o.t
                self.say(o.t, f'back off the ladder: {100 * along:+.0f} cm to the tile centre')
                return Cmd(), RUNNING
            vx, vy = self._body(o, -self.speed, vy_axis)
            return Cmd(vx, vy, wz), RUNNING
        if not self.slip.calm(o.t) and o.t - self.settle_t < self.slip.p.settle_max:
            return Cmd(), RUNNING
        return Cmd(), DONE


class CurtainWalk(Walk):
    """
    WALK through a curtain the camera found, proving on the way that it is one (21 Nov).

    The camera's word is all there is (the lidar reads a curtain and a wall alike, bags 21 Nov),
    so the crossing checks it: from prove_lead_m before the body's front meets the curtain line,
    over the next prove_m commanded (the integral of the forward speed asked), at least
    prove_share of it must be made good along the walk (odometry); and the body must not pitch
    over tilt_deg for tilt_s (the WALK tilt limit). Else: stop, walk straight back (heading
    kept) at most back_m towards where it started, and FAILED with not_curtain set (the
    executor makes the edge a wall again). The terrain node is in pass-through throughout
    (freeze_why 'through a curtain'), the tile map frozen.
    """

    name = 'WALK'

    def __init__(self, target, heading: float, p: Optional[WalkParams] = None,
                 slip: Optional[SlipParams] = None, door_xy=None,
                 cp: Optional[CurtainParams] = None, tilt_deg: float = 10.0,
                 tilt_s: float = 0.3, key=None):
        super().__init__(target, heading, p, slip, door_xy=door_xy)
        self.cp = cp or CurtainParams()
        self.tilt_deg, self.tilt_s = tilt_deg, tilt_s
        self.key = key
        self.freeze_map, self.freeze_why = True, 'through a curtain'
        self.start_xy = None
        self.lead = None                    # m along the walk where the proof starts
        self.cmd_m = 0.0                    # m commanded forward so far
        self.win0 = None                    # (commanded, made good) when the proof started
        self.proven = False
        self.not_curtain = False
        self.why = ''
        self.tilt_since = None
        self.last = None                    # (t, forward speed asked along the walk)
        self.back_from = None
        self.back_m = 0.0
        self.handover = False               # the tile behind maybe terrain: DONE at the line,
        self.handed = False                 # ... the executor CROSSes on (_curtain_handover)

    def _made_good(self, o: Obs) -> float:
        c, s = math.cos(self.heading), math.sin(self.heading)
        return c * (o.x - self.start_xy[0]) + s * (o.y - self.start_xy[1])

    def _fail(self, o: Obs, why: str):
        self.not_curtain, self.why = True, why
        self.phase = 'BACK'
        made = max(0.0, self._made_good(o))
        self.back_m = min(self.cp.back_m, max(0.10, made))
        self.back_from = (o.x, o.y)
        self.say(o.t, f'NOT A CURTAIN: {why}: stop, back off {self.back_m:.2f} m, the edge '
                      'is a wall')

    def _run(self, o: Obs) -> Tuple[Cmd, str]:
        if self.start_xy is None:
            self.start_xy = (o.x, o.y)
            c, s = math.cos(self.heading), math.sin(self.heading)
            to_go = c * (self.target[0] - o.x) + s * (self.target[1] - o.y)
            # the curtain line: half way to the next tile's centre
            self.lead = max(0.0, to_go / 2.0 - self.cp.body_front_m - self.cp.prove_lead_m)
        if self.phase == 'BACK':
            gone = math.hypot(o.x - self.back_from[0], o.y - self.back_from[1])
            if gone >= self.back_m - 0.02 or o.t - self.t0 > self.p.timeout + 15.0:
                self.say(o.t, f'backed off {gone:.2f} m')
                return Cmd(), FAILED
            vx, vy = self._body(o, -self.cp.back_speed, 0.0)
            return Cmd(vx, vy, 0.0), RUNNING          # (no yaw: below)
        if self.last is not None:
            self.cmd_m += max(0.0, self.last[1]) * max(0.0, o.t - self.last[0])
        made = self._made_good(o)
        if not self.proven:
            if self.win0 is None and self.cmd_m >= self.lead:
                self.win0 = (self.cmd_m, made)
                if self.handover:
                    # (the CROSS proves it; after the proof the front feet were on the pipe)
                    self.handed = True
                    self.say(o.t, 'at the curtain line; the tile behind may be terrain (the '
                                  'roller?): stop here, the terrain node crosses on and proves '
                                  'the curtain')
                    return Cmd(), DONE
            if self.win0 is not None:
                dc, dm = self.cmd_m - self.win0[0], made - self.win0[1]
                if dc >= self.cp.prove_m:
                    if dm < self.cp.prove_share * dc:
                        self._fail(o, f'{dm:.2f} m made good of {dc:.2f} m commanded at the '
                                      'curtain line')
                        return Cmd(), RUNNING
                    self.proven = True
                    self.say(o.t, f'through the curtain line: {dm:.2f} m made good of '
                                  f'{dc:.2f} m commanded: a curtain')
            pitch = getattr(o, 'pitch_deg', None)
            tilt = pitch if pitch is not None else getattr(o, 'tilt_deg', None)
            if tilt is not None and tilt > self.tilt_deg:
                self.tilt_since = o.t if self.tilt_since is None else self.tilt_since
                if o.t - self.tilt_since >= self.tilt_s:
                    self._fail(o, f'body pitched {tilt:.0f} deg')
                    return Cmd(), RUNNING
            else:
                self.tilt_since = None
        cmd, st = super()._run(o)
        # (The WALK's heading hold stays: without it the random courses' 0.56 m doorways were
        # hit, 28-150 contact ticks; its turn rate is floored to the gait's dead band, never
        # below it. C12 / C13's 'ROBOT DOWN' was the robot not in auto mode, curtain_detect.)
        d = wrap(self.heading - o.yaw)
        self.last = (o.t, cmd.vx * math.cos(d) + cmd.vy * math.sin(d))
        return cmd, st


class StandBack(Walk):
    """
    Walk straight back a little, heading kept, on the same tile (a targeted curtain check).

    21 Nov review: the colour camera is ~25 cm ahead of the body's centre and pitched down:
    from the tile's centre a curtain on its far edge is ~0.25 m from the lens, only its bottom
    in view. Backed off `back` m first, it sees more of it.
    """

    name = 'STANDBACK'

    def __init__(self, target, heading: float, p: Optional[WalkParams] = None,
                 speed: float = 0.08):
        super().__init__(target, heading, replace(p or WalkParams(), timeout=8.0))
        self.speed = speed

    def _run(self, o: Obs) -> Tuple[Cmd, str]:
        p = self.p
        along, lat, eyaw = self.errors(o)           # along < 0: the target is behind
        if o.t - self.t0 > p.timeout or along >= -0.02:
            return Cmd(), DONE
        vx, vy = self._body(o, -self.speed, 0.0)
        return Cmd(vx, vy, 0.0), RUNNING            # (no yaw: a few cm, DownWatch)


def merge_cross(steps: List[Step]) -> Tuple[Step, int]:
    """First step, extended over the forward steps after it while they stay on uneven tiles."""
    first = steps[0]
    if first.action != 'forward' or first.kind != 'uneven':
        return first, 1
    n = 1
    # Not into stairs: they are a CLIMB of their own. A module right before the stairs was
    # merged into one CROSS and the terrain node walked onto them (simulated course 19,
    # 13 Nov: pitch -37 deg, abort).
    while (n < len(steps) and steps[n].action == 'forward' and steps[n].kind == 'uneven'):
        n += 1
    return steps[n - 1], n


def rugged_soon(steps: List[Step], on_module: bool, bridge: int) -> bool:
    """
    Tell whether to keep the rugged gait after the module the robot is on or about to cross.

    True when the plan reaches another module after at most `bridge` flat tiles (turns don't
    count). Stairs end it (CLIMB uses its own gait).
    """
    flat = 0
    for s in steps:
        if s.action != 'forward':
            continue
        if s.kind == 'stairs':
            return False
        if s.kind == 'uneven':
            if on_module and flat > 0:
                return flat <= bridge
            on_module, flat = True, 0
        elif on_module:
            flat += 1
            if flat > bridge:
                return False
    return False


class AIStairs(Climb):
    """
    Cross the stairs in the AI gait.

    Line up on the tile before them, Enter AI, walk over to the landing tile's centre, stop,
    Exit AI, the flat gait code. A Climb to the executor (tiles visited, edges walked, the
    grid re-fitted after; a failure with the robot possibly on the stairs stops the mission),
    but nothing for /climb_stairs:
    the executor drives. The caller sends the codes: take_ai() -> 'enter' / 'exit' / 'flat'.
    Any stop on the way (tilt, no progress, time) exits AI first, then fails.
    """

    name = 'CLIMB'

    def __init__(self, start_xy, heading: float, landing: Tile, landing_xy,
                 p: Optional[ClimbParams] = None, ai: Optional[AIStairsParams] = None,
                 slip: Optional[SlipParams] = None):
        super().__init__(start_xy, heading, landing, p, slip)
        self.ai = ai or AIStairsParams()
        self.landing_xy = (float(landing_xy[0]), float(landing_xy[1]))
        self.ai_requests: List[str] = []
        self.ai_on = False
        self.best = None                 # furthest along so far, and when
        self.walk_t0 = None
        self.why = ''
        self.blind = False               # odometry lost during the walk: by the IMU (see above)
        self.walk_dist = None            # m to the landing's centre when the walk began
        self.tilted = False              # the body tilted at some point in the walk
        self.level_t = None              # level since
        self.landed_blind = False        # on the landing by the body, not by the odometry
        self.landed = False              # on the landing (decided: by the odometry or the body)
        self.lost_after = False          # the odometry went bad after that: the landing stands
        self.landing_told = False        # ... and the watchdog told so (either)
        self.odom_on_t = None            # the odometry's landing reached, the body not yet: since
        self.lineup_failed = False       # not lined up in centre_time: no AI gait, failed

    @property
    def climbing(self) -> bool:
        return False                     # the executor drives (cmd_vel), no action

    @property
    def keep_landing(self) -> bool:
        """Tell whether the step ends on the planned landing whatever the odometry says."""
        return self.landed_blind or self.lost_after

    def take_ai(self) -> Optional[str]:
        return self.ai_requests.pop(0) if self.ai_requests else None

    def slip_watch(self, o=None) -> bool:
        """
        No slip stop while the AI gait walks over the stairs (WALK, LANDING).

        21 Nov V46: 'SLIP (roll 62, pitch 110 dps): stop and wait' over the stairs' top, 2 s
        standing on them; V44 stood nose-down on the way down ~5 s. The body's rates there are
        the stairs, and the AI gait keeps its own balance (the tilt limit still stops it).
        """
        return self.phase not in ('WALK', 'LANDING')

    def _along(self, o: ExecObs, xy) -> float:
        c, s = math.cos(self.heading), math.sin(self.heading)
        return c * (xy[0] - o.x) + s * (xy[1] - o.y)

    def _line(self):
        return self.stairs_xy if self.stairs_xy is not None else self.start_xy

    def _drive(self, o: ExecObs, vx: float) -> Cmd:
        """Forward at vx along the heading, back onto the line, heading held (body frame)."""
        a = self.ai
        c, s = math.cos(self.heading), math.sin(self.heading)
        lx, ly = self._line()
        lat = -s * (lx - o.x) + c * (ly - o.y)
        eyaw = wrap(self.heading - o.yaw)
        vy_a = max(-a.max_vy, min(a.max_vy, a.kp_lat * lat))
        wz = max(-a.max_wz, min(a.max_wz, a.kp_yaw * eyaw))
        d = eyaw
        cd, sd = math.cos(d), math.sin(d)
        return Cmd(cd * vx - sd * vy_a, sd * vx + cd * vy_a, wz)

    def _go(self, phase: str, o: ExecObs):
        self.phase, self.phase_t = phase, o.t

    def _bail(self, o: ExecObs, why: str) -> Tuple[Cmd, str]:
        """Stop where it is and leave the AI gait, then fail (EXIT_FAIL)."""
        self.why = why
        # (walking by the IMU the position is not known: maybe on the stairs, a fatal stop)
        on = self.blind or self._along(o, self.start_xy) < -self.ai.on_stairs_m
        self.fatal, self.blocked_early = on, not on
        self.say(o.t, f'{why}: stop, Exit AI'
                 + (' (the robot may be on the stairs)' if on else ''))
        self.ai_requests.append('exit')
        self._go('EXIT_FAIL', o)
        return Cmd(), RUNNING

    def _walk_blind(self, o: ExecObs) -> Tuple[Cmd, str]:
        """WALK with the odometry lost: forward, heading from the IMU; the landing by the body."""
        a = self.ai
        tilt = o.tilt_deg
        if tilt is not None and tilt > a.max_tilt_deg:
            return self._bail(o, f'body tilted {tilt:.0f} deg')
        walked = o.t - self.walk_t0
        expected = self.walk_dist / a.speed
        if tilt is not None and tilt >= a.blind_tilt_deg:
            self.tilted, self.level_t = True, None
        elif tilt is not None and tilt < a.blind_level_deg:
            if self.level_t is None:
                self.level_t = o.t
        else:
            self.level_t = None
        level_for = 0.0 if self.level_t is None else o.t - self.level_t
        landed = (self.tilted and level_for >= a.blind_level_s
                  and walked >= a.blind_min_frac * expected)
        # (by the time only off the stairs' tilt: still pitched on them, on to blind_max_frac)
        by_time = (not landed and self.tilted and a.blind_stop_frac > 0.0
                   and tilt is not None and tilt < a.blind_tilt_deg
                   and walked >= a.blind_stop_frac * expected)
        landed = landed or by_time
        if not landed and walked >= a.blind_max_frac * expected + 1.0:
            if self.tilted and self.level_t is not None:
                landed = True
            else:
                return self._bail(o, f'odometry lost, {walked:.1f} s walked (expected '
                                     f'{expected:.1f} s), the body not '
                                     + ('level again' if self.tilted else 'tilted yet'))
        if landed:
            self.landed_blind = self.landed = True
            how = (f'by the time: tilted, {a.blind_stop_frac:.2f} x the expected walk'
                   if by_time else f'by the body: tilted then level for {level_for:.1f} s')
            # By the body (level 0.5 s after the stairs' tilt): all four feet on the landing, no
            # walk on (V44's stop on the way down was the slip hold, gone since 6f3e58c). By the
            # time (under the stairs' tilt, not level yet): on, at most landing_past_m past the
            # reckoned centre.
            centre_t = a.blind_stop_frac * expected + a.landing_past_m / max(a.speed, 0.1)
            self.landing_walk = (0.0 if not by_time else
                                 max(0.0, min(a.landing_walk_s, centre_t - walked)))
            self.say(o.t, f'on the landing {self.landing} {how}, {walked:.1f} s walked '
                          f'(expected {expected:.1f} s): on {self.landing_walk:.1f} s more, then '
                          'stop, Exit AI')
            return self._landing_walk(o)
        eyaw = wrap(self.heading - o.yaw)          # o.yaw: the IMU's (+ the grid offset)
        wz = max(-a.max_wz, min(a.max_wz, a.kp_yaw * eyaw))
        return Cmd(a.speed * math.cos(eyaw), a.speed * math.sin(eyaw), wz), RUNNING

    def _landing_walk(self, o: ExecObs) -> Tuple[Cmd, str]:
        """On the landing (decided): forward landing_walk_s more, then stop and Exit AI."""
        a = self.ai
        if self.phase != 'LANDING':
            self._go('LANDING', o)
        if o.t - self.phase_t < getattr(self, 'landing_walk', a.landing_walk_s):
            if self.blind or getattr(o, 'odom_bad', False):
                eyaw = wrap(self.heading - o.yaw)
                wz = max(-a.max_wz, min(a.max_wz, a.kp_yaw * eyaw))
                return Cmd(a.speed * math.cos(eyaw), a.speed * math.sin(eyaw), wz), RUNNING
            return self._drive(o, a.speed), RUNNING
        self.say(o.t, f'walked on {getattr(self, "landing_walk", a.landing_walk_s):.1f} s on the '
                      'landing: stop, Exit AI')
        self.ai_requests.append('exit')
        self._go('EXIT', o)
        return Cmd(), RUNNING

    def _run(self, o: ExecObs) -> Tuple[Cmd, str]:
        a = self.ai
        if self.phase_t is None:
            self.phase_t = o.t
        if self.phase == 'LANDING':
            if o.tilt_deg is not None and o.tilt_deg > a.max_tilt_deg:
                return self._bail(o, f'body tilted {o.tilt_deg:.0f} deg')
            return self._landing_walk(o)
        if self.landed and not self.lost_after and not self.landed_blind \
                and getattr(o, 'odom_bad', False):
            # 21 Nov (the course 2 fault 1.2 s after the landing): the odometry jumped during
            # Exit AI / the flat code; the step then ended 'said CROSSED but the robot is on
            # (1, 1)' and stopped the run. On the landing is decided: it stands (as by the body).
            self.lost_after = True
            self.say(o.t, f'odometry lost (FAST-LIO) after the landing: on {self.landing} as '
                          'decided, the step ends there')
        if self.phase == 'CENTRE':
            c, s = math.cos(self.heading), math.sin(self.heading)
            if self.stairs_xy is None and o.stairs_centre is not None and self.p.stairs_centre:
                off = max(-self.p.stairs_centre_max, min(self.p.stairs_centre_max,
                                                         o.stairs_centre))
                self.stairs_xy = (self.start_xy[0] - s * off, self.start_xy[1] + c * off)
                self.say(o.t, f"stairs' middle {100 * o.stairs_centre:+.0f} cm left: lining "
                              f'up on it ({100 * off:+.0f} cm)')
            lx, ly = self._line()
            lat = -s * (lx - o.x) + c * (ly - o.y)
            ex = c * (self.start_xy[0] - o.x) + s * (self.start_xy[1] - o.y)
            eyaw = wrap(self.heading - o.yaw)
            ok = (abs(lat) <= a.lat_tol and abs(ex) <= 0.05
                  and abs(eyaw) <= math.radians(a.yaw_tol_deg))
            if not ok and o.t - self.phase_t < a.centre_time:
                self.ok_t = None
                vx = _floor(ex, 0.08, 0.05, 0.02, ex)
                return self._drive(o, vx), RUNNING
            if self.ok_t is None:                # still for at most settle_max (as Climb)
                self.ok_t = o.t
            if not self.slip.calm(o.t) and o.t - self.ok_t < self.slip.p.settle_max:
                return Cmd(), RUNNING
            if not ok and (abs(lat) > a.lineup_max_lat
                           or abs(eyaw) > math.radians(a.lineup_max_yaw_deg)):
                # (21 Nov review) far off the line: no AI gait from here, a failure on the floor
                self.why = (f'lining up timed out {100 * lat:+.0f} cm, '
                            f'{math.degrees(eyaw):+.1f} deg off the line (over '
                            f'{100 * a.lineup_max_lat:.0f} cm / {a.lineup_max_yaw_deg:.0f} deg)')
                self.say(o.t, f'{self.why}: no Enter AI, not climbed')
                self.fatal, self.blocked_early, self.lineup_failed = False, True, True
                self.outcome, self.reason = 'STOPPED', self.why
                return Cmd(), FAILED
            self.say(o.t, ('lined up' if ok else 'lining up timed out')
                     + f' {100 * lat:+.0f} cm, {math.degrees(eyaw):+.1f} deg: Enter AI '
                     f'(the AI gait for the stairs, {self._along(o, self.landing_xy):.2f} m to '
                     f'the landing {self.landing})')
            self.ai_requests.append('enter')
            self.ai_on = True
            self.freeze_map = True
            self._go('ENTER', o)
            return Cmd(), RUNNING
        if self.phase == 'ENTER':
            if o.t - self.phase_t < a.enter_s:
                return Cmd(), RUNNING
            if not self.slip.calm(o.t) and o.t - self.phase_t < a.enter_s + a.calm_extra_s:
                return Cmd(), RUNNING
            self._go('WALK', o)
            self.walk_t0 = o.t
            self.walk_dist = max(0.3, self._along(o, self.landing_xy))
            self.say(o.t, f'AI gait: over the stairs at {a.speed:.2f} m/s')
            return Cmd(), RUNNING
        # (on odom_hold: latched, or 2+ updates in a row ignored; a single ignored update is
        # dropped by the filter and the walk keeps steering on the pose, 21 Nov)
        if self.phase == 'WALK' and not self.blind and odom_hold(o):
            self.blind = True
            self.say(o.t, f'odometry lost (FAST-LIO): walking on by the IMU, the landing by the '
                          f'body (expected {self.walk_dist / a.speed:.1f} s of walking)')
        if self.phase == 'WALK' and self.blind:
            return self._walk_blind(o)
        if self.phase == 'WALK':
            left = self._along(o, self.landing_xy)
            tilt = o.tilt_deg
            if tilt is not None and tilt > a.max_tilt_deg:
                return self._bail(o, f'body tilted {tilt:.0f} deg')
            if tilt is not None and tilt >= a.blind_tilt_deg:   # (as the blind walk's)
                self.tilted, self.level_t = True, None
            elif tilt is not None and tilt < a.blind_level_deg:
                if self.level_t is None:
                    self.level_t = o.t
            else:
                self.level_t = None
            level_for = 0.0 if self.level_t is None else o.t - self.level_t
            body = tilt is None or (self.tilted and (tilt < a.odom_exit_deg
                                                     or level_for >= a.odom_level_s))
            if left <= a.arrive_tol or self.odom_on_t is not None:
                walked = o.t - self.walk_t0
                expected = self.walk_dist / a.speed
                if body:
                    # (No walk on here: by the odometry the robot is on the landing's centre,
                    # the steps 0.5 m behind; 0.6 s more put it ~15 cm from a wall past the
                    # landing, unseen that close, and it walked into it: course 2 copies.)
                    how = ('no tilt reading: by the odometry alone' if tilt is None else
                           f'the body tilted, now {tilt:.0f} deg' if level_for < a.odom_level_s
                           else f'the body tilted, level for {level_for:.1f} s')
                    self.say(o.t, f'on the landing {self.landing}, {left:+.2f} m from its '
                                  f'centre ({how}): stop, Exit AI')
                    self.landed = True
                    self.ai_requests.append('exit')
                    self._go('EXIT', o)
                    return Cmd(), RUNNING
                limit = a.blind_stop_frac * expected + a.landing_past_m / max(a.speed, 0.1)
                state = ('the body never tilted' if not self.tilted else
                         f'the body still tilted ({tilt:.0f} deg)' if tilt >= a.blind_tilt_deg
                         else f'the body not level yet ({tilt:.0f} deg)')
                if self.odom_on_t is None:
                    # 21 Nov review: odometry running ahead puts its landing on the stairs
                    self.odom_on_t = o.t
                    self.say(o.t, f'the odometry says the landing {self.landing} '
                                  f'({left:+.2f} m), but {state}: on, waiting for the body, '
                                  f"at most {limit:.1f} s from the walk's start")
                # (never tilted: no stairs under the feet, the odometry is all there is, at most
                # landing_past_m past its centre; tilted: the body is the better witness, on to
                # the time limit)
                if not self.tilted and -left > a.landing_past_m:
                    return self._bail(o, f'{state}, the odometry {-left:+.2f} m past the '
                                         f"landing's centre (the limit, "
                                         f'{100 * a.landing_past_m:.0f} cm)')
                if walked >= limit:
                    return self._bail(o, f'{state} {walked:.1f} s into the walk (the limit, '
                                         f'{a.blind_stop_frac:.2f} x the expected {expected:.1f} s'
                                         f' + {100 * a.landing_past_m:.0f} cm), the odometry '
                                         f"{-left:+.2f} m past the landing's centre")
                return self._drive(o, a.speed), RUNNING
            if o.t - self.walk_t0 > a.timeout:
                return self._bail(o, f'not on the landing after {a.timeout:.0f} s')
            if self.best is None or left < self.best[0] - a.progress_m:
                self.best = (left, o.t)
            elif o.t - self.best[1] > a.stall_s:
                return self._bail(o, f'no progress for {a.stall_s:.0f} s, {left:.2f} m from '
                                     'the landing')
            return self._drive(o, a.speed), RUNNING
        if self.phase in ('EXIT', 'EXIT_FAIL'):
            if o.t - self.phase_t < a.exit_s:
                return Cmd(), RUNNING
            if not self.slip.calm(o.t) and o.t - self.phase_t < a.exit_s + a.calm_extra_s:
                return Cmd(), RUNNING
            self.ai_on = False
            self.ai_requests.append('flat')
            self._go('FLAT' if self.phase == 'EXIT' else 'FLAT_FAIL', o)
            return Cmd(), RUNNING
        if self.phase in ('FLAT', 'FLAT_FAIL'):
            if o.t - self.phase_t < a.flat_s:
                return Cmd(), RUNNING
            self.freeze_map = False
            if self.phase == 'FLAT':
                self.outcome = 'CROSSED'
                self.say(o.t, 'AI gait left, flat gait: stairs crossed')
                return Cmd(), DONE
            self.outcome, self.reason = 'STOPPED', self.why
            return Cmd(), FAILED
        return Cmd(), FAILED


@dataclass
class ExecParams:
    plan: PlanParams = field(default_factory=PlanParams)
    steps: StepParams = field(default_factory=StepParams)
    look_s: float = 2.0              # wait this long for an unseen next tile (was 3.0)
    # ... not counting while the tile map is frozen (TileMap.map_frozen_since, set by the
    # caller), for at most this long
    look_frozen_max_s: float = 20.0
    # 14 Nov: a CROSS onto a tile where the plan then turns (course 2: onto the ladder, turn
    # left on it) lines up this far towards the turn side before the crossing, and the turn
    # there keeps it (the robot's corners stay ~3 cm inside a 0.935 m tile while it turns).
    turn_side_offset: float = 0.08
    # ... and before the CROSS onto it (0: off). 14 Nov L4q: the terrain node takes its own
    # lane once rugged anyway; off = as before 14 Nov, the turn on the module does the shift.
    cross_side_offset: float = 0.0
    # ... and the terrain node's lane before that CROSS moved this far towards the turn side
    # (its align.lane_bias; it picks the lane with the best footing, now preferring that side
    # among near-equal ones). 14 Nov: on course 2 it lined up 8-12 cm right of the ladder's
    # middle before the left turn on it.
    cross_lane_bias: float = 0.15    # (0.08 until 14 Nov L4x: lane only -4 cm, footing won)
    suspect_blocked: float = 0.1     # an unseen edge with this share of wall in view is suspect
    # 22 Nov (sim_random curtains seeds 3 / 10, robot V15): the plan walked into a suspect edge
    # (still unseen after the LOOK and the curtain photo: a wall in the lidar's near blind ring
    # ahead) and into the wall. Before that walk: step back this far (StandBack) and LOOK once
    # more (look_s, a frozen map waited for as the LOOK); still unseen and no curtain in a photo
    # from there: a wall, not fixed (a later read reopens it). 0: walk on as before.
    suspect_back_m: float = 0.25
    # 22 Nov (sim_random35 seeds 3, 4, 12): the same step from the same tile and heading more
    # than this often in one goal, nothing new on the map between: a loop, the goal given up.
    loop_max: int = 3
    # An edge between a low floor tile and a module refused by the terrain node: closed only
    # after this many refusals (others: after 2-3; 22 Nov sim_random35 seed 6).
    low_block_max: int = 5
    max_blind: int = 2               # steps in a row into tiles still unseen before giving up
    tile_hysteresis: float = 0.15    # tiles: keep the planned tile unless this far past its edge
    retries: int = 1                 # a failed routine is retried this often
    # The only way on, blocked a third time right after a push through that went at least
    # this far (m; the push is at most 0.40): one more push before the edge is closed.
    second_push_min: float = 0.30
    rugged_bridge: int = 2           # flat tiles between two modules walked in the rugged gait
    # Goal mode, the goal tile: stopped at a wall further than this from its centre, push in
    # once (Cross.goal_reach; 16 Nov: L5j / L5k 'arrived' with the body on the tile's edge).
    goal_reach: float = 0.30
    rugged_carry: float = 0.8        # WALK walk-on in the rugged gait (m per m/s): 8-16 cm at
    #                                  0.15 m/s after a stop (ladder_4/5/6), ~2 cm in flat
    max_steps: int = 30              # steps for one goal before giving up on it (a loop guard)
    # Over one module then a turn on it (course 2's ladder): turn at the flat tile's centre
    # first and cross sideways (SideCross), never turning on the slots. Off by default (14 Nov:
    # not yet run on the robot); tile_executor parameter side_cross.
    side_cross: bool = False
    side: SideParams = field(default_factory=SideParams)
    # 19 Nov, the user: over an identified ladder (either slot case) and round the turn after
    # it in one curve (arc.py, ArcCross) instead of SideCross / the turn on the module. Off by
    # default (not yet run on the robot); tile_executor parameter ladder_arc.
    ladder_arc: bool = False
    # 21 Nov (the user, course 2: the slopes (1, 0) before the ladder (1, 1), then a left turn):
    # the arc also from a module tile in front of the ladder (not a ladder, not stairs), from
    # the rugged hold there (tile_executor arc_from_module). On by default since 21 Nov (the
    # user, after V59's arc from the slopes: "always use the arcing by default").
    arc_from_module: bool = True
    arc: ArcParams = field(default_factory=ArcParams)
    # 20 Nov V14/V15/V17 (course 2: a ramp tile before the ladder, then a turn on the ladder):
    # the arc and SideCross started from a flat tile only, so the robot crossed onto the ladder
    # and turned on the slats (V14 roll -55 deg, FAST-LIO lost in V15 and V17). With this on,
    # SideCross also starts from a module tile the robot stands on in the rugged gait, onto an
    # identified ladder (side_cases), turning there with the module turn. OFF by default: in
    # the simulator (tools/sim_course2_ramp.py) the sidestep down off the ramp onto the slats
    # tilted the body 30 deg (sideways, the 0.37 m width takes the ~20 cm drop) and stopped
    # the run; ladder_step_off below crossed the same course every time.
    side_from_module: bool = False
    # If the robot stands on an identified ladder with a 90 deg turn next: no turn on the
    # slats. It sidesteps off towards the turn side onto the next tile, heading kept (SideOff:
    # the ladder's top is level with the floor there), and plans from there. On by default.
    ladder_step_off: bool = True
    # 22 Nov, the roller (docs/PLAN_roller.md; module_kind roller_detect, off by default): how a
    # tile identified as a roller is crossed. 'forward': CROSS straight over it in the rugged
    # gait, never a turn on it (the default); 'side_in': SideCross (turn parallel to the pipe
    # on the tile before, sideways over it, straight off forward); 'side_off': CROSS forward
    # over it, then SideOff towards the turn instead of turning on it. Never the AI gait.
    # Without a roller on the map: no change. tile_executor parameter roller_strategy.
    roller_strategy: str = 'forward'
    # ... and the terrain node's forward speed (m/s) while a CROSS goes over a roller tile (its
    # crossing.straight_speed, and its cap crossing.max_vx raised to it), instead of the usual
    # 0.15 m/s. 22 Nov R6b: at 0.15 m/s the front feet stalled against the pipe (24-26 cm, round)
    # and the robot slid 25 cm sideways off it; driven by hand over it at 0.25-0.6 m/s (RB2, RB3)
    # it got over every time. 0: as any module. Not scaled by terrain_speed. tile_executor
    # parameter roller_speed. roller_speed_all_modules (a lab test while the roller is not
    # identified yet): on every module CROSS.
    roller_speed: float = 0.45
    roller_speed_all_modules: bool = False
    # ... with roller_dash (22 Nov, after R6e stalled at 0.45 m/s walking onto the pipe), not
    # at roller_speed all the way: on at the usual terrain speed until the front feet are
    # roller_dash_gap (m) from the pipe, still roller_dash_pause (s), then roller_speed for the
    # rest of the crossing (the terrain node's crossing.dash; roller_crossing below). Off:
    # roller_speed all the way, as R6c / R6e. tile_executor parameters of the same names.
    roller_dash: bool = True
    roller_dash_gap: float = 0.10
    roller_dash_pause: float = 1.0
    # ... and where that fast crossing ends at the latest: the body's centre this far (m) past
    # the far edge of the CROSS's last tile, still CROSSING or EXIT_CONFIRM: stop and hold the
    # rugged gait there (Cross.fast_cap). 22 Nov R6c: a slip jolt on the pipe dropped the
    # odometry 15 cm, the flat floor beyond read 10 cm off level, and the node crossed on at
    # 0.35 m/s until it took the floor for a new level, 1.53 m past the roller tile's centre
    # (a tile past the goal). The rear feet clear a pipe on the tile ~0.3 m past its far edge.
    # 0: off. tile_executor parameter roller_overrun.
    roller_overrun: float = 0.45
    # 22 Nov, the user: from a low flat tile onto a ladder, the crossing speed this many times the
    # usual one (Executor.cross_speed_scale). 1.0: off.
    ladder_from_low_x: float = 1.5
    # 22 Nov F10: walking straight back off a ladder (BackOff, the last resort) at most this
    # fast (m/s); off it forward at twice this
    ladder_back_speed: float = 0.08
    # 22 Nov F13 / the user: a crossing to stop on a ladder, held more than this (m) short of its
    # centre, goes on onto it at ladder_push_speed (the low-tile-to-ladder speed: the usual
    # 0.24 m/s crossing x ladder_from_low_x 1.5), never the slow push. 0: off.
    # 22 Nov F16 / the user: always sideways onto a ladder (SideCross) and sideways off it
    # (SideOff), straight over too; no arc, no head-on crossing onto a ladder
    ladder_side_always: bool = False    # (tiles.launch.py ladder_side_always: on by default)
    ladder_fast_low_only: bool = False  # True: ladder_from_low_x only from a low tile (as before)
    ladder_centre_lane: bool = True     # the terrain node's centre lane onto a ladder (F14)
    # 22 Nov F26 (the user): the centre lane for every CROSS (the node's lane search put the
    # crossing onto the high flat tile (1, 0), read 'ramps', 20 cm right of the centre).
    # False: only onto a ladder or a flat tile (ladder_centre_lane), as before.
    centre_lane_all: bool = True
    ladder_centre_reach: float = 0.15
    ladder_centre_off: float = 0.20     # SideOff / off a ladder: centred within this (m) first
    ladder_late_stop: float = 0.10      # a room stop asked this far past a ladder's centre: off
    ladder_level_deg: float = 5.0       # ahead of a ladder's centre and this level: back to it
    ladder_push_speed: float = 0.36
    curtain_checks: bool = False     # a curtain detector answers (tile_executor / simulators)
    # Stairs looks (Mission, 13 Nov L1b): stairs are only recognised square on, 0.3-2 m away;
    # from the side they read as a module or a blocked tile, and exploring never goes back.
    # Before giving up, face each such tile from a flat neighbour and hold still look_s.
    stairs_looks: bool = False
    # s still, facing it: the votes need 3 views; /stairs_status runs at ~10 Hz (14 Nov bags),
    # the map needs ~1 s to fill in after the turn. Was 4.0 (written for ~1 Hz).
    stairs_look_s: float = 2.0
    max_stairs_looks: int = 12
    # Looks wait for nearby unseen tiles (seen head-on along the way, they need no look), and
    # blocked tiles go before modules (13 Nov, 50 random courses: 124 looks found stairs twice;
    # all 8 went on modules before the stairs tile was seen; +5: looks 54 -> 42, same results).
    stairs_look_offset: float = 5.0
    stairs_look_uneven: float = 2.0  # added for a module (blocked tiles first)
    stairs_relook_cost: float = 15.0  # a second look at a tile already looked at (once)
    # Room photos (Mission, 16 Nov, the scene teammate): a room (rooms.py: three walls, one
    # way in) gets three photos from the tile it opens to (a module too, rugged gait): facing its
    # back wall, then room_side_deg left and right, still room_photo_s each (/scene/trigger).
    room_looks: bool = True
    room_photo_s: float = 1.0
    # 19 Nov, the user: was 45; V1/V2's side views at 45 deg mostly saw outside the room (from
    # the way in, the room's walls are ~17-40 deg off the centre view).
    room_side_deg: float = 30.0
    # Off the photo tile's centre by more than this: the first view's turn centres first (was
    # 0.15; 20 Nov, the user: centred unless already within 5 cm).
    room_centre_m: float = 0.05
    # 20 Nov M8, the user: a scene room's props read as a bumpy module ('blocks'); the robot
    # crossed into it before its walls read and, once stood on, it was terrain, not a room: no
    # photos. Before a CROSS from flat floor into an unvisited bumpy tile not identified as a
    # ladder or ramps, stand in its way in, facing it, up to this long so its walls can read;
    # if it reads as a room (candidate), the mission waits there for it and takes the photos
    # from the way in instead of going in (M8: the three walls read 1.4 s after the CROSS
    # began). 0: off (the default here; tile_executor's room_door_look_s, 3.0 by default, sets
    # it on the robot).
    room_door_look_s: float = 0.0
    # After the arc: turn to an edge of its end tile the map has not read, stand still this
    # long (20 Nov V31, the user: the room beside the arc's end tile was behind the robot).
    # 0: off.
    look_back_s: float = 2.5
    # 21 Nov V49: after the arc (and after SideCross / SideOff / BackOff ending on a module) the
    # next look or turn waits until the body is calm, at most this long (SettleWait). 0: off.
    settle_s: float = 2.0
    # ... and that turn (a module tile) centres at most this far in one go, else on the spot
    # (TurnParams.centre_max_module; 21 Nov V51: a -46 cm centring after a FAST-LIO jump).
    module_centre_max: float = 0.20
    # The robot-down watch (DownWatch, Mission.step); its tilt_deg 0: off.
    down: DownParams = field(default_factory=DownParams)
    # 20 Nov (the user; courses so far one way only): at a junction (a tile with two or more
    # unread ways into tiles not visited), before the next explore goal, turn to each side and
    # stand still look_back_s, so the choice sees walls, rooms, the exit (Mission). Off here
    # (tests, simulators); tile_executor's junction_look (default on) sets it on the robot.
    junction_look: bool = False
    # 'explore exit': out of the maze, or the next goal outside the course, with unseen tiles
    # still reachable inside the course (the arena, below): go back in and finish them first,
    # then exit (Mission). Off here; tile_executor's finish_inside (default on) sets it.
    finish_inside: bool = False
    # Exploring, nothing unseen left: stairs found but never climbed (both ends seen another
    # way, so no explore goal went over them) are climbed once (Mission._climb_found_stairs;
    # 21 Nov). tile_executor's climb_found_stairs (default on) sets it on the robot.
    climb_found_stairs: bool = True
    # A turn on flat ground with the terrain node still crossing: the crossing ends first (the
    # flat gait), for at most this long (21 Nov V41, Executor._turn_on_flat_next).
    turn_flat_wait_s: float = 8.0
    # Straight over an identified ladder with its far edge not read: centre, then stand still
    # this long for it (21 Nov V45, Executor._ladder_far_look). 0: off.
    ladder_look_s: float = 3.0
    # 22 Nov, the user (rooms beside a ladder were only found after crossing it, simulator and
    # course 2 bags): before going onto an identified ladder with its far edge or a side not
    # read, the ladder look (Executor._ladder_peek, instead of the far-edge look above): to the
    # furthest point of the tile before it that still leaves room to turn (the body's centre
    # ladder_peek_clear from the ladder's near edge), still ladder_peek_s; a side still not
    # read: ladder_peek_deg towards it, still ladder_peek_s, each side, then square again. It
    # only reads the map (the room finder, the far edge): no photos.
    ladder_peek: bool = True
    ladder_peek_s: float = 2.5
    ladder_peek_deg: float = 45.0
    ladder_peek_clear: float = 0.42   # the turning body sweeps 0.36 m round its centre
    ladder_peek_fwd: float = 0.07     # 22 Nov, the user: this much further before the 45 deg looks
    # ... and a turn at a ladder with a possible room on its other side (that edge not a wall):
    # no arc, the turn on the higher of the tile before the ladder (SideCross) and the one
    # beside it the route goes on to (CROSS, then SideOff and the turn there): a terrain tile
    # or high flat tile over a flat tile low_tile_drop (m) or more below the other (the low
    # floor); even: the tile before. Off: the arc / SideCross / SideOff as before.
    ladder_turn_by_level: bool = True
    low_tile_drop: float = 0.07
    # Room photos from a way in identified as a ladder (turns on the slats for the views). On by
    # default (21 Nov, the user: a room missed costs more, and the identifier calls props a
    # ladder at times); off: no photos from a ladder (tile_executor's room_photos_on_ladder).
    room_photos_on_ladder: bool = True
    arena: Tuple[int, int] = (0, 0)  # the course in tiles, either way round; (0, 0): no limit
    # 22 Nov review, the time budget (Mission._deadline): after deadline_s of mission time no
    # more exploring; the room photos with a way in planned within deadline_room_cost, then the
    # way out (a known exit, the exit curtain named by hand, or the exit search). 0: off.
    deadline_s: float = 0.0
    deadline_room_cost: float = 8.0
    # 'nothing left right after a map change: wait 3 s and plan again' at most this often in a
    # run (a map that kept changing outside the arena looped there), and explore goals outside
    # the arena (in exit mode) at most this many: further ones skipped.
    map_change_waits: int = 5
    # 22 Nov F12: nothing left within this many s after a stairs climb (the map round the
    # landing cleared): wait for the fresh map, then plan again (once per climb)
    after_climb_map_s: float = 4.0
    # 22 Nov F27 (the user): a stairs tile costs this much for the explore goal (5 for routes),
    # and before a goal over them this side's room candidates and curtains come first. 0: off.
    stairs_explore_cost: float = 40.0
    max_outside_goals: int = 4
    # A forward step with the body this far off the planned heading turns square first (the
    # room look now ends on its last side view, room_side_deg off a tile axis: 18 Nov; 30 deg
    # since 19 Nov, still over this). 0: off.
    square_up_deg: float = 20.0
    # The exit curtain, named by hand until the curtain detector is in (17 Nov, the user):
    # edges ((i, j), (i, j)) kept as walls while exploring; when nothing is left to explore,
    # the robot goes through the first one slowly and stops on the tile beyond (EXITED).
    curtain_last: tuple = ()
    # 14 Nov L4s: course 2's low tile (1, 2) before the stairs reads 'uneven'; the robot stayed
    # in the rugged gait there (slow 3-phase look turn, 22 s). On a tile module_kind identified
    # as flat, with the body level, finish the crossing (flat gait). Only with ladder_detect
    # (16 Nov K4: the old guess, a level dead end after a module, fired on the ladder).
    low_tile_flat: bool = True
    low_tile_level_deg: float = 4.0
    low_tile_level_s: float = 1.0
    low_tile_wait: float = 12.0
    # 21 Nov, the course's low floor (most tiles 13 cm below the start tile): the terrain node
    # took the low floor as the new level only 13-30 s after the robot reached the low tile's
    # centre (bag replay: V24 30 s, K2 20 s, M8 13 s; the walls and the higher tiles around
    # fill a quarter to two fifths of its 0.6 m disc), and the whole low floor read 'uneven'.
    # Standing level (low_tile_level_deg) within level_hint_centre (m, either axis) of the
    # centre of a tile module_kind identified as flat: tell the node
    # (pipeline.level_hint), its relevel then needs ground.relevel_share_hint, not
    # relevel_share. False: as before.
    # (0.35: K2, 20 Nov, stood 0.29-0.30 m off the centre of the low tile before the stairs:
    # with 0.25 the hint was off there and the relevel came 12 s later, bag replay)
    level_hint: bool = True
    level_hint_centre: float = 0.35
    # ... and before planning from such a tile still read 'uneven', wait up to this long (s,
    # once per tile) for the map to read it flat (TileParams.relabel_flat_here): planned from
    # an 'uneven' tile, the way over the ladder beside it was a CROSS onto the slats, not the
    # arc (sim_lowcourse 'side', start high). 0: no wait.
    level_hint_wait: float = 3.0
    # The CROSS onto a goal tile the map reads 'uneven' but module_kind identified as flat
    # (a low flat tile): stop on it, as on a module to stop on (sim_lowcourse 'side', start
    # high: the CROSS to the low tile went on over the ladder beyond, 'crossed the goal (1, 0)
    # (a module: the terrain node does not stop on it)', then back and over again: +108 s).
    stop_on_low_goal: bool = True
    # A CROSS onto a flat goal tile: the terrain node still CROSSING this far (m) past the
    # tile's centre is running on into what lies beyond; stop there (rugged hold). The low
    # floor, start high (sim_lowcourse 'side'): back off the ladder onto the low tile before
    # the start, the start tile (13 cm up) read 'uneven' to the node, which crossed on onto it
    # and stopped at its wall: 'ended on (0, 0)', the way back over again. On level floor the
    # node has gone to EXIT_CONFIRM by the centre. Only where the plan turns or ends there,
    # not with straight on next. 0: off.
    flat_goal_overrun: float = 0.10
    # 21 Nov gait audit (finding 5): a WALK in the flat gait (the terrain node in pass-through:
    # no feet / tilt trigger, no zone) that tilts the body over walk_tilt_deg for walk_tilt_s
    # is on a module the map took for floor (V42: onto the unseen ladder in the flat gait,
    # pitch +35.5 deg): stop, the rugged hold where the robot stands, the tile ahead planned
    # as a module from then on (TileMap.tilt_marked), re-plan: a CROSS. To or from a tile
    # module_kind identified as flat (a low tile, 6-13 cm down: the step pitches the body,
    # 12-13 deg on the robot) only over walk_tilt_low_deg. 0: off.
    walk_tilt_deg: float = 10.0
    walk_tilt_low_deg: float = 20.0
    walk_tilt_s: float = 0.3
    # 22 Nov F21: the ladder swapped for a high flat tile (12 cm up), the map read it 'flat'
    # (the floor level taken from it): a WALK in the flat gait onto the step, the body over
    # at once (SLIP, 42 deg, robot down) while the step detector had seen 'up +12 cm' for
    # 25 s. A WALK in the flat gait, still short of its target tile, with a step up of
    # walk_step_up_min..walk_step_up_max (m) seen on its way (before the target's far half):
    # stop, the rugged hold, the tile with the step planned as a module (a CROSS, at
    # ladder_from_low_x), re-plan. 0: off.
    # 22 Nov F31: on the landing after the stairs (the map round it just cleared) the WALK
    # into the unseen room (4, -1) went on into the wall for 19 s; the step detector read
    # 'wall +36-40 cm at 0.36-0.40 m' all along. A WALK in the flat gait with a wall seen
    # walk_wall_m or nearer, at the next tile edge on the way (within walk_wall_edge of it):
    # stop, that edge a wall (kept for the run), re-plan. 0: off.
    walk_wall_m: float = 0.60
    walk_wall_edge: float = 0.30   # (the landing's walls sit 0.10-0.24 m past the grid edge)
    landing_centre_tol: float = 0.05   # after a climb: back to the landing's centre over this
    walk_step_up_min: float = 0.07
    walk_step_up_max: float = 0.20
    # 22 Nov F1: on the blocks (identified, the robot within module_hold_inside of the tile's
    # centre) with the terrain node FLAT: the rugged hold first (module_hold_settle_s for the
    # gait), never a turn or a walk there in the flat gait. No hold after module_hold_wait_s:
    # on as before. 0: off.
    module_hold_inside: float = 0.35
    module_hold_settle_s: float = 1.5
    module_hold_wait_s: float = 6.0
    centre_before_cross: bool = True  # CROSS: centre on the start tile first (12 Nov, T6b)
    door_max_gap: float = 0.75        # m: openings narrower than this are doorways (CROSS)
    climb: ClimbParams = field(default_factory=ClimbParams)
    # The stairs in the AI gait (AIStairs, 17 Nov) instead of /climb_stairs. Off until the
    # robot's AI mode is unlocked and tried on flat floor (tile_executor stairs_ai).
    stairs_ai: bool = False
    ai: AIStairsParams = field(default_factory=AIStairsParams)
    stairs_tiles: int = 1            # tiles one stairs block covers (course 1: 1, to measure)
    final_centre_tol: float = 0.05   # m: on the goal tile further than this from its centre:
    #                                  walk to the centre (12 Nov: 10-20 cm short after modules)
    curtain: CurtainParams = field(default_factory=CurtainParams)


ROLLER_STRATEGIES = ('forward', 'side_in', 'side_off')     # ExecParams.roller_strategy


def roller_crossing(cr, base: Tuple[float, float], speed: Optional[float], safety_max: float,
                    p: 'ExecParams', scale: float = 1.0, dash: bool = True) -> Optional[str]:
    """
    Set the terrain node's crossing parameters `cr` for this tick; a line to log if changed.

    speed: Executor.roller_speed_now (None: the usual crossing, base = (straight_speed,
    max_vx) as the node started). With p.roller_dash the usual speed up to the pipe, then the
    dash at `speed` (crossing.dash); without it, `speed` all the way. tile_executor and the
    simulators both call this.
    """
    cap = (base[1] if speed is None else min(max(speed, base[1]), safety_max))
    if speed is None and scale != 1.0:
        # (Executor.cross_speed_scale: from a low flat tile onto a ladder, 22 Nov the user)
        fast = min(base[0] * scale, safety_max)
        want = (fast, min(max(base[1], fast), safety_max), False, cr.dash_speed, cr.dash_gap,
                cr.dash_pause)
    elif speed is None:
        want = (base[0], cap, False, cr.dash_speed, cr.dash_gap, cr.dash_pause)
    elif p.roller_dash and dash:
        want = (base[0], cap, True, min(speed, safety_max), p.roller_dash_gap,
                p.roller_dash_pause)
    else:
        want = (min(speed, safety_max), cap, False, cr.dash_speed, cr.dash_gap, cr.dash_pause)
    now = (cr.straight_speed, cr.max_vx, cr.dash, cr.dash_speed, cr.dash_gap, cr.dash_pause)
    if now == want:
        return None
    (cr.straight_speed, cr.max_vx, cr.dash, cr.dash_speed, cr.dash_gap, cr.dash_pause) = want
    if speed is None and scale != 1.0:
        return (f'terrain node: crossing at {want[0]:.2f} m/s (cap {want[1]:.2f}), x{scale:.1f}: '
                'from flat ground onto terrain, or onto a ladder')
    if speed is None:
        return f'terrain node: crossing at {want[0]:.2f} m/s (cap {want[1]:.2f}), as usual'
    if want[2]:
        return (f'terrain node: over the roller at {want[0]:.2f} m/s to {100 * want[4]:.0f} cm '
                f'before the pipe, still {want[5]:.1f} s, then {want[3]:.2f} m/s (cap '
                f'{want[1]:.2f})')
    return f'terrain node: crossing at {want[0]:.2f} m/s (cap {want[1]:.2f}) over the roller'


class Executor:
    def __init__(self, tm: TileMap, start: Tile, heading: int, goal: Tile,
                 p: Optional[ExecParams] = None, use_terrain_node: bool = True,
                 blind: int = 0, keep_rugged: bool = False, face: Optional[int] = None,
                 face_why: str = 'curtain check'):
        self.tm = tm
        self.tile, self.heading = start, heading
        self.start_tile = start                  # (_ground_flat: unknown + visited, before a map)
        self.start_checked = False               # _keep_on_module_start done
        self.walk_tilt_since: Optional[float] = None   # WALK tilted since (_walk_tilt_stop)
        self.goal = goal
        self.final_goal = False      # the mission's own goal (goal mode), not an explore leg
        self.stop_on_goal = False    # the goal is a module to stop on (the mission's room photos)
        self.p = p or ExecParams()
        self.use_terrain_node = use_terrain_node
        if self.p.side_cross and not self.p.plan.side_turns:
            self.p = replace(self.p, plan=replace(self.p.plan, side_turns=True,
                                                  side_min_gap=self.p.side.min_gap,
                                                  side_cases=self.p.side.cases,
                                                  side_from_module=self.p.side_from_module))
        rs, rs_note = self.p.roller_strategy, None
        if rs not in ROLLER_STRATEGIES:
            rs_note = (f'[EXEC] roller_strategy {rs!r} is not one of '
                       f'{", ".join(ROLLER_STRATEGIES)}: forward')
            rs = 'forward'
        if rs != self.p.roller_strategy or rs != self.p.plan.roller_strategy:
            plan_p = replace(self.p.plan, roller_strategy=rs)
            if rs == 'side_in':     # (the planner's SideCross checks as the executor's)
                plan_p = replace(plan_p, side_min_gap=self.p.side.min_gap,
                                 side_from_module=self.p.side_from_module)
            self.p = replace(self.p, roller_strategy=rs, plan=plan_p)
        self.routine: Optional[Routine] = None
        self.after: Optional[Step] = None        # where the robot is when the routine is done
        self.look_since: Optional[float] = None
        self.kind_wait = None                    # (tile, since): waiting for a module kind
        self.face_wait = None                    # (tile, since): looking before a CROSS
        self.door_wait = None                    # (tile, since): a room? before a CROSS
        self.stand_at = None                     # (tile, since): standing before entering it
        self.turn_toward = None                  # tile the plan's turn is for (_cut_turn)
        self.push_next = False                   # the next CROSS pushes through (only way on)
        self.last_push = (None, 0.0)             # (edge key, metres) of the last push through
        self.failures = 0
        self.status = RUNNING
        self.log: List[str] = [rs_note] if rs_note else []
        self.done_steps: List[str] = []
        self.fail_reason = ''                    # 'blind', 'no way', 'routine'
        self.blind = blind                       # steps in a row into unseen tiles (carried
        #                                          over from the previous goal when exploring)
        self.keep_rugged = keep_rugged           # the terrain node's keep_rugged (see above)
        self.checked_at = None                   # (tile, heading) of the last curtain check
        self.look_checked = set()                # edges photographed after a failed LOOK
        self.loop_seen = {}                      # (tile, heading, step) -> (n, map counts)
        self.crossed = set()                     # tiles the last CROSS went over
        self.clear_request = False               # the caller clears the height map round the
        self.stuck_since = None                  # robot (phantom obstacles, see step())
        # The caller resets the terrain node to FLAT (flat gait) when this is set: the robot is
        # on flat ground but the node still thinks it is crossing (12 Nov: held at a wall it
        # stopped the robot 10-20 cm short and aborted 10 s after 'arrived').
        self.finish_request = False
        self.turn_flat_since = None      # since when a turn on flat ground waits for the flat gait
        self.ladder_look = None          # (edge, since): the far edge of a ladder ahead, looked at
        self.ladder_peek = None          # the ladder look under way (_ladder_peek), a dict
        self.peek_routine = None         # ... its own walk / turn (no loop guard on them)
        self.hold_request = False                # rugged hold before a turn on a module
        self.hold_tile: Optional[Tile] = None    # ... asked on this tile
        self.keep_release: Optional[bool] = None   # keep_rugged once the node crosses again
        self.lane_bias = 0.0             # m (+ left) for the terrain node's lane choice (CROSS)
        self.level_hint = False          # for the terrain node: level on a flat tile (21 Nov)
        self.last_finish = -math.inf
        self.last_odom_note = -math.inf          # 'odometry jumping: no flat gait' said then
        self.finish_since: Optional[float] = None
        self.centred_final = False               # the last walk to the goal's centre is done
        self.regrid_request = False              # the caller re-fits the grid (after stairs)
        self.after_side = False                  # the last step was SideCross (no centring)
        self.arc_refused = set()                 # (flat tile, ladder): an arc failed there
        self.round_warned = None                 # a turn on this ladder was logged (tile / pair)
        self.unknown_rugged = None               # tile: rugged kept there, not mapped yet
        self.module_hold = None                  # [tile, t asked, t held]: _module_gait_wait
        self.climb_from: Optional[Tile] = None
        self.climb_tiles: List[Tile] = []
        self.last_clear = -math.inf
        self.steps = 0
        self.face = face                         # at the goal, turn to this heading (a wall
        #                                          to check for a curtain, Mission)
        self.face_why = face_why
        # The mission's curtain rules (21 Nov, the YOLO model): key -> (near, far) or None
        # (Mission._curtain_sides), what a curtain found does (Mission._curtain_found), and the
        # wall this executor goes to face (a targeted check). None: as before 21 Nov.
        self.curtain_sides = None
        self.curtain_found = None
        self.curtain_target = None
        self.target_asked = False
        self.stood_back = False
        self.curtain_hold_until = -math.inf    # after a curtain: no step before this
        self.curtain_rugged = None    # [edge, t asked, t held]: the rugged hold before a curtain

    def say(self, t: float, text: str):
        self.log.append(f'{t:7.2f} [EXEC] {text}')

    def update_map(self, cls: ClassGrid, t: float, robot_xy) -> List[str]:
        return self.tm.update(cls, t, robot_xy)

    def _low_by_module(self, a: Tile, b: Tile) -> bool:
        """Tell whether one of a, b is a low floor tile and the other a module (not stairs)."""
        def module(t):
            m = self.tm.module(t)
            return (t not in self.tm.stairs and (m is None or m[0] not in ('flat', 'stairs'))
                    and self.tm.tile(t).kind in ('uneven', 'blocked'))
        # (once read low, kept: 22 Nov sim_random35 seed 7, the low tile (0, 1) read flat again
        # under the robot, TileParams.relabel_flat_here, and the push went on)
        seen = self.tm.__dict__.get('low_seen', set())

        def low(t):
            return self._low_flat(t) or (t in seen and (self.tm.module(t) or ('',))[0] == 'flat')
        return (low(a) and module(b)) or (low(b) and module(a))

    def _low_flat(self, t) -> bool:
        """Tell whether tile t reads 'uneven' on the map but module_kind says flat."""
        m = self.tm.module(t)
        low = m is not None and m[0] == 'flat' and self.tm.tile(t).kind == 'uneven'
        if low:
            self.tm.__dict__.setdefault('low_seen', set()).add(t)    # (_low_by_module)
        return low

    def _update_level_hint(self, o: ExecObs):
        """Set level_hint (for the terrain node): level, near the centre of a flat tile."""
        p, g = self.p, self.tm.grid
        hint = False
        if p.level_hint and self.use_terrain_node and g is not None and not self.climbing \
                and o.tilt_deg is not None and o.tilt_deg < p.low_tile_level_deg:
            loc = g.to_local((o.x, o.y))
            t = (int(math.floor(loc[0] + 0.5)), int(math.floor(loc[1] + 0.5)))
            m = self.tm.module(t)
            off = max(abs(loc[0] - t[0]), abs(loc[1] - t[1])) * g.size
            hint = bool(m is not None and m[0] == 'flat' and off <= p.level_hint_centre)
        self.level_hint = hint

    def _low_relabel_wait(self, o: ExecObs) -> bool:
        """Hold still (True) a moment on a low flat tile still read 'uneven' (level_hint)."""
        p = self.p
        if p.level_hint_wait <= 0.0 or not self.level_hint or not self._low_flat(self.tile):
            return False
        done = self.tm.__dict__.setdefault('relabel_waited', {})
        t0 = done.setdefault(self.tile, o.t)
        if o.t - t0 >= p.level_hint_wait:
            if t0 > -1e9:
                done[self.tile] = -math.inf      # once per tile
                self.say(o.t, f'{self.tile}: still read uneven after {p.level_hint_wait:.0f} s '
                              'level on it: planned as a module')
            return False
        if o.t == t0:
            self.say(o.t, f'{self.tile}: identified flat, read uneven (a low floor?): waiting up '
                          f'to {p.level_hint_wait:.0f} s for the map to read it flat')
        return True

    def _low_tile(self, o: ExecObs) -> bool:
        """
        On a tile mapped 'uneven' that module_kind identified as flat, body level: flat gait.

        Course 2's low tile before the stairs reads 'uneven' (14 Nov L4s: rugged gait there, a
        slow 22 s turn). The flat gait only when the identifier knows the tile is flat
        (ladder_detect); the old guess (a level dead end reached from a module) went to the
        flat gait on the ladder (16 Nov K4: its top is level with the floor) and is gone.
        True while waiting for the terrain node to go FLAT (the robot holds still).
        """
        p = self.p
        done = getattr(self.tm, 'low_tile_done', None)
        if done is None:
            done = self.tm.low_tile_done = set()
        m = self.tm.module(self.tile)
        if (not p.low_tile_flat or not self.use_terrain_node or self.tile in done
                or o.node_state not in ('CROSSING', 'EXIT_CONFIRM', 'RUGGED_HOLD')
                or self.tm.tile(self.tile).kind != 'uneven'
                or m is None or m[0] != 'flat' or self.keep_rugged
                or self._high_flat(self.tile)):
            self.low_since = None
            return False
        t0 = getattr(self, 'low_t0', None)
        if t0 is None or t0[0] != self.tile:
            self.low_t0, self.low_since = (self.tile, o.t), None
            t0 = self.low_t0
        level = o.tilt_deg is not None and o.tilt_deg < p.low_tile_level_deg
        if not level and getattr(self, 'low_since', None) is None:
            if o.t - t0[1] > 1.5:
                done.add(self.tile)
                self.tm.__dict__.setdefault('low_not_level', set()).add(self.tile)
                self.say(o.t, f'{self.tile}: not level, stays in the rugged gait')
                return False
            return True
        if level and self.low_since is None:
            self.low_since = o.t
        if o.t - self.low_since < p.low_tile_level_s:
            return True
        if o.t - t0[1] > p.low_tile_wait:
            done.add(self.tile)
            self.say(o.t, f'{self.tile}: the terrain node did not go FLAT, rugged gait kept')
            return False
        self._ask_finish(o, f'{self.tile}: identified as flat, body level')
        return True

    def _note_stairs_middle(self, o: ExecObs):
        """Keep the stairs' middle (a point in odom) read while square to a grid heading."""
        if o.stairs_centre is None:
            return
        g = self.tm.grid
        h = int(round(math.degrees(wrap(o.yaw - g.yaw)) / 90.0)) % 4
        if abs(wrap(o.yaw - grid_heading(g, h))) > math.radians(4.0):
            return
        off = max(-self.p.climb.stairs_centre_max, min(self.p.climb.stairs_centre_max,
                                                       o.stairs_centre))
        self.tm.stairs_mid = (self.tile, h, (o.x - math.sin(o.yaw) * off,
                                             o.y + math.cos(o.yaw) * off), off)

    def _turn_point(self, tile: Tile, yaw_now: float, yaw_to: float, on_module: bool,
                    heading: Optional[int] = None):
        """
        Where a turn on `tile` centres: on a module, turn_side_offset towards the turn side.

        14 Nov L4p: the line-up towards the turn before crossing onto the ladder was undone by
        the terrain node (its own lane once rugged); the turn's own centring puts it back. On a
        flat tile: the tile centre.
        """
        cx, cy = self.tm.grid.centre(tile)
        d = wrap(yaw_to - yaw_now)
        if not on_module or self.p.turn_side_offset <= 0 or abs(d) < math.radians(45):
            return (float(cx), float(cy))
        if heading is not None:
            # Only on the first module after flat ground (the tile behind the robot flat:
            # course 2's ladder), never towards the stairs (14 Nov: on (1, 2), the tile before
            # the stairs, reached from module (1, 1), it kept hitting the walls).
            du, dv, _ = DIRS[heading]
            ahead = (tile[0] + du, tile[1] + dv)
            g = self.tm.grid
            back = int(round(math.degrees(wrap(yaw_now - g.yaw)) / 90.0)) % 4
            bu, bv, _ = DIRS[back]
            behind = (tile[0] - bu, tile[1] - bv)
            bi = self.tm.tile(behind)
            flat_behind = bi.kind == 'flat' or (bi.kind == 'unknown' and bi.visited)
            # (14 Nov L4s: the start tile is 'unknown' on the map, never seen from outside,
            # so the offset never applied on the ladder.)
            if ahead in self.tm.stairs or not flat_behind:
                return (float(cx), float(cy))
        off = math.copysign(self.p.turn_side_offset, d)
        return (float(cx) - math.sin(yaw_now) * off, float(cy) + math.cos(yaw_now) * off)

    def _cross(self, last: Step, first: Step, side: int = 0) -> Routine:
        g = self.tm.grid
        e = self.tm.edge(self.tile, first.tile)
        # A doorway is an opening narrower than the tile: the sidestep to its middle when the
        # node holds the robot short of it (Cross) would otherwise pull the robot off the
        # node's lane to the middle of a fully open edge (17 Nov C6, 684.3-685.1 s: 9 cm).
        door = (e.gap_xy if e.state in ('open', 'curtain') and e.gap < self.p.door_max_gap
                else None)
        c = Cross(tuple(g.centre(last.tile)), grid_heading(g, last.heading),
                  WalkParams(**vars(self.p.steps.walk)), door_xy=door)
        if side:
            # The plan turns on `last.tile` next: line up towards that side now, and keep it
            # for the turn there (left +, in the crossing's direction).
            off = side * self.p.cross_side_offset
            c.pre_lat = off
            yaw = grid_heading(g, last.heading)
            cx, cy = g.centre(last.tile)
            self.turn_centre = (last.tile, (float(cx) - math.sin(yaw) * off,
                                            float(cy) + math.cos(yaw) * off))
        # (Walked before: the node held there is pushed through in pass-through; not from a low
        # floor tile onto a module or back: 22 Nov sim_random35 seed 7, back up from the low tile
        # (0, 1) onto the wedges (1, 1), the push in pass-through rolled the body to -30 deg and
        # the node aborted. The step up is what the node refuses, not a phantom wall.)
        # (23 Nov layout 1555: held at the roller's pipe after a 13 cm step, the push in
        # pass-through for 'a way walked before' went over both and pitched the body 37 deg:
        # never with a roller or a low / high tile on the crossing's line)
        c.curtain = e.state == 'curtain' or (
            edge_key(self.tile, first.tile) in self.tm.passed
            and not self._low_by_module(self.tile, first.tile)
            and not self._roller_or_step_on(self.tile, last.tile))
        if self.p.centre_before_cross:
            c.start_xy = tuple(g.centre(self.tile))
        c.curtain_speed = self.p.curtain.speed
        c.tile_size = float(g.size)
        ck = edge_key(self.tile, first.tile)
        if e.state == 'curtain' and ck in self.tm.camera_curtains:
            # 23 Nov curtain review (R0): through a curtain the camera found as a CROSS (every
            # curtain step after the rugged hold, terrain either side) had no proof: a wall the
            # camera took for one was pushed 90 s a try, for ever (sim_curtain_course
            # false_wall: RUNNING at 900 s, 15 700 bumps). Proved by the distance made good.
            c.curtain_key, c.curtain_cp = ck, self.p.curtain
            c.curtain_from = tuple(float(v) for v in g.centre(self.tile))
        return c

    def _side_case(self, first) -> Optional[str]:
        """
        Say whether SideCross may go onto the tile ahead, and as which ladder case.

        '' (any module: side.cases empty), ' (ladder case C/D)' if the tile ahead is an
        identified ladder met as an allowed case, else None (no SideCross).
        """
        cases = self.p.side.cases
        if not cases:
            return ''
        from .module_kind import ladder_case
        m = self.tm.module(first.tile)
        if m is None or m[0] != 'ladder':
            return None
        c = ladder_case(m[1], first.heading)
        return f' (ladder case {c})' if c is not None and c in cases else None

    def _roller_side_case(self, first) -> Optional[str]:
        """
        Say whether SideCross may go onto the roller ahead ('side_in'), and how it meets it.

        A tile identified as a roller (is_roller): ' (roller, axis u, at 0.33)' if
        roller_strategy is 'side_in' and the route enters across the pipe (module_kind
        roller_case 'C', as the ladder's case C: the pipe's axis plays the slots), else None
        (no SideCross onto a roller: 'forward' / 'side_off', or along the pipe).
        """
        from .module_kind import roller_case
        if self.p.roller_strategy != 'side_in':
            return None
        m = self.tm.module(first.tile)
        axis = m[1] if m is not None and m[0] == 'roller' else None
        if roller_case(axis, first.heading) != 'C':
            return None
        at = self.tm.roller_at.get(first.tile)
        return f' (roller, axis {axis}' + (f', at {at:.2f}' if at is not None else '') + ')'

    def _door_look(self, o: ExecObs, first: Step, here: str) -> bool:
        """
        Stand in a bumpy tile's way in before crossing into it, in case it is a room.

        True while waiting (the caller holds still). The mission ends the wait early when the
        tile reads as a room or a room candidate (Mission.step: door_wait), and then takes the
        photos from here; after the wait the CROSS goes ahead, once per tile.
        """
        s = self.p.room_door_look_s
        if s > 0 and self.p.room_looks and first.action == 'forward' and first.kind == 'flat':
            return self._dead_end_look(o, first, s)
        if (s <= 0 or not self.p.room_looks or first.action != 'forward'
                or first.kind != 'uneven' or here != 'flat'):
            return False
        t = first.tile
        info = self.tm.tiles.get(t)
        mod = self.tm.module(t)
        looked = self.tm.__dict__.setdefault('door_looked', set())
        if (t in looked or (info is not None and info.visited) or t in self.tm.stairs
                or t in getattr(self.tm, 'rooms', {})
                or (mod is not None and mod[0] in ('ladder', 'ramps', 'stairs', 'flat',
                                                   'roller'))):
            return False
        # 21 Nov review: not a room either when the tile has an open edge besides the way in
        # (a room has three walls: a module on the route), nor from the start tile (its only
        # way out is the course, not a room); 'flat' above: a low tile (V31: 3 s on (1, 2)).
        if self.tile == (0, 0):
            return False
        for du, dv, _ in DIRS:
            n = (t[0] + du, t[1] + dv)
            if n != self.tile and self.tm.edge(t, n).state == 'open':
                return False
        if self.door_wait is None or self.door_wait[0] != t:
            self.door_wait = (t, self._stand_t0(t, o.t))
            self.say(o.t, f'{t} bumpy, not a ladder or ramps: a room full of props? standing '
                          f'in its way in up to {s:.0f} s for its walls')
        if o.t - self.door_wait[1] < s:
            return True
        looked.add(t)
        self.door_wait = None
        self.say(o.t, f'{t}: not a room, CROSS')
        return False

    def _dead_end_look(self, o: ExecObs, first: Step, s: float) -> bool:
        """
        Never step into the explore goal when it reads as a dead end from its way in: a room.

        22 Nov sim_random35 seed 8: the robot came over the stairs to (0, -4), turned to the
        goal (0, -3) and the map read its three walls (a room) 2.6 s before the WALK into it
        began; the room finder holds a room for hold_s (3 s) first, so it was walked into and
        never photographed. The goal was seen by then: nothing to explore inside. Now: stand in
        its way in up to room_door_look_s (the mission takes the photos when it reads as a room
        or a candidate: door_wait), then the goal counts as reached by sight (ARRIVED here),
        not entered. Exploring only (no face, not goal mode's own goal); flat tiles, not the
        start, not visited, three walls read and the way in from here.
        """
        t = first.tile
        # (Not from the start: the tile ahead of the 3-walled start room is the course's way
        # on, a curtain beside it if it reads three walls; sim_random35 seed 10.)
        if t != self.goal or self.face is not None or self.final_goal or (0, 0) in (t, self.tile) \
                or t in self.tm.stairs or self.tm.tile(t).kind != 'flat' \
                or self.tm.tile(t).visited or (self.tm.module(t) or ('flat',))[0] != 'flat':
            return False
        ways = room_ways(self.tm, t)
        walls = [n for n, w in ways if w == 'wall']
        if len(walls) != 3 or any(n == self.tile for n in walls):
            return False
        looked = self.tm.__dict__.setdefault('door_looked', set())
        if t in looked:
            return False
        if self.door_wait is None or self.door_wait[0] != t:
            self.door_wait = (t, self._stand_t0(t, o.t))
            self.say(o.t, f'{t} reads as a dead end (three walls): a room? standing in its way '
                          f'in up to {s:.0f} s, not going in')
        if o.t - self.door_wait[1] < s:
            return True
        looked.add(t)
        self.door_wait = None
        self.status = ARRIVED
        self.say(o.t, f'{t}: seen from its way in {self.tile} (a dead end): not entered, '
                      'arrived by sight')
        return True

    def _cut_turn(self, o: ExecObs):
        """
        End a turn early when what it was for is settled (21 Nov reviews).

        - The stairs look's turn: the stairs are marked and the robot faces them within 10 deg
          (no re-centring: the climb's CENTRE lines up; V31 +5 s, V29 +4 s after [MAP] stairs).
        - A plan turn towards the next tile: the edge into it reads as a wall now (V31: a turn
          towards (0, 1), then 'no way' and the turn back, 8.6 s). The plan is made again from
          the heading reached (a square-up if needed).
        """
        r = self.routine
        if not isinstance(r, Turn) or r.status != RUNNING or r.t0 is None:
            return
        if self.face is not None and self.tile == self.goal and self.face_why == 'stairs look':
            du, dv, _ = DIRS[self.face]
            there = (self.tile[0] + du, self.tile[1] + dv)
            if there in self.tm.stairs and abs(wrap(grid_heading(self.tm.grid, self.face)
                                                    - o.yaw)) < math.radians(10.0):
                r.status = DONE
                self.say(o.t, f'stairs {there} marked, facing them: the turn ends here')
                return
        t = self.turn_toward
        if t is not None:
            k = edge_key(self.tile, t)
            # (Not towards stairs along their axis: their riser reads as a wall on the map but
            # the plan goes through it; 22 Nov sim_random35 seed 11, the turn to the stairs (2, 1)
            # ended at once and was planned again, four times in 0.3 s.)
            if self.tm.edge(self.tile, t).state == 'wall' and k not in self.tm.passed \
                    and from_tile_map(self.tm)[1](self.tile, t) == 'wall':
                r.status = DONE
                self.say(o.t, f'the way to {t} reads as a wall now: the turn ends here, re-plan')

    def _roller_into_room(self, last: Step, nxt: Optional[Step]) -> bool:
        """
        Tell whether a CROSS ending on roller `last` must stop on it, not cross it whole.

        The tile past it (along the crossing) a room or a room candidate (off limits), or the
        plan turning on it next with no wall past it (the node would carry the robot on).
        """
        t = last.tile
        du, dv, _ = DIRS[last.heading]
        beyond = (t[0] + du, t[1] + dv)
        if beyond in getattr(self.tm, 'rooms', {}) \
                or beyond in self.tm.__dict__.get('room_candidates', {}) \
                or beyond in self.tm.__dict__.get('room_off_limits', ()):
            return self.tm.edge(t, beyond).state != 'wall'
        turn = nxt is not None and nxt.tile == t and nxt.action in ('left', 'right')
        return turn and self.tm.edge(t, beyond).state != 'wall'

    def _carried_past(self, last: Step, nxt: Optional[Step], kind, edge) -> str:
        """
        Say why a CROSS ending on module `last` must stop on it ('' if it need not).

        22 Nov, sim_random35 seeds 3 / 12: the plan turned on the module (1, 4) because the
        tile past it, the room (0, 4), is off limits (the planner takes it as a wall), but its
        doorway is open: the terrain node carried the robot over the module into the room every
        time, and back over two modules, for 700 s. And seed 4: a CROSS onto the props
        (-1, -3) went on over the flat tile and the low tile after it to the wall 2.9 m on, the
        same CROSS again and again. So the crossing stops on the module (Cross.stop_on, the
        room photos' stop) when the plan turns there next with a way on past it (an off-limits
        room, or a tile the plan could walk into: the planner's module stop turns, seed 9),
        or when the same CROSS carried the robot past this tile before (overshot).
        Not stairs, not a ladder (no turns on the slats: those keep their own handling).
        """
        t = last.tile
        if not self.use_terrain_node or kind(t) != 'uneven' or t in self.tm.stairs:
            return ''
        du, dv, _ = DIRS[last.heading]
        beyond = (t[0] + du, t[1] + dv)
        into = ((nxt is None and t == self.goal)
                or (nxt is not None and nxt.action == 'forward' and nxt.tile == beyond))
        # (22 Nov F10: the ladder (1, 0) not identified in the kind wait; the look-from-it stop
        # put the robot on its slats, and every way off was a risk: backed off over the slats,
        # down. An unrecognised module is not stopped on to look past it: crossed whole.)
        known = self.tm.module(t) is not None
        if (known and self.face is None and not self.final_goal and kind(beyond) == 'unknown'
                and edge(t, beyond) != 'wall' and into):
            # 22 Nov sim_random35 seed 9: the first goal, the module (1, 0) at the start's exit;
            # the node carried the robot over it into the unseen tile past it, the room (2, 0).
            # sim_extreme ladder_to_room / ladder_props_deadend: over the ladder into the room
            # (2, 2) past it, never photographed. Exploring onto a module (a ladder too: a stop,
            # no turn) with unseen ground past it: stop on it and look first (the LOOK, a room
            # there photographed from the module, BackOff off a ladder).
            return f'{beyond} past it not seen yet (a room?): look from the module first'
        if (known and self.face is None and not self.final_goal and into
                and edge(t, beyond) != 'wall' and not self.tm.tile(beyond).visited
                and kind(beyond) == 'flat'
                and not any(w == 'open' for n, w in room_ways(self.tm, beyond) if n != t)):
            # (seed 9 again: the room (2, 0) past the goal module read flat from the start, its
            # walls not all read yet: no way on known past it, so it may be a room. Flat floor
            # only: modules back to back are crossed as one zone, random course 5. Also with the
            # plan going on into it: sim_extreme ladder_to_room, (2, 2) read flat from (2, 0).)
            return f'{beyond} past it has no way on known (a room?): look from the module first'
        turn = nxt is not None and nxt.tile == t and nxt.action in ('left', 'right')
        if (self.tm.module(t) or ('',))[0] == 'ladder' or self._ladder_at(t):
            if turn:
                # 22 Nov F11: from (2, 0) back onto the ladder (1, 0) to sidestep off it to
                # (1, -1); not stopped on it, the node crossed it whole and on 1.63 m past, behind
                # the start tile. A turn planned on the ladder (SideOff / _step_off: no turn on
                # the slats; the user: standing on it to sidestep off is fine): stop on it.
                return 'a turn planned on the ladder next (sideways off it, no turn on the slats)'
            return ''                       # (no turns on the slats: their own handling)
        if turn and edge(t, beyond) != 'wall':
            if beyond in getattr(kind, 'off_limits', ()):
                return (f'turning there next, the room {beyond} past it is open (the terrain '
                        'node would carry the robot in)')
            if kind(beyond) in self.p.plan.tile_cost:
                return (f'turning there next with a way on to {beyond} past it (the terrain '
                        'node would carry the robot on)')
        if nxt is not None and (t, last.heading) in self.tm.__dict__.get('overshot', ()):
            return 'a crossing carried the robot past it before'
        return ''

    def _note_overshoot(self, actual: Tile):
        """Remember a CROSS that ended a tile or more past its planned end (along it)."""
        end, h = self.after.tile, self.after.heading
        du, dv, _ = DIRS[h]
        past = (actual[0] - end[0]) * du + (actual[1] - end[1]) * dv
        side = abs((actual[0] - end[0]) * dv) + abs((actual[1] - end[1]) * du)
        if past >= 1 and side == 0:
            self.tm.__dict__.setdefault('overshot', set()).add((end, h))

    def _map_sig(self) -> tuple:
        """Count what the map knows (the loop guard: nothing new learnt)."""
        tm = self.tm
        return (sum(1 for i in tm.tiles.values() if i.kind != 'unknown'),
                sum(1 for e in tm.edges.values() if e.state != 'unknown'),
                len(tm.stairs), len(getattr(tm, 'rooms', {})), len(tm.passed),
                sum(tm.blocked.values()), len(tm.suspect), len(tm.modules),
                len(tm.__dict__.get('overshot', ())))

    def _loop_guard(self, o: ExecObs, step: Step) -> bool:
        """
        Tell whether the same step from the same place came round too often (FAILED 'loop').

        22 Nov, sim_random35 seeds 3, 4 and 12 ran to 900 s: one goal, the same CROSS from the
        same tile and heading again and again, each ending where the last began. The same step
        from the same (tile, heading) more than loop_max times with nothing new learnt in
        between (TileMap: tiles / edges read, stairs, rooms, edges walked, blocks, suspects,
        modules identified, overshoots): this goal is given up (the mission skips it and
        chooses again).
        """
        if self.p.loop_max <= 0 or (self.routine is not None
                                    and self.routine is getattr(self, 'peek_routine', None)):
            return False                  # (the ladder look's own walk and turns)
        k = (self.tile, self.heading, type(self.routine).__name__, step.tile, step.heading)
        sig = self._map_sig()
        n, last_sig = self.loop_seen.get(k, (0, None))
        n = n + 1 if sig == last_sig else 1
        self.loop_seen[k] = (n, sig)
        if n <= self.p.loop_max:
            return False
        self.status, self.fail_reason = FAILED, 'loop'
        self.say(o.t, f'the same {self.routine.name} to {step.tile} from {self.tile} for the '
                      f'{n}th time with nothing new on the map: a loop, giving up {self.goal}')
        return True

    def _suspect_relook(self, o: ExecObs, key: EdgeKey, ahead: Tile) -> Optional[Cmd]:
        """
        Before walking into a suspect edge: back off, look again, a wall if still unseen.

        22 Nov (sim_random with curtains, seeds 3 and 10; robot V15): the edge ahead and the
        tile behind it stayed unseen after the LOOK (the wall in the lidar's near blind ring
        right in front of the robot; in seed 3 the map also frozen after two curtains), the
        camera saw no curtain, the edge became suspect and the next tick the plan walked into
        it: a wall. Now, once per edge: StandBack suspect_back_m (less with a wall behind),
        LOOK again (look_s, waiting for a frozen map up to look_frozen_max_s), one curtain photo
        from there (curtain_checks), and if the edge is still unseen: a wall, not fixed and not
        checked (a later open read reopens it; the curtain search can still face it when the
        tile behind it can't be reached another way). Only from flat floor towards a tile not
        known to be a module (a module's sides read only from close: tiles.py), and not the
        tile's only way out. Returns the command while it backs off / looks, None to walk on.
        """
        if self.p.suspect_back_m <= 0 or self.tm.edge(self.tile, ahead).state != 'unknown':
            return None
        # (22 Nov F31: the landing after the stairs never reads 'flat' (its near part is the
        # stairs' far side): stood on is floor enough for the look again)
        du_, dv_, _ = DIRS[self.heading]
        on_landing = (self.tm.tile(self.tile).visited
                      and (self.tile[0] - du_, self.tile[1] - dv_) in self.tm.stairs)
        here_ok = self.tm.tile(self.tile).kind == 'flat' or on_landing
        if not here_ok or self.tm.tile(ahead).kind not in (
                'unknown', 'flat') or (self.tm.module(ahead) or ('flat',))[0] != 'flat' \
                or ahead in self.tm.stairs:
            return None
        # (Not the tile's only way out: the start room's exit read 50 % wall from its centre
        # (the doorway's posts, its floor in the blind ring) and was closed: EXPLORED at 6.5 s,
        # sim_random curtains seeds 1 / 16. A wall there would leave no way on at all: as
        # before, on carefully.)
        others = [n for n in ((self.tile[0] + du, self.tile[1] + dv) for du, dv, _ in DIRS)
                  if n != ahead and (edge_key(self.tile, n) in self.tm.passed
                                     or self.tm.edge(self.tile, n).state != 'wall')]
        if not others:
            return None
        state = self.tm.__dict__.setdefault('relook', {})
        st = state.get(key)
        if st == 'done':
            return None
        g = self.tm.grid
        if st is None:
            du, dv, _ = DIRS[self.heading]
            behind = (self.tile[0] - du, self.tile[1] - dv)
            free = edge_key(self.tile, behind) in self.tm.passed or self.tm.edge(
                self.tile, behind).state in ('open', 'curtain')
            back = self.p.suspect_back_m if free else min(self.p.suspect_back_m, 0.12)
            if behind in self.tm.stairs:
                back = 0.0              # on the landing: to its centre, not onto the steps
            yaw = grid_heading(g, self.heading)
            cx, cy = g.centre(self.tile)
            self.routine = StandBack((float(cx) - back * math.cos(yaw),
                                      float(cy) - back * math.sin(yaw)), yaw, self.p.steps.walk)
            self.after = None
            state[key] = ('look', None)
            self.say(o.t, f'edge {key} suspect and the plan walks into it: {back:.2f} m back '
                          'first, LOOK once more')
            return Cmd()
        if st[0] == 'look':
            t0 = st[1] if st[1] is not None else o.t
            state[key] = ('look', t0)
            fs = self.tm.__dict__.get('map_frozen_since')
            frozen = fs is not None and o.t - t0 < self.p.look_frozen_max_s
            if o.t - t0 < self.p.look_s or frozen:
                return Cmd()
            if self.p.curtain_checks and self._check_floor(o):
                state[key] = ('photo', t0)
                if self.curtain_sides is None:
                    self.routine = CheckCurtain([key], self.p.curtain)
                else:
                    self.routine = CheckCurtain([], self.p.curtain, confirm=True,
                                                targeted=[key], found=self.curtain_found,
                                                tm=self.tm, check_after=True,
                                                sides=self.curtain_sides)
                self.after = None
                self.say(o.t, f'CHECK: edge {key} still unseen from further back: curtain?')
                return Cmd()
        t0 = st[1]
        state[key] = 'done'
        e = self.tm.edge(self.tile, ahead)
        if e.state != 'unknown' or self.tm.tile(ahead).kind not in ('unknown', 'flat'):
            self.say(o.t, f'edge {key} reads {e.state} now: re-plan')
            return Cmd()
        frozen = self.tm.__dict__.get('map_frozen_since') is not None
        if self.tm.__dict__.get('update_t', -math.inf) <= t0 and not frozen:
            # (no map update since backing off, the map not frozen: a stale map, a wall can't
            # be told; on as before, the blind-step count stops a stale map)
            self.say(o.t, f'edge {key}: no map update during the look, on as before')
            return None
        if frozen and self.tm.__dict__.get('update_t', -math.inf) <= t0:
            # 22 Nov sim_random curtains seed 10: on (3, -1), drawn flat behind a curtain but
            # a module, the body stood tilted 13 deg and the map stayed frozen 40 s; the walk on
            # blind went into the wall. Nothing can be read: a wall for now (not fixed).
            self.say(o.t, f'edge {key}: the map frozen the whole look '
                          f'({o.t - t0:.0f} s): nothing read, a wall for now')
        self.tm.edges[key] = EdgeInfo('wall', gap=e.gap, blocked=e.blocked, seen_t=o.t)
        self.tm.__dict__.setdefault('blind_walls', set()).add(key)
        self.say(o.t, f'edge {key} still unseen from further back, no curtain seen: a wall '
                      '(not fixed), re-plan')
        return Cmd()

    def _stand_t0(self, tile: Tile, t: float) -> float:
        """
        When the robot began standing before stepping into `tile` (one clock for the waits).

        21 Nov review: the LOOK (look_s), the stairs face wait, the kind wait and the door look
        each started their own clock, one after the other, facing the same tile (V27 / V28:
        6 s at the first module). Now each ends at this start plus its own length: together
        the longest of them, not the sum. Reset when a routine ends (the robot moved).
        """
        if self.stand_at is None or self.stand_at[0] != tile:
            self.stand_at = (tile, t)
        return self.stand_at[1]

    @staticmethod
    def _turns_next(steps: List[Step]) -> bool:
        """Tell whether the plan turns left or right on the tile its first step goes to."""
        return (len(steps) > 1 and steps[1].tile == steps[0].tile
                and steps[1].action in ('left', 'right'))

    def _arc(self, o: ExecObs, pl, first: Step, nxt: Step, n: int) -> bool:
        """
        Start ArcCross over the ladder ahead and round the turn after it, if it may (arc.py).

        Only onto an identified ladder (either slot case, 19 Nov: the user), the plan turning
        on it next and then going on into the tile beside it (not stairs), no wall on the way,
        no arc failed here before, and the body swept along the path at least arc.min_clear
        from the walls the tile map knows (_arc_check; the arc itself waits for the
        way out to be seen open). False: as before (SideCross, or CROSS and the turn on the
        module), with the reason logged.
        """
        from .module_kind import ladder_case
        ladder = first.tile
        m = self.tm.module(ladder)
        case = ladder_case(m[1], first.heading) if m is not None and m[0] == 'ladder' else None
        if case is None:
            return False                             # not an identified ladder: no arc
        out = pl.steps[n + 1] if n + 1 < len(pl.steps) else None
        du, dv, _ = DIRS[nxt.heading]
        beyond = (ladder[0] + du, ladder[1] + dv)
        why = None
        if out is None or out.action != 'forward' or out.tile != beyond:
            why = f'the plan does not go on into {beyond} after the turn'
        elif out.kind == 'stairs' or beyond in self.tm.stairs:
            why = f'stairs on {beyond}'
        elif (self.tile, ladder) in self.arc_refused:
            why = 'an arc from here failed before'
        else:
            g = self.tm.grid
            ap = self.p.arc
            args = (tuple(g.centre(self.tile)), grid_heading(g, first.heading),
                    1 if nxt.action == 'left' else -1, float(g.size))
            path = ArcPath(*args, ap)
            e_in = self.tm.edge(self.tile, ladder)
            if (ap.door_lineup and e_in.gap_xy is not None and e_in.state in ('open', 'curtain')
                    and 0.0 < e_in.gap < self.p.door_max_gap):
                # through a doorway: the line-up within its mapped gap (ArcParams.door_lineup)
                off = door_offset(path, e_in.gap_xy, e_in.gap, ap)
                if abs(off - ap.offset) > 0.005:
                    self.say(o.t, f'arc through a {e_in.gap:.2f} m doorway into {ladder}: line '
                                  f'up {100 * off:+.0f} cm to the turn side (not '
                                  f'{100 * ap.offset:+.0f})')
                    path = ArcPath(*args, replace(ap, offset=off))
            if not path.ok:
                why = f'radius {self.p.arc.radius:.2f} m too large for the tile'
        if why is None:
            check = self._arc_check(path, ladder, beyond)
            go, what, _ = check()
            if go is False:
                why = what
        if why is not None:
            self.say(o.t, f'no ARC over {ladder} (ladder case {case}): {why}')
            return False
        self.routine = ArcCross(path, check, self.p.arc)
        self.after = Step('forward', ladder, nxt.heading, 'uneven')
        self.keep_rugged = True           # rugged from the line-up on, over the next module too
        self.steps += 1
        self.say(o.t, f'from {self.tile}: ARC over {ladder} (ladder case {case}) and {nxt.action} '
                      f'onto {beyond}, facing {DIRS[nxt.heading][2]} ({what}; plan cost '
                      f'{pl.cost:.1f}, {len(pl.steps)} step(s) left)')
        return True

    def _ladder_at(self, t: Tile) -> bool:
        """
        Tell whether t is a ladder: identified now, or by the run's votes (TileMap.ladder_seen).

        A later misread (the identifier on a half-seen or shifted map) must not drop the
        ladder's rules (no turns on the slats). Mission keeps ladder_seen: the tiles 'ladder'
        was the answer for longest (a single misread of a flat tile does not stay a ladder).
        """
        seen = self.tm.__dict__.setdefault('ladder_seen', set())
        m = self.tm.module(t)
        if m is not None and m[0] == 'ladder':
            seen.add(t)
        return t in seen

    def _ladder_slots(self, t: Tile) -> Optional[str]:
        """Return the axis ladder t's slots run along ('u' / 'v'): read now, else last read."""
        mem = self.tm.__dict__.setdefault('ladder_slots', {})
        m = self.tm.module(t)
        if m is not None and m[0] == 'ladder' and m[1] in ('u', 'v'):
            mem[t] = m[1]
        return mem.get(t)

    def _roller_at(self, t: Tile) -> bool:
        """Tell whether t is a roller (roller_detect; now or by the run's votes, roller_seen)."""
        return is_roller(self.tm, t)

    def _roller_spot(self, t: Tile, heading: int) -> Optional[float]:
        """
        Return where on roller t, entered in `heading`, the feet are clear of the pipe, or None.

        In m ahead of the tile's centre along `heading` (planner.roller_stop_spot: entered
        across the pipe, its place known, far enough off the middle); None otherwise.
        """
        from types import SimpleNamespace
        shim = SimpleNamespace(module=self.tm.module,
                               roller_at=lambda x: getattr(self.tm, 'roller_at', {}).get(x))
        spot = roller_stop_spot(shim, t, heading % 4)
        return None if spot is None else (spot - 0.5) * self.tm.grid.size

    @property
    def roller_speed_now(self) -> Optional[float]:
        """
        Return the terrain node's crossing speed for this step (m/s), or None: the usual one.

        ExecParams.roller_speed while a CROSS goes over a roller tile (the tiles in line from
        here to its end), or over any module with roller_speed_all_modules.
        """
        p = self.p
        if p.roller_speed <= 0.0 or not isinstance(self.routine, Cross) \
                or isinstance(self.routine, (CurtainWalk, BackOff)) \
                or getattr(self.routine, 'before_pipe', False):
            return None
        if p.roller_speed_all_modules or getattr(self.routine, 'maybe_roller', False):
            # (maybe_roller: the CROSS on from a curtain walk, the tile behind not seen first)
            return p.roller_speed
        end = getattr(self.after, 'tile', None)
        if end is None:
            return None
        a, b = self.tile, tuple(end)
        n = abs(b[0] - a[0]) + abs(b[1] - a[1])
        du, dv = (b[0] > a[0]) - (b[0] < a[0]), (b[1] > a[1]) - (b[1] < a[1])
        # (from the robot's own tile too: a crossing that starts on the roller, after a stop or
        # a re-plan on it, still dashes; 22 Nov review: 0.15 m/s over the pipe, R6b's stall)
        line = [a, b] if n == 0 or (du and dv) else [(a[0] + k * du, a[1] + k * dv)
                                                     for k in range(0, n + 1)]
        if n and not (du and dv) and self._roller_at(b) \
                and self.tm.edge(b, (b[0] + du, b[1] + dv)).state != 'open':
            # 23 Nov layouts 1557, 6 (class K): the CROSS ends on the roller and the edge past
            # it is not read open (a wall, the arena's edge, not seen): the dash over the pipe
            # ran on into the wall past it. The usual crossing speed there, no dash, no overrun.
            return None
        return p.roller_speed if any(self._roller_at(t) for t in line) else None

    def _roller_or_step_on(self, a: Tile, b: Tile) -> bool:
        """Say if the straight line a..b has a roller, or a low / high flat tile, on it."""
        du, dv = (b[0] > a[0]) - (b[0] < a[0]), (b[1] > a[1]) - (b[1] < a[1])
        if du and dv:
            return False
        n = abs(b[0] - a[0]) + abs(b[1] - a[1])
        low = set(self.tm.__dict__.get('low_seen', ())) | set(
            self.tm.__dict__.get('step_marked', ()))
        for k in range(0, n + 1):
            t = (a[0] + k * du, a[1] + k * dv)
            if self._roller_at(t) or t in low or self._low_flat(t):
                return True
        return False

    @property
    def roller_no_dash(self) -> bool:
        """
        Tell whether a roller crossing goes without the dash: a level step on its way first.

        23 Nov layout 1555: a 2-tile CROSS from a low tile 13 cm down over the roller; the
        dash's pipe search lost the pipe after the step, went onto it at 0.45 m/s and pitched
        the body 37 deg (ABORTED). From a low / high tile, or over one before the roller: the
        roller speed all the way, no dash.
        """
        if self.roller_speed_now is None or getattr(self.routine, 'maybe_roller', False):
            return False                  # (through a curtain: the dash, the user 23 Nov)
        end = getattr(self.after, 'tile', None)
        if end is None:
            return False
        a, b = self.tile, tuple(end)
        du, dv = (b[0] > a[0]) - (b[0] < a[0]), (b[1] > a[1]) - (b[1] < a[1])
        if du and dv:
            return False
        n = abs(b[0] - a[0]) + abs(b[1] - a[1])
        lv = self.tm.__dict__.get('levels', {})
        low = set(self.tm.__dict__.get('low_seen', ())) | set(
            self.tm.__dict__.get('step_marked', ()))
        for k in range(0, n + 1):
            t = (a[0] + k * du, a[1] + k * dv)
            if self._roller_at(t):
                return False
            if t in low or self._low_flat(t):
                return True
            nxt = (t[0] + du, t[1] + dv)
            if t in lv and nxt in lv and abs(lv[t] - lv[nxt]) >= self.p.low_tile_drop:
                return True
        return False

    @property
    def cross_speed_scale(self) -> float:
        """
        Return the terrain node's crossing speed factor for this step (1.0: as usual).

        22 Nov, the user: from a low flat tile onto a ladder, ladder_from_low_x (1.5) times the
        usual crossing speed (the step up onto the ladder's frame); since F14 (the user) from
        any flat tile onto any terrain, and onto a ladder from anywhere (ladder_fast_low_only
        off). A CROSS from the robot's own
        tile, low (the identifier's flat read 'uneven', or 13 cm under the ladder's level),
        whose first tile is an identified ladder.
        """
        p = self.p
        r = self.routine
        if p.ladder_from_low_x == 1.0 or not isinstance(r, Cross) \
                or isinstance(r, (CurtainWalk, BackOff)) or self.roller_speed_now is not None:
            return 1.0
        end = getattr(self.after, 'tile', None)
        if end is None:
            return 1.0
        a, b = self.tile, tuple(end)
        du, dv = (b[0] > a[0]) - (b[0] < a[0]), (b[1] > a[1]) - (b[1] < a[1])
        if (du and dv) or (not du and not dv):
            return 1.0
        first = (a[0] + du, a[1] + dv)
        if not p.ladder_fast_low_only:
            # 22 Nov F14, the user: the new crossing speed from any flat tile onto terrain (a
            # module, not the stairs), and onto a ladder from anywhere
            if self._ladder_at(first):
                return p.ladder_from_low_x
            m0 = (self.tm.module(a) or ('',))[0]
            k0 = self.tm.tile(a).kind
            flat0 = m0 == 'flat' or self._low_flat(a) or (not m0 and k0 in ('flat', 'unknown'))
            m1 = (self.tm.module(first) or ('',))[0]
            terrain1 = (first not in self.tm.stairs and m1 != 'stairs' and m1 != 'flat'
                        and (bool(m1) or self.tm.tile(first).kind == 'uneven'))
            if flat0 and (terrain1 or first in self.tm.__dict__.get('step_marked', ())):
                return p.ladder_from_low_x
            # 22 Nov, the user (the ladder swapped for a high flat tile): a step up from a flat
            # tile onto a flat one low_tile_drop or more higher (module_kind levels; the own
            # tile under the robot: the base less 0.30 m) at ladder_from_low_x too, the same
            # step as onto the ladder's frame. Not down.
            if flat0 and m1 == 'flat' and first not in self.tm.stairs:
                o = getattr(self, 'last_obs', None)
                lv = self.tm.__dict__.get('levels', {})
                za = lv.get(a) if o is None else self._level(a, o)
                zb = lv.get(first)
                if za is not None and zb is not None and za < zb - p.low_tile_drop:
                    return p.ladder_from_low_x
            return 1.0
        if not self._ladder_at(first):
            return 1.0
        low = self._low_flat(a) or a in self.tm.__dict__.get('low_seen', set())
        lv = self.tm.__dict__.get('levels', {})
        if not low and a in lv and first in lv:
            low = lv[a] < lv[first] - p.low_tile_drop
        return p.ladder_from_low_x if low else 1.0

    @property
    def lane_centre(self) -> bool:
        """
        Tell whether the terrain node must keep to the centre lane (onto a ladder, a flat tile).

        22 Nov F14: the node's lane search put the crossing onto the ladder 16 cm left of its
        centre (its centre corridor touched 'obstacle' cells, the frame): up on the frame's
        edge, back off, no way on. The user: the centre lane onto a ladder.
        """
        r = self.routine
        if not isinstance(r, Cross) or isinstance(r, (CurtainWalk, BackOff)):
            return False
        if self.p.centre_lane_all:
            return True
        if not self.p.ladder_centre_lane:
            return False
        end = getattr(self.after, 'tile', None)
        if end is None:
            return False
        a, b = self.tile, tuple(end)
        du, dv = (b[0] > a[0]) - (b[0] < a[0]), (b[1] > a[1]) - (b[1] < a[1])
        if (du and dv) or (not du and not dv):
            return self._ladder_at(a)
        first = (a[0] + du, a[1] + dv)
        return self._ladder_at(a) or self._ladder_at(first) or self._flat_step_at(first)

    def _flat_step_at(self, t: Tile) -> bool:
        """
        Tell whether t is a flat tile to step onto (the centre lane, 22 Nov F24, the user).

        F24: onto the high flat tile (1, 0) (never identified, the map 'uneven') the node's
        lane search went 8 cm left of the centre: a step the same height all the way across
        gains nothing from a lane. Identified flat, marked by a WALK's step-up stop, or not
        identified with a step up of walk_step_up_min..max seen ahead now.
        """
        p = self.p
        if t in self.tm.stairs:
            return False
        m = (self.tm.module(t) or ('',))[0]
        if m == 'flat' or t in self.tm.__dict__.get('step_marked', ()):
            return True
        if m:
            return False
        o = getattr(self, 'last_obs', None)
        h = getattr(o, 'step_up_h', None)
        return h is not None and p.walk_step_up_min <= h <= p.walk_step_up_max

    def _floor_at(self, t: Tile, kind) -> bool:
        """
        Say if t is flat floor to step off a ladder onto (as Mission._flat_tile).

        floor_fn (Mission._flat_tile: the identifier's votes over the run, tiles stood on
        level, a low tile the map reads 'uneven'), else the map / the identifier now. 21 Nov
        V57 / V61: the low tile (0, 1) read 'uneven' and SideOff refused it ('not flat floor
        (uneven)'): the robot turned on the slats.
        """
        fn = getattr(self, 'floor_fn', None)
        if fn is not None and fn(t):
            return True
        m = self.tm.module(t)
        info = self.tm.tiles.get(t)
        return kind(t) == 'flat' or (m is not None and m[0] == 'flat') or bool(
            info is not None and info.visited and info.kind in ('unknown', 'flat'))

    def _off_rank(self, t: Tile, kind, planned: bool):
        """
        Rank tile t for a step off the ladder sideways: (rank, note), rank None: refused.

        0: floor (or not seen yet, nothing known against it: _unseen_off, only the plan's own
        tile); 1: a module that is not a ladder (the sidestep in the rugged gait); 2: floor
        through an opening mapped narrower than side.min_gap (a last resort). Refused: a
        ladder, the stairs, a blocked tile, a wall, a sidestep there that failed before, and
        (not the plan's tile) an edge not read open.
        """
        failed = self.tm.__dict__.get('side_off_failed', set())
        if (self.tile, t) in failed:
            return None, f'a sidestep onto {t} failed before'
        m = self.tm.module(t)
        if t in self.tm.stairs or (m is not None and m[0] == 'stairs'):
            return None, f'{t} is the stairs'
        if self._ladder_at(t):
            return None, f'{t} is a ladder'
        if self._roller_at(t) and self.p.roller_strategy != 'side_in':
            # (sideways onto a roller is over its pipe: only as the side-in strategy, rank 1
            # below; TODO(roller): SideOff stops at the tile's centre, maybe on the pipe)
            return None, f'{t} is a roller (roller_strategy {self.p.roller_strategy})'
        if t in getattr(self.tm, 'rooms', {}) or t in getattr(self.tm, 'room_off_limits', ()):
            return None, f'{t} is a room'
        k = edge_key(self.tile, t)
        e = self.tm.edge(self.tile, t)
        if k not in self.tm.passed and (e.state == 'wall' or (
                not planned and e.state not in ('open', 'curtain'))):
            return None, f'the edge onto {t} is {e.state}'
        info = self.tm.tiles.get(t)
        if info is not None and info.kind == 'blocked' and not info.visited:
            return None, f'{t} is blocked'
        floor = self._floor_at(t, kind)
        note = 'floor'
        if not floor and kind(t) == 'unknown' and planned:
            unseen = self._unseen_off(t, kind)
            if unseen is not None:
                return None, f'{t} is not flat floor ({unseen})'
            floor, note = True, f'{t} not seen yet: no wall, module or arena edge known there'
        if not floor:
            if kind(t) not in ('uneven', 'flat') and not (info is not None and info.visited):
                return None, f'{t} is not flat floor ({self.tm.tile(t).kind})'
            return 1, (f'{t} is not flat floor ({(m or (self.tm.tile(t).kind,))[0]}): sideways '
                       'only in the rugged gait')
        gap = e.gap
        if 0.0 < self.p.side.min_gap and gap < self.p.side.min_gap:
            # (21 Nov: the body's 0.61 m length goes through side-on; SideOff ignored
            # side_min_gap and sidestepped through every simulated 0.56 m doorway. A post
            # brushed at 0.10 m/s, not a foot in a slot: still before a turn on the slats.)
            return 2, (f'the opening onto {t} maps {gap:.2f} m (< side_min_gap '
                       f'{self.p.side.min_gap:.2f} m)')
        return 0, f'{t} is floor' if note == 'floor' else note

    def _step_off(self, o: ExecObs, pl, kind) -> bool:
        """
        On a ladder with a turn next: SideOff / BackOff instead, never a turn on the slats.

        The plan's turn(s) on the robot's tile, then forward: a 90 deg turn sidesteps onto
        the plan's next tile, heading kept (SideOff, 20 Nov V14-V17): onto floor, else back
        the way it came (BackOff), else onto a module that is no ladder in the rugged gait. A
        180 deg turn (21 Nov review): BackOff first (onto the tile it came from, a module too),
        then SideOff to either side (floor first). Nothing: the run stops ('ladder: no safe
        way off'), the robot standing on the ladder, rather than a turn on the slats. True:
        a routine set, or the stop (status FAILED).
        """
        # (a roller too, roller_detect: its strategy 'side_off' plans the turn on it for this;
        # with 'forward' / 'side_in' none is planned there, but one from the robot's own tile
        # is taken off it the same way. TODO(roller): BackOff walks back over the pipe.)
        roller = not self._ladder_at(self.tile) and self._roller_at(self.tile)
        if not (roller or self._ladder_at(self.tile)):
            return False
        k = 0
        while k < len(pl.steps) and pl.steps[k].action != 'forward' \
                and pl.steps[k].tile == self.tile:
            k += 1
        if k == 0:
            return False
        h2 = pl.steps[k - 1].heading
        d = (h2 - self.heading) % 4
        if d == 0 or k >= len(pl.steps):
            return False
        g = self.tm.grid
        loc = g.to_local((o.x, o.y)) - self.tile          # (in tiles)
        u, v = DIRS[self.heading][0], DIRS[self.heading][1]
        along = (float(loc[0]) * u + float(loc[1]) * v) * g.size
        # (a roller entered across its pipe, its place known: not to the centre, on the pipe;
        # the CROSS stopped where the feet are clear of it, Executor._roller_spot)
        spot = self._roller_spot(self.tile, self.heading) if roller else None
        if spot is not None:
            self.off_centred = self.tile
        if along > self.p.ladder_centre_off and self.__dict__.get('off_centred') != self.tile:
            # Ahead of the centre (22 Nov F15: 0.46 m past it, half off the slats, 12 deg; the
            # walk back could only nudge). The user: still on the ladder (level): back to its
            # centre; half off it (tilted): off it forward, the turn on the next tile, back.
            self.off_centred = self.tile
            tilt = getattr(o, 'tilt_deg', None)
            if tilt is not None and tilt > self.p.ladder_level_deg:
                w0 = 'round' if d == 2 else 'left' if d == 1 else 'right'
                ok, no = self._forward_off(o, w0, kind)
                if ok:
                    return True
                self.say(o.t, f'on the ladder {self.tile}, half off it ({tilt:.0f} deg) but not '
                              f'off forward ({no}): back to its centre')
            self.routine = BackOff(tuple(g.centre(self.tile)), grid_heading(g, self.heading),
                                   p=replace(self.p.steps.walk, speed=min(
                                       self.p.steps.walk.speed, self.p.ladder_back_speed)))
            self.after = Step('forward', self.tile, self.heading, kind(self.tile))
            self.keep_rugged = True
            self.say(o.t, f'on the ladder {self.tile}, {100 * along:+.0f} cm from its centre'
                          + (f', level ({tilt:.0f} deg)' if tilt is not None else '')
                          + ': back to its centre at a crawl, then off it sideways')
            return True
        if along < -self.p.ladder_centre_off and self.__dict__.get('off_centred') != self.tile:
            # 22 Nov F13: SideOff began 0.50 m short of the ladder's centre, half on the slats,
            # sideways into a 0.56 m opening. Straight on to the centre first, in the rugged
            # gait, heading kept.
            self.off_centred = self.tile
            self.routine = Walk(tuple(g.centre(self.tile)), grid_heading(g, self.heading),
                                p=replace(self.p.steps.walk, speed=min(
                                    self.p.steps.walk.speed, 2 * self.p.ladder_back_speed)))
            self.after = Step('forward', self.tile, self.heading, kind(self.tile))
            self.keep_rugged = True
            self.say(o.t, f'on the {"roller" if roller else "ladder"} {self.tile}, '
                          f'{100 * along:+.0f} cm from its centre: to the centre first, then off '
                          'it sideways')
            return True

        def nb(h):
            du, dv, _ = DIRS[h % 4]
            return (self.tile[0] + du, self.tile[1] + dv)
        fwd = pl.steps[k]
        planned = nb(h2) if fwd.action == 'forward' and fwd.tile == nb(h2) else None
        # 22 Nov F10 / the user: off the ladder forward (on in the rugged gait, then the turn
        # there and over the ladder again) before backing up over the slats (BackOff slipped
        # twice on them, robot down); sideways onto flat floor first, as before; straight back
        # at a crawl; sideways onto a module last (20 Nov, the user: back before that).
        if d == 2:
            sides = [nb(self.heading + 1), nb(self.heading - 1)]
            ranked = [(self._off_rank(t, kind, False), t) for t in sides]
            order = ([('fwd', None)] + [('side', t) for (rk, _), t in ranked if rk == 0]
                     + [('back', None)] + [('side', t) for r in (1, 2)
                                           for (rk, _), t in ranked if rk == r])
        else:
            if planned is None:
                return False
            rk, _ = rank_p = self._off_rank(planned, kind, True)
            ranked = [(rank_p, planned)]
            order = ([('side', planned)] if rk == 0 else []) + [('fwd', None), ('back', None)] \
                + ([('side', planned)] if rk in (1, 2) else [])
            if self.p.ladder_side_always and not roller and rk is not None:
                # 22 Nov F17, the user: sideways on, sideways off - onto the planned tile first,
                # whatever it reads as ((2, 0) read 'ramps' from one quarter; 'forward' went
                # off the ladder's side onto the real ramps, 12 cm down: robot down)
                order = [('side', planned)] + [h for h in order if h != ('side', planned)]
        notes = {t: why for (_, why), t in ranked}
        w = 'round' if d == 2 else 'left' if d == 1 else 'right'
        tried = []
        for how, t in order:
            if how == 'fwd':
                ok, no = self._forward_off(o, w, kind)
                if ok:
                    return True
                tried.append(no)
                continue
            if how == 'back':
                why = '; '.join(([f'no turn {w} on the slats'] if d == 2 else [])
                                + [notes[n] for n in notes])
                ok, no = self._back_off(o, why, kind)
                if ok:
                    return True
                tried.append(no)
                continue
            g = self.tm.grid
            here_yaw = grid_heading(g, self.heading)
            centre = tuple(g.centre(self.tile))
            tp = replace(self.p.steps.turn_uneven, phases=1, combine=False)
            # Onto a tile the map does not read flat (a low floor tile, 13 cm down: the body
            # rolls ~22 deg as the feet step down sideways; a module): the module's tilt limit,
            # as SideCross from a module (sim_course2_ramp --low-floor --no-arc).
            sp = self.p.side if (self.tm.tile(t).kind == 'flat' and not roller
                                 and not self._level_step(self.tile, t)) else replace(
                self.p.side, tilt_max=max(self.p.side.tilt_max, self.p.side.tilt_max_module))
            target = tuple(g.centre(t))
            if spot is not None:
                # (straight sideways, along the pipe: the place ahead / behind the centre
                # kept, never towards the pipe; centred on the next tile after)
                hx, hy = math.cos(here_yaw), math.sin(here_yaw)
                target = (target[0] + along * hx, target[1] + along * hy)
            self.routine = SideOff(centre, here_yaw, target, Turn(here_yaw, tp), sp)
            self.after = Step('forward', t, self.heading, kind(t))
            self.keep_rugged = True           # rugged during the sidestep; the next step decides
            self.steps += 1
            side = 'left' if nb(self.heading + 1) == t else 'right'
            gap = self.tm.edge(self.tile, t).gap
            self.say(o.t, f'on the {"roller" if roller else "ladder"} {self.tile}: '
                          + (f'no way straight back: sideways all the same ({tried[-1]}), '
                             'not a turn on the slats: ' if tried else '')
                          + f'no turn {w} on the slats: SIDEOFF sideways {side} onto {t} '
                          f'({notes[t]}'
                          + ('' if t == planned else "; not the plan's way: re-plan there")
                          + f'), still facing {DIRS[self.heading][2]} '
                          f'(opening {gap:.2f} m; plan cost {pl.cost:.1f}, '
                          f'{len(pl.steps)} step(s) left)')
            return True
        tried = [f'no way straight back ({n})' for n in tried] \
            + [notes[t] for t in notes if ('side', t) not in order]
        self.status = FAILED
        self.fail_reason = 'ladder'
        self.routine = None
        self.say(o.t, f'ladder: no safe way off {self.tile} (no turn {w} on the slats; '
                      + '; '.join(tried) + '): stop, the robot stands on the ladder')
        return True

    def _unseen_off(self, beyond: Tile, kind) -> Optional[str]:
        """
        Say why SideOff may not step onto `beyond` (None: it may), the tile not flat floor.

        Only a tile the map has not seen yet: its kind unknown, no module kind from the
        identifier, not the stairs, the edge onto it not read as a wall nor closed by hand
        (the start room's walls, the exit curtain), and inside the arena with the tiles
        stood on (ExecParams.arena). Anything known (a module, blocked) stays refused.
        """
        from .rooms import fits_arena
        k = kind(beyond)
        if k != 'unknown':
            return k
        m = self.tm.module(beyond)
        if m is not None and m[0] != 'flat':
            return f'unknown, identified as {m[0]}'
        if beyond in self.tm.stairs:
            return 'stairs'
        e = self.tm.edge(self.tile, beyond)
        if e.state == 'wall' or e.fixed:
            return 'unknown, the edge onto it closed'
        arena = tuple(self.p.arena or (0, 0))
        if arena and min(arena) > 0:
            stood = {t for t, i in self.tm.tiles.items() if i.visited} | {self.tile}
            if not fits_arena(stood | {beyond}, arena):
                return f'unknown, outside the {arena[0]} x {arena[1]} arena'
        return None

    def _look_back(self, o: ExecObs) -> bool:
        """
        After the arc, face an unread edge of the tile it ended on (once); True if started.

        The edges not read yet (no wall, no opening) of the arc's end tile, other than the way
        back onto the ladder; the nearest turn first. Not on a ladder (no turns on the slats),
        not when the look_back_s knob is 0.
        """
        lb = self.tm.__dict__.get('look_back_at')
        if self.p.look_back_s <= 0:
            return False
        if self.face is not None and self.tile == self.goal:
            # 21 Nov review: a facing is asked for here (stairs look, curtain check, photos):
            # that first; a look round now turned away and back (4-6 s).
            return False
        if lb is None:
            return self._look_round(o)
        here, ladder = lb
        if self.tile == ladder:
            return False                               # still on the ladder: once off it
        if here != self.tile:
            self.tm.look_back_at = None                # went elsewhere: too late
            return False
        if (self.tm.module(self.tile) or ('',))[0] == 'ladder':
            self.tm.look_back_at = None
            return False
        # Every unread way in turn, nearest turn first (21 Nov V41, the user: the look faced
        # only (1, 2) ahead, the room (0, 1) behind never; each way once).
        done = self.tm.__dict__.setdefault('look_back_done', set())
        unread = []
        for d, (du, dv, _) in enumerate(DIRS):
            n = (self.tile[0] + du, self.tile[1] + dv)
            k = edge_key(self.tile, n)
            if n == ladder or k in self.tm.passed or (self.tile, d) in done:
                continue
            state = self.tm.edge(self.tile, n).state
            info = self.tm.tiles.get(n)
            # 21 Nov V40: the edge to the room (0, 1) beside the arc's end had read open from
            # the start tile, the room itself never seen: no look, the robot went on (over the
            # stairs). An opening into a tile not seen yet (nor stood on) is looked at too.
            unseen = state == 'open' and (info is None or (info.kind == 'unknown'
                                                           and not info.visited))
            if state != 'unknown' and not unseen:
                continue
            unread.append((min((d - self.heading) % 4, (self.heading - d) % 4), d, n, unseen))
        if not unread:
            self.tm.look_back_at = None                # all looked at
            return False
        _, d, n, unseen = min(unread)
        done.add((self.tile, d))
        g = self.tm.grid
        on_module = self.tm.tile(self.tile).kind != 'flat'
        tp = replace(self.p.steps.turn_uneven, phases=1) if on_module else self.p.steps.turn_flat
        to = grid_heading(g, d)
        # 21 Nov V49: this look's centring (forward and sideways on the blocks, right after the
        # arc) tipped the robot over; V51: it read '-46 cm left' after a FAST-LIO jump. On a
        # module the look turns on the spot.
        turn = Turn(to, tp, centre=None if on_module else
                    self._turn_point(self.tile, o.yaw, to, on_module, d))
        self.routine = LookBack(turn, self.p.look_back_s)
        self.after = Step('left', self.tile, d, self.tm.tile(self.tile).kind)
        self._hold_for_turn(o, on_module)
        what = (f'the opening to {n}, not seen yet' if unseen
                else f'the edge to {n} not read yet')
        self.say(o.t, f'after the arc on {self.tile}: {what}: LOOK {DIRS[d][2]} at it '
                      f'({len(unread)} unread)' + (', on the spot (a module: no centring)'
                                                   if on_module else ''))
        return True

    def _room_like(self, n: Tile) -> bool:
        """Tell whether tile n could be a room: seen, not visited, two or more walls read."""
        info = self.tm.tiles.get(n)
        if info is None or info.visited or info.kind == 'unknown' or n in self.tm.stairs \
                or n in getattr(self.tm, 'rooms', {}):
            return False
        if (self.tm.module(n) or ('',))[0] in ('ladder', 'ramps', 'stairs', 'roller'):
            return False                     # a module, not a room (props read as blocks)
        walls = 0
        for du, dv, _ in DIRS:
            if self.tm.edge(n, (n[0] + du, n[1] + dv)).state == 'wall':
                walls += 1
        return walls >= 2

    def _look_round(self, o: ExecObs) -> bool:
        """
        At any stop: face an unread edge into a tile that could be a room (once per edge).

        20 Nov (the user): the look-back after the arc, at every stop. A seen, unvisited tile
        with two or more walls read whose edge with the robot's tile is not read yet: turn to
        it, stand still look_back_s (LookBack), so its opening reads and a room is confirmed
        from its way in (V31: course 3's room beside the arc's end, read 35 s later; the same
        layout with the robot walking past it). Not on a ladder.
        """
        if (self.tm.module(self.tile) or ('',))[0] == 'ladder':
            return False
        done = self.tm.__dict__.setdefault('looked_round', set())
        cand = []
        for d, (du, dv, _) in enumerate(DIRS):
            n = (self.tile[0] + du, self.tile[1] + dv)
            k = edge_key(self.tile, n)
            if (d == self.heading or k in done or k in self.tm.passed
                    or self.tm.edge(self.tile, n).state != 'unknown' or not self._room_like(n)):
                continue                     # (facing it already: the map reads it as it is)
            cand.append((min((d - self.heading) % 4, (self.heading - d) % 4), d, n, k))
        if not cand:
            return False
        _, d, n, k = min(cand)
        done.add(k)
        g = self.tm.grid
        on_module = self.tm.tile(self.tile).kind != 'flat'
        tp = replace(self.p.steps.turn_uneven, phases=1) if on_module else self.p.steps.turn_flat
        to = grid_heading(g, d)
        # (on a module on the spot, no centring: 21 Nov V49, as _look_back)
        turn = Turn(to, tp, centre=None if on_module else
                    self._turn_point(self.tile, o.yaw, to, on_module, d))
        self.routine = LookBack(turn, self.p.look_back_s)
        self.after = Step('left', self.tile, d, self.tm.tile(self.tile).kind)
        self._hold_for_turn(o, on_module)
        self.say(o.t, f'on {self.tile}: {n} could be a room (walls read, its way in from here '
                      f'not): LOOK {DIRS[d][2]} at it' + (', on the spot (a module: no centring)'
                                                          if on_module else ''))
        return True

    def _forward_off(self, o: ExecObs, w: str, kind):
        """
        Walk straight on off the ladder onto the tile ahead (once per ladder); (True, '') if set.

        22 Nov, the user (F10): off the ladder forward in the rugged gait, then the turn on the
        tile ahead and over the ladder again, rather than backing up over the slats. The tile
        ahead seen and open (the edge read open or walked), not the stairs, not blocked, not
        a ladder. (False, why not) otherwise.
        """
        done = self.tm.__dict__.setdefault('forward_off', set())
        du, dv, _ = DIRS[self.heading]
        ahead = (self.tile[0] + du, self.tile[1] + dv)
        e = self.tm.edge(self.tile, ahead)
        info = self.tm.tiles.get(ahead)
        m = self.tm.module(ahead)
        if self.tile in done:
            return False, f'off this ladder forward once already ({ahead})'
        if e.state not in ('open', 'curtain') and edge_key(self.tile, ahead) not in self.tm.passed:
            return False, f'the edge ahead to {ahead} {e.state}'
        if info is None or info.kind == 'unknown':
            return False, f'{ahead} ahead not seen'
        if ahead in self.tm.stairs or (m is not None and m[0] in ('stairs', 'ladder')) \
                or self._ladder_at(ahead):
            return False, f'{ahead} ahead is the stairs / a ladder'
        if info.kind == 'blocked' and not info.visited:
            return False, f'{ahead} ahead blocked'
        if not (self._floor_at(ahead, kind) if kind is not None else info.kind == 'flat'):
            # 22 Nov F17: facing across the ladder (after SideCross), 'straight on' was off its
            # side onto the ramps, 12 cm down, robot down. Only onto flat floor.
            return False, f'{ahead} ahead is not flat floor'
        done.add(self.tile)
        g = self.tm.grid
        self.routine = Walk(tuple(g.centre(ahead)), grid_heading(g, self.heading),
                            p=replace(self.p.steps.walk, speed=min(self.p.steps.walk.speed,
                                                                   self.p.ladder_back_speed * 2)))
        floor = self._floor_at(ahead, kind) if kind is not None else info.kind == 'flat'
        self.after = Step('forward', ahead, self.heading,
                          'flat' if floor else (kind(ahead) if kind is not None else 'uneven'))
        self.keep_rugged = True
        self.hold_tile = ahead
        self.steps += 1
        self.say(o.t, f'on the ladder {self.tile}: no turn {w} on the slats: off it straight on '
                      f'onto {ahead} (in the rugged gait), then the turn there and over the '
                      'ladder again (never backing up over the slats)')
        return True, ''

    def _back_off(self, o: ExecObs, why: str, kind=None):
        """
        Start BackOff onto the tile behind the ladder (once per ladder); (True, '') if set.

        The tile it came from (the edge read open or walked), floor or a module in the rugged
        gait (21 Nov review: a turn round on the slats), never the stairs nor a blocked tile.
        (False, why not) otherwise.
        """
        backed = self.tm.__dict__.setdefault('backed_off', set())
        du, dv, _ = DIRS[self.heading]
        behind = (self.tile[0] - du, self.tile[1] - dv)
        e = self.tm.edge(self.tile, behind)
        k = edge_key(self.tile, behind)
        info = self.tm.tiles.get(behind)
        m = self.tm.module(behind)
        if self.tile in backed:
            return False, f'backed off this ladder once already ({behind})'
        if e.state not in ('open', 'curtain') and k not in self.tm.passed:
            return False, f'the edge to {behind} {e.state}'
        if info is None or (info.kind == 'unknown' and not info.visited):
            return False, f'{behind} not seen'
        if behind in self.tm.stairs or (m is not None and m[0] == 'stairs'):
            return False, f'{behind} is the stairs'
        if info.kind == 'blocked' and not info.visited:
            return False, f'{behind} blocked'
        floor = self._floor_at(behind, kind) if kind is not None else info.kind == 'flat'
        # (into backed_off only once it is done: a failed back-off is not a reason to turn on
        # the slats, 21 Nov review; see the step's end)
        self.backing_from = self.tile
        g = self.tm.grid
        # (at a crawl, 22 Nov F10: the last resort, slips on the slats at the usual speed)
        self.routine = BackOff(tuple(g.centre(behind)), grid_heading(g, self.heading),
                               p=replace(self.p.steps.walk, speed=min(
                                   self.p.steps.walk.speed, self.p.ladder_back_speed)))
        self.after = Step('forward', behind, self.heading,
                          'flat' if floor else (kind(behind) if kind is not None else 'uneven'))
        self.keep_rugged = True
        self.steps += 1
        self.say(o.t, f'on the ladder {self.tile}: {why}: BACKOFF straight back onto '
                      f'{behind}' + ('' if floor else ' (a module: in the rugged gait)')
                      + f', still facing {DIRS[self.heading][2]}, then on from there')
        return True, ''

    def _arc_check(self, path: ArcPath, ladder: Tile, beyond: Tile):
        """
        Return ArcCross's check() for this way: (go, why, wall points), from the tile map now.

        go False: a wall on the way (the edge into the ladder or out of it), or the body swept
        along the path closer than arc.min_clear to the walls known round the three
        tiles; None: the edge out of the ladder not seen open yet; True: go.
        """
        tiles = (self.tile, ladder, beyond)
        way = (edge_key(self.tile, ladder), edge_key(ladder, beyond))
        p = self.p.arc

        def check():
            walls = wall_points(self.tm, tiles, through=way)
            states = [self.tm.edge(*k).state for k in way]
            if 'wall' in states:
                k = way[states.index('wall')]
                return False, f'a wall on the way ({k[0]}-{k[1]})', walls
            clear = path_clearance(path, walls, p)
            if clear < p.min_clear:
                return False, (f'the body would pass {100 * clear:.0f} cm from a wall or post '
                               f'(at least {100 * p.min_clear:.0f})'), walls
            if states[1] != 'open':
                # (The edge into the ladder may stay unseen: from the flat tile's centre it is
                # in the sensors' blind spot close in, 19 Nov simulator; the ladder itself is
                # identified, so seen. The way out of it must be seen open.)
                return None, f'the way out {way[1][0]}-{way[1][1]} not seen open yet', walls
            return True, f'planned clearance {100 * clear:.0f} cm', walls
        return check

    def _next(self, o: ExecObs) -> Optional[Cmd]:
        """Plan and start the next routine; returns a command if it has to wait instead."""
        self.lane_bias = 0.0
        self.turn_toward = None
        self._mark_high_tiles(o)
        if o.t < self.curtain_hold_until:
            return Cmd()                # through a curtain: the map frozen, then cleared
        if self._centre_after_climb(o):
            return None
        if self._module_gait_wait(o):
            return Cmd()
        if self._low_tile(o):
            return Cmd()
        if self._low_relabel_wait(o):
            return Cmd()
        if self._look_back(o):
            return None
        if self.tile == self.goal and self.face is not None and self.heading != self.face \
                and self._check_curtains(o):
            # 23 Nov curtain review (R6): the walls in view on arrival, before the face turn
            # (standing still anyway; after it, they were out of the picture)
            return None
        if self.tile == self.goal and self.face is not None and self.heading != self.face:
            g = self.tm.grid
            on_module = (self.tm.tile(self.tile).kind in ('uneven', 'stairs')
                         and not (self.use_terrain_node and o.node_state == 'FLAT'))
            to = grid_heading(g, self.face)
            # A junction look on a module turns on the spot (21 Nov V49, as the look-back).
            spot = on_module and self.face_why == 'junction look'
            self.routine = Turn(to, self.p.steps.turn_uneven if on_module else
                                self.p.steps.turn_flat,
                                centre=None if spot else
                                self._turn_point(self.tile, o.yaw, to, on_module, self.face))
            self.after = Step('left', self.tile, self.face, self.tm.tile(self.tile).kind)
            self.say(o.t, f'at {self.tile}: TURN to face {DIRS[self.face][2]} ({self.face_why})'
                     + (', on the spot (a module: no centring)' if spot else ''))
            self._hold_for_turn(o, on_module)        # (every turn on a module: finding 6)
            return None
        if self._check_curtains(o):
            return None
        if self.tile == self.goal or (self.goal in self.crossed and self.face is None):
            wait = self._finish_at_goal(o)
            if wait is not None:
                return wait
            if self.routine is not None:
                return None                        # the walk to the goal's centre
            self.status = ARRIVED
            self.say(o.t, f'arrived at {self.goal}' if self.tile == self.goal else
                     f'crossed the goal {self.goal} (a module: the terrain node does not stop on '
                     f'it), now on {self.tile}')
            return Cmd()
        kind, seen_edge = from_tile_map(self.tm)

        edge = seen_edge                          # 'suspect' edges come from tm.suspect
        wrap_edge = self.__dict__.get('plan_edge')
        if wrap_edge is not None:
            edge = wrap_edge(edge)                # (Mission: the climb over found stairs, H)
        pl = plan(kind, edge, self.tile, self.heading, self.goal, known=list(self.tm.tiles),
                  p=self.p.plan)
        self.last_plan = pl                       # (for RViz: decision_viz)
        if pl is None or not pl.steps:
            self.status = FAILED
            self.fail_reason = 'no way'
            self.say(o.t, f'no way from {self.tile} to {self.goal}')
            return Cmd()
        if (self.p.side_cross and self.face is not None and pl.steps[-1].tile == self.goal
                and (self.face - pl.steps[-1].heading) % 4 in (1, 3)):
            # A look from a module (the mission's stairs look: face the next tile from it): the
            # turn there is the plan's last step, so SideCross can take it on the flat tile.
            last_h = pl.steps[-1].heading
            act = 'left' if (self.face - last_h) % 4 == 1 else 'right'
            pl.steps.append(Step(act, self.goal, self.face, kind(self.goal)))
        first = pl.steps[0]
        on_module = kind(self.tile) == 'uneven' or o.node_state in RUGGED_STATES
        want = grid_heading(self.tm.grid, self.heading)
        # (Not on an identified ladder, no turns on the slats: after room photos from a ladder
        # way in (room_photos_on_ladder) the step off it starts from the last view's heading and
        # the crossing steers; all-modules copy seeds 2-5, gait fixes, 21 Nov.)
        if first.action == 'forward' and self.p.square_up_deg > 0 \
                and (self.tm.module(self.tile) or ('',))[0] != 'ladder' \
                and abs(wrap(want - o.yaw)) > math.radians(self.p.square_up_deg):
            # Facing between two tile axes (a room look ends on its last side view, 18 Nov):
            # square up before walking or crossing, the way the plan expects.
            # One phase, like the room views' own side turns (a 2-phase module turn here made
            # the course-2 replica as slow as the old turn back to the centre view).
            # (22 Nov overnight audit: centred on the tile too, unless on a module or in the
            # ladder look, whose look spot is off the centre on purpose)
            sq_c = None if on_module or self.ladder_peek is not None \
                else tuple(self.tm.grid.centre(self.tile))
            self.routine = Turn(want, replace(self.p.steps.turn_uneven, phases=1) if on_module
                                else self.p.steps.turn_flat, centre=sq_c)
            self.after = Step('left', self.tile, self.heading, kind(self.tile))
            self.say(o.t, f'at {self.tile}: {math.degrees(wrap(want - o.yaw)):+.0f} deg off '
                          f'the heading {DIRS[self.heading][2]}: TURN square first')
            self._hold_for_turn(o, on_module)        # (every turn on a module: finding 6)
            return None
        # (A tile the identifier calls stairs is the stairs here too: climbed from the flat gait,
        # never a reason to stay rugged; 21 Nov V41: (0, 2) read 'uneven' on the map.)
        steps_k = [replace(s_, kind='stairs')
                   if s_.action == 'forward' and (self.tm.module(s_.tile) or ('',))[0] == 'stairs'
                   else s_ for s_ in pl.steps]
        keep = self.use_terrain_node and rugged_soon(steps_k, on_module, self.p.rugged_bridge)
        turn_flat = self._turn_on_flat_next(o, first)
        if turn_flat:
            keep = False                    # a turn on flat ground next: the flat gait for it
        if self.use_terrain_node and self._stop_on_goal():
            keep = True                     # stopping on the module: stay rugged on it
        lb = self.tm.__dict__.get('look_back_at')
        if (self.use_terrain_node and lb is not None and self.p.look_back_s > 0
                and first.action == 'forward' and kind(lb[0]) != 'flat'
                and any(st.tile == lb[0] for st in pl.steps if st.action == 'forward')):
            # 21 Nov V47: the CROSS stopped on the arc's end tile (1, 1), the blocks, for the
            # look-back (V44 fix), but 'no module close ahead' (only flat tiles past it) sent
            # the flat gait with all four feet on the blocks. Stopping on a module: rugged.
            keep = True
        # (21 Nov gait audit, finding 2: the map's own 'unknown', not the planner's kind(),
        # which reads a visited tile 'flat': this check never fired after the first update.)
        if (self.use_terrain_node and self.after_side
                and self.tm.tile(self.tile).kind == 'unknown'
                and self.tile not in self.tm.__dict__.get('stood_flat', ())
                and (self.tm.module(self.tile) or ('',))[0] != 'flat'):
            # 20 Nov V31: the arc ended on course 3's blocks (1, 1), not mapped yet (round the
            # ladder's corner, in the sensors' blind spot); 'no module ahead' switched to the
            # flat gait on the blocks until the body tilted 9 deg. Off the ladder onto a tile
            # not known yet: rugged until the map or the identifier says it is flat.
            if not keep and self.unknown_rugged != self.tile:
                self.unknown_rugged = self.tile
                self.say(o.t, f'on {self.tile}, not mapped yet (after the ladder): keep the '
                              'rugged gait until it reads flat')
            keep = True
        self.keep_release = None
        cr = self.curtain_rugged
        at_curtain = (cr is not None and first.action == 'forward'
                      and cr[0] == edge_key(self.tile, first.tile))
        if self.use_terrain_node and at_curtain and (
                cr[1] is not None or o.node_state in RUGGED_STATES):
            # the rugged hold before a curtain (_curtain_rugged_wait, 22 Nov): asked, or held
            if not keep:
                self.keep_release = False
            keep = True
        if self.use_terrain_node and o.node_state == 'RUGGED_HOLD' and (
                kind(self.tile) == 'uneven' or self.after_side or self.tile == self.hold_tile):
            # On a module in the rugged gait, not crossing (after SideCross): keep it until the
            # next CROSS takes the robot off, or the node switches to flat on the slots (15 Nov,
            # course-2 replica with a 0.56 m doorway: the map read the ladder / the blocks not
            # 'uneven' after the sidestep, keep_rugged dropped, flat gait on the ladder).
            # Only until the node is crossing again: then the plan's own value, so it leaves
            # the module in the flat gait as usual (17 Nov: kept on, the node went RUGGED_HOLD at
            # the module's end and the robot walked on 0.89 m into the next tile, L-course sim).
            if not keep:
                self.keep_release = False
            keep = True
        if keep != self.keep_rugged:
            self.keep_rugged = keep
            self.say(o.t, 'another module close ahead: keep the rugged gait' if keep else
                     'no module close ahead: back to the flat gait after this one')
        key = edge_key(self.tile, first.tile)
        if first.action == 'forward' and seen_edge(self.tile, first.tile) == 'unknown' \
                and key not in self.tm.suspect \
                and self.tm.edge(self.tile, first.tile).blocked >= self.p.suspect_blocked:
            # Unseen, but part of a wall is in view along it (the end of a corridor wall
            # beside the robot): don't walk into it, plan round if there is a way.
            self.tm.suspect.add(key)
            seen = self.tm.edge(self.tile, first.tile).blocked
            self.say(o.t, f'edge {key} unseen with {seen:.0%} wall in view: suspect, re-plan')
            return Cmd()
        if first.action == 'forward' and kind(first.tile) == 'unknown' \
                and seen_edge(self.tile, first.tile) != 'curtain':   # can't see behind it
            if key not in self.tm.suspect:
                if self.look_since is None:
                    self.look_since = self._stand_t0(first.tile, o.t)
                    self.say(o.t, f'LOOK: next tile {first.tile} or the edge into it not seen')
                if o.t - self.look_since < self.p.look_s:
                    return Cmd()
                fs = self.tm.__dict__.get('map_frozen_since')
                if fs is not None and o.t - fs < self.p.look_frozen_max_s:
                    # 21 Nov (random curtain courses): the LOOK ran out while the map was frozen
                    # (out from under a curtain, then its clear): the edge never read, the WALK
                    # went on through the wall. The map's look starts once it is live again.
                    self.look_since = o.t
                    return Cmd()
                self.look_since = None
                if self.p.curtain_checks and self._check_floor(o) \
                        and not self.tm.edge(self.tile, first.tile).checked \
                        and key not in self.look_checked:
                    # Still unseen: a curtain hides what is behind it. One photo first.
                    self.look_checked.add(key)
                    if self.curtain_sides is None:
                        self.routine = CheckCurtain([key], self.p.curtain)
                    else:
                        self.routine = CheckCurtain([], self.p.curtain, confirm=True,
                                                    targeted=[key], found=self.curtain_found,
                                                    tm=self.tm, check_after=True,
                                                    sides=self.curtain_sides)
                    self.after = None
                    self.say(o.t, f'CHECK: edge {key} ahead hides the next tile: curtain?')
                    return None
                if seen_edge(self.tile, first.tile) == 'unknown':
                    self.tm.suspect.add(key)
                    self.say(o.t, f'edge {key} still unseen: suspect, re-plan')
                    return Cmd()
                if o.node_blocked and o.node_state in ('CROSSING', 'EXIT_CONFIRM'):
                    # 14 Nov L4w: on course 2's ladder, the terrain node stopped 0.30 m before
                    # its end wall; the far edge had read 'open' from the start tile, so the
                    # plan went straight on and this blind WALK (node in pass-through) walked
                    # into the wall. Held at an obstacle ahead: that edge is a wall.
                    # 22 Nov F23 (the user): kept for the run (fixed): the map redrew it 'open'
                    # 1.4 s later, the robot turned 180 deg on the ramps twice and walked into it
                    self.tm.edges[key] = EdgeInfo('wall', fixed=True)
                    self.say(o.t, f'the terrain node holds the robot at an obstacle ahead: edge '
                                  f'{key} is a wall (kept for the run), re-plan')
                    return Cmd()
                if key in self.tm.__dict__.get('wall_stops', ()):
                    # 23 Nov layout 12 (class J): the CROSS onto this tile had ended 'stopped
                    # at a wall' facing this edge; the map then read it open (its far tile never
                    # seen), and the blind WALK went into the arena's outer wall. A wall.
                    self.tm.edges[key] = EdgeInfo('wall', fixed=True)
                    self.say(o.t, f'the terrain node stopped at a wall facing edge {key} on '
                                  'the way here: a wall (kept for the run), re-plan')
                    return Cmd()
                self.say(o.t, f'tile {first.tile} still unseen: going on carefully')
        if first.action == 'forward' and key in self.tm.suspect:
            wait = self._suspect_relook(o, key, first.tile)
            if wait is not None:
                return wait if self.routine is None else None
        self.look_since = None
        if self._curtain_rugged_wait(o, first):
            # (before the blind count: each tick of the wait counted as a step into an unseen
            # tile, 'the map is not updating' after 0.3 s, sim_random35 seeds 1 / 3 / 7 / 11)
            return Cmd()
        if first.action == 'forward':
            self.blind = self.blind + 1 if kind(first.tile) == 'unknown' else 0
            if self.blind > self.p.max_blind:
                self.status = FAILED
                self.fail_reason = 'blind'
                self.say(o.t, f'{self.blind} steps in a row into unseen tiles: the map is not '
                              'seeing them (class map stale?), giving up')
                return Cmd()
        here = kind(self.tile)
        if (first.action == 'forward' and first.kind == 'uneven' and self.p.stairs_looks
                and not self.tm.stairs and self.tm.needs_face(first.tile, first.heading)
                and (self.tm.module(first.tile) or ('',))[0] not in ('ladder', 'ramps', 'flat',
                                                                     'roller')):
            # (21 Nov review: not for a tile identified as a ladder, ramps or flat: stairs read
            # as 'stairs (rises N cm)'; kept for blocks and unknown, stairs side-on look so)
            # A module not seen head-on this way may be stairs (13 Nov L1b: from the side they
            # read as a module): face it, still, before crossing; marked stairs re-plan.
            if self.face_wait is None or self.face_wait[0] != first.tile:
                self.face_wait = (first.tile, self._stand_t0(first.tile, o.t))
                self.say(o.t, f'module {first.tile} not seen head-on: look before the CROSS '
                              '(stairs?)')
            if o.t - self.face_wait[1] < self.p.stairs_look_s + 2.0:
                return Cmd()
            self.tm.faced.setdefault(first.tile, set()).add(first.heading % 2)
            self.say(o.t, f'module {first.tile}: no stairs seen, CROSS')
        # (from a module only with a turn after the next one: SideCross from there)
        side_here = here == 'flat' or (here == 'uneven' and self.p.side_from_module
                                       and self._turns_next(pl.steps)) \
            or self.p.ladder_side_always      # (the user: the ladder's slots known first)
        if (first.action == 'forward' and first.kind == 'uneven' and side_here
                and ((self.p.side_cross and self.p.side.cases)
                     or (self.p.ladder_arc and self._turns_next(pl.steps)))
                and self.tm.module(first.tile) is None and self.p.side.kind_wait_s > 0):
            # ladder_detect: SideCross only onto an identified ladder; wait a moment for it.
            # (The arc too: only onto an identified ladder, 19 Nov.)
            if self.kind_wait is None or self.kind_wait[0] != first.tile:
                self.kind_wait = (first.tile, self._stand_t0(first.tile, o.t))
                self.say(o.t, f'module {first.tile}: kind not known yet, waiting up to '
                              f'{self.p.side.kind_wait_s:.0f} s for it')
            if o.t - self.kind_wait[1] < self.p.side.kind_wait_s:
                return Cmd()
            kc = self.__dict__.get('kind_closer')
            if self.kind_wait[1] > -1e9 and self.p.side.kind_closer_s > 0 \
                    and (kc is None or kc[0] != first.tile):
                # 22 Nov F15: not identified in 8 s from the tile's centre, it was 2 s into the
                # approach; crossed unidentified, no ladder look, the room stop came late. Up to
                # the ladder look's spot first, and wait there kind_closer_s more.
                g = self.tm.grid
                yaw = grid_heading(g, first.heading)
                c = g.centre(self.tile)
                fwd = max(0.0, g.size / 2.0 - self.p.ladder_peek_clear) + self.p.ladder_peek_fwd
                spot = (float(c[0]) + fwd * math.cos(yaw), float(c[1]) + fwd * math.sin(yaw))
                self.kind_closer = (first.tile, None)
                if math.hypot(spot[0] - o.x, spot[1] - o.y) > 0.04:
                    self.routine = Walk(spot, yaw, WalkParams(**vars(self.p.steps.walk)))
                    self.after = Step('forward', self.tile, self.heading, kind(self.tile))
                    self.say(o.t, f'module {first.tile}: kind still not known: up '
                                  f'{100 * fwd:.0f} cm ahead of the centre of {self.tile}, then '
                                  f'up to {self.p.side.kind_closer_s:.0f} s more for it')
                    return None
                kc = self.kind_closer
            if self.kind_wait[1] > -1e9 and kc is not None and kc[0] == first.tile:
                if kc[1] is None:
                    self.kind_closer = kc = (first.tile, o.t)
                if o.t - kc[1] < self.p.side.kind_closer_s:
                    return Cmd()
            if self.kind_wait[1] > -1e9:
                # 23 Nov, the user: not known (a ladder's slots unknown), stop and look again,
                # never on without it (F7-F32: (1, 0) crossed unidentified in 9 runs).
                self.say(o.t, f'module {first.tile}: kind still not known: stop and look '
                              f'again (up to {self.p.side.kind_wait_s:.0f} s more)')
                self.kind_wait = (first.tile, o.t)
                return Cmd()
        if self.p.ladder_peek and self._ladder_peek(o, pl, first, kind):
            return Cmd() if self.routine is None else None
        if not self.p.ladder_peek and self._ladder_far_look(o, pl, first):
            return Cmd() if self.routine is None else None
        if self._door_look(o, first, here):
            return Cmd()
        if self.p.ladder_step_off and first.action != 'forward' and self._step_off(o, pl, kind):
            return None if self.routine is not None else Cmd()     # (Cmd: the stop, FAILED)
        if first.action == 'forward' and first.kind == 'stairs':
            # Over the stairs tile(s) with /climb_stairs, onto the tile after them.
            n = 1
            while n < len(pl.steps) and pl.steps[n].action == 'forward' \
                    and pl.steps[n].kind == 'stairs':
                n += 1
            du, dv, _ = DIRS[first.heading]
            last_stairs = pl.steps[n - 1].tile
            landing = (last_stairs[0] + du, last_stairs[1] + dv)
            g = self.tm.grid
            behind = (self.tile[0] - du, self.tile[1] - dv)
            eb = self.tm.edge(self.tile, behind)
            room = eb.state == 'open' and not eb.fixed and kind(behind) == 'flat'
            # (never the AI gait onto a roller, docs/PLAN_roller.md: the AI gait is stairs-only)
            ai = self.p.stairs_ai and not any(self._roller_at(st.tile) for st in pl.steps[:n])
            if self.p.stairs_ai and not ai:
                self.say(o.t, 'a roller among the stairs tiles: not in the AI gait')
            if ai:
                self.routine = AIStairs(tuple(g.centre(self.tile)),
                                        grid_heading(g, first.heading), landing,
                                        tuple(g.centre(landing)), self.p.climb, self.p.ai)
            else:
                self.routine = Climb(tuple(g.centre(self.tile)), grid_heading(g, first.heading),
                                     landing, replace(self.p.climb, room_behind=room))
            self.after = Step('forward', landing, first.heading, kind(landing))
            self.climb_from, self.climb_tiles = self.tile, [s.tile for s in pl.steps[:n]]
            mid = getattr(self.tm, 'stairs_mid', None)
            if mid is not None and mid[0] == self.tile and mid[1] == first.heading:
                self.routine.stairs_xy = mid[2]       # read during the look: no wait for it
                self.say(o.t, f"stairs' middle {100 * mid[3]:+.0f} cm left (read facing them "
                              'before): lining up on it')
            what = (f'CLIMB over {n} stairs tile(s) to {landing}'
                    + (' in the AI gait' if ai else
                       '' if room else f' (no room behind: edge to {behind} {eb.state})'))
        elif first.action == 'forward' and self.use_terrain_node and (
                first.kind == 'uneven' or (o.node_state == 'RUGGED_HOLD' and (
                    self.after_side or self.keep_release is False and (
                        here == 'uneven' or self.tile == self.hold_tile)))):
            # (after SideCross the robot stands on the module: off it always with the node, in
            # the rugged gait, whatever the map says about the tile ahead; 21 Nov gait audit,
            # findings 4 / 6: held on a module (after a held turn, or a new executor's hold)
            # with no module close ahead too: a WALK off it in the hold stayed rugged in
            # pass-through, no zone exit. With one ahead, the WALK in the hold as before.)
            last, n = merge_cross(pl.steps)
            if self.p.stairs_looks and not self.tm.stairs:
                # Not on into a module not seen head-on: that one gets its look first.
                k = 1
                while k < n and not self.tm.needs_face(pl.steps[k].tile, pl.steps[k].heading):
                    k += 1
                last, n = pl.steps[k - 1], k
            # 21 Nov V44: the arc ended at the ladder's edge (still the ladder), the CROSS onto
            # its end tile (1, 1), the blocks, went over them whole to (1, 2): the look-back at
            # (1, 1) was 'too late' and the room (0, 1) beside it never looked at. A look-back
            # due on a tile of this crossing: the crossing stops on that tile.
            lb = self.tm.__dict__.get('look_back_at')
            lb_stop = None
            if lb is not None and self.p.look_back_s > 0:
                for k in range(n):
                    if pl.steps[k].tile == lb[0]:
                        last, n, lb_stop = pl.steps[k], k + 1, lb[0]
                        break
            nxt = pl.steps[n] if n < len(pl.steps) else None
            turn = (0 if nxt is None or nxt.tile != last.tile
                    else 1 if nxt.action == 'left' else -1 if nxt.action == 'right' else 0)
            backed = first.tile in self.tm.__dict__.get('backed_off', ())
            switching = o.node_state in ('SWITCH_TO_FLAT', 'SWITCH_TO_RUGGED', 'APPROACH')
            if backed and self.p.ladder_arc and turn and n == 1 and here == 'flat':
                # Backed off the ladder (BackOff): the arc from here whatever gait the node is
                # in (the arc sends the rugged code itself, pass-through); a gait switch under
                # way settles first (at most 6 s). The node may stay CROSSING: the ladder's
                # edge is under the front feet (course 2 replica, seed 2).
                w = getattr(self, 'backed_wait', None)
                if w is None or w[0] != first.tile:
                    w = self.backed_wait = (first.tile, o.t)
                if switching and o.t - w[1] < 6.0:
                    return Cmd()
            # (21 Nov, the low floor: the CROSS stopped on the low flat tile before the ladder,
            # stop_on_low_goal, holds the rugged gait there; the arc from that hold, as from a
            # BackOff, not a CROSS planned first that the node ends at once on going FLAT.)
            m_here = self.tm.module(self.tile)
            held_flat = (self.p.stop_on_low_goal and o.node_state == 'RUGGED_HOLD'
                         and m_here is not None and m_here[0] == 'flat')
            # (arc_from_module: from a module tile in front of the ladder too, the slopes on
            # course 2; not from a ladder or the stairs; from the rugged hold or crossing there)
            from_module = (self.p.arc_from_module and here == 'uneven'
                           and (m_here is None or m_here[0] not in ('ladder', 'stairs'))
                           and self.tile not in self.tm.stairs
                           and o.node_state in ('RUGGED_HOLD', 'CROSSING', None))
            where = None
            # 22 Nov F16 / the user (teleop): always sideways on and sideways off a ladder - the
            # head-on crossing stuck at its frame (F13-F16), at 0.24 and at 0.36 m/s
            side_always = self.p.ladder_side_always and self._ladder_at(first.tile)
            if side_always and n != 1:
                # (the ladder alone: the modules after it merged into this crossing are the
                # next steps, from the tile past it)
                last, n = first, 1
                nxt = pl.steps[1] if len(pl.steps) > 1 else None
                turn = (0 if nxt is None or nxt.tile != last.tile
                        else 1 if nxt.action == 'left' else -1 if nxt.action == 'right' else 0)
            if (self.p.ladder_turn_by_level and turn and n == 1 and nxt is not None
                    and self._ladder_at(first.tile) and not side_always):
                where = self._ladder_turn_where(o, first.tile, nxt)
            if (where is None and self.p.ladder_arc and turn and n == 1 and not side_always
                    and (here == 'flat' or from_module)
                    and (o.node_state in (None, 'FLAT') or (backed and not switching)
                         or held_flat or from_module)
                    and self._arc(o, pl, first, nxt, n)):
                if from_module:
                    self.say(o.t, f'the arc from the module {self.tile} (arc_from_module)')
                return None
            case = self._side_case(first)
            roller = self._roller_at(first.tile)
            if roller:
                # (the roller, docs/PLAN_roller.md: SideCross only with roller_strategy
                # 'side_in', entering across the pipe; 'forward' / 'side_off': the CROSS)
                case = self._roller_side_case(first)
            # From a flat tile in the flat gait, as before; or (side_from_module) from a module
            # in the rugged gait onto an identified ladder (20 Nov V14-V17: a ramp tile first).
            side_flat = here == 'flat' and o.node_state in (None, 'FLAT')
            side_module = ((self.p.side_from_module or where == 'before') and here == 'uneven'
                           and bool(case) and o.node_state in (None, 'FLAT', 'RUGGED_HOLD'))
            if where == 'after':
                side_flat = side_module = False   # straight on, then SideOff (_step_off)
            straight_side = False
            ladder_d_stop = False
            if side_always:
                # 23 Nov, the user: the ladder's slots decide, never the tile the robot stands
                # on (the blocks / roller check, layout 1556, dropped). The body along the slots
                # on the ladder, never a turn on it:
                # case 1 (slots along the heading, ladder case D): straight on to its centre,
                #   then off it sideways to the plan's side (SideOff, _step_off) or straight on;
                # cases 2 / 3 (slots across, case C): turn here to the plan's next way, sideways
                #   onto its centre, then straight off; straight over: turn left here, sideways
                #   on, sideways off straight on (straight_side).
                from .module_kind import ladder_case
                lc = ladder_case(self._ladder_slots(first.tile), first.heading)
                if lc is None:
                    # (the user: slots not known: stop and look again, never on without them)
                    lw = self.__dict__.get('slots_wait')
                    if lw is None or lw[0] != first.tile or o.t - lw[1] >= 10.0:
                        self.slots_wait = (first.tile, o.t)
                        self.say(o.t, f'ladder {first.tile}: which way its slots run not known '
                                      'yet: stop and look again')
                    return Cmd()
                if o.node_state not in (None, 'FLAT', 'RUGGED_HOLD'):
                    gw = self.__dict__.get('ladder_gait_wait')
                    if gw != first.tile:
                        self.ladder_gait_wait = first.tile
                        self.say(o.t, f'ladder {first.tile}: wait for the gait to settle '
                                      f'({o.node_state}) first')
                    return Cmd()
                if lc == 'D':
                    case = None                       # no SideCross: the CROSS straight on
                    ladder_d_stop = bool(turn)
                    self.say(o.t, f'ladder {first.tile}: slots along the way (case 1): straight '
                                  'onto its centre, then '
                                  + (f'sideways off to the {nxt.action}' if turn
                                     else 'straight off'))
                else:
                    side_module = here == 'uneven'
                    side_flat = not side_module
                    case = (f' (ladder case {"2" if turn == 1 else "3" if turn == -1 else "C"}: '
                            'slots across the way)')
                    if not turn:
                        # straight over: facing across the way, sideways onto it, then (SideOff,
                        # _step_off) sideways off onto the tile past it, the turn back there
                        straight_side, last, n = True, first, 1
            if ((self.p.side_cross or (roller and case is not None) or where == 'before'
                 or side_always)
                    and (turn or straight_side) and n == 1
                    and (side_flat or side_module)
                    and self.tm.edge(self.tile, first.tile).gap >= self.p.side.min_gap
                    and case is not None):
                g = self.tm.grid
                out_h = nxt.heading if turn else (first.heading + 1) % 4
                out = grid_heading(g, out_h)
                centre = tuple(g.centre(self.tile))
                tp = replace(self.p.steps.turn_uneven if side_module else self.p.steps.turn_flat,
                             combine=False)
                c0, c1 = g.centre(self.tile), g.centre(last.tile)
                into = self.p.side.into
                # TODO(roller, docs/PLAN_roller.md): over a roller the sidestep must stop with
                # the whole body past the pipe: set `into` from its position (tm.roller_at:
                # 0-1 along +u / +v; from the entry edge `at` entering along +axis, 1 - at
                # along -axis) plus its radius, half the body's 0.37 m width and a margin,
                # once the bags give the pipe's place on the robot's map. side.into for now.
                stop = c1 if into <= 0 else c0 + (c1 - c0) * (0.5 + into / g.size)
                # (and from a low or high tile onto it: the step sideways tilts the body,
                # _level_step; the SideOff off it straight on checks its own tiles)
                sp = (replace(self.p.side, tilt_max=max(self.p.side.tilt_max,
                                                        self.p.side.tilt_max_module))
                      if side_module or self._level_step(self.tile, last.tile) else self.p.side)
                self.routine = SideCross(centre, out, tuple(stop),
                                         Turn(out, tp, centre=centre), sp)
                self.after = Step('forward', last.tile, out_h, 'uneven')
                self.keep_rugged = True           # the node stays rugged after the leg
                self.steps += 1
                how = (f'turn {nxt.action}' if turn else 'turn left')
                self.say(o.t, f'from {self.tile}{" (a module)" if side_module else ""}: SIDE '
                              f'over {last.tile}{case}: {how} '
                              f'here, then sideways onto it, facing {DIRS[out_h][2]}'
                              + (', then sideways off it straight on' if straight_side else '')
                              + f' (plan cost {pl.cost:.1f}, {len(pl.steps)} step(s) left)')
                return None
            side = turn if self.p.cross_side_offset > 0 else 0
            self.turn_centre = None
            self.routine, self.after = self._cross(last, first, side), last
            self.routine.centre_lane = self.lane_centre
            if self.after_side or o.node_state == 'RUGGED_HOLD':
                # Straight on from where SideCross (or a held turn) left the robot: on a module
                # the centring is a sidestep across it (17 Nov F3 462.7-466.2 s: 30 cm sideways
                # over the ladder's slats after a stairs look had made a new executor and lost
                # after_side; the rear slid 12 cm onto the wall line; K1, L5f, F1, F5 alike).
                # 22 Nov overnight audit (the user: always centre before the next action):
                # 29 of 35 crossings from the hold started over 5 cm off; on floor (a tile
                # identified flat, read flat, a low / high flat tile) centre sideways first in
                # the held gait. Never after SideCross, never on a module.
                if self.after_side or not self._floor_here():
                    self.routine.centring = False
                else:
                    self.routine.centre_lat_tol = 0.04
            if side:
                self.say(o.t, f'turning {nxt.action} on {last.tile} next: lining up '
                              f'{100 * self.p.cross_side_offset:.0f} cm to the {nxt.action} first')
            # (overnight audit: with the centre lane on every crossing (the tile line) the lane
            # bias has no effect: not set, not logged)
            if turn and self.p.cross_lane_bias > 0 and not self.p.centre_lane_all and not (
                    self.p.ladder_centre_lane and self._ladder_at(last.tile)):
                self.lane_bias = turn * self.p.cross_lane_bias
                self.say(o.t, f'turning {nxt.action} on {last.tile} next: terrain node lane '
                              f'{100 * self.p.cross_lane_bias:.0f} cm to the {nxt.action} '
                              '(where the footing allows)')
            if self.push_next:
                self.routine.force_push, self.push_next = True, False
            if last.tile == self.goal and self.final_goal:
                self.routine.goal_reach = self.p.goal_reach
            carried = self._carried_past(last, nxt, kind, seen_edge)
            stop = (last.tile == self.goal and self._stop_on_goal()) or last.tile == lb_stop \
                or carried or ladder_d_stop
            into_room = self._roller_at(last.tile) and self._roller_into_room(last, nxt)
            if stop and self._roller_at(last.tile) and not into_room:
                # 22 Nov review: a stop on the roller tile's centre is on its pipe, mid-dash; the
                # crossing goes over it whole (the overshoot cap still stops it past)
                self.say(o.t, f'{last.tile} is a roller: not stopped on (on its pipe), crossed '
                              'whole')
                stop, lb_stop, carried = False, None, ''
            elif into_room:
                # 23 Nov layouts 6, 23, 1559 (classes A / K): crossed whole, the node carried
                # the robot over the roller into the room past it (off limits) every time, and
                # back. With a turn planned on it next (taken off it by SideOff), or a room past
                # it: stop on it, no dash. Entered across the pipe, its place known: where the
                # feet are clear of it (planner.roller_stop_spot; layout 23: the tile's centre
                # is 0.16 m from the pipe, the front feet on it), short of it (no dash) or past.
                stop = True
                spot = self._roller_spot(last.tile, last.heading)
                self.say(o.t, f'{last.tile} is a roller with a room or a turn past it: stop on '
                              'it' + (' (no dash)' if spot is None else
                                      f', {100 * spot:+.0f} cm from its centre, the feet clear '
                                      'of the pipe' + (' (short of it, no dash)'
                                                       if spot < 0 else '')))
            if self._ladder_at(first.tile) or self._ladder_at(last.tile):
                # 22 Nov F14, the user: any push onto / over a ladder at the fast speed, never
                # the slow one (the slow push does not get it up the frame)
                self.routine.push_speed = self.p.ladder_push_speed
            if stop:
                self.routine.stop_on = True
                spot = self._roller_spot(last.tile, last.heading) if into_room else None
                if spot is not None:
                    self.routine.stop_along = -spot
                    self.routine.before_pipe = spot < 0
                if self._ladder_at(last.tile) and self.p.ladder_centre_reach > 0:
                    # 22 Nov F13: the node stopped 0.50 m short of the ladder's centre (its
                    # raised frame read as an obstacle), and SideOff began half on the slats.
                    # Held short of the centre: on to it, at the low-tile-to-ladder speed (the
                    # user: a slow push does not get it onto the ladder).
                    self.routine.goal_reach = self.p.ladder_centre_reach
                    self.routine.push_speed = self.p.ladder_push_speed
                    self.routine.ladder_push = True
                if last.tile == lb_stop:
                    self.say(o.t, f"the arc's end tile {lb_stop}: stop on it to look round "
                                  '(not across it)')
                elif carried:
                    self.say(o.t, f'{last.tile}: {carried}: stop on it (not across it)')
            elif self.p.flat_goal_overrun > 0 and (self.tm.tile(last.tile).kind == 'flat'
                                                   or self._low_flat(last.tile)) \
                    and (nxt is None or nxt.action != 'forward'):
                # (Not with straight on next: random course 2 off the arc, the node crossing
                # on into the module ahead was the plan's next CROSS; held, it went FLAT and
                # had to start again, 3 s.)
                self.routine.overrun = self.p.flat_goal_overrun
            if self.p.roller_overrun > 0 and not self.routine.stop_on \
                    and self.roller_speed_now is not None:
                half = (self.routine.tile_size or self.tm.grid.size) / 2
                self.routine.fast_cap = half + self.p.roller_overrun
            what = f'CROSS {n} tile(s) to {last.tile}'
        else:
            if turn_flat:
                # 21 Nov V41: a CROSS onto the low tile (1, 2) stopped at its wall with the node
                # still CROSSING; 'another module close ahead' (the stairs, the blocks) kept the
                # rugged gait and the turn ran through the node, which steered: 20-27 cm off the
                # centre in a walled corner, roll 23 deg, pitch -35 deg, abort. On flat ground
                # the crossing ends first (the flat gait, as V40 on the same tile), then the
                # turn, which centres to within its centre_tol (6 cm).
                if self.turn_flat_since is None:
                    self.turn_flat_since = o.t
                if o.t - self.turn_flat_since < self.p.turn_flat_wait_s:
                    self.keep_rugged = False
                    if o.node_state != 'SWITCH_TO_FLAT':
                        self._ask_finish(o, f'turning {first.action} on flat ground ({self.tile}) '
                                            'next', again_s=4.0)
                    return Cmd()
                self.say(o.t, f'terrain node still {o.node_state} after '
                              f'{self.p.turn_flat_wait_s:.0f} s: turning as it is')
            self.turn_flat_since = None
            door, curtain = None, False
            if first.action == 'forward':
                e = self.tm.edge(self.tile, first.tile)
                door = e.gap_xy if e.state in ('open', 'curtain') else None
                curtain = e.state == 'curtain'
            sp = self.p.steps
            if curtain:
                sp = replace(sp, walk=replace(sp.walk, speed=self.p.curtain.speed))
            if o.node_state in RUGGED_STATES and first.action == 'forward':
                # The rugged gait walks on further after a stop: stop earlier.
                sp = replace(sp, walk=replace(sp.walk, carry=self.p.rugged_carry))
            if (first.action != 'forward' and self.use_terrain_node and o.node_state == 'FLAT'
                    and here in ('uneven', 'stairs')):
                # The 3-phase turn is for the rugged gait on a module. In the flat gait the
                # robot is on flat floor whatever the map says: a flat tile 6 cm off the
                # floor level flickered to 'uneven' and got the slow turn (12 Nov, T9c).
                here = 'flat'
            if first.action != 'forward':
                # Several turns in a row on this tile (a look behind, 14 Nov): one turn
                # straight to the last heading, not 90 deg at a time with a settle each.
                k = 1
                while k < len(pl.steps) and pl.steps[k].action != 'forward' \
                        and pl.steps[k].tile == first.tile:
                    k += 1
                if k > 1 and here == 'flat' and self._mid_turn_photo(o, pl.steps[0].heading,
                                                                     pl.steps[k - 1].heading):
                    # 23 Nov curtain review (R5): a turn round on floor sweeps past a wall that
                    # may be a curtain, seen by no photo (none while turning): half way first,
                    # the free photo there, then the rest of the turn
                    k = 1
                    self.say(o.t, f'turn round on {self.tile}: half way first, a wall that may '
                                  'be a curtain in view there')
                if k > 1:
                    first = pl.steps[k - 1]
            self.routine = routine_for(first, here, self.tm.grid, sp, door_xy=door)
            if (isinstance(self.routine, Turn) and here in ('uneven', 'stairs')
                    and self._floor_here()):
                # 22 Nov overnight audit: a floor tile the map reads 'uneven' (a low / high
                # flat tile) turns with the flat tile's centring, in the held gait
                ft = self.p.steps.turn_flat
                self.routine.p = replace(self.routine.p, centre_time=ft.centre_time,
                                         centre_tol=ft.centre_tol, recentre_tol=None,
                                         recentre_time=None, phase_max_deg=None)
            if first.action != 'forward':
                # 21 Nov gait audit (finding 6): the hold for every turn on a module. It was
                # only when a CROSS followed: a WALK off the module in the hold left it in the
                # rugged gait and pass-through, without the node's zone exit (random course 2:
                # wall contact, 15 rugged zones instead of 8). With flat ground next the turn
                # went through the crossing node instead (V41: capped at 0.24 rad/s, its
                # centring held forward; module turns 24.2 s crossing against 16.7 s held).
                # The step off the module after the held turn is a CROSS now (the forward
                # branch above: node in RUGGED_HOLD on this tile), so the node's zone exit
                # takes the rugged gait off on the flat ground.
                fwd = next((st for st in pl.steps if st.action == 'forward'), None)
                self._hold_for_turn(o, here == 'uneven')
                if fwd is not None and abs(fwd.tile[0] - self.tile[0]) \
                        + abs(fwd.tile[1] - self.tile[1]) == 1:
                    self.turn_toward = fwd.tile          # (_cut_turn: a wall there now)
                if fwd is not None and fwd.kind == 'stairs' and isinstance(self.routine, Turn):
                    # The climb's CENTRE lines up on the stairs itself: no re-centring after
                    # the turn (21 Nov review; a CROSS from the rugged hold doesn't centre, so
                    # the turn's re-centring stays before a CROSS).
                    self.routine.p = replace(self.routine.p, recentre_last=False)
            if first.action != 'forward' and getattr(self.routine, 'centre', None) is not None:
                self.routine.centre = self._turn_point(
                    self.tile, o.yaw, grid_heading(self.tm.grid, first.heading),
                    here in ('uneven', 'stairs'), first.heading)
            ckey = edge_key(self.tile, first.tile)
            if curtain and ckey in self.tm.camera_curtains and type(self.routine) is Walk:
                # found by the camera: the crossing proves it (CurtainWalk); terrain possible
                # either side (22 Nov): a pitch is the module, not the proof
                w = self.routine
                tilt = self.p.walk_tilt_deg or 10.0
                if not self._curtain_flat_both(first.tile) \
                        or self._level_step(self.tile, first.tile):
                    # (a low / high tile either side too: 23 Nov layout study, class D)
                    tilt = max(tilt, self.p.curtain.terrain_tilt_deg)
                self.routine = CurtainWalk(w.target, w.heading, w.p, door_xy=door,
                                           cp=self.p.curtain, tilt_deg=tilt,
                                           tilt_s=self.p.walk_tilt_s, key=ckey)
                self.routine.handover = (self.p.curtain.roller_handover
                                         and self.use_terrain_node
                                         and not self._known_flat(first.tile))
            if curtain:
                self.routine.freeze_map, self.routine.freeze_why = True, 'through a curtain'
            self.after = first
            what = f'{self.routine.name} {first}'
        self.after_side = False
        self.steps += 1
        if self.steps > self.p.max_steps:
            self.routine = None
            self.status = FAILED
            self.fail_reason = 'steps'
            self.say(o.t, f'{self.p.max_steps} steps without reaching {self.goal}: give up on it')
            return Cmd()
        self.say(o.t, f'from {self.tile}: {what} (plan cost {pl.cost:.1f}, '
                      f'{len(pl.steps)} step(s) left)')
        return None

    def _past_stairs(self, o: ExecObs) -> bool:
        """Tell whether the robot is beyond the last stairs tile, along the climb."""
        g = self.tm.grid
        du, dv, _ = DIRS[self.after.heading]
        local = g.to_local((o.x, o.y))
        last = self.climb_tiles[-1]
        return (local[0] - last[0]) * du + (local[1] - last[1]) * dv > 0.3

    def _ground_flat(self, o: ExecObs) -> bool:
        """Tell whether the tile under the robot is flat floor (the visited start tile counts)."""
        t = self.tm.grid.tile_of((o.x, o.y))
        info = self.tm.tiles.get(t)
        if info is None:
            return False
        if info.kind == 'flat':
            return True
        # 21 Nov gait audit (finding 2): 'unknown' but visited is the start tile before the
        # first map update, nothing else. Any other such tile was stood on without being
        # classified (the tile under the robot never is; a CROSS marks the tiles it went
        # over visited): V31's blocks at the arc's end counted as flat floor, and the goal
        # and stuck checks sent the flat gait on them. Never a tile the identifier calls a
        # module.
        if info.kind != 'unknown' or not info.visited:
            return False
        if (self.tm.module(t) or ('',))[0] in MODULE_KINDS:
            return False
        stood = self.tm.__dict__.get('stood_flat')
        return t in stood if stood else t == self.start_tile

    def _ladder_sides(self, ladder: Tile, heading: int) -> List[Tuple[int, Tile]]:
        """Return [(+1 left / -1 right, tile)] beside the ladder, entered along `heading`."""
        out = []
        for s_ in (1, -1):
            du, dv, _ = DIRS[(heading + s_) % 4]
            out.append((s_, (ladder[0] + du, ladder[1] + dv)))
        return out

    def _side_unread(self, ladder: Tile, side: Tile) -> bool:
        """
        Tell whether the ladder's side towards `side` still needs a look (_ladder_peek).

        Its edge not read; or open, the tile past it neither stood on nor a room yet, with one
        of its other three edges not read (a room needs all its walls read: the simulator's
        rooms beside the ladder read 'open' from the tile before it, their walls only later).
        """
        e = self.tm.edge(ladder, side).state
        if e == 'unknown':
            return True
        if e not in ('open', 'curtain') or self.tm.tile(side).visited \
                or side in getattr(self.tm, 'rooms', {}):
            return False
        return any(self.tm.edge(side, (side[0] + du, side[1] + dv)).state == 'unknown'
                   for du, dv, _ in DIRS if (side[0] + du, side[1] + dv) != ladder)

    def _ladder_peek(self, o: ExecObs, pl, first: Step, kind) -> bool:
        """
        Before going onto an identified ladder: the ladder look (True: under way, wait).

        22 Nov, the user: rooms beside a ladder were only found after crossing it (simulator:
        rooms (2, +-1) on the ladder (2, 0) at 99.6 s, the crossing at 83 s; course 2 V57 / V58
        the 'room' (0, 1) beside the ladder (1, 1) 20-45 s after it). From the tile before the
        ladder, its far edge or a side (edge, or the tile past an opening) not read: to the
        furthest point that still leaves room to turn (ladder_peek_clear from the ladder's near
        edge), still ladder_peek_s; a side still not read: ladder_peek_deg towards it, still,
        each side, then square again. Reads the map only (the room finder, the edges), no
        photos. Once per ladder and direction (TileMap ladder_peeked, (ladder, heading % 2)).
        The far edge still not read after it, straight over: suspect, re-plan (as the far-edge
        look).
        """
        ladder = first.tile
        if (not self.use_terrain_node or first.action != 'forward' or len(pl.steps) < 2
                or not self._ladder_at(ladder) or self._ladder_at(self.tile)
                or self.tile in self.tm.stairs or self.climbing):
            self.ladder_peek = None
            return False
        peeked = self.tm.__dict__.setdefault('ladder_peeked', set())
        nxt = pl.steps[1]
        du, dv, _ = DIRS[first.heading]
        beyond = (ladder[0] + du, ladder[1] + dv)
        straight = nxt.action == 'forward' and nxt.tile == beyond
        out = None                                   # the tile beside it the route turns to
        if nxt.action != 'forward' and nxt.tile == ladder:
            k = 1
            while k < len(pl.steps) and pl.steps[k].action != 'forward':
                k += 1
            if k < len(pl.steps):
                out = pl.steps[k].tile
        key = edge_key(ladder, beyond)
        far_unknown = straight and self.tm.edge(ladder, beyond).state == 'unknown' \
            and key not in self.tm.suspect
        pk = self.ladder_peek
        axis = first.heading % 2          # once per ladder and direction (22 Nov review)
        mine = pk is not None and pk['L'] == ladder and pk.get('axis') == axis
        if (ladder, axis) in peeked and not mine:
            if far_unknown:
                self.tm.suspect.add(key)
                self.say(o.t, f'the ladder {ladder}: its far edge to {beyond} still not read '
                              'after the ladder look: suspect, re-plan')
                return True
            return False
        sides = [(s_, t) for s_, t in self._ladder_sides(ladder, first.heading) if t != out]
        unread = [(s_, t) for s_, t in sides if self._side_unread(ladder, t)]
        g = self.tm.grid
        yaw0 = grid_heading(g, first.heading)
        if not mine:
            if not far_unknown and not unread:
                return False
            c = g.centre(self.tile)
            fwd = max(0.0, g.size / 2.0 - self.p.ladder_peek_clear)
            p_ = (float(c[0]) + fwd * math.cos(yaw0), float(c[1]) + fwd * math.sin(yaw0))
            pk = self.ladder_peek = {'L': ladder, 'axis': axis,
                                     'P': (float(p_[0]), float(p_[1])),
                                     'phase': 'look', 't': None, 'views': [], 'k': 0}
            what = ([f'its far edge to {beyond}'] if far_unknown else []) + [
                f'its {"left" if s_ > 0 else "right"} side ({t})' for s_, t in unread]
            self.say(o.t, f'the ladder {ladder}: {", ".join(what)} not read: the ladder look '
                          f'from {100 * fwd:.0f} cm ahead of the centre of {self.tile}, still '
                          f'{self.p.ladder_peek_s:.1f} s')
            if math.hypot(p_[0] - o.x, p_[1] - o.y) > 0.04:
                self.routine = self.peek_routine = Walk(pk['P'], yaw0,
                                                        WalkParams(**vars(self.p.steps.walk)))
                self.after = Step('forward', self.tile, self.heading, kind(self.tile))
                return True
        on_module = kind(self.tile) == 'uneven' or o.node_state in RUGGED_STATES
        if pk['phase'] == 'look':
            if pk['t'] is None:
                pk['t'] = o.t
            if o.t - pk['t'] < self.p.ladder_peek_s:
                return True
            if not unread:
                return self._ladder_peek_done(o, pk, sides, beyond, far_unknown)
            if o.node_state not in (None, 'FLAT'):
                # (22 Nov review: the node in the rugged gait, e.g. CROSSING with keep_rugged
                # off a module: no 45 deg turns through it; the still look only)
                self.say(o.t, f'the ladder {ladder}: the node is {o.node_state}, not FLAT: no '
                              '45 deg looks, the still look only')
                return self._ladder_peek_done(o, pk, sides, beyond, far_unknown)
            a = math.radians(self.p.ladder_peek_deg)
            # (22 Nov, the user: ladder_peek_fwd further forward before the 45 deg looks, and
            # back square on that spot before each look: each side's view, then square again)
            pk['views'] = [v for s_, _ in unread for v in (yaw0 + s_ * a, yaw0)]
            d2 = self.p.ladder_peek_fwd
            pk['P2'] = (pk['P'][0] + d2 * math.cos(yaw0), pk['P'][1] + d2 * math.sin(yaw0))
            pk['yaw0'], pk['anchored'] = yaw0, set()
            pk['phase'], pk['k'] = 'turn', 0
            self.say(o.t, f'the ladder {ladder}: ' + ', '.join(
                f'{"left" if s_ > 0 else "right"} side ({t}) still not read' for s_, t in unread)
                + f': look {self.p.ladder_peek_deg:.0f} deg towards it, still '
                f'{self.p.ladder_peek_s:.1f} s')
        if pk['phase'] == 'hold':
            vk = pk['views'][pk['k']] - pk.get('yaw0', yaw0)
            if abs(math.atan2(math.sin(vk), math.cos(vk))) > 0.1:      # (a side's view: still)
                if pk['t'] is None:
                    pk['t'] = o.t
                if o.t - pk['t'] < self.p.ladder_peek_s:
                    return True
            pk['k'] += 1
            if pk['k'] >= len(pk['views']):
                return self._ladder_peek_done(o, pk, sides, beyond, far_unknown)
            pk['phase'] = 'turn'
        if pk['phase'] == 'turn':
            k, anchor = pk['k'], pk.get('P2', pk['P'])
            side_view = abs(math.atan2(math.sin(pk['views'][k] - pk.get('yaw0', yaw0)),
                                       math.cos(pk['views'][k] - pk.get('yaw0', yaw0)))) > 0.1
            if side_view and k not in pk.setdefault('anchored', set()) \
                    and math.hypot(anchor[0] - o.x, anchor[1] - o.y) > 0.03:
                # forward to the look spot (the first time), or back onto it, square, before
                # each side's look (22 Nov, the user)
                pk['anchored'].add(k)
                self.routine = self.peek_routine = Walk(
                    anchor, pk.get('yaw0', yaw0), WalkParams(**vars(self.p.steps.walk)))
                self.after = Step('forward', self.tile, self.heading, kind(self.tile))
                self.say(o.t, f'the ladder {ladder}: onto the look spot '
                              f'{100 * math.hypot(anchor[0] - o.x, anchor[1] - o.y):.0f} cm '
                              'away, square, before the look')
                return True
            if k == len(pk['views']) - 1:
                # (22 Nov F13: the look cut off after its last turn - a wall misread, 'no way' -
                # was not marked done and ran again in full, 30 s)
                self.tm.__dict__.setdefault('ladder_peeked', set()).add(
                    (ladder, pk.get('axis', 0)))
            tp = (replace(self.p.steps.turn_uneven, phases=1) if on_module
                  else self.p.steps.turn_flat)
            self.routine = self.peek_routine = Turn(pk['views'][k], tp, centre=anchor)
            self.after = Step('left', self.tile, self.heading, kind(self.tile))
            self._hold_for_turn(o, on_module)
            pk['phase'], pk['t'] = 'hold', None
            return True
        return True

    def _ladder_peek_done(self, o: ExecObs, pk, sides, beyond, far_unknown: bool) -> bool:
        """
        End the ladder look: log what the sides read; once per ladder. False: plan on.

        Straight over with the far edge still not read: it is suspect (as the far-edge look),
        True: re-plan first.
        """
        ladder = pk['L']
        self.tm.__dict__.setdefault('ladder_peeked', set()).add((ladder, pk.get('axis', 0)))
        self.ladder_peek = None
        rooms = getattr(self.tm, 'rooms', {})
        cands = self.tm.__dict__.get('room_candidates', {})
        notes = [f'far edge {self.tm.edge(ladder, beyond).state}']
        for s_, t in sides:
            e = self.tm.edge(ladder, t).state
            room = ' (a room)' if t in rooms else ' (a room candidate)' if t in cands else ''
            walls = [(t[0] + du, t[1] + dv) for du, dv, _ in DIRS
                     if (t[0] + du, t[1] + dv) != ladder]
            unread = [w for w in walls if self.tm.edge(t, w).state == 'unknown']
            notes.append(f'{"left" if s_ > 0 else "right"} {t}: edge {e}{room}'
                         + (f', its edges to {", ".join(map(str, unread))} not read'
                            if unread and e != 'wall' else ''))
        self.say(o.t, f'the ladder {ladder}: look done: ' + '; '.join(notes))
        if far_unknown and self.tm.edge(ladder, beyond).state == 'unknown':
            self.tm.suspect.add(edge_key(ladder, beyond))
            self.say(o.t, f'the ladder {ladder}: its far edge to {beyond} still not read after '
                          'the ladder look: suspect, re-plan')
            return True
        return False

    def _level_step(self, a: Tile, b: Tile) -> bool:
        """
        Tell whether a sideways move from tile a to tile b steps up or down (a low / high tile).

        Either tile a low flat tile (identified flat, read uneven; low_seen), a high one
        (_high_flat), or an identified flat tile whose level (module_kind's levels) is
        low_tile_drop or more off the floor's (the median level of the identified flat tiles;
        not the ladder's own, which its slots pull down ~10 cm). 23 Nov layouts 14, 18, 1555:
        sideways onto / off a ladder next to a tile 13 cm down, the body rolled 22 deg as the
        feet stepped down (the simulator's wedges alike, side.tilt_max_module), and the 20 deg
        limit stopped the run.
        """
        low = self.tm.__dict__.get('low_seen', set())
        for t in (a, b):
            if t in low or self._low_flat(t) or self._high_flat(t):
                return True
        o = getattr(self, 'last_obs', None)
        lv = self.tm.__dict__.get('levels') or {}
        flat = sorted(z for t, z in lv.items() if (self.tm.module(t) or ('',))[0] == 'flat')
        if not flat:
            return False
        floor = flat[len(flat) // 2]
        for t in (a, b):
            if (self.tm.module(t) or ('',))[0] != 'flat':
                continue
            z = lv.get(t) if o is None else self._level(t, o)
            if z is not None and abs(z - floor) >= self.p.low_tile_drop:
                return True
        return False

    def _level(self, t: Tile, o: ExecObs) -> Optional[float]:
        """Return a tile's floor level (module_kind levels; own tile: the base less 0.30 m)."""
        z = self.tm.__dict__.get('levels', {}).get(t)
        if z is None and t == self.tile and getattr(o, 'z', None) is not None \
                and not getattr(o, 'odom_bad', False):
            z = float(o.z) - 0.30
        return z

    def _turn_tile_rank(self, t: Tile, other: Tile, o: ExecObs) -> Tuple[int, str]:
        """
        Rank a tile to turn on beside a ladder: 0 terrain / high flat, 1 low flat, 2 unknown.

        3: never (a ladder, stairs, a roller). Low: flat and low_tile_drop or more below
        `other` (module_kind levels), or (no levels) identified flat but read uneven.
        """
        m = (self.tm.module(t) or ('',))[0]
        if m in ('ladder', 'stairs', 'roller') or t in self.tm.stairs:
            return 3, m or 'stairs'
        if m and m != 'flat':
            return 0, f'terrain ({m})'
        k = self.tm.tile(t).kind
        if m == 'flat' or k == 'flat':
            # (levels only flat against flat, 22 Nov review: a high flat tile beside raised
            # terrain read 'low'; the terrain's level is not a floor)
            mo = (self.tm.module(other) or ('',))[0]
            flat_other = mo == 'flat' or (not mo and self.tm.tile(other).kind == 'flat')
            za = self._level(t, o)
            zb = self._level(other, o) if flat_other else None
            if za is not None and zb is not None and za < zb - self.p.low_tile_drop:
                return 1, f'low flat ({100 * (zb - za):.0f} cm below {other})'
            if (za is None or zb is None) and self._low_flat(t):
                return 1, 'low flat (identified flat, read uneven)'
            return 0, 'flat' if za is None or zb is None else 'high flat'
        if k == 'uneven':
            return 0, 'terrain'
        return 2, k

    def _ladder_turn_where(self, o: ExecObs, ladder: Tile, nxt: Step) -> Optional[str]:
        """
        Choose where to turn at the ladder ahead when a room is possible on its other side.

        'before' (SideCross: the turn on this tile, sideways onto the ladder, straight off it),
        'after' (straight onto it, SideOff onto the tile beside it, the turn there), or None:
        no room possible there (that edge a wall), as before (the arc first). 22 Nov, the user:
        no arc when the rooms beside the ladder need looking at; the turn on the higher tile.
        """
        du, dv, _ = DIRS[nxt.heading]
        out = (ladder[0] + du, ladder[1] + dv)
        du, dv, _ = DIRS[(nxt.heading + 2) % 4]
        other = (ladder[0] + du, ladder[1] + dv)
        e = self.tm.edge(ladder, other).state
        if e == 'wall' or other in self.tm.stairs:
            return None
        ra, wa = self._turn_tile_rank(self.tile, out, o)
        rb, wb = self._turn_tile_rank(out, self.tile, o)
        if ra == 3 and rb == 3:
            return None                  # (neither: as before, 22 Nov review)
        where = 'before' if ra <= rb and ra != 3 else 'after'
        key = (ladder, where)
        if getattr(self, 'turn_where_said', None) != key:
            self.turn_where_said = key
            at = f'on {self.tile} before it' if where == 'before' else f'on {out} after it'
            self.say(o.t, f'the ladder {ladder}: a room possible on {other} (edge {e}): no arc; '
                          f'the turn {at} ({self.tile}: {wa}; {out}: {wb})')
        return where

    def _ladder_far_look(self, o: ExecObs, pl, first: Step) -> bool:
        """
        Before going straight over an identified ladder: its far edge read first (True: wait).

        21 Nov V45: the wall past the ladder (1, 0)-(2, 0) read at 856 s; the start's grid fit
        at 857 s moved the grid 16 cm and made the tile map anew, and that wall was not read
        again in 20 s standing 30 cm off the start tile's centre. The plan went straight over
        the ladder to (2, 0), no arc; on the ladder the wall read (it had, 1 s before the step
        on, once centred), no turn on the slats: a back-off. Now: centred on this tile (a WALK,
        over 8 cm off), then standing still up to ladder_look_s for the far edge; still not
        read: it is suspect (the plan then takes the arc where there is one).
        """
        if (not self.use_terrain_node or self.p.ladder_look_s <= 0 or first.action != 'forward'
                or (self.tm.module(first.tile) or ('',))[0] != 'ladder' or len(pl.steps) < 2):
            return False
        du, dv, _ = DIRS[first.heading]
        beyond = (first.tile[0] + du, first.tile[1] + dv)
        nxt = pl.steps[1]
        key = edge_key(first.tile, beyond)
        if (nxt.action != 'forward' or nxt.tile != beyond or key in self.tm.suspect
                or self.tm.edge(first.tile, beyond).state != 'unknown'):
            self.ladder_look = None
            return False
        g = self.tm.grid
        c = g.centre(self.tile)
        lk = self.ladder_look
        if lk is None or lk[0] != key:
            off = math.hypot(c[0] - o.x, c[1] - o.y)
            self.say(o.t, f'the ladder {first.tile}: its far edge to {beyond} not read yet: '
                          + (f'to the centre of {self.tile} ({100 * off:.0f} cm off), then '
                             if off > 0.08 else '')
                          + f'stand and look up to {self.p.ladder_look_s:.0f} s before going on')
            self.ladder_look = lk = (key, None)
            if off > 0.08:
                self.routine = Walk(tuple(c), grid_heading(g, self.heading),
                                    WalkParams(**vars(self.p.steps.walk)))
                self.after = Step('forward', self.tile, self.heading, self.tm.tile(self.tile).kind)
                return True
        if lk[1] is None:
            self.ladder_look = lk = (key, o.t)
        if o.t - lk[1] < self.p.ladder_look_s:
            return True
        self.tm.suspect.add(key)
        self.say(o.t, f'the ladder {first.tile}: its far edge to {beyond} still not read after '
                      f'{self.p.ladder_look_s:.0f} s: suspect, re-plan')
        return True

    def _turn_on_flat_next(self, o: ExecObs, first: Step) -> bool:
        """
        Tell whether the next step is a turn on flat ground with the terrain node still crossing.

        Flat: the map or the identifier says so (a low flat tile reads 'uneven' on the map: the
        identifier's 'flat' counts), and the identifier doesn't call it a module. Then the
        crossing is finished first and the turn is in the flat gait (V41).
        """
        if (first.action == 'forward' or not self.use_terrain_node or self.turn_flat_since is None
                and o.node_state not in ('CROSSING', 'EXIT_CONFIRM')):
            return False
        if self.turn_flat_since is not None and o.node_state not in (
                'CROSSING', 'EXIT_CONFIRM', 'SWITCH_TO_FLAT'):
            return False
        m = (self.tm.module(self.tile) or ('',))[0]
        if m in ('ladder', 'blocks', 'ramps', 'stairs', 'roller') or self.tile in self.tm.stairs:
            return False
        if self.tm.tile(self.tile).kind == 'flat' or self._ground_flat(o):
            return True
        if m != 'flat':
            return False
        if self.turn_flat_since is not None:
            return True                       # (decided: the switch to flat is under way)
        # 21 Nov gait audit (finding 3): only the identifier says flat, the map reads the tile
        # 'uneven'. A frozen identifier 'flat' on a module (V48: the blocks (1, 1) stepped on
        # as 'stairs'; V40 / V48 blocks read 'flat' from afar) took the module for floor and
        # finished the crossing there: the flat gait on the blocks. A low flat tile has the
        # body level on it; a module tilts it. The body must say so too (as _low_tile), and
        # not on a tile _low_tile already found not level.
        p = self.p
        return (o.tilt_deg is not None and o.tilt_deg < p.low_tile_level_deg
                and self.tile not in self.tm.__dict__.get('low_not_level', ()))

    def _ask_finish(self, o: ExecObs, why: str, again_s: float = 8.0):
        if getattr(o, 'odom_bad', False):
            # 17 Nov C1: FAST-LIO jumping on the ladder; the pose put the robot on a flat tile
            # and _watch_stuck asked for the flat gait on the slats. Where the robot stands is
            # not known: keep the gait (rugged on terrain is safe), finish nothing.
            if o.t - self.last_odom_note > 8.0:
                self.last_odom_note = o.t
                self.say(o.t, f'{why}, but the odometry is jumping (FAST-LIO): no flat gait '
                              'now, the crossing is not finished')
            return
        if o.t - self.last_finish > again_s:
            self.finish_request, self.last_finish = True, o.t
            self.say(o.t, f'{why}: finish the crossing (terrain node to FLAT, flat gait)')

    def _floor_here(self) -> bool:
        """Say if the robot's own tile is floor (sideways centring safe), not a module."""
        t = self.tile
        if t in self.tm.stairs or self._ladder_at(t):
            return False
        m = (self.tm.module(t) or ('',))[0]
        if m:
            return m == 'flat'
        return self.tm.tile(t).kind == 'flat' or t in self.tm.__dict__.get('stood_flat', ())

    def _centre_after_climb(self, o: ExecObs) -> bool:
        """Walk back to the landing's centre once after a stairs climb (F31). True: started."""
        land = self.tm.__dict__.get('centre_after_climb')
        if land is None or o.node_state not in (None, 'FLAT'):
            return False
        self.tm.__dict__['centre_after_climb'] = None
        if tuple(self.tile) != land:
            return False
        g = self.tm.grid
        c = g.centre(self.tile)
        off = math.hypot(c[0] - o.x, c[1] - o.y)
        if off <= self.p.landing_centre_tol:
            return False
        self.centred_final = True
        self.routine = Walk(tuple(c), grid_heading(g, self.heading),
                            WalkParams(**vars(self.p.steps.walk)))
        self.after = Step('forward', self.tile, self.heading, self.tm.tile(self.tile).kind)
        self.say(o.t, f"after the stairs: {off * 100:.0f} cm from the landing's centre: back to "
                      'it first (the camera then reads the wall ahead)')
        return True

    def _finish_at_goal(self, o: ExecObs) -> Optional[Cmd]:
        """
        On the goal tile: end the crossing on flat ground, then walk to the tile's centre.

        Returns a command to wait with, or None (with self.routine set: walk to the centre).
        On a module the node keeps its rugged gait; the caller keeps commanding a stop so
        the node does not abort at the wall.
        """
        if not self.use_terrain_node:
            return None
        if o.node_state not in (None, 'FLAT', 'ABORTED') and self._ground_flat(o) \
                and not self.keep_rugged:
            if self.finish_since is None:
                self.finish_since = o.t
            if o.t - self.finish_since < 12.0:
                if o.node_state != 'SWITCH_TO_FLAT':
                    self._ask_finish(o, 'on the goal tile, on flat ground')
                return Cmd()
            self.say(o.t, f'terrain node still {o.node_state} after 12 s: arrived as it is')
            return None
        if self.centred_final or not (o.node_state in (None, 'FLAT') or (
                o.node_state == 'RUGGED_HOLD' and self._floor_here())):
            return None
        g = self.tm.grid
        c = g.centre(self.tile)
        if math.hypot(c[0] - o.x, c[1] - o.y) <= self.p.final_centre_tol:
            return None
        self.centred_final = True
        self.routine = Walk(tuple(c), grid_heading(g, self.heading),
                            WalkParams(**vars(self.p.steps.walk)))
        self.after = Step('forward', self.tile, self.heading, self.tm.tile(self.tile).kind)
        self.say(o.t, f'on the goal tile {math.hypot(c[0] - o.x, c[1] - o.y) * 100:.0f} cm '
                      'from its centre: WALK to the centre')
        return None

    def _watch_stuck(self, o: ExecObs):
        """
        Ask for a height map clear round the robot when the terrain node holds a WALK / TURN.

        Mid-crossing on flat ground, the node holds the robot when the map shows obstacles at
        its feet and ahead: junk the map keeps (fabric of a curtain pushed into before it was
        known as one, walls drawn thick). Its exit check can't pass and it aborts after 10 s
        at the 'wall' (random courses, 8 Nov). A real wall is back in the next scan.
        """
        held = (o.node_blocked and o.node_state in ('CROSSING', 'EXIT_CONFIRM')
                and not isinstance(self.routine, Cross))
        # Only on flat ground: on a module the node holds the robot at the module's end wall
        # on purpose, and a clear there wiped the map under the feet mid-turn (12 Nov, T7b /
        # T9: 4-5 clears per run). On flat ground the crossing is over: end it.
        if not held or not self._ground_flat(o) or self.keep_rugged:
            self.stuck_since = None
            return
        if self.stuck_since is None:
            self.stuck_since = o.t
        elif o.t - self.stuck_since > 1.0:
            self._ask_finish(o, 'terrain node holds the robot mid-crossing on flat ground')

    def _only_way(self, here: Tile, ahead: Tile) -> bool:
        """Tell whether the goal is out of reach with the edge here-ahead closed."""
        key = edge_key(here, ahead)
        saved = self.tm.edges.get(key)
        self.tm.edges[key] = EdgeInfo('wall', fixed=True)
        try:
            kind, edge = from_tile_map(self.tm)
            return plan(kind, edge, here, self.heading, self.goal, known=list(self.tm.tiles),
                        p=self.p.plan) is None
        finally:
            if saved is None:
                del self.tm.edges[key]
            else:
                self.tm.edges[key] = saved

    def _check_curtains(self, o: ExecObs) -> bool:
        """
        Start CHECK if candidate walls are in view (once per pose), or the targeted wall.

        With the mission's rules (curtain_sides): the walls in view it allows (a free photo,
        confirmed by a second frame on a hit), and on the goal facing `face`, the wall it
        sent the robot to (curtain_target: up to targeted_frames frames, then checked).
        """
        if not self.p.curtain_checks or not self._check_floor(o):
            return False
        target = None
        if (self.curtain_target is not None and not self.target_asked
                and self.tile == self.goal and self.heading == self.face):
            target = self.curtain_target
        if target is None and self.checked_at == (self.tile, self.heading):
            return False
        if target is None and (self._roller_at(self.tile) or self._ladder_at(self.tile)):
            # (23 Nov merge, layout 23: a free photo on the roller right after the stop clear
            # of its pipe broke the planned SideOff (it backed off instead); no free photos on
            # a roller or a ladder: the step off them comes first)
            return False
        if target is None and self._free_photo_blocked(o):
            # 23 Nov curtain review (R2a): only after a clear of the height map round the
            # robot (a curtain walked through, an odometry height jump), or while the freeze
            # that ends in one lasts; not after every tilt / rocking freeze (the protect_s
            # after crossing a module hid the curtain straight ahead on arrival, sim_random35
            # curtain_terrain seed 3).
            # 22 Nov sim_random35 seed 11: a free photo right after walking through the exit
            # curtain, the map just cleared round the robot and not re-made: the camera's ray
            # met no wall nearer and the detection was pinned on the course's outer wall 2.5 m
            # on (a 'curtain' out of the arena, opened at the end: 124 ticks of wall contact).
            # No free photos while the map is frozen or just live again (protect_s).
            return False
        back = self.p.curtain.stand_back_m
        if target is not None and back > 0 and not self.stood_back \
                and self.tm.tile(self.tile).kind == 'flat':
            # stand back first (less on a wall behind: the body's 0.31 m half length)
            self.stood_back = True
            du, dv, _ = DIRS[self.heading]
            behind = (self.tile[0] - du, self.tile[1] - dv)
            k = edge_key(self.tile, behind)
            free = k in self.tm.passed or self.tm.edge(self.tile, behind).state in (
                'open', 'curtain')
            back = back if free else min(back, 0.12)
            g = self.tm.grid
            yaw = grid_heading(g, self.heading)
            cx, cy = g.centre(self.tile)
            self.routine = StandBack((float(cx) - back * math.cos(yaw),
                                      float(cy) - back * math.sin(yaw)), yaw,
                                     self.p.steps.walk)
            self.after = None
            self.say(o.t, f'facing {target}: {back:.2f} m back first, the camera sees more of '
                          'it')
            return True
        self.checked_at = (self.tile, self.heading)
        if self.curtain_sides is None:
            walls = candidate_walls(self.tm, o.x, o.y, o.yaw, self.p.curtain)
            if not walls:
                return False
            self.routine, self.after = CheckCurtain(walls, self.p.curtain), None
            self.say(o.t, f'CHECK: {len(walls)} unchecked wall(s) in view: curtain?')
            return True
        walls = [k for k in candidate_walls(self.tm, o.x, o.y, o.yaw, self.p.curtain,
                                            sides=self.curtain_sides) if k != target]
        if not walls and target is None:
            return False
        self.target_asked = self.target_asked or target is not None
        self.routine = CheckCurtain(walls, self.p.curtain, confirm=True,
                                    targeted=[target] if target is not None else (),
                                    found=self.curtain_found, tm=self.tm,
                                    sides=self.curtain_sides)
        self.after = None
        self.say(o.t, (f'CHECK: facing {target} (targeted)' if target is not None else 'CHECK:')
                 + (f' {len(walls)} candidate wall(s) in view' if walls else '')
                 + ': curtain?')
        return True

    def _mid_turn_photo(self, o: ExecObs, mid: int, end: int) -> bool:
        """
        Say if a free photo facing `mid` (a turn round's half way to `end`) has a wall (R5).

        Only on the way: the turn takes the shorter way from the yaw now (off the grid after
        the room photos' turns, a 180 deg plan turned the other way round: layout run 1563).
        """
        if (not self.p.curtain_checks or self.curtain_sides is None
                or (self.tile, mid) == self.checked_at or not self._check_floor(o)
                or self._free_photo_blocked(o)):
            return False
        g = self.tm.grid
        d_end = wrap(grid_heading(g, end) - o.yaw)
        d_mid = wrap(grid_heading(g, mid) - o.yaw)
        if d_mid * d_end <= 0.0 or abs(d_mid) >= abs(d_end):
            return False
        cx, cy = g.centre(self.tile)
        return bool(candidate_walls(self.tm, float(cx), float(cy), grid_heading(g, mid),
                                    self.p.curtain, sides=self.curtain_sides))

    def _free_photo_blocked(self, o: ExecObs) -> bool:
        """Tell whether free photos wait: a clear of the height map round the robot (R2a)."""
        cleared = self.tm.__dict__.get('cleared_t', -math.inf)
        why = self.tm.__dict__.get('map_frozen_why', 'curtain')
        clearing = self.tm.__dict__.get('map_frozen_since') is not None and (
            'curtain' in why or 'height jump' in why)
        return o.t - cleared < self.p.curtain.free_after_clear_s or clearing

    def _check_floor(self, o: ExecObs) -> bool:
        """
        Tell whether a curtain check may be taken here: standing on floor, not on a module.

        21 Nov (curtain_detect C15 / C16): the robot slipped on the ladder in the 0.5 s it stood
        still for the photo (and turning there). The mission's floor rule (curtain_floor:
        identified flat, stood on level, the start), else the map's flat; never in the rugged
        gait.
        """
        if o.node_state == 'RUGGED_HOLD' and not self.p.curtain.flat_only:
            # 22 Nov F4: the mission sent the robot to check walls from the blocks (the tile
            # before a curtain may be terrain); held still in the rugged hold there, no photo
            # was taken ('0 frame(s)') and the curtain wall was marked checked. 22 Nov, the
            # user: the photos on any terrain, standing still in the rugged hold (the ladder,
            # a roller too; the turn to face a wall on the ladder is still never planned).
            return True
        if o.node_state not in (None, 'FLAT') or self.tile in self.tm.stairs:
            return False
        floor = getattr(self, 'curtain_floor', None)
        if floor is not None:
            return bool(floor(self.tile))
        info = self.tm.tile(self.tile)
        return info.kind == 'flat' or (info.visited and info.kind == 'unknown')

    def _not_a_curtain(self, o: ExecObs, r: 'CurtainWalk'):
        """
        Take the crossing's word over the camera's: a retry, then the edge a wall again.

        21 Nov review: FAST-LIO's distance made good is least sure while the fabric covers the
        lidar, so one stall is not enough. The first prove_retries failures: backed off, the
        curtain kept, the executor ends (FAILED, 'not curtain': the mission chooses again,
        the same way is tried again). After that: a wall again (not fixed, the camera saw it:
        the hits are cleared and the wall is kept out of the checks until the final round,
        TileMap.not_curtains), the far tile's flat drawing (if it came only from the curtain)
        taken back; fixed (and checked) for good after prove_fixed_after failures.
        """
        key = r.key
        cp = self.p.curtain
        g = self.tm.grid
        here = g.tile_of((o.x, o.y))
        n = self.tm.curtain_proof_fails[key] = self.tm.curtain_proof_fails.get(key, 0) + 1
        self.tile = here if here in key else self.tile
        self.status, self.fail_reason = FAILED, 'not curtain'
        if n <= cp.prove_retries:
            self.say(o.t, f'edge {key}: the crossing says no curtain ({r.why}): once more '
                          f'({n} of {cp.prove_retries + 1}); back on {self.tile}')
            return
        fixed = n >= cp.prove_fixed_after
        self.tm.edges[key] = EdgeInfo('wall', fixed=fixed, checked=fixed)
        self.tm.camera_curtains.discard(key)
        self.tm.not_curtains.add(key)
        self.tm.curtain_hits.pop(key, None)
        undone = self.tm.undraw_flat(key)
        self.say(o.t, f'edge {key} is NOT a curtain ({r.why}; {n} crossing(s) failed): a wall '
                 + ('again, fixed and checked' if fixed else 'again (asked once more at the '
                    'end)')
                 + (f', {", ".join(str(t) for t in undone)} no longer drawn flat'
                    if undone else '') + f'; back on {self.tile}')

    def _stop_on_goal(self) -> bool:
        """
        Tell whether the CROSS onto the goal must stop on it (a module), not cross it whole.

        The mission's room photos (stop_on_goal), and any goal to face a way from (face: a
        look or a curtain check from a module): random course 5 (17 Nov), a curtain check from
        the ladder (1, -2): every CROSS onto it went over the ladder and the blocks beyond as one
        zone and stopped a tile past it, 'ended on (2, -2)' / '(0, -2)', back and forth for
        230 s. Not stairs (the climb).
        """
        if self.stop_on_goal:
            return True
        if self.p.stop_on_low_goal and self._low_flat(self.goal):
            return True
        if self._high_flat(self.goal):
            return True                 # (22 Nov F25: a high flat tile, rugged on it)
        return (self.face is not None and self.tm.tile(self.goal).kind == 'uneven'
                and self.goal not in self.tm.stairs)

    def take_rugged_request(self) -> bool:
        """Tell whether to hold the rugged gait now (once; SideCross, Cross.stop_on, a turn)."""
        if self.hold_request:
            self.hold_request = False
            return True
        r = self.routine
        if isinstance(r, (SideCross, Cross, ArcCross)) and r.rugged_request:
            r.rugged_request = False
            to = self.after.tile if isinstance(self.after, Step) else self.tile
            if isinstance(r, Cross) and self._terrain_module(to):
                # 22 Nov F1: the stop on the blocks held the node rugged but keep_rugged stayed
                # the plan's (off: no module close ahead), pushed the next tick: RUGGED_HOLD ->
                # SWITCH_TO_FLAT on the blocks. Kept, as the other holds, until the CROSS off it.
                if not self.keep_rugged:
                    self.keep_release = False
                self.keep_rugged, self.hold_tile = True, to
            return True
        return False

    def _terrain_module(self, t: Tile) -> bool:
        """Say if tile t is terrain to hold the rugged gait on (the identifier's module)."""
        m = (self.tm.module(t) or ('',))[0]
        return m in ('ladder', 'blocks', 'ramps', 'roller') or self._high_flat(t) or (
            self.tm.tile(t).kind == 'uneven' and m != 'flat' and t not in self.tm.stairs
            and m != 'stairs')

    def _high_flat(self, t) -> bool:
        """
        Tell whether t is a high flat tile: a step on and off it, rugged on it (22 Nov F25).

        F25: the high flat tile (1, 0) (13 cm over the floor round it), marked by the WALK's
        step-up stop, was still the identifier's 'flat': the CROSS onto it from the blocks
        stopped on it in the rugged hold, then 'no more terrain on the route', the flat gait
        on it, and the WALK off it down 13 cm onto (1, -1) in the flat gait. A tile marked by a
        step-up stop (step_marked) or found high by _mark_high_tiles.
        """
        return t is not None and tuple(t) in self.tm.__dict__.get('step_marked', ())

    def _mark_high_tiles(self, o: ExecObs):
        """
        Mark identified flat tiles low_tile_drop or more over an identified flat neighbour.

        module_kind's floor levels (the median height of each tile seen); a marked tile is
        planned as a module (tilt_marked: CROSS on and off it) and held rugged on (_high_flat).
        Not the start tile, nor the stairs' tiles.
        """
        lv = self.tm.__dict__.get('levels') or {}
        if not lv or self.p.low_tile_drop <= 0:
            return
        marked = self.tm.__dict__.setdefault('step_marked', set())
        stood = self.tm.__dict__.get('stood_flat', ())
        for t, z in list(lv.items()):
            if t in marked or t in stood or t in self.tm.stairs \
                    or (self.tm.module(t) or ('',))[0] != 'flat':
                continue
            for du, dv, _ in DIRS:
                n = (t[0] + du, t[1] + dv)
                zn = lv.get(n)
                if zn is None or n in self.tm.stairs \
                        or (self.tm.module(n) or ('',))[0] != 'flat' \
                        or self.tm.edge(t, n).state == 'wall':
                    continue
                if z - zn >= self.p.low_tile_drop:
                    marked.add(t)
                    self.tm.__dict__.setdefault('tilt_marked', set()).add(t)
                    self.say(o.t, f'{t}: a high flat tile ({100 * (z - zn):.0f} cm over {n}): '
                                  'crossed on and off in the rugged gait, held rugged on it')
                    break

    def _module_gait_wait(self, o: ExecObs) -> bool:
        """
        On an identified module with the terrain node FLAT: the rugged hold first (True: wait).

        22 Nov F1: on the blocks (2, 0) in the flat gait (the hold above dropped), a curtain
        check turned -94 deg, walked 44 cm to the centre (33 deg tilt) and turned -172 deg:
        pitch -35 deg, abort. Before any turn, walk or look there: the terrain node to
        RUGGED_HOLD standing (as SideCross), module_hold_settle_s for the gait, keep_rugged until
        the CROSS off the module. Only the identifier's ladder / blocks / ramps / roller (a low
        flat tile the map reads 'uneven' stays flat: 12 Nov T9c), with the robot within
        module_hold_inside of the tile's centre (not at its edge after the zone's exit).
        """
        p = self.p
        mh = self.module_hold
        if (p.module_hold_inside <= 0 or not self.use_terrain_node
                or o.node_state not in ('FLAT', 'RUGGED_HOLD', 'SWITCH_TO_RUGGED')):
            return False
        m = (self.tm.module(self.tile) or ('',))[0]
        g = self.tm.grid
        off = g.to_local((o.x, o.y)) - self.tile          # (in tiles)
        inside = max(abs(float(off[0])), abs(float(off[1]))) * g.size <= p.module_hold_inside
        if mh is not None and mh[0] == self.tile:
            if mh[1] is None:
                return False                        # (settled, or given up)
            if o.node_state == 'RUGGED_HOLD':
                mh[2] = o.t if mh[2] is None else mh[2]
                if o.t - mh[2] >= p.module_hold_settle_s:
                    self.module_hold = [self.tile, None, None]
                    return False
            else:
                mh[2] = None
            if o.t - mh[1] >= p.module_hold_wait_s:
                self.say(o.t, f'on the {m} {self.tile}: the terrain node still {o.node_state} '
                              f'after {o.t - mh[1]:.0f} s: on as it is')
                self.module_hold = [self.tile, None, None]
                return False
            return True
        if o.node_state != 'FLAT' or m not in ('ladder', 'blocks', 'ramps', 'roller') \
                or not inside:
            return False
        self.say(o.t, f'on the {m} {self.tile} with the terrain node FLAT (the flat gait): '
                      f'rugged hold first, {p.module_hold_settle_s:.1f} s for the gait')
        self.hold_request = True
        if not self.keep_rugged:
            self.keep_release = False
        self.keep_rugged, self.hold_tile = True, self.tile
        self.module_hold = [self.tile, o.t, None]
        return True

    def _known_flat(self, t: Tile) -> bool:
        """Say if tile t is known flat floor: the map's flat, seen (not drawn behind a curtain)."""
        m = (self.tm.module(t) or ('',))[0]
        if t in self.tm.stairs or (m and m != 'flat'):
            return False
        if self.tm.tile(t).kind != 'flat':
            return False
        drawn = self.tm.curtain_flat.get(t)
        # (drawn behind a curtain: known flat only if the map had read it flat before; the
        # lidar may see the floor under a curtain, 21 Nov review. 23 Nov layout 19, class E:
        # and the identifier calls it flat: a ladder behind the curtain, its top level with the
        # floor, read flat from afar; the walk through it in the flat gait, 'body pitched'.
        # No identifier in the run: the map alone, as before)
        return drawn is None or (drawn[1] is not None and drawn[1].kind == 'flat'
                                 and (m == 'flat' or not self.tm.modules))

    def _curtain_flat_both(self, far: Tile) -> bool:
        """Say if both sides of the curtain step from this tile onto `far` are known flat."""
        return self._known_flat(self.tile) and self._known_flat(far)

    def _curtain_handover(self, o: ExecObs, walk: 'CurtainWalk'):
        """
        Hand the step on to the terrain node: a curtain walk onto a tile not known flat.

        23 Nov layout study (the user: through a curtain, treat the tile behind as possibly the
        roller): the rest of the step is a CROSS from where the robot stands (no centring back),
        in the rugged gait the hold already has, the roller's dash armed (maybe_roller): the
        node stands before a pipe it sees, then dashes over it; none seen, the usual speed.
        Held at the cloth, the push through is the dash (Cross._dash_push); the CROSS proves
        the curtain (R0).
        """
        first = self.after
        c = self._cross(first, first)
        c.centring = False
        c.curtain = True
        if walk.key is not None and walk.key in self.tm.camera_curtains:
            g = self.tm.grid
            c.curtain_key, c.curtain_cp = walk.key, self.p.curtain
            c.curtain_from = tuple(float(v) for v in g.centre(self.tile))
        c.maybe_roller = c.from_curtain = True
        c.dash_v = self.p.roller_speed if self.p.roller_speed > 0 else c.dash_v
        c.dash_pause = self.p.roller_dash_pause
        c.centre_lane = self.lane_centre
        c.freeze_map, c.freeze_why = False, ''
        self.keep_rugged, self.hold_tile = True, first.tile
        if self.keep_release is None:
            self.keep_release = False             # the CROSS off the far tile takes it off
        self.routine = c
        self.say(o.t, f'from {self.tile}: CROSS on through the curtain {walk.key} onto '
                      f'{first.tile} (maybe terrain: the roller dash armed)')

    def _handover_overrun(self, o: ExecObs, r) -> None:
        """
        Arm the flat-goal stop on the CROSS on through a curtain once its tile reads flat.

        23 Nov layout check (class C, layouts 116, 214, 246, 1014, 1026): the handover CROSS
        is built without the usual goal stop (the tile behind the cloth not known yet); onto
        flat ground the node crossed on and stopped at a wall 1.9 m past the target. The
        mapper reads the tile as the robot comes onto it: flat (or a low flat tile), the stop
        flat_goal_overrun past its centre, as any CROSS onto flat ground.
        """
        if not isinstance(r, Cross) or not getattr(r, 'from_curtain', False) \
                or r.overrun is not None or r.stop_on or self.p.flat_goal_overrun <= 0:
            return
        last = self.after.tile if isinstance(self.after, Step) else None
        if last is None or self._roller_at(last):
            return
        if self.tm.tile(last).kind == 'flat' or self._low_flat(last):
            r.overrun = self.p.flat_goal_overrun
            self.say(o.t, f'{last} behind the curtain reads flat: stop '
                          f'{100 * r.overrun:.0f} cm past its centre')

    def _curtain_rugged_wait(self, o: ExecObs, first: Step) -> bool:
        """
        Before a step through a curtain: the rugged hold unless both sides are flat (True: wait).

        22 Nov, the user: the terrain before and after a curtain is not necessarily flat ground.
        The tile behind is never seen first (the lidar stops at the cloth; a curtain the camera
        found is drawn flat for the plan): through it in the flat gait onto blocks or a ramp, or
        pushed through in pass-through off one, is how the robot falls. Unless both sides are
        known flat floor: the terrain node to RUGGED_HOLD standing (as SideCross), the gait's
        rugged_settle_s, then the step as before (a WALK through in the hold's pass-through, or
        the CROSS from it); keep_rugged until the CROSS off the far tile (its zone exit back to
        the flat gait). No node, or the hold not there after rugged_wait_max_s: on as before.
        """
        cp = self.p.curtain
        if (not cp.rugged_unless_flat or not self.use_terrain_node or first.action != 'forward'
                or self.tm.edge(self.tile, first.tile).state != 'curtain'
                or o.node_state is None
                or (not cp.rugged_always and self._curtain_flat_both(first.tile))):
            self.curtain_rugged = None
            return False
        key = edge_key(self.tile, first.tile)
        cr = self.curtain_rugged
        if cr is not None and cr[0] == key:
            if cr[1] is None:
                return False                       # (settled, or given up: the step as before)
            if o.node_state == 'RUGGED_HOLD':
                cr[2] = o.t if cr[2] is None else cr[2]
                if o.t - cr[2] >= cp.rugged_settle_s:
                    self.curtain_rugged = [key, None, None]
                    return False
            else:
                cr[2] = None
            waited = o.t - cr[1]
            if waited >= cp.rugged_wait_max_s:
                self.say(o.t, f'curtain {key}: the terrain node still {o.node_state} after '
                              f'{waited:.0f} s, not settled in RUGGED_HOLD: through as it is')
                self.curtain_rugged = [key, None, None]
                return False
            return True
        if o.node_state == 'RUGGED_HOLD':
            self.curtain_rugged = [key, None, None]      # rugged already: the hold kept on
            self.keep_rugged, self.hold_tile = True, first.tile
            return False
        if o.node_state in ('CROSSING', 'EXIT_CONFIRM'):
            # 23 Nov layout study run 8: a CROSS onto the roller ended at the curtain (the node
            # still CROSSING); 'rugged already' made the step through it a WALK in the node's
            # pass-through, no hold, no proof. The user's rule: the rugged hold first, standing
            # still, then through (from a module a CROSS: keep_release, the CROSS off the far
            # tile ends it).
            self.keep_release = False
        sides = ', '.join(f'{t} {"flat" if self._known_flat(t) else "maybe terrain"}'
                          for t in (self.tile, first.tile))
        why = 'always rugged through a curtain' if cp.rugged_always else \
            'not both sides known flat floor'
        self.say(o.t, f'curtain {key}: {why} ({sides}): rugged hold '
                      f'first, {cp.rugged_settle_s:.1f} s for the gait, then through it')
        self.hold_request = True
        if not self.keep_rugged:
            self.keep_release = False              # the CROSS off the far tile takes it off
        self.keep_rugged, self.hold_tile = True, first.tile
        self.curtain_rugged = [key, o.t, None]
        return True

    def _hold_for_turn(self, o: ExecObs, on_module: bool):
        """
        Before a turn on a module with the terrain node still crossing: the rugged hold.

        A CROSS that ends at a wall on a module leaves the node CROSSING (active): the turn after
        it went through the node, capped at 0.15 rad/s with stops, its centring held forward.
        Robot logs (all of them): multi-phase module turns 24.2 s on average with the node
        CROSSING (54; two timed out at 90 s, C1), 16.7 s in the rugged hold (6); one-phase 14.4 s
        against 7.0 s. 17 Nov C6 692.6-717.3 s: 25 s for 89 deg on the slope. The hold is the
        one after SideCross: node in RUGGED_HOLD (pass-through, rugged gait kept), keep_rugged on
        until the next CROSS takes the robot off the module.
        """
        if not (self.use_terrain_node and on_module
                and o.node_state in ('CROSSING', 'EXIT_CONFIRM')):
            return
        self.hold_request = True
        if not self.keep_rugged:
            self.keep_release = False         # the CROSS off the module takes the hold off
        self.keep_rugged = True
        self.hold_tile = self.tile
        self.say(o.t, 'turning on a module with the terrain node still crossing: rugged hold '
                      'first (pass-through, the rugged gait kept)')

    @property
    def climb_request(self):
        """Goal fields for /climb_stairs when the CLIMB step wants it sent, else None."""
        r = self.routine
        return r.request if isinstance(r, Climb) else None

    @property
    def climbing(self) -> bool:
        """Tell whether the stairs action drives (send no speed)."""
        return isinstance(self.routine, Climb) and self.routine.climbing

    def take_ai_request(self) -> Optional[str]:
        """Return the AI gait code to send now: 'enter' / 'exit' / 'flat' (AIStairs), or None."""
        r = self.routine
        return r.take_ai() if isinstance(r, AIStairs) else None

    @property
    def ai_on(self) -> bool:
        """Tell whether the AI gait is (or may be) on: leave it before stopping."""
        r = self.routine
        return isinstance(r, AIStairs) and r.ai_on

    @property
    def ai_climbing(self) -> bool:
        """Tell whether an AI climb is under way, Enter AI to its end (no hold, no restart)."""
        r = self.routine
        return isinstance(r, AIStairs) and r.phase != 'CENTRE'

    def take_ai_crossed(self) -> Optional[Tile]:
        """Return the landing of an AI climb that crossed by the body (odometry lost), once."""
        t, self.tm.ai_crossed = getattr(self.tm, 'ai_crossed', None), None
        return t

    def climb_accepted(self):
        if isinstance(self.routine, Climb):
            self.routine.accepted()

    def climb_result(self, outcome: str, reason: str = ''):
        if isinstance(self.routine, Climb):
            self.routine.result(outcome, reason)

    @property
    def curtain_request(self):
        """Walls to check for curtains now (the caller asks the detector), else None."""
        r = self.routine
        return r.request if isinstance(r, CheckCurtain) else None

    def curtain_result(self, detections):
        """Give the detector's answer: [(bearing rad, + left, confidence), ...]."""
        if isinstance(self.routine, CheckCurtain):
            self.routine.give(detections)

    def terrain_wanted(self, o: ExecObs) -> bool:
        """
        Tell whether the terrain node should be active (True) or pass-through (its ~/enable).

        Active for CROSS steps and while it is mid-crossing (not FLAT); pass-through for WALK
        and TURN on flat ground. Otherwise it crosses any module it sees ahead, on the route
        or not (random courses, 7 Nov: walking to a tile to turn there, it crossed the block
        field beyond and stopped a tile away, ignoring the turn).
        """
        if not self.use_terrain_node:
            return False
        if isinstance(self.routine, Climb):
            # pass-through: the climb drives. But while its CENTRE phase waits for the flat gait
            # (flat_first), active: in pass-through the node's state machine never steps, so
            # SWITCH_TO_FLAT never finished and no flat code was sent (21 Nov review; V29 /
            # V31: 8-12 s standing on every climb, then Enter AI from the rugged gait anyway).
            r = self.routine
            return bool(r.p.flat_first and r.phase == 'CENTRE'
                        and o.node_state not in (None, 'FLAT', 'ABORTED'))
        if isinstance(self.routine, (SideCross, ArcCross)):
            return False                          # pass-through: SideCross / the arc drives
        if getattr(self.routine, 'freeze_why', '') in ('through a curtain', 'pushing through') \
                and getattr(self.routine, 'freeze_map', False):
            # The node sees the curtain as a wall and would hold the robot short of it.
            return False
        if o.node_state == 'RUGGED_HOLD':
            # Rugged gait kept between modules: pass-through for WALK / TURN, active for the
            # next CROSS, or to switch back to flat once keep_rugged is off.
            if isinstance(self.routine, Cross) and self.routine.pre_centring():
                return False                      # pass-through while it centres (held gait)
            return isinstance(self.routine, Cross) or not self.keep_rugged
        if o.node_state not in (None, 'FLAT', 'ABORTED'):
            return True
        # Pass-through while CROSS centres on the start tile: the node would start its own
        # approach (and the gait switch) from wherever the robot stands.
        return isinstance(self.routine, Cross) and not self.routine.pre_centring()

    def _walk_tilt_stop(self, o: ExecObs) -> bool:
        """
        Stop a WALK in the flat gait that tilts the body (on a module): rugged hold, re-plan.

        21 Nov gait audit (finding 5): in pass-through the terrain node neither switches the
        gait (its feet / tilt triggers) nor stops a tip-over, and WALK had no tilt check: V42
        walked from the start tile onto the unseen ladder in the flat gait until the body
        pitched +35.5 deg. Over walk_tilt_deg (walk_tilt_low_deg to or from an identified flat
        tile) for walk_tilt_s: the routine ends, the tile under the front feet (else the one
        under the robot, else the WALK's target; never the start tile nor the tile the WALK
        started from) is planned as a module (TileMap.tilt_marked, planner.from_tile_map), the
        rugged gait is held where the robot stands, and the next step there is a CROSS. True:
        stopped this tick.
        """
        p, r = self.p, self.routine
        # (a CurtainWalk past its proof too: a module behind a curtain, drawn flat; 21 Nov, the
        # random curtain courses, which put curtains beside modules: 13 deg for 20 s)
        walk = type(r) is Walk or (type(r) is CurtainWalk and r.proven)
        if (p.walk_tilt_deg <= 0 or not self.use_terrain_node or not walk
                or o.node_state not in (None, 'FLAT') or o.tilt_deg is None):
            self.walk_tilt_since = None
            return False
        to = self.after.tile if isinstance(self.after, Step) else self.tile
        low = any((self.tm.module(t) or ('',))[0] == 'flat' for t in (self.tile, to))
        if o.tilt_deg < (p.walk_tilt_low_deg if low else p.walk_tilt_deg):
            self.walk_tilt_since = None
            return False
        if self.walk_tilt_since is None:
            self.walk_tilt_since = o.t
        if o.t - self.walk_tilt_since < p.walk_tilt_s:
            return False
        self.walk_tilt_since = None
        g = self.tm.grid
        here = g.tile_of((o.x, o.y))
        front = g.tile_of((o.x + 0.25 * math.cos(o.yaw), o.y + 0.25 * math.sin(o.yaw)))
        stood = self.tm.__dict__.get('stood_flat', ())
        mark = next((t for t in (front, here, to) if t not in stood and t != self.tile), None)
        if mark is not None:
            self.tm.__dict__.setdefault('tilt_marked', set()).add(mark)
        self._flush(r)
        self.done_steps.append(f'WALK(tilt)->{here}')
        heading = int(round(math.degrees(wrap(o.yaw - g.yaw)) / 90.0)) % 4
        self.routine, self.tile, self.heading = None, here, heading
        self.hold_request = True
        if not self.keep_rugged:
            self.keep_release = False             # the CROSS off it takes the hold off
        self.keep_rugged = True
        self.hold_tile = here
        self.say(o.t, f'WALK in the flat gait: body tilted {o.tilt_deg:.0f} deg for '
                      f'{p.walk_tilt_s:.1f} s on {here}: on a module? stop, rugged hold, '
                      + (f'{mark} planned as a module, ' if mark is not None else '')
                      + 're-plan')
        return True

    def _walk_step_stop(self, o: ExecObs) -> bool:
        """
        Stop a WALK in the flat gait before a step up seen on its way: rugged hold, re-plan.

        22 Nov F21: the map read the high flat tile past the low start tile 'flat' and the
        WALK went onto the 12 cm step in the flat gait (robot down). With a step up of
        walk_step_up_min..walk_step_up_max seen ahead, the robot still short of the WALK's
        target tile, the step on the way (in a tile after the robot's, up to the target):
        that tile is planned as a module (tilt_marked; step_marked: the CROSS at
        ladder_from_low_x), the rugged gait held where the robot stands. True: stopped.
        """
        p, r = self.p, self.routine
        walk = type(r) is Walk or (type(r) is CurtainWalk and r.proven)
        h, d = getattr(o, 'step_up_h', None), getattr(o, 'step_up_m', None)
        if (p.walk_step_up_min <= 0 or not self.use_terrain_node or not walk
                or o.node_state not in (None, 'FLAT') or h is None or d is None
                or not p.walk_step_up_min <= h <= p.walk_step_up_max
                or not isinstance(self.after, Step)):
            return False
        g = self.tm.grid
        to = tuple(self.after.tile)
        here = g.tile_of((o.x, o.y))
        if here == to:
            return False
        du, dv = (to[0] > self.tile[0]) - (to[0] < self.tile[0]), \
            (to[1] > self.tile[1]) - (to[1] < self.tile[1])
        # The step is on a tile edge: the first one at or past d (a step hidden at the feet is
        # reported where the unseen part starts, 0.25 m, still in the robot's own tile)
        loc = g.to_local((o.x, o.y))
        along = loc[0] * du + loc[1] * dv
        edge = (here[0] * du + here[1] * dv + 0.5 - along) * g.size
        ahead = max(d, edge) + 0.05
        mark = g.tile_of((o.x + ahead * math.cos(o.yaw), o.y + ahead * math.sin(o.yaw)))
        line = [self.tile]
        while line[-1] != to and (du or dv) and len(line) < 8:
            line.append((line[-1][0] + du, line[-1][1] + dv))
        stood = self.tm.__dict__.get('stood_flat', ())
        if (mark == here or mark not in line or mark in stood or mark in self.tm.stairs
                or (self.tm.module(mark) or ('',))[0] == 'stairs'):
            return False
        self.tm.__dict__.setdefault('tilt_marked', set()).add(mark)
        self.tm.__dict__.setdefault('step_marked', set()).add(mark)
        self._flush(r)
        self.done_steps.append(f'WALK(step)->{here}')
        heading = int(round(math.degrees(wrap(o.yaw - g.yaw)) / 90.0)) % 4
        self.routine, self.tile, self.heading = None, here, heading
        self.hold_request = True
        if not self.keep_rugged:
            self.keep_release = False             # the CROSS onto the step takes the hold off
        self.keep_rugged = True
        self.hold_tile = here
        self.say(o.t, f'WALK in the flat gait: a step up +{100 * h:.0f} cm {d:.2f} m ahead '
                      f'(the step detector): stop, rugged hold, {mark} planned as a module, '
                      're-plan')
        return True

    def _walk_wall_stop(self, o: ExecObs) -> bool:
        """
        Stop a WALK at a wall the step detector sees at the next tile edge (F31). True: stopped.

        Not a curtain walk (through the curtain the step detector sees it as a wall).
        """
        p, r = self.p, self.routine
        d = getattr(o, 'step_wall_m', None)
        if (p.walk_wall_m <= 0 or type(r) is not Walk or d is None or d > p.walk_wall_m
                or not isinstance(self.after, Step) or o.node_state not in (None, 'FLAT')):
            return False
        g = self.tm.grid
        to = tuple(self.after.tile)
        here = g.tile_of((o.x, o.y))
        if here == to:
            return False
        du, dv = (to[0] > here[0]) - (to[0] < here[0]), (to[1] > here[1]) - (to[1] < here[1])
        if (du and dv) or not (du or dv):
            return False
        loc = g.to_local((o.x, o.y))
        along = loc[0] * du + loc[1] * dv
        edge = (here[0] * du + here[1] * dv + 0.5 - along) * g.size
        if abs(d - edge) > p.walk_wall_edge:
            return False
        nxt = (here[0] + du, here[1] + dv)
        key = edge_key(here, nxt)
        if self.tm.edge(here, nxt).state == 'curtain':
            return False                # a curtain (named by hand): the detector sees a wall
        self.tm.edges[key] = EdgeInfo('wall', fixed=True)
        self._flush(r)
        self.done_steps.append(f'WALK(wall)->{here}')
        heading = int(round(math.degrees(wrap(o.yaw - g.yaw)) / 90.0)) % 4
        self.routine, self.tile, self.heading = None, here, heading
        self.say(o.t, f'WALK: a wall {d:.2f} m ahead (the step detector), at the edge {key} '
                      f'({edge:.2f} m): stop, the edge a wall (kept for the run), re-plan')
        return True

    def _keep_on_module_start(self, o: ExecObs):
        """
        Keep the rugged gait (once) for a new executor on a module, the terrain node rugged.

        21 Nov gait audit (finding 4): every 'explore' / 'goal' command (and a Mission's first
        executor) starts with keep_rugged off, and _next works keep_rugged out only once it
        plans a step. A look round, a face turn, a curtain check or the goal itself return
        before that, and the tick pushed keep_rugged off with the node active: SWITCH_TO_FLAT
        with the feet on the module. On a module (the identifier's ladder / blocks / ramps, or
        the map's 'uneven' the identifier doesn't call flat) with the node in the rugged gait,
        it is on from the start; the plan's own value takes over at the first planned step.
        """
        self.start_checked = True
        if (not self.use_terrain_node or self.keep_rugged
                or o.node_state not in ('RUGGED_HOLD', 'CROSSING', 'SWITCH_TO_RUGGED')):
            return
        m = (self.tm.module(self.tile) or ('',))[0]
        if m in ('ladder', 'blocks', 'ramps', 'roller') or (
                self.tm.tile(self.tile).kind == 'uneven' and m != 'flat'):
            self.keep_rugged = True
            self.say(o.t, f'starting on the module {self.tile} with the terrain node '
                          f'{o.node_state}: keep the rugged gait')
        elif self.tm.__dict__.pop('resume_rugged', None) == self.tile:
            # 22 Nov review: a resume after teleop off the floor (feet on a module, a tile not
            # read yet) set RUGGED_HOLD and the rugged gait; on a tile that reads flat this
            # dropped it on the first tick (SWITCH_TO_FLAT with the feet on the module)
            self.keep_rugged = True
            self.say(o.t, f'resumed on {self.tile} off the floor (the rugged gait): keep it')

    def _settling(self, o: ExecObs) -> bool:
        """
        Hold a look / turn not started yet while the body settles (SettleWait); True: wait.

        Any other routine next (a CROSS off the module, a walk): no wait, the settle is dropped.
        """
        s = self.tm.__dict__.get('settle_due')
        r = self.routine
        if s is None or r is None or r.t0 is not None:
            return False
        if not isinstance(r, (Turn, LookBack, SideCross)):
            self.tm.settle_due = None
            return False
        if not s.started:
            s.started = True
            self.say(o.t, f'{s.why}: standing still until the body is calm (at most '
                          f'{s.max_s:.1f} s) before the {r.name}')
            turn = r if isinstance(r, Turn) else getattr(r, 'turn', None)
            if (isinstance(turn, Turn) and self.p.module_centre_max > 0
                    and self.tm.tile(self.tile).kind != 'flat'
                    and (self.tm.module(self.tile) or ('',))[0] != 'flat'):
                turn.p = replace(turn.p, centre_max_module=self.p.module_centre_max)
        line = s.done(o)
        if line is None:
            return True
        self.say(o.t, line)
        self.tm.settle_due = None
        return False

    def settle_wait(self, o: ExecObs, what: str) -> bool:
        """Hold a turn the mission runs itself (the room photos') the same; True: wait."""
        s = self.tm.__dict__.get('settle_due')
        if s is None:
            return False
        if not s.started:
            s.started = True
            self.say(o.t, f'{s.why}: standing still until the body is calm (at most '
                          f'{s.max_s:.1f} s) before {what}')
        line = s.done(o)
        if line is None:
            return True
        self.say(o.t, line)
        self.tm.settle_due = None
        return False

    def _flush(self, r: Optional[Routine]):
        """
        Move the routine's new log lines into the executor's log (every tick, as they come).

        21 Nov V44: stopped mid-climb, none of the climb's lines were written (a routine's lines
        joined the log only at its end; AIStairs flushed since). 21 Nov V49: the look-back's
        TURN ran 20 s with the robot down until the user's stop, and none of its lines
        (centring, phases) were ever written. Every routine now.
        """
        if r is None:
            return
        k = getattr(r, 'log_flushed', 0)
        if len(r.log) > k:
            self.log += r.log[k:]
            r.log_flushed = len(r.log)

    def step(self, o: ExecObs) -> Tuple[Cmd, str]:
        self.last_obs = o
        self._update_level_hint(o)
        if self.status != RUNNING:
            return Cmd(), self.status
        if not self.start_checked:
            self._keep_on_module_start(o)
        settle = self.tm.__dict__.get('settle_due')
        if settle is not None:
            settle.add(o)
        if self.routine is None:
            wait = self._next(o)
            if wait is not None:
                return wait, self.status
            if self.routine is not None and self.after is not None \
                    and self._loop_guard(o, self.after):
                self.routine = None
                return Cmd(), self.status
        if self._settling(o):
            return Cmd(), RUNNING
        self._note_stairs_middle(o)
        r = self.routine
        # (not on the CROSS on through a curtain, _curtain_handover: the tile it ends on may be
        # the roller, not known yet; 23 Nov check: released at once, the crossing was finished
        # on the roller's board before the pipe and the flat-gait WALK to the centre stepped
        # onto the pipe, body tilted 24-29 deg, in 6 of 13 handovers)
        if self.keep_release is not None and not getattr(r, 'from_curtain', False) and (
                isinstance(r, Climb) or isinstance(r, Cross)
                and o.node_state in ('CROSSING', 'EXIT_CONFIRM')):
            self.keep_rugged, self.keep_release = self.keep_release, None
            self.say(o.t, 'off the module: no module close ahead, back to the flat gait after it')
        if isinstance(r, Climb) and r.p.flat_first and self.use_terrain_node \
                and r.phase == 'CENTRE' and o.node_state not in (None, 'FLAT', 'ABORTED'):
            if r.flat_t0 is None:
                r.flat_t0 = o.t
            if o.t - r.flat_t0 < r.p.flat_first_s:
                # (asked again after 2.5 s if the switch hasn't finished, not after 8 s)
                self._ask_finish(o, 'the tile before the stairs is flat floor',
                                 again_s=2.5 if o.node_state == 'SWITCH_TO_FLAT' else 8.0)
                return Cmd(), RUNNING
        self._cut_turn(o)
        if self._walk_tilt_stop(o) or self._walk_step_stop(o) or self._walk_wall_stop(o):
            return Cmd(), RUNNING
        self._handover_overrun(o, r)
        cmd, st = self.routine.step(o)
        r = self.routine
        self._flush(r)
        if isinstance(r, CurtainWalk) and r.handed and st == DONE and isinstance(self.after, Step):
            self._curtain_handover(o, r)
            return Cmd(), RUNNING
        if isinstance(r, AIStairs) and r.keep_landing and not r.landing_told:
            # On the landing by the body, or the odometry lost after it: tell the watchdog now
            # (it re-anchors there if FAST-LIO is not OK), not only at the step's end.
            r.landing_told = True
            self.tm.ai_crossed = r.landing
        self._watch_stuck(o)
        if st == RUNNING:
            return cmd, RUNNING
        self.stand_at = None                     # moved (or ended): the stand-still clock anew
        self._flush(self.routine)
        if isinstance(self.routine, StandBack):
            self.routine = None                   # (same tile: no step done)
            return Cmd(), RUNNING
        if isinstance(self.routine, CheckCurtain):
            for n in self.routine.apply(self.tm, o.t):
                self.say(o.t, n)
            self.routine = None
            return Cmd(), RUNNING
        if st == FAILED and isinstance(self.routine, Climb) and self.routine.outcome \
                and self.routine.outcome != 'CROSSED' and self.climb_tiles \
                and not getattr(self.routine, 'blind', False) and self._past_stairs(o) \
                and (o.tilt_deg is None or o.tilt_deg < 12.0):
            # 14 Nov L4s: over the top and down the far side in one go; the descent then saw
            # no drop at its feet and gave up. The robot is past the stairs and level: crossed.
            self.say(o.t, f'/climb_stairs: {self.routine.outcome}, but the robot is past the '
                          f'stairs {self.climb_tiles} and level: crossed')
            st = DONE
            self.routine.fatal = self.routine.blocked_early = False
        # (on the landing by the body, or the odometry lost after the landing: the planned
        # landing, never the tile from the odometry)
        blind = isinstance(self.routine, AIStairs) and self.routine.keep_landing
        if st == DONE and isinstance(self.routine, Climb) and not blind \
                and not self._past_stairs(o):
            # CROSSED, but by the odometry the robot is not past the stairs: never climb them
            # again from here (a stand-in climb that didn't move climbed again and again);
            # odometry that jumped on the stairs is not something to plan on either.
            here = self.tm.grid.tile_of((o.x, o.y))
            self.status, self.fail_reason = FAILED, 'climb'
            self.say(o.t, f'/climb_stairs said CROSSED but the robot is on {here}, not past '
                          f'the stairs {self.climb_tiles}: odometry? stop')
            self.routine = None
            return Cmd(), self.status
        if st == DONE:
            # Where the robot really is, not where the plan said: the terrain node crosses
            # back-to-back modules as one zone and can carry the robot a tile further
            # (random courses, 7 Nov: the executor then planned from the wrong tile).
            g = self.tm.grid
            actual = g.tile_of((o.x, o.y))
            off = g.to_local((o.x, o.y)) - self.after.tile
            if max(abs(off[0]), abs(off[1])) <= 0.5 + self.p.tile_hysteresis or blind:
                actual = self.after.tile          # just past an edge (or on the landing by the
                #                                   body, the odometry lost): the planned tile
            heading = int(round(math.degrees(math.atan2(math.sin(o.yaw - g.yaw),
                                                        math.cos(o.yaw - g.yaw))) / 90.0)) % 4
            if self.routine is getattr(self, 'peek_routine', None):
                # (the ladder look's 45 deg views: still facing the ladder, not the side the
                # yaw rounds to; that re-planned with a turn first and dropped the look)
                actual, heading = self.after.tile, self.after.heading
            if actual != self.after.tile or heading != self.after.heading:
                self.say(o.t, f'ended on {actual} facing {DIRS[heading][2]} (planned '
                              f'{self.after.tile} facing {DIRS[self.after.heading][2]})')
                if isinstance(self.routine, Cross):
                    self._note_overshoot(actual)
            self.done_steps.append(f'{self.routine.name}->{actual}')
            if getattr(self.routine, 'freeze_why', '') == 'through a curtain' \
                    and self.p.curtain.after_cross_s > 0:
                # 21 Nov (random curtain courses): the next tile's LOOK ran out while the map was
                # still frozen / being re-made after the curtain, and the WALK went on blind
                # through a wall it had not read yet. Stand still until the map is live again.
                self.curtain_hold_until = o.t + self.p.curtain.after_cross_s
                self.say(o.t, f'through the curtain: standing {self.p.curtain.after_cross_s:.1f}'
                              ' s for the map (frozen, then cleared) before the next step')
            self.crossed = set()
            if isinstance(self.routine, Cross) and getattr(self.routine, 'stopped_at_wall', False):
                # 22 Nov sim (curtain course seeds 3 / 4, after the rugged gait kept on the
                # ladder, 36d4db2): the CROSS off it ended 'stopped at a wall' 0.57 m from the
                # far edge, in the lidar's blind ring, the edge never read; the next WALK went
                # 'carefully' into the unseen tile in pass-through: wall contact, 5 times. The
                # edge ahead not read: suspect (0.25 m back and a look before any plan over it).
                du, dv, _ = DIRS[heading]
                ahead = (actual[0] + du, actual[1] + dv)
                ek = edge_key(actual, ahead)
                if actual == self.after.tile and heading == self.after.heading:
                    # (23 Nov layout 12, class J: remembered; a blind WALK over it later is
                    # refused, the edge a wall: below, 'going on carefully')
                    self.tm.__dict__.setdefault('wall_stops', set()).add(ek)
                if self.tm.edge(actual, ahead).state == 'unknown' and ek not in self.tm.suspect:
                    self.tm.suspect.add(ek)
                    self.say(o.t, f'the terrain node stopped at a wall ahead, edge {ek} not '
                                  'read (the blind ring): suspect')
            if isinstance(self.routine, Cross):
                # The terrain node crosses a module whole: the tiles it went over were visited.
                di, dj = actual[0] - self.tile[0], actual[1] - self.tile[1]
                n = abs(di) + abs(dj)
                if n and (di == 0 or dj == 0):
                    for k in range(1, n + 1):
                        t = (self.tile[0] + k * (di // n), self.tile[1] + k * (dj // n))
                        self.crossed.add(t)
                        self.tm.tiles.setdefault(t, TileInfo()).visited = True
            if isinstance(self.routine, Climb):
                self.tm.__dict__['climb_end_t'] = o.t      # (Mission: the map after it, F12)
                for t in self.climb_tiles:
                    self.tm.tiles.setdefault(t, TileInfo()).visited = True
                path = [self.climb_from] + self.climb_tiles + [self.routine.landing]
                for a, b in zip(path, path[1:]):
                    self.tm.passed.add(edge_key(a, b))
                # FAST-LIO's position and height jump on the stairs: re-fit the grid now.
                self.regrid_request = True
                # 22 Nov F31: the AI gait coasts 0.26-0.44 m past the stop (all 7 landings
                # today); planned from 0.22 m past the landing's centre, 0.39 m from the wall
                # ahead, the camera could not map that wall after the post-climb clear: back to
                # the landing's centre before anything else (_centre_after_climb)
                # (not after a climb FAST-LIO lost: the pose is not to be walked by)
                rt = self.routine
                lost = (getattr(rt, 'blind', False) or getattr(rt, 'landed_blind', False)
                        or getattr(rt, 'lost_after', False) or getattr(o, 'odom_bad', False))
                self.tm.__dict__['centre_after_climb'] = None if lost else tuple(rt.landing)
            if isinstance(self.routine, BackOff):
                # (not the walk back to the ladder's centre, _step_off: it sets no backing_from;
                # 23 Nov layout 1557: AttributeError after that one)
                bf = self.__dict__.pop('backing_from', None)
                if bf is not None:
                    self.tm.__dict__.setdefault('backed_off', set()).add(bf)
            if isinstance(self.routine, ArcCross):
                # Over the ladder's corner, maybe just onto the tile beside it: both visited.
                lad = self.after.tile
                self.tm.tiles.setdefault(lad, TileInfo()).visited = True
                # Look round the tile the arc goes on to (LookBack): reached by the arc
                # itself (V31) or by the CROSS off the ladder after it.
                du, dv, _ = DIRS[self.after.heading]
                self.tm.look_back_at = ((lad[0] + du, lad[1] + dv), lad)
                self.tm.passed.add(edge_key(self.tile, lad))
                if abs(actual[0] - lad[0]) + abs(actual[1] - lad[1]) == 1:
                    self.tm.passed.add(edge_key(lad, actual))
            di, dj = actual[0] - self.tile[0], actual[1] - self.tile[1]
            if (di == 0) != (dj == 0) and abs(di) + abs(dj) <= 3:
                # (at most 3 along, as rooms.reachable: further is an odometry jump, no walk)
                # Every edge walked over, not only a 1-tile step's: the terrain node carries
                # the robot over a module and on (ladder at the start's exit: (0, 0) -> (2, 0),
                # the start's edge never read open and no room was ever confirmed; V41/V44/V46).
                n = abs(di) + abs(dj)
                line = [(self.tile[0] + k * (di // n), self.tile[1] + k * (dj // n))
                        for k in range(n + 1)]
                for a, b in zip(line, line[1:]):
                    k = edge_key(a, b)
                    self.tm.passed.add(k)
                    e = self.tm.edges.get(k)
                    if e is not None and e.state == 'wall' and not e.fixed:
                        e.state = 'open'
            on_module = (self.tm.tile(actual).kind != 'flat'
                         and (self.tm.module(actual) or ('',))[0] != 'flat')
            if self.p.settle_s > 0 and (isinstance(self.routine, ArcCross) or (
                    isinstance(self.routine, (SideCross, BackOff)) and on_module)):
                # 21 Nov V49: the look-back's TURN 0.04 s after the arc, the body still rocking
                # on the blocks: the robot fell. The next look / turn waits for calm first.
                self.tm.settle_due = SettleWait(o.t, f'after the {self.routine.name} on '
                                                     f'{actual}', self.p.settle_s)
            self.tile, self.heading = actual, heading
            self.after_side = isinstance(self.routine, (SideCross, ArcCross))
            if isinstance(self.routine, SideOff) and self.tm.tile(actual).kind == 'flat':
                self.after_side = False           # off the ladder onto the floor: as a WALK
            self.failures = 0
        elif getattr(self.routine, 'not_curtain', False):
            self._not_a_curtain(o, self.routine)
        elif isinstance(self.routine, BackOff):
            # Not back off the ladder: stop, never the turn on the slats (21 Nov review).
            self.status = FAILED
            self.fail_reason = 'ladder'
            self.say(o.t, 'could not back off the ladder: stop (the robot may be on the ladder)')
        elif isinstance(self.routine, SideCross) and self.routine.fatal:
            if isinstance(self.routine, SideOff) and isinstance(self.after, Step):
                # not again onto that tile from this ladder: straight back next time
                self.tm.__dict__.setdefault('side_off_failed', set()).add(
                    (self.tile, self.after.tile))
            self.status = FAILED
            self.fail_reason = 'side'
            self.say(o.t, 'the sideways crossing did not finish (the robot may be on the '
                          'module): stop')
        elif isinstance(self.routine, ArcCross) and self.routine.fatal:
            self.status = FAILED
            self.fail_reason = 'arc'
            self.say(o.t, f'the arc stopped on the ladder ({self.routine.why}): stop')
        elif isinstance(self.routine, ArcCross):
            # Stopped before the ladder: not again from here (SideCross or the turn on the
            # module next time).
            self.arc_refused.add((self.tile, self.after.tile))
            self.failures += 1
            self.say(o.t, f'ARC failed before the ladder ({self.failures}): no arc from '
                          f'{self.tile} again')
            if self.failures > self.p.retries:
                self.status = FAILED
                self.fail_reason = 'routine'
        elif isinstance(self.routine, Climb) and self.routine.fatal:
            self.status = FAILED
            self.fail_reason = 'climb'
            self.say(o.t, 'the climb did not finish (the robot may be on the stairs): stop')
        elif isinstance(self.routine, Climb) and getattr(self.routine, 'lineup_failed', False) \
                and self.failures < self.p.retries:
            # Not lined up for the AI gait (21 Nov review): once more from here, then closed.
            self.failures += 1
            self.say(o.t, f'stairs {self.climb_tiles[0]}: not lined up for the AI gait '
                          f'({self.failures}): once more')
        elif isinstance(self.routine, Climb):
            # Refused, or gave up on the floor: the stairs are not crossable from here.
            self.tm.close_edge(self.tile, self.climb_tiles[0])
            self.say(o.t, f'stairs {self.climb_tiles[0]} not climbed from {self.tile}: that way '
                          'closed, re-plan')
        elif getattr(self.routine, 'blocked_early', False):
            # The terrain node found the way ahead blocked: close that edge, re-plan from where
            # the robot is (the node lets the planner steer it away now).
            g = self.tm.grid
            here = g.tile_of((o.x, o.y))
            ahead = (here[0] + DIRS[self.after.heading][0], here[1] + DIRS[self.after.heading][1])
            if getattr(self.routine, 'pushed_m', 0.0) > 0.0:
                self.last_push = (edge_key(here, ahead), self.routine.pushed_m)
            # Suspect, not closed: a doorway post or an angled entry can stop the node too,
            # and closing the only way left 'no way' (random courses, 7 Nov). Blocked twice:
            # closed, so the plan goes round or fails cleanly instead of looping.
            key = edge_key(here, ahead)
            self.tm.blocked[key] = self.tm.blocked.get(key, 0) + 1
            ck = getattr(self.routine, 'curtain_key', None)
            if ck is not None and not self.routine.proven and key == ck:
                # (R0: held at a camera curtain, not through it: the camera's word not proved)
                self.routine.key = ck
                self.routine.why = self.routine.why or 'the terrain node held the robot at it'
                self._not_a_curtain(o, self.routine)
            elif self.tm.edge(here, ahead).state == 'curtain' or key in self.tm.passed:
                # Not a wall; but don't loop on it (8 Nov: re-planned the same CROSS every tick).
                self.failures += 1
                self.say(o.t, f'edge {here}-{ahead} (a curtain, or walked through before) held '
                              f'the terrain node ({self.failures})')
                if self.failures > self.p.retries:
                    self.status = FAILED
                    self.fail_reason = 'routine'
            elif self.tm.blocked[key] == 2 and self._only_way(here, ahead):
                # The only way on: a third try before closing it (13 Nov L4: off the ladder
                # sideways the node saw its 30 cm rail and refused twice; L1b got over it on
                # the second try; closing it ended the run).
                self.tm.suspect.add(key)
                self.say(o.t, f'edge {here}-{ahead} blocked on the terrain twice, but it is the '
                              'only way on: one more try, pushing through slowly')
                # Not the same try a third time (13 Nov L4g: refused three times within 3.5 s,
                # the next module's edge a 'wall' at the front feet; L1b walked over it).
                self.push_next = True
            elif (self.tm.blocked[key] == 3 and self.last_push[0] == key
                  and self.last_push[1] >= self.p.second_push_min
                  and self.tm.tile(ahead).kind != 'blocked' and ahead not in self.tm.stairs
                  and self._only_way(here, ahead)):
                # 18 Nov D1: off the ladder onto the floor tile before the curtain, the push
                # went its full 0.40 m (nothing held the robot) and the node, back on, read a
                # wall at the front feet again (cells round the robot it could not see); the
                # third block closed the only way to the curtain. A push that went its whole
                # way met no wall: one more, then close.
                self.tm.suspect.add(key)
                self.say(o.t, f'edge {here}-{ahead} blocked on the terrain 3 times, but the push '
                              f'went {self.last_push[1]:.2f} m (nothing in the way) and it is '
                              'the only way on: one more push')
                self.push_next = True
            elif self.tm.blocked[key] < self.p.low_block_max and self._low_by_module(here, ahead):
                # 22 Nov sim_random35 seed 6: from the low tile (2, 0) (13 cm down) the wedges
                # (3, 0) read as a wall to the terrain node (the step and the module together);
                # three refusals closed the only way on and half the course was never seen.
                # Not closed before low_block_max refusals (suspect: the plan goes round if it
                # can, else tries again), then closed.
                self.tm.suspect.add(key)
                self.say(o.t, f'edge {here}-{ahead} blocked on the terrain '
                              f'{self.tm.blocked[key]} times, a low tile next to a module (the '
                              f'step reads as a wall): not closed before '
                              f'{self.p.low_block_max}')
            elif self.tm.blocked[key] >= 2:
                self.tm.close_edge(here, ahead)
                self.say(o.t, f'edge {here}-{ahead} blocked on the terrain '
                              f'{self.tm.blocked[key]} times: closed')
            else:
                self.tm.suspect.add(key)
                self.say(o.t, f'edge {here}-{ahead} blocked on the terrain: suspect, re-plan')
            self.tile = here
        else:
            self.failures += 1
            self.say(o.t, f'{self.routine.name} failed ({self.failures})')
            if self.failures > self.p.retries:
                self.status = FAILED
                self.fail_reason = 'routine'
        self.routine = None
        return Cmd(), self.status
