"""Climbing routine: the decisions, without ROS, so they can be replayed on bags and tested.

Stages:
  SNAPSHOT  robot standing ~0.8-1.2 m from the stairs: collect a few clear step detections and fix
            the first riser's position (in odom) and the stairs' direction. Refuse if the stairs are
            too close/far, too turned, or the first step is too high for H-Step.
  CLIMB     walk forward. Progress p = how far base_link is past the first riser (negative before
            it), from FAST-LIO against the snapshot. Bottom part (pitch never above commit_pitch):
            hesitation (less than stall_min of progress in stall_window) or sliding sideways
            (more than drift_max off the line this attempt started along) -> BACK_OFF.
            Hesitation is only judged once the robot has moved moved_min (after backing off it
            needs ~1.3 s to get going again); not moving at all for not_moving_s counts too.
            Drifting more than total_drift_max off the FIRST attempt's line -> GAVE_UP.
            Committed (pitch above commit_pitch with base_link past the riser line, p >= commit_p;
            before that the back legs are still on the floor): no backing off; stop when on top (p >= top_from
            and pitch below level_pitch), when the body levels out after the climb (pitch was above
            level_off_peak, now below level_off_pitch, p >= level_off_p), or at the latest at
            p >= hard_stop, before the far edge. The hard stop usually comes still tilted (23-28 deg)
            and the robot finishes the step by itself while stopping (29 Oct, `full_pre2`: level
            within ~1 s, 1-9 cm). So it stands creep_wait s first (zero speed; the on-top /
            levelled-off checks end it as soon as it is level), and only if still tilted >=
            creep_pitch after that (back legs stuck on the stairs: `full_pre1` stayed at 22 deg) does
            it creep on at top_speed until level, the nose goes down, or creep_max m (FAST-LIO) /
            creep_s s more. (`full_pre4` 3 Nov: creeping straight away while it was already levelling
            took it to 0.595 m, and it carried on over the far edge.) Once committed, p for these (and for top_speed) is the
            larger of FAST-LIO's and a backup: p at commit + commanded distance x backup_k (29 Oct:
            FAST-LIO stalled on the stairs, so the stop and the slow-down came late and the robot
            went over the far edge in 2 of 3 runs). The backup alone only stops it once the body is
            levelling (pitch below backup_stop_pitch): in `full_1` the robot really slowed half up
            (pitch ~27 deg), the backup reached 0.50 m anyway and stopped it there, tilted 22 deg.
            The same goes for the slow-down to top_speed: while tilted it follows FAST-LIO's p only.
            On 29 Oct every run that got stuck half up (full_6, 10, 11, 12, 13) had slowed to 0.10
            m/s on the backup's 0.30 m while FAST-LIO said 0.04-0.17 m, i.e. still on the lower
            steps; every run that went straight up slowed at FAST-LIO's ~0.30 m.
            If the front legs fall back off the first step (pitch below floor_pitch for floor_s
            while p is still near the riser), it counts as the bottom again.
  ALIGN (align, before the first climb only) the snapshot measures how far off square the robot is
            (the detector's yaw_to_square_deg, median) and where the stairs' centre is (side frames,
            only trusted near square). Not square within align_turn_deg -> TURN to that measured
            angle by odom yaw; square but off centre more than align_centre -> CENTRE (sidestep,
            holding the heading); either way a new SNAPSHOT checks the result, and this repeats until
            square AND centred, then CLIMB. More than align_rounds moves -> GAVE_UP (still on the
            floor). Tuned on the 3-4 Nov bags: odom yaw matched the detector's change within 1 deg
            on every turn and odom sideways moves matched the centre's change within 1-3 cm; a
            snapshot median is good to ~1 deg and ~2 cm; the centre reading moves ~2.4 cm per degree
            off square (pre4: +13 cm at 10.7 deg, -12 cm square), hence 2 deg. bt_run_1 (4 Nov) turned
            only 2 deg of 5 and climbed 18 cm off centre: the old TURN steered by the riser memory's
            coarse corridor turn, which the detector leaves at 0 below 3 deg.
  BACK_OFF  walk backwards back_dist, then CENTRE, then RETRY, at most max_retries times, else
            GAVE_UP. All of this happens while still on the floor.
  CENTRE    sidestep (linear.y) back onto the first attempt's line and turn square to the stairs
            (angular.z), until within centre_tol / centre_turn_deg or centre_timeout. If the robot
            doesn't respond to the sideways command, it says so and goes on.
  RETRY     stand retry_s, then climb again using the first snapshot's riser (by then the camera
            can't see the floor before the riser: the detector says HIDDEN; FAST-LIO still knows
            where the riser is). Refuse if the robot ended up turned more than max_turn_deg, or
            more than total_drift_max off the first line.
  DONE / GAVE_UP / ABORTED  zero speed.

Numbers from the lab stairs (HANDOFF §0.6; top measured 4 Nov): risers at 0 / 0.20 / 0.40 m, an
18 cm flat top, the first edge down at 0.58 m. The robot (feet ±0.17 m) never fits on the top: it
straddles it, level at ~0.49-0.57 m, nose-down ~10 cm further on. H-Step coasts ~5 cm after zero speed; clean climbs had the
pitch above 12 deg within ~1 s of the front feet reaching the riser; failed ones stalled at
pitch < 8 deg and slid 15-35 cm sideways. First routine runs: the pitch stays 25-35 deg until
p ~0.5, so the hard stop is what stops it on top.

FAST-LIO: an odom update more than jump_max from the last accepted one is ignored; if the ignored
updates agree with each other for 3 updates it was a lasting shift and is accepted (logged); if
they keep jumping for odom_bad_n updates, odom has run away (27 Oct try 6):
  - still at the bottom -> ABORTED (stopping on the floor is safe);
  - committed on the stairs -> carry on BY PITCH (stopping steep on the stairs is what fell over on
    27 Oct): keep climbing while tilted, DONE once the pitch drops below level_pitch for 0.3 s
    (all four feet on top), or at once if the nose starts going down (pitch < nose_down_stop,
    front feet over the far edge). The stairs timeout still applies.

Tilt limits, IMU loss and the operator's Enter key are the ROS node's job (climb_routine.py).
"""
import math
from collections import deque
from dataclasses import dataclass

from lite3_climb.riser_distance import first_riser, RiserMemory

SNAPSHOT, APPROACH, TURN, CLIMB, BACK_OFF, CENTRE, RETRY, DONE, GAVE_UP, ABORTED = (
    'SNAPSHOT', 'APPROACH', 'TURN', 'CLIMB', 'BACK_OFF', 'CENTRE', 'RETRY', 'DONE', 'GAVE_UP', 'ABORTED')


@dataclass
class Config:
    speed: float = 0.15            # m/s forward while climbing
    standoff_min: float = 0.6      # m; snapshot only if the first riser is this far or more...
    standoff_max: float = 1.4      # ...and this far or less (further, up to approach_max: APPROACH)
    approach: bool = True          # first riser approach_trigger..approach_max away: walk to approach_to,
    approach_trigger: float = 1.2  # stop, snapshot again (the detector sees up to 2 m ahead, but is
    approach_max: float = 2.0      # most accurate around 1 m)
    approach_to: float = 1.0
    approach_speed: float = 0.15
    backup_trigger: float = 0.8    # first riser closer than this (but seen clearly, >= standoff_min):
                                   # walk BACK to approach_to at back_speed, snapshot again
    align: bool = False            # square up (angular.z) and centre on the stairs (linear.y) before
                                   # climbing: needs the robot to obey those commands (test on 29 Oct)
    align_turn_deg: float = 2.0    # square = within this (snapshot median); else turn (~5 cm of centre error)
    align_max_turn_deg: float = 20.0   # ...but refuse beyond this
    align_centre: float = 0.04     # m: centred = the stairs' centre within this to the side
    align_turn_done: float = 1.0   # deg: a TURN stops this close to its target (odom yaw)
    align_min_wz: float = 0.05     # rad/s at least while turning (bt_run_1 turned fine at 0.07)
    align_rounds: int = 6          # turn / sidestep moves before giving up
    # No approach (wall_behind: course 2's (1, 2), 14 Nov L4u / L4z): from ~0.52-0.54 m the side
    # frames are never seen, and backing up hits the wall. Square, but the centre not read after
    # this many looks: climb from here (the tile code centred it on the tile; the stairs' middle
    # was 1-14 cm off the tile centre in the 14 Nov runs; 29 Oct climbs went from 25 cm off).
    centre_optional_rounds: int = 2
    centre_square_deg: float = 3.0 # trust the stairs' centre (side frames) only this square (detector:
                                   # a turned robot shifts it ~10 cm per 5 deg)
    width_range: tuple = (0.7, 1.2)  # m between the side frames for a believable reading (lab: ~0.9)
    step_speed: float = 0.0        # m/s from step_from before the first riser (0 = off): longer stride,
    step_from: float = 0.35        # momentum (speed changes take ~0.5-1 s to act)
    top_speed: float = 0.0         # m/s once committed and top_slow_from past the riser (0 = off):
    top_slow_from: float = 0.30    # less coasting towards the far edge
    snapshot_s: float = 2.0        # s standing still for detections (14 Nov L4y: 1.5 s gave 1 view)
    snapshot_min: int = 3          # clear detections needed
    max_turn_deg: float = 5.0      # refuse if the robot is turned more than this to the stairs
    max_step: float = 0.155        # m; H-Step is rated to 15 cm
    startup_s: float = 1.5         # s after starting before the hesitation check (0.5-1 s lag)
    moved_min: float = 0.05        # m of progress before hesitation is judged (27 Oct: 2 false
                                   # back-offs, the robot took ~1.3 s to start after backing off)
    not_moving_s: float = 4.0      # s without moving moved_min = hesitating too
    stall_window: float = 1.0      # s
    stall_min: float = 0.03        # m of progress needed per stall_window at the bottom
    drift_max: float = 0.08        # m off this attempt's start line, at the bottom
    total_drift_max: float = 0.30  # m off the first attempt's line -> give up (side frames; 27 Oct
                                   # retries started 13-30 cm off without centring, and climbed
                                   # from up to 25 cm off)
    commit_pitch: float = 12.0     # deg nose up and...
    commit_p: float = 0.0          # ...base_link past the riser line = on the stairs, no backing off
                                   # (27 Oct climb 3 slid 13-18 cm sideways half up, at p -0.1 m)
    floor_pitch: float = 6.0       # deg; below this for floor_s while p < fall_back_p after
    floor_s: float = 0.5           # committing = the front legs fell back off the step
    fall_back_p: float = 0.15      # m past the first riser (27 Oct: 17 and 27 deg, then fell back)
    top_from: float = 0.40         # m past the first riser (the top starts 0.40, coast ~0.05)
    level_pitch: float = 10.0      # deg; below this past top_from = on top
    # 14 Nov L4o (course 2's stairs, step_speed 0.30): FAST-LIO said 0.56 m at the stop, the
    # back legs were already on the top step (commanded 0.80 m); it tipped over the far edge.
    hard_stop: float = 0.45        # m past the first riser: stop whatever the pitch (was 0.50; edge down 0.58;
                                   # 27 Oct: at 0.55 + ~5 cm coast it ended nose-down 6-7.5 deg)
    backup_k: float = 1.1          # once committed, backup p = p at commit + commanded distance x this
                                   # (29 Oct v2_4, FAST-LIO fine: 0.48 m for 0.43 m commanded; v2_2:
                                   # FAST-LIO stalled, 0.73 m commanded by the stop -> over the edge)
    backup_stop_pitch: float = 20.0  # deg; the backup alone stops it only below this pitch
    backup_hard: float = 0.60      # m; ...or at this, whatever the pitch (L4o: pitch 20-30 deg until 0.80)
    # 14 Nov (L4p): standing 1.5 s nose-up on the steps it slid back 10 cm, then crept only 5 cm:
    # left on the stairs. Now: a short pause, then step on slowly until level (or the limits).
    creep_wait: float = 0.3        # s of zero speed after the hard stop before judging 'stuck' (was 1.5)
    creep_pitch: float = 15.0      # deg; still this tilted after creep_wait: creep on until level...
    creep_max: float = 0.20        # ...at most this much further (FAST-LIO; 0 = no creeping; was 0.05; base_link
                                   # tips over the far edge from ~0.67 m; full_pre4 went over from 0.595)...
    # ...or this long. 14 Nov L4s: 6 s at 0.15 m/s with FAST-LIO stuck at 0.3-0.4 m carried
    # it over the top and down the far side. Now 2 s, and it stops on pitch (below).
    creep_s: float = 2.0
    creep_p_max: float = 0.58      # m past the first riser (FAST-LIO): never creep beyond (full_pre4: over from 0.595)
    creep_speed: float = 0.10      # m/s when top_speed is off
    level_off_peak: float = 25.0   # deg; after the climb peak (pitch above this)...
    level_off_pitch: float = 12.0  # ...pitch below this for level_off_s...
    level_off_s: float = 0.2
    level_off_p: float = 0.35      # ...this far past the riser = the body levelling on top: stop
    stairs_timeout: float = 10.0   # s committed without reaching the top -> stop (node: manual)
    nose_down_stop: float = -5.0   # deg; committed and the nose going down = over the far edge: stop
    back_dist: float = 0.20        # m to walk back after a hesitation/slide
    back_speed: float = 0.10       # m/s
    back_timeout: float = 4.0      # s
    max_retries: int = 2
    retry_s: float = 1.0           # s standing still before a retry
    centre: bool = True            # sidestep back onto the first line before a retry
    centre_tol: float = 0.03       # m
    centre_turn_deg: float = 3.0
    centre_timeout: float = 6.0    # s
    centre_check_s: float = 2.5    # s; by then the offset must have shrunk by 1 cm, else 'ignored'
    k_centre: float = 1.0          # m/s per m
    jump_max: float = 0.05         # m between two odom updates (0.1 s apart: walking is ~1.5 cm)
    odom_bad_n: int = 10           # updates in a row that keep jumping = odom ran away
    steer: bool = False            # hold heading/line with angular.z / linear.y while climbing
    k_yaw: float = 1.0             # rad/s per rad
    k_lat: float = 1.0             # m/s per m
    max_wz: float = 0.3
    max_vy: float = 0.08


class Routine:
    def __init__(self, cfg=None, auto_climb=True):
        self.cfg = cfg or Config()
        self.auto_climb = auto_climb       # False: the caller starts the climb (bag replay)
        self.mem = RiserMemory(keep=10)
        self.stage = SNAPSHOT
        self.reason = ''
        self.events = []                   # (t, text)
        self.t = 0.0
        self.pitch = 0.0
        self.max_pitch = 0.0
        self.retries = 0
        self.line = None                   # (x, y, yaw) where this attempt started
        self.line0 = None                  # (x, y, yaw) where the first attempt started
        self.climb_p0 = 0.0
        self.started = False
        self.last_pose = None              # (t, x, y) of the last accepted odom update
        self.rejected = []                 # odom updates ignored in a row
        self.odom_bad = False
        self.blind = False                 # committed and odom gone: going by pitch
        self.backup_p = None               # committed: p at commit + commanded distance x backup_k
        self.last_cmd = None               # (t, vx) last forward speed sent while climbing
        self.backup_said = False
        self.approached = self.turned = False
        self.align_rounds = 0              # align moves (turn / sidestep) so far
        self.turn_target = None            # rad, odom yaw an align TURN aims for
        self.align_yaw = None              # rad, heading an align CENTRE holds
        self.approach_stop_t = None
        self.stairs_line = None            # (x, y, yaw): the stairs' centre line, from the side frames
        self._new_stage(SNAPSHOT, 0.0)

    # ---- inputs -------------------------------------------------------------------------------
    def on_pose(self, t, x, y, yaw):
        c = self.cfg
        if self.stage in (DONE, GAVE_UP, ABORTED):
            return
        # The gap is to the last update RECEIVED: while updates are being ignored, time passing
        # must not let a runaway value through (pretend-robot test, 27 Oct).
        gap = t - self.last_rx if getattr(self, 'last_rx', None) is not None else 0.0
        self.last_rx = t
        if self.last_pose is not None and gap <= 0.3 \
                and math.hypot(x - self.last_pose[1], y - self.last_pose[2]) > c.jump_max:
            self.rejected.append((t, x, y))
            if len(self.rejected) == 1:
                jump = math.hypot(x - self.last_pose[1], y - self.last_pose[2])
                self.events.append((t, f'odom jump of {100 * jump:.0f} cm ignored'))
            r = self.rejected[-3:]
            if len(r) == 3 and all(math.hypot(a[1] - b[1], a[2] - b[2]) <= c.jump_max
                                   for a, b in zip(r, r[1:])):
                self.events.append((t, 'odom shifted and stayed: accepted'))
            else:
                if len(self.rejected) >= c.odom_bad_n:
                    self.odom_bad = True
                return
        self.rejected = []
        self.last_pose = (t, x, y)
        self.mem.on_pose(t, x, y, yaw)
        if self.mem.riser is not None:
            p, lat = self.progress()
            self.hist.append((t, p, lat, self.lat_from(self.line0)))

    def on_imu(self, t, pitch_up_deg):
        self.pitch = pitch_up_deg
        self.max_pitch = max(self.max_pitch, pitch_up_deg)

    def on_detection(self, t, det):
        if self.stage != SNAPSHOT or t < self.stage_t + 0.3:
            return                          # only fix the riser while standing for the snapshot
        self.mem.on_detection(t, det)
        r = first_riser(det)
        if r is not None:
            self.snap.append((r[0], r[1],
                              det.get('yaw_to_square_deg'), det.get('corridor_turn_deg') or 0.0,
                              det.get('stairs_centre'), det.get('stairs_width')))

    # ---- state --------------------------------------------------------------------------------
    def _new_stage(self, stage, t, why=''):
        self.stage, self.stage_t = stage, t
        if stage == SNAPSHOT:
            self.mem = RiserMemory(keep=10)
            self.snap = []
        if stage == CLIMB:
            self.committed = False
            self.max_pitch = self.pitch
            self.level_since = None
            self.creep_from = None         # (t, FAST-LIO p) when the hard stop came still tilted
        self.hist = deque()
        self.events.append((t, f'{stage}' + (f': {why}' if why else '')))
        if why and stage in (GAVE_UP, ABORTED, BACK_OFF):
            self.reason = why

    def lat_from(self, line):
        """Sideways offset (m, left +) of the current pose from a line (x, y, yaw), 0 if none."""
        if not line or self.mem.pose is None:
            return 0.0
        _, x, y, _ = self.mem.pose
        lx, ly, lyaw = line
        return -(x - lx) * math.sin(lyaw) + (y - ly) * math.cos(lyaw)

    def progress(self):
        """(p = m past the first riser along the stairs' direction, sideways offset from the line
        this attempt started along, m) from the current pose. The sideways offset uses the robot's
        own start heading, so a robot a few degrees off square doesn't look like sliding."""
        d, _ = self.mem.distance()
        return -d, self.lat_from(self.line)

    def _smooth(self, t, k, span):
        """Median of progress (k=1), sideways offset from this attempt's line (k=2) or from the first
        attempt's line (k=3) over the last span s: FAST-LIO jumps around on the stairs and the body
        sways a few cm with every step."""
        while self.hist and self.hist[0][0] < t - 3.0:
            self.hist.popleft()
        vals = sorted(h[k] for h in self.hist if h[0] >= t - span)
        return vals[len(vals) // 2] if vals else None

    def begin_climb(self, t):
        """Snapshot done: check it and start climbing (or refuse)."""
        c = self.cfg
        if self.stage == RETRY:
            d, turn = self.mem.distance()
            if abs(turn) > c.max_turn_deg and not c.steer:
                return self._new_stage(GAVE_UP, t, f'turned {turn:+.1f} deg to the stairs after backing off')
            lat0 = self.lat_from(self.line0)
            if abs(lat0) > c.total_drift_max:
                return self._new_stage(GAVE_UP, t, f'{100 * lat0:+.0f} cm off the first line after backing off')
            _, x, y, yaw = self.mem.pose
            self.line = (x, y, yaw)
            self.climb_p0 = -d
            what = 'retry' if self.retries else 'start (centred)'
            return self._new_stage(CLIMB, t, f'{what} from {d:.2f} m before the riser (remembered), '
                                   f'turn {turn:+.1f} deg, {100 * lat0:+.0f} cm off the line')
        if len(self.snap) < c.snapshot_min or self.mem.riser is None:
            return self._new_stage(GAVE_UP, t, f'only {len(self.snap)} clear detections of the stairs')
        dist = sorted(s[0] for s in self.snap)[len(self.snap) // 2]
        height = sorted(s[1] for s in self.snap)[len(self.snap) // 2]
        squares = [s[2] for s in self.snap if s[2] is not None]
        square = sorted(squares)[len(squares) // 2] if squares else 0.0
        if height > c.max_step:
            return self._new_stage(GAVE_UP, t, f'first step {100 * height:.1f} cm, over H-Step\'s 15 cm')
        far = c.approach_max if (c.approach and not self.approached) else c.standoff_max
        if not c.standoff_min <= dist <= far:
            return self._new_stage(GAVE_UP, t, f'first riser at {dist:.2f} m: place the robot '
                                   f'{c.standoff_min}-{far} m from it')
        if c.approach and not self.approached and (dist > c.approach_trigger or dist < c.backup_trigger):
            self.approached = True
            self.approach_p0 = -dist
            self.approach_dir = 1.0 if dist > c.approach_to else -1.0
            how = 'walking' if self.approach_dir > 0 else 'backing up'
            return self._new_stage(APPROACH, t, f'first riser {dist:.2f} m away: {how} to {c.approach_to:.2f} m')
        if abs(square) > c.max_turn_deg and not c.steer and not c.align:
            return self._new_stage(GAVE_UP, t, f'turned {square:+.1f} deg to the stairs: straighten up')
        _, x, y, yaw = self.mem.pose
        self.line = self.line0 = (x, y, yaw)
        centres = [s[4] for s in self.snap if s[4] is not None and s[5] is not None and s[2] is not None
                   and abs(s[2]) <= c.centre_square_deg and c.width_range[0] <= s[5] <= c.width_range[1]]
        centre = sorted(centres)[len(centres) // 2] if len(centres) >= c.snapshot_min else None
        if c.align and abs(square) > c.align_turn_deg:
            centre = None                  # read while turned: off by ~2.4 cm per degree
        remembered = False
        if centre is None and self.stairs_line is not None and abs(square) <= c.align_turn_deg:
            # 14 Nov L4k (course 2, a low tile before the stairs): the side frames were read
            # before the sidestep (+13 cm, 4 views), never after it. Odometry since then.
            centre, remembered = -self.lat_from(self.stairs_line), True
        if centre is not None:
            # the stairs' centre line, parallel to the robot (square now): what re-centring aims for
            self.stairs_line = (x - math.sin(yaw) * centre, y + math.cos(yaw) * centre, yaw)
            self.line0 = self.stairs_line
        self.climb_p0 = -dist
        self.snapshot = {'distance': dist, 'height': height, 'square_deg': square, 'centre': centre}
        ctext = f', stairs centre {100 * centre:+.0f} cm' if centre is not None else ', stairs centre not seen'
        if remembered:
            ctext += ' (read before the sidestep, odometry since)'
        if c.align and self._align(t, square, centre, yaw):
            return
        rounds = f' (aligned in {self.align_rounds} moves)' if c.align else ''
        self._new_stage(CLIMB, t, f'first riser {dist:.2f} m, {100 * height:.1f} cm, turn {square:+.1f} deg{ctext}{rounds}')

    def _align(self, t, square, centre, yaw):
        """Before the first climb: not square or not centred -> one more move (TURN / CENTRE / look
        again) and True; square and centred -> False (climb)."""
        c = self.cfg
        if abs(square) > c.align_max_turn_deg:
            self._new_stage(GAVE_UP, t, f'turned {square:+.1f} deg to the stairs: too far to turn')
            return True
        if abs(square) <= c.align_turn_deg and centre is not None and abs(centre) <= c.align_centre:
            return False
        ctext = f'{100 * centre:+.0f} cm' if centre is not None else 'not read'
        if (centre is None and not c.approach and abs(square) <= c.align_turn_deg
                and self.align_rounds >= c.centre_optional_rounds):
            self.events.append((t, f'square ({square:+.1f} deg), stairs centre not read after '
                                   f'{self.align_rounds} looks, no room to back up: climbing from here'))
            return False
        if self.align_rounds >= c.align_rounds:
            self._new_stage(GAVE_UP, t, f'not aligned after {self.align_rounds} moves: {square:+.1f} deg off square, '
                            f'stairs centre {ctext}')
            return True
        self.align_rounds += 1
        n = self.align_rounds
        if abs(square) > c.align_turn_deg:
            self.turn_target, self.turn_from = yaw + math.radians(square), square
            self._new_stage(TURN, t, f'align {n}: {square:+.1f} deg off square: turning to it')
        elif centre is None:
            self._new_stage(SNAPSHOT, t, f'align {n}: square ({square:+.1f} deg) but the stairs\' centre was not read: '
                            f'looking again')
        else:
            self.align_yaw = yaw
            self.centre_from = self.lat_from(self.line0)
            self._new_stage(CENTRE, t, f'align {n}: square ({square:+.1f} deg), stairs centre {ctext}: sidestepping')
        return True

    # ---- decide -------------------------------------------------------------------------------
    def step(self, t):
        """(vx, vy, wz) to send now."""
        self.t = t
        c = self.cfg
        if not self.started:               # the clock starts with the first call
            self.started = True
            self.stage_t = t
        if self.stage in (DONE, GAVE_UP, ABORTED):
            return 0.0, 0.0, 0.0
        if self.odom_bad and not self.blind:
            if self.stage == CLIMB and self.committed:
                self.blind = True
                self.events.append((t, f'odom (FAST-LIO) keeps jumping on the stairs: going by pitch '
                                       f'(pitch {self.pitch:+.1f})'))
            else:
                self._new_stage(ABORTED, t, f'odom (FAST-LIO) keeps jumping: {len(self.rejected)} updates in a row')
                return 0.0, 0.0, 0.0
        if self.blind and self.stage == CLIMB:
            return self._climb_by_pitch(t)
        if self.stage == SNAPSHOT:
            if self.auto_climb and t - self.stage_t >= c.snapshot_s:
                self.begin_climb(t)
            return 0.0, 0.0, 0.0
        if self.stage == RETRY:
            if t - self.stage_t >= c.retry_s:
                self.begin_climb(t)
            return 0.0, 0.0, 0.0
        if self.stage == CENTRE:
            return self._centre(t)
        if self.stage == APPROACH:
            return self._approach(t)
        if self.stage == TURN:
            return self._turn(t)
        p, lat = self.progress()
        ps = self._smooth(t, 1, 0.3)
        ps = p if ps is None else ps
        lat_s = self._smooth(t, 2, 0.6)
        lat = lat if lat_s is None else lat_s

        if self.stage == BACK_OFF:
            if ps <= self.back_from - c.back_dist or t - self.stage_t > c.back_timeout:
                self.retries += 1
                if c.centre:
                    self.centre_from = self.lat_from(self.line0)
                    self._new_stage(CENTRE, t, f'{100 * self.centre_from:+.0f} cm off the first line')
                else:
                    self._new_stage(RETRY, t, f'retry {self.retries} of {c.max_retries}')
                return 0.0, 0.0, 0.0
            return -c.back_speed, 0.0, 0.0

        # CLIMB
        if self.pitch >= c.commit_pitch and ps >= c.commit_p and not self.committed:
            self.committed = True
            self.committed_t = t
            self.floor_since = None
            self.backup_p = ps
            self.peak = self.pitch
            self.level_off_since = None
            self.events.append((t, f'committed (pitch {self.pitch:+.1f} deg at p {ps:+.2f} m)'))
        elif self.committed and self.pitch < c.floor_pitch and ps < c.fall_back_p:
            self.floor_since = self.floor_since if self.floor_since is not None else t
            if t - self.floor_since >= c.floor_s:
                self.committed = False
                self.hist.clear()          # start the hesitation check afresh from here
                self.stage_t = t - c.startup_s
                self.climb_p0 = ps - c.moved_min
                self.events.append((t, f'fell back off the step (pitch {self.pitch:+.1f} at p {ps:+.2f} m)'))
        elif self.committed:
            self.floor_since = None
        run_t = t - self.stage_t
        if not self.committed:
            lat0 = self._smooth(t, 3, 0.6)
            lat0 = self.lat_from(self.line0) if lat0 is None else lat0
            if abs(lat0) > c.total_drift_max:
                self._new_stage(GAVE_UP, t, f'{100 * lat0:+.0f} cm off the first line at p {ps:+.2f} m')
                return 0.0, 0.0, 0.0
            moved = ps - self.climb_p0
            old = [h[1] for h in self.hist if h[0] <= t - c.stall_window]
            if moved < c.moved_min:
                if run_t > c.not_moving_s:
                    return self._back_off(t, ps, f'not moving: {100 * moved:.1f} cm in {run_t:.1f} s')
            elif run_t > c.startup_s and old and ps - old[-1] < c.stall_min:
                return self._back_off(t, ps, f'hesitating at the bottom: {100 * (ps - old[-1]):.1f} cm '
                                      f'in {c.stall_window:.0f} s at p {ps:+.2f} m, pitch {self.pitch:+.1f}')
            if abs(lat) > c.drift_max:
                return self._back_off(t, ps, f'sliding sideways {100 * lat:+.0f} cm at p {ps:+.2f} m')
        else:
            pe = self._p_eff(t, ps)
            if pe >= c.top_from and self.pitch < c.level_pitch:
                self.level_since = self.level_since if self.level_since is not None else t
                if t - self.level_since >= 0.3:
                    self._new_stage(DONE, t, f'on top: p {self._p_text(ps)}, pitch {self.pitch:+.1f}')
                    return 0.0, 0.0, 0.0
            else:
                self.level_since = None
            if self._levelled_off(t, pe):
                self._new_stage(DONE, t, f'levelled off after the climb: p {self._p_text(ps)}, '
                                f'pitch {self.pitch:+.1f}')
                return 0.0, 0.0, 0.0
            if t - self.committed_t > c.stairs_timeout and self.creep_from is None:   # creeping has its own limits
                self._new_stage(ABORTED, t, f'{c.stairs_timeout:.0f} s on the stairs without reaching the top')
                return 0.0, 0.0, 0.0
        po, ps = ps, (pe if self.committed else ps)    # hard stop and top speed go by the larger too
        if self.creep_from is not None:                # hard stop already reached: stand / creep only
            return self._creep(t, po)
        if ps >= c.hard_stop and (po >= c.hard_stop or self.pitch < c.backup_stop_pitch
                                  or (self.committed and ps >= c.backup_hard)):
            if self.committed and c.creep_max > 0 and (self.creep_from is not None or self.pitch >= c.creep_pitch):
                return self._creep(t, po)              # stand first; creep only if still tilted
            self._new_stage(DONE, t, f'hard stop at p {self._p_text(po)} (pitch {self.pitch:+.1f})')
            return 0.0, 0.0, 0.0

        speed = c.speed
        if c.step_speed > 0 and ps > -c.step_from:
            speed = c.step_speed                       # longer stride for the steps
        slow_p = ps if self.pitch < c.backup_stop_pitch else po   # tilted: FAST-LIO only (full_10-13)
        if c.top_speed > 0 and self.committed and slow_p > c.top_slow_from:
            speed = c.top_speed                        # less coasting towards the far edge
        vx = speed * min(1.0, run_t / 0.5)
        self.last_cmd = (t, vx)
        vy = wz = 0.0
        if c.steer:
            _, turn = self.mem.distance()
            wz = max(-c.max_wz, min(c.max_wz, c.k_yaw * math.radians(turn)))
            vy = max(-c.max_vy, min(c.max_vy, -c.k_lat * lat))
        return vx, vy, wz

    def _creep(self, t, po):
        """Hard stop reached still tilted. First stand creep_wait s (the on-top / levelled-off checks,
        which run before this, end the climb as soon as it levels). Still tilted >= creep_pitch after
        that = stuck on the last step: creep on slowly until level, nose down, or creep_max / creep_s."""
        c = self.cfg
        if self.creep_from is None:
            self.creep_from = (t, None)                 # (t of the hard stop, p when creeping started)
            self.events.append((t, f'hard stop at p {self._p_text(po)}, still tilted (pitch {self.pitch:+.1f}): '
                                   f'standing {c.creep_wait:.1f} s to see if it levels'))
        t0, p0 = self.creep_from
        if p0 is None:                                  # standing
            if t - t0 < c.creep_wait:
                self.last_cmd = (t, 0.0)
                return 0.0, 0.0, 0.0
            if self.pitch < c.creep_pitch:
                self._new_stage(DONE, t, f'hard stop: stood {c.creep_wait:.1f} s, pitch now {self.pitch:+.1f} '
                                f'(p {self._p_text(po)})')
                return 0.0, 0.0, 0.0
            self.creep_from = (t, po)
            t0, p0 = self.creep_from
            self.events.append((t, f'still tilted after {c.creep_wait:.1f} s (pitch {self.pitch:+.1f}): '
                                   f'creeping on until level'))
        if self.pitch < c.nose_down_stop:
            self._new_stage(DONE, t, f'nose going down while creeping (pitch {self.pitch:+.1f}): stop')
            return 0.0, 0.0, 0.0
        if self.pitch < c.creep_pitch:
            self._new_stage(DONE, t, f'creeping: nose down to {self.pitch:+.1f} deg (under '
                            f'{c.creep_pitch:.0f}): on top, stop (p {self._p_text(po)})')
            return 0.0, 0.0, 0.0
        if po >= c.creep_p_max:
            self._new_stage(DONE, t, f'creeping: p {self._p_text(po)} reached {c.creep_p_max:.2f} m, '
                            f'pitch {self.pitch:+.1f}: stop')
            return 0.0, 0.0, 0.0
        if po - p0 >= c.creep_max or t - t0 >= c.creep_s:
            self._new_stage(DONE, t, f'still tilted after creeping {100 * (po - p0):.0f} cm / {t - t0:.1f} s '
                            f'(p {self._p_text(po)}, pitch {self.pitch:+.1f}): stop')
            return 0.0, 0.0, 0.0
        vx = c.top_speed if c.top_speed > 0 else min(c.speed, c.creep_speed)
        self.last_cmd = (t, vx)
        return vx, 0.0, 0.0

    def _climb_by_pitch(self, t):
        """Committed on the stairs with odom gone: keep walking while tilted, stop once level on top
        or the moment the nose starts going down."""
        c = self.cfg
        pe = self._p_eff(t, None)                       # the backup only: odom is gone
        if pe >= c.hard_stop and self.pitch < c.backup_stop_pitch:
            self._new_stage(DONE, t, f'backup p {pe:+.2f} m (commanded distance): stop (going by pitch)')
            return 0.0, 0.0, 0.0
        if self.pitch < c.nose_down_stop:
            self._new_stage(DONE, t, f'nose going down (pitch {self.pitch:+.1f}): stop (going by pitch)')
            return 0.0, 0.0, 0.0
        if self.pitch < c.level_pitch:
            self.level_since = self.level_since if self.level_since is not None else t
            if t - self.level_since >= 0.3:
                self._new_stage(DONE, t, f'level on top (pitch {self.pitch:+.1f}, going by pitch)')
                return 0.0, 0.0, 0.0
        else:
            self.level_since = None
        if t - self.committed_t > c.stairs_timeout:
            self._new_stage(ABORTED, t, f'{c.stairs_timeout:.0f} s on the stairs without reaching the top')
            return 0.0, 0.0, 0.0
        vx = c.step_speed or c.speed                   # keep the stride while tilted (full_6 stalled at
        if c.top_speed > 0 and self.pitch < c.backup_stop_pitch:   # top_speed), slow once levelling
            vx = c.top_speed
        self.last_cmd = (t, vx)
        return vx, 0.0, 0.0

    def _p_eff(self, t, ps):
        """Committed: add the forward speed sent since the last step to the backup p, and return the
        larger of FAST-LIO's p and the backup."""
        c = self.cfg
        if self.last_cmd is not None and self.backup_p is not None:
            lt, lvx = self.last_cmd
            self.backup_p += c.backup_k * max(0.0, lvx) * max(0.0, t - lt)
            self.last_cmd = (t, lvx)
        if self.backup_p is None:
            return ps if ps is not None else -1.0
        if ps is None:
            return self.backup_p
        if self.backup_p > ps + 0.05 and not self.backup_said:
            self.backup_said = True
            self.events.append((t, f'FAST-LIO behind the commanded distance (p {ps:+.2f}, backup '
                                   f'{self.backup_p:+.2f} m): going by the larger'))
        return max(ps, self.backup_p)

    def _p_text(self, ps):
        b = self.backup_p
        return f'{ps:+.2f} m' + (f' (backup {b:+.2f})' if b is not None and b > ps + 0.01 else '')

    def _levelled_off(self, t, pe):
        """After the climb's peak pitch, the body levelling out = the back legs are up: stop."""
        c = self.cfg
        self.peak = max(self.peak, self.pitch)
        if self.peak >= c.level_off_peak and self.pitch < c.level_off_pitch and pe >= c.level_off_p:
            self.level_off_since = self.level_off_since if self.level_off_since is not None else t
            return t - self.level_off_since >= c.level_off_s
        self.level_off_since = None
        return False

    def _approach(self, t):
        """Walk straight towards the stairs (or back away from them, if too close) until approach_to
        before the first riser, stop, settle, then snapshot again from there."""
        c = self.cfg
        ps = self._smooth(t, 1, 0.3)
        ps = self.progress()[0] if ps is None else ps
        run_t = t - self.stage_t
        if self.approach_stop_t is not None:
            if t - self.approach_stop_t >= 1.5:        # stood still: a fresh, close snapshot
                self.approach_stop_t = None
                self._new_stage(SNAPSHOT, t, f'stopped {-ps:.2f} m before the riser: new snapshot')
            return 0.0, 0.0, 0.0
        forward = self.approach_dir > 0
        if (forward and ps >= -c.approach_to) or (not forward and ps <= -c.approach_to):
            self.approach_stop_t = t
            return 0.0, 0.0, 0.0
        if run_t > c.not_moving_s and abs(ps - self.approach_p0) < c.moved_min:
            self._new_stage(GAVE_UP, t, f'not moving on the approach ({100 * abs(ps - self.approach_p0):.0f} cm '
                            f'in {run_t:.0f} s)')
            return 0.0, 0.0, 0.0
        speed = c.approach_speed if forward else -c.back_speed
        return speed * min(1.0, run_t / 0.5), 0.0, 0.0

    def _turn(self, t):
        """Turn on the spot to turn_target (odom yaw, set from the snapshot's measured angle), then
        snapshot again: the stairs' centre can only be read square."""
        c = self.cfg
        _, _, _, yaw = self.mem.pose
        rem = math.degrees(math.atan2(math.sin(self.turn_target - yaw), math.cos(self.turn_target - yaw)))
        ct = t - self.stage_t
        if abs(rem) <= c.align_turn_done or ct > c.centre_timeout:
            why = f'turned ({rem:+.1f} deg to go)' if abs(rem) <= c.align_turn_done else \
                f'turning timed out {rem:+.1f} deg short'
            self._new_stage(SNAPSHOT, t, f'{why}: new snapshot')
            return 0.0, 0.0, 0.0
        if ct > c.centre_check_s and abs(rem) > abs(self.turn_from) - 1.0:
            self._new_stage(SNAPSHOT, t, f'turning command had no effect ({self.turn_from:+.1f} -> {rem:+.1f} deg)')
            return 0.0, 0.0, 0.0
        wz = c.k_yaw * math.radians(rem)
        wz = math.copysign(min(c.max_wz, max(c.align_min_wz, abs(wz))), wz)
        return 0.0, 0.0, wz

    def _centre(self, t):
        """Sidestep onto line0 (the stairs' centre line if the side frames were read, else where the
        first attempt started) and turn square to the stairs: before the first climb (align) or a
        retry."""
        c = self.cfg
        lat0 = self._smooth(t, 3, 0.3)
        lat0 = self.lat_from(self.line0) if lat0 is None else lat0
        if self.align_yaw is not None:
            return self._align_centre(t, lat0)
        _, turn = self.mem.distance()
        ct = t - self.stage_t
        if abs(lat0) <= c.centre_tol and abs(turn) <= c.centre_turn_deg:
            nxt = f'retry {self.retries} of {c.max_retries}' if self.retries else 'starting the climb'
            self._new_stage(RETRY, t, f'centred ({100 * lat0:+.1f} cm, {turn:+.1f} deg); {nxt}')
            return 0.0, 0.0, 0.0
        if ct > c.centre_check_s and abs(self.centre_from) > c.centre_tol \
                and abs(lat0) > abs(self.centre_from) - 0.01:
            self._new_stage(RETRY, t, f'sideways command had no effect ({100 * self.centre_from:+.0f} -> '
                            f'{100 * lat0:+.0f} cm); retry {self.retries} of {c.max_retries} from here')
            return 0.0, 0.0, 0.0
        if ct > c.centre_timeout:
            self._new_stage(RETRY, t, f'centring timed out at {100 * lat0:+.0f} cm, {turn:+.1f} deg; '
                            f'retry {self.retries} of {c.max_retries}')
            return 0.0, 0.0, 0.0
        vy = max(-c.max_vy, min(c.max_vy, -c.k_centre * lat0))
        wz = max(-c.max_wz, min(c.max_wz, c.k_yaw * math.radians(turn)))
        return 0.0, vy, wz

    def _align_centre(self, t, lat0):
        """Align before the first climb: sidestep onto the stairs' centre line holding the heading
        the snapshot was square at, then snapshot again to check (sidesteps drift up to ~4 cm after
        the command stops, pre7)."""
        c = self.cfg
        _, _, _, yaw = self.mem.pose
        herr = math.atan2(math.sin(self.align_yaw - yaw), math.cos(self.align_yaw - yaw))
        ct = t - self.stage_t
        why = None
        if abs(lat0) <= c.centre_tol:
            why = f'sidestepped ({100 * lat0:+.1f} cm to go)'
        elif ct > c.centre_check_s and abs(self.centre_from) > c.centre_tol and abs(lat0) > abs(self.centre_from) - 0.01:
            why = f'sideways command had no effect ({100 * self.centre_from:+.0f} -> {100 * lat0:+.0f} cm)'
        elif ct > c.centre_timeout:
            why = f'sidestep timed out at {100 * lat0:+.0f} cm'
        if why:
            self.align_yaw = None
            self._new_stage(SNAPSHOT, t, f'{why}: new snapshot')
            return 0.0, 0.0, 0.0
        vy = max(-c.max_vy, min(c.max_vy, -c.k_centre * lat0))
        wz = max(-c.max_wz, min(c.max_wz, c.k_yaw * herr))
        return 0.0, vy, wz

    def _back_off(self, t, ps, why):
        if self.retries >= self.cfg.max_retries:
            self._new_stage(GAVE_UP, t, why + f' (after {self.retries} retries)')
            return 0.0, 0.0, 0.0
        self.back_from = ps
        self._new_stage(BACK_OFF, t, why)
        return -self.cfg.back_speed, 0.0, 0.0
