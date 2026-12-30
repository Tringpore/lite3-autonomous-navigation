"""Course runner decisions (no ROS, replayable): walk the course and hand each obstacle to its routine.

Frames: everything is in odom (FAST-LIO). The *course line* starts where the run starts and points
along the robot's heading then (or a heading given in the config). `s` = distance along that line,
`lat` = offset from it (+ = left).

Stages:
  CRUISE   walk along the line at cruise speed; slow down as the next thing ahead gets close; keep
           heading; steer sideways (the Lite3 can strafe) to the lateral target: the line, the
           middle of a corridor
  HOLD     something unknown right ahead (blind spot / map not filled yet): stand and wait
  AVOID    a wall/obstacle ahead with room beside it: sidestep until the way ahead is clear
  HANDOFF  an obstacle that needs a routine (stairs, a single step, the wedge box) is ~1.1 m away
           and seen the same way several times in a row: stop and return its kind. The ROS node
           runs the routine, then calls resume()
  FINISHED travelled `course_length` along the line (if set) or finish() was called
  FAILED   blocked with no way round, unknown for too long, or a routine failed

Obstacle kinds, from the step detector's first edge (lite3_step_detector Detection JSON):
  stairs     up 4..15.5 cm, then another climbable up 12..45 cm further on
  step_up    a single climbable step up;  step_down  a climbable step down
  box        up 15.5..22 cm (the wedge box's rim measured ~18 cm on 27 Oct)
  blocked    detector 'wall' (rise > 22 cm) or 'drop'
  unknown    no data ahead
"""
import math
from dataclasses import dataclass

CRUISE, HOLD, AVOID, HANDOFF, FINISHED, FAILED = 'CRUISE', 'HOLD', 'AVOID', 'HANDOFF', 'FINISHED', 'FAILED'
STAIRS, STEP_UP, STEP_DOWN, BOX, BLOCKED, UNKNOWN, CLEAR = (
    'stairs', 'step_up', 'step_down', 'box', 'blocked', 'unknown', 'clear')
ROUTINE_KINDS = (STAIRS, STEP_UP, STEP_DOWN, BOX)


@dataclass
class Config:
    cruise_speed: float = 0.35     # m/s on open floor (flat gait; raise once it's reliable)
    approach_speed: float = 0.15   # m/s when the next obstacle is at handoff distance
    slow_dist: float = 2.5         # m; start slowing down for an obstacle this far ahead
    handoff_dist: float = 1.25     # m; stop and hand over once the obstacle is this close. The climb
                                   # routine wants 1.2-2.0 (walks to 1.0) or 0.8-1.2 m
    min_handoff_dist: float = 0.75 # m; seen closer than this for the first time = too late, hold
    consensus: int = 3             # detections in a row that must agree on the kind
    step_min: float = 0.04         # m (detector's step_min)
    climb_max: float = 0.155       # m; H-Step limit
    box_max: float = 0.22          # m; the detector calls anything taller a wall
    stair_gap: tuple = (0.12, 0.45)  # m between the first and second riser for 'stairs'
    unknown_stop: float = 0.7      # m; unknown closer than this: HOLD
    hold_max: float = 4.0          # s of HOLD before giving up
    avoid_dist: float = 1.3        # m; a wall/drop this close starts AVOID
    half_width: float = 0.20       # m, half the robot's width (body 0.37 m)
    margin: float = 0.15           # m of extra clearance beside walls
    avoid_step: float = 0.55       # m; sidestep this far to get round a blocked strip
    pass_len: float = 0.8          # m past an avoided obstacle's front face before drifting back
                                   # (its depth isn't known: the detector stops at the face)
    return_rate: float = 0.08      # m/s; how fast the lateral target drifts back to the course line
    detector_half_width: float = 0.15  # m; the step detector's strip is narrower than the robot, so
                                       # "clear ahead" still needs this much more sidestep
    max_lat: float = 1.5           # m; never steer further than this from the course line
    k_lat: float = 0.8             # (m/s) per m of lateral error
    vy_max: float = 0.15           # m/s sideways
    k_yaw: float = 1.2             # (rad/s) per rad of heading error
    wz_max: float = 0.5            # rad/s
    heading: float = math.nan      # rad in odom; NaN = the heading at the start
    course_length: float = 0.0     # m along the line to the finish; 0 = no automatic finish
    det_timeout: float = 0.6       # s; older detections count as none (stop)


@dataclass
class Command:
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    handoff: str = None            # set once, when entering HANDOFF


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def classify(det, cfg):
    """(kind, distance) of the first thing ahead in a step-detector Detection dict."""
    edges = (det or {}).get('edges') or []
    if not edges:
        return CLEAR, math.inf
    e = edges[0]
    d = e.get('distance')
    d = math.inf if d is None else float(d)
    h = e.get('height')
    kind = e.get('kind')
    if kind == 'unknown' or h is None:
        return UNKNOWN, d
    if kind in ('wall', 'drop'):
        return BLOCKED, d
    if kind == 'up':
        if h <= cfg.climb_max:
            if len(edges) > 1:
                n = edges[1]
                gap = (n.get('distance') or math.inf) - d
                if n.get('kind') == 'up' and (n.get('height') or 0) <= cfg.climb_max and \
                        cfg.stair_gap[0] <= gap <= cfg.stair_gap[1]:
                    return STAIRS, d
            return STEP_UP, d
        return (BOX, d) if h <= cfg.box_max else (BLOCKED, d)
    if kind == 'down':
        return (STEP_DOWN, d) if -h <= cfg.climb_max else (BLOCKED, d)
    return BLOCKED, d


@dataclass
class Obs:
    """What the node feeds in every cycle."""
    now: float
    x: float
    y: float
    yaw: float
    det: dict = None               # latest step-detector Detection (dict) ...
    det_t: float = -math.inf       # ... and when it arrived
    corridor: tuple = None         # (left, right) blocked offsets from traversability.corridor, or None


class Executive:
    def __init__(self, cfg=None):
        self.cfg = cfg or Config()
        self.stage = CRUISE
        self.origin = None             # (x, y) of the course line's start
        self.heading = None
        self.lat0 = 0.0                # lateral target when nothing needs avoiding
        self.lat_target = 0.0
        self.events = []
        self.reason = ''
        self.kind_run = (None, 0)      # (kind, how many detections in a row)
        self.hold_since = None
        self.avoid_side = 0
        self.handoffs = []             # (kind, s) handed over, for the log
        self.last_det_t = None
        self.last_now = None
        self.avoid_front_s = None      # s of the face being avoided
        self.keep_until_s = -math.inf  # hold the lateral target until past this s

    # --- geometry -------------------------------------------------------------------------------
    def line_coords(self, x, y):
        """(s along the course line, lat + = left) of a point."""
        dx, dy = x - self.origin[0], y - self.origin[1]
        c, s = math.cos(self.heading), math.sin(self.heading)
        return dx * c + dy * s, -dx * s + dy * c

    def log(self, now, text):
        self.events.append((now, text))

    # --- main step ------------------------------------------------------------------------------
    def step(self, o):
        cfg = self.cfg
        if self.origin is None:
            self.origin = (o.x, o.y)
            self.heading = o.yaw if math.isnan(cfg.heading) else cfg.heading
            self.log(o.now, f'course line from ({o.x:.2f}, {o.y:.2f}) heading {math.degrees(self.heading):.0f} deg')
        if self.stage in (HANDOFF, FINISHED, FAILED):
            return Command()
        s, lat = self.line_coords(o.x, o.y)
        dt = 0.0 if self.last_now is None else max(0.0, o.now - self.last_now)
        self.last_now = o.now
        if cfg.course_length > 0 and s >= cfg.course_length:
            return self._end(o.now, FINISHED, f'{s:.2f} m along the course: finish')

        fresh = o.det is not None and o.now - o.det_t <= cfg.det_timeout
        if not fresh:
            return self._hold(o.now, 'no fresh step detection')
        kind, dist = classify(o.det, cfg)
        if o.det_t != self.last_det_t:          # count each detection once for the consensus
            self.last_det_t = o.det_t
            same = self.kind_run[0] == kind
            self.kind_run = (kind, self.kind_run[1] + 1 if same else 1)
        agreed = self.kind_run[0] == kind and self.kind_run[1] >= cfg.consensus

        # Unknown right ahead: stand still until the map fills in (or give up).
        if kind == UNKNOWN and dist < cfg.unknown_stop:
            return self._hold(o.now, f'unknown {dist:.2f} m ahead')
        if self.stage == HOLD:
            self.stage = CRUISE
            self.hold_since = None
            self.log(o.now, 'way ahead visible again')

        # A climbable obstacle close enough: hand over once the view is steady.
        if kind in ROUTINE_KINDS and dist <= cfg.handoff_dist:
            if dist < cfg.min_handoff_dist:
                return self._hold(o.now, f'{kind} first seen only {dist:.2f} m ahead (too close)')
            if agreed:
                self.stage = HANDOFF
                self.handoffs.append((kind, round(s, 2)))
                self.log(o.now, f'HANDOFF {kind} at {dist:.2f} m (s {s:.2f})')
                return Command(handoff=kind)
            return Command()                     # stand and let the consensus build

        target = self.lat0
        # Wall/drop ahead: sidestep if there's room.
        if kind == BLOCKED and dist < cfg.avoid_dist and agreed:
            side = self._free_side(o.corridor, lat)
            if side == 0:
                return self._end(o.now, FAILED, f'blocked {dist:.2f} m ahead, no room on either side')
            self.avoid_front_s = s + dist
            if self.stage != AVOID:
                self.stage, self.avoid_side = AVOID, side
                self.log(o.now, f'AVOID blocked {dist:.2f} m ahead: sidestepping {"left" if side > 0 else "right"}')
            target = lat + self.avoid_side * cfg.avoid_step
            return self._drive(o, lat, target, 0.0)  # sidestep only, no forward speed
        if self.stage == AVOID:
            self.stage = CRUISE
            extra = cfg.half_width + cfg.margin - cfg.detector_half_width
            self.lat0 = max(-cfg.max_lat, min(cfg.max_lat, lat + self.avoid_side * extra))   # carry on ...
            self.keep_until_s = self.avoid_front_s + cfg.pass_len   # ... until past the obstacle
            self.log(o.now, f'way ahead clear again at lat {lat:+.2f} m; keeping it until s {self.keep_until_s:.2f}')
        elif s > self.keep_until_s:              # then drift back to the course line, gently
            step = cfg.return_rate * dt
            self.lat0 += max(-step, min(step, -self.lat0))

        speed = self._speed(kind, dist)
        return self._drive(o, lat, target, speed)

    # --- pieces ---------------------------------------------------------------------------------
    def _speed(self, kind, dist):
        cfg = self.cfg
        if kind == CLEAR or dist >= cfg.slow_dist:
            return cfg.cruise_speed
        stop_at = cfg.handoff_dist if kind in ROUTINE_KINDS else cfg.avoid_dist
        f = max(0.0, min(1.0, (dist - stop_at) / max(cfg.slow_dist - stop_at, 1e-6)))
        return cfg.approach_speed + f * (cfg.cruise_speed - cfg.approach_speed)

    def _drive(self, o, lat, lat_target, speed):
        cfg = self.cfg
        lat_target = max(-cfg.max_lat, min(cfg.max_lat, lat_target))
        self.lat_target = lat_target
        err_lat = lat_target - lat
        yaw_err = wrap(self.heading - o.yaw)
        # Lateral error is in the course frame; the robot may be turned a little, so rotate it into
        # the body frame (forward speed stays along the body's x).
        vy_course = max(-cfg.vy_max, min(cfg.vy_max, cfg.k_lat * err_lat))
        a = wrap(o.yaw - self.heading)
        vx = speed * math.cos(a) + vy_course * math.sin(a)
        vy = -speed * math.sin(a) + vy_course * math.cos(a)
        wz = max(-cfg.wz_max, min(cfg.wz_max, cfg.k_yaw * yaw_err))
        return Command(vx, vy, wz)

    def _hold(self, now, why):
        if self.stage != HOLD:
            self.stage, self.hold_since = HOLD, now
            self.log(now, f'HOLD: {why}')
        elif now - self.hold_since > self.cfg.hold_max:
            return self._end(now, FAILED, f'held {self.cfg.hold_max:.0f} s: {why}')
        return Command()

    def _end(self, now, stage, why):
        self.stage, self.reason = stage, why
        self.log(now, f'{stage}: {why}')
        return Command()

    def _free_side(self, corridor, lat):
        """+1 (left) / -1 (right) with room to sidestep, 0 if neither."""
        cfg = self.cfg
        need = cfg.avoid_step + cfg.half_width + cfg.margin
        left, right = corridor if corridor else (None, None)
        room_l = math.inf if left is None else left
        room_r = math.inf if right is None else -right
        room_l = min(room_l, cfg.max_lat - lat + cfg.half_width)    # don't leave the course band
        room_r = min(room_r, cfg.max_lat + lat + cfg.half_width)
        if max(room_l, room_r) < need:
            return 0
        return 1 if room_l >= room_r else -1

    # --- after a routine ------------------------------------------------------------------------
    def resume(self, now, ok, x, y, why=''):
        """The node ran the routine: carry on (re-anchoring the line sideways only) or fail."""
        if not ok:
            return self._end(now, FAILED, f'routine failed: {why}')
        _, lat = self.line_coords(x, y)
        self.lat0 = max(-self.cfg.max_lat, min(self.cfg.max_lat, lat))
        self.stage = CRUISE
        self.kind_run = (None, 0)
        self.log(now, f'routine done ({why}); cruising on from lat {lat:+.2f} m')

    def finish(self, now, why='finish signal'):
        self._end(now, FINISHED, why)
