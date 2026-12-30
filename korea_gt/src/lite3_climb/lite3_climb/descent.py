"""Descent routine: the decisions, without ROS, so they can be replayed on bags and tested.
Plan: BUILD_PLAN_descent.md and HANDOFF §0.4 (forwards, H-Step, slow, no backing off on the stairs).

Stages (the robot starts standing on top of the stairs, after a climb):
  SETTLE   zero speed until level (|pitch| < level_pitch, |roll| < level_roll) for settle_s.
           While level it keeps the detector's views (the default go/no-go, see SNAPSHOT_DOWN).
           Or already NOSE-DOWN and steady (pitch nose_down_min..-level_pitch, |roll| < level_roll,
           within nose_steady deg for settle_s; nose_down_ok, --no-nose-down turns it off): the
           climb carried it on over the far edge, front legs on the first step down (3 Nov
           `full_pre4` -34 deg, `full_pre6` -17 deg, both steady, both gave up waiting for level).
           That is the descent already begun, so straight to DESCEND, without the drop check (the
           tilt shows the step). Nose-UP (back legs still on the stairs up) never counts.
           Neither within settle_timeout -> GAVE_UP.
  SNAPSHOT_DOWN  is there a staircase down ahead? From the views kept while standing LEVEL on top.
           Tilting nose-down (Pose mode) didn't show the steps (`top_look_1` / `descent_1`: stick
           25000 -> -10 deg, 32767 -> -14 deg, nearest seen 0.75 -> 0.5 m, no step edge ever), so it
           was removed. Level on top the detector reported, all the time, a hidden drop of 26-28 cm
           at the robot's feet (0.25 m) with lower ground seen from ~0.75 m. The real drop is 38 cm
           (far side measured = near side): FAST-LIO's height on top was ~10 cm off after the
           climbs, so the size is only checked loosely (hidden_drop_min..max). Needs snap_min such
           views and level_frac of the last level_keep; the bottom edge is put (n - 1) treads past
           the drop, for the log only (the descent is judged by pitch). check_only (--check-only)
           stops here (DONE) without walking.
  DESCEND  forwards at `speed`, no backing off. **Judged by pitch, not position:** on the 27 Oct
           hand-driven descent (`climb_teleop`) FAST-LIO jumped 5-13 cm again and again and ran 20 cm
           backwards while the robot went down, and the climb's odom checks would have stopped it
           halfway down at -35 deg. The pitch was clean: -22..-40 deg the whole way, then back to
           ~0 once all four feet were on the floor.
           - On top (pitch not yet below stairs_pitch): FAST-LIO is fine; not moving for
             not_moving_s -> GAVE_UP; odom running away -> ABORTED.
           - On the stairs: roll over max_roll or pitch below max_down_pitch -> ABORTED (the node
             also sends manual mode); longer than stairs_timeout -> ABORTED. FAST-LIO trouble and
             q (m past the bottom edge, from the snapshot) are only logged.
  DONE     on the stairs earlier, now level (|pitch| < done_pitch, |roll| < level_roll) for
           done_level_s, then clear_s more walking so the back feet are off the last step.

step(t) returns (vx, vy, wz): only speeds, no /simple_cmd codes (the gait stays H-Step from the climb).

Numbers: both sides of the lab stairs are the same shape (down: 12, 12, 14 cm, 20 cm treads). The
27 Oct hand-driven descent (`climb_teleop`): ~10 s at about -31 deg, peak -40 deg; 29 Oct
(`descent_1`, by remote): ~8 s on the stairs at -28..-34 deg, FAST-LIO jumping up to 0.6 m / 0.8 m.
"""
import math
from collections import deque
from dataclasses import dataclass

SETTLE, SNAPSHOT_DOWN, DESCEND, DONE, GAVE_UP, ABORTED = (
    'SETTLE', 'SNAPSHOT_DOWN', 'DESCEND', 'DONE', 'GAVE_UP', 'ABORTED')


@dataclass
class Config:
    speed: float = 0.10            # m/s down the stairs
    level_pitch: float = 5.0       # deg
    level_roll: float = 5.0        # deg
    settle_s: float = 2.0
    settle_timeout: float = 10.0
    check_only: bool = False       # stop after SNAPSHOT_DOWN (DONE, never walks): for testing in stages
    nose_down_ok: bool = True      # steady nose-down on top = descent begun: go (no drop check)
    nose_down_min: float = -40.0   # deg; steeper than this on top: refuse (full_pre4 sat at -34)
    nose_steady: float = 4.0       # deg; pitch must stay within this band for settle_s
    steps_down: tuple = (0.12, 0.12, 0.14)   # m, top to floor (the far side = the near side)
    tread: float = 0.20            # m
    snap_min: int = 3              # views that place the bottom edge
    hidden_drop_min: float = 0.18  # m: level on top, a hidden drop at the feet this deep...
    hidden_drop_max: float = 0.48  # ...up to this (38 cm real, read 26-28 cm on 29 Oct)
    hidden_dist_max: float = 0.35  # m ahead: the drop starts at the feet (detector reports 0.25)
    lower_seen_max: float = 0.85   # m: and the lower ground is seen this close (29 Oct: 0.73-0.77)
    level_keep: int = 40           # the last this many level views are judged...
    level_frac: float = 0.5        # ...and at least this share of them (and snap_min) must show it
    max_roll: float = 20.0
    max_down_pitch: float = -50.0  # deg; 27 Oct hand-driven descent peaked at -40
    stairs_pitch: float = -10.0    # deg; below this = on the stairs
    stairs_timeout: float = 25.0   # s on the stairs (27 Oct by hand: ~10 s)
    not_moving_s: float = 5.0      # s on top without moving 2 cm (odom is fine on top)
    done_pitch: float = 8.0        # deg
    done_level_s: float = 1.0      # s level after the stairs
    clear_s: float = 1.0           # s more walking (~10 cm) so the back feet clear the last step
    jump_max: float = 0.05         # odom jump filter, as in routine.py
    odom_bad_n: int = 10


class OdomFilter:
    """The climb routine's FAST-LIO jump filter: an update more than jump_max from the last accepted
    one is ignored; 3 ignored ones that agree = a lasting shift, accepted; odom_bad_n that keep
    jumping = odom ran away. The gap is measured to the last update received.

    max_speed (m/s, 0 = off as before): the limit grows by max_speed x the time since the last
    accepted update (and between ignored ones). 22 Nov review: at the roller's 0.45 m/s a fixed
    5 cm limit took a normal 0.17 s gap between ~10 Hz updates for a jump (R6i stopped on the
    pipe), and at 0.55 m/s coming off it latched 'keeps jumping' (R6w); a hand drive over
    ~0.5 m/s latched it too (the resume after teleop then started from the wrong tile)."""

    def __init__(self, jump_max, odom_bad_n, max_speed=0.0, z_jump_max=0.0):
        self.jump_max, self.bad_n = jump_max, odom_bad_n
        self.max_speed = max(0.0, float(max_speed))
        # (23 Nov F34: with the IMU starved FAST-LIO went 1.3 m sideways and 2.1 m down in a
        # turn on the spot, taken in four 'shifted and stayed' steps. A lasting shift up or
        # down by more than z_jump_max (m) from the last accepted height is not taken: it
        # counts on towards 'keeps jumping'. 0: off, z not looked at.)
        self.z_jump_max = max(0.0, float(z_jump_max))
        self.last_z = None
        self.last = None              # (t, x, y) accepted
        self.last_rx = None
        self.rejected = []
        self.bad = False
        self.events = []

    DT_CAP = 0.3                      # s: the speed allowance at most this long (the gap rule)

    def limit(self, dt):
        # (capped: while updates are ignored the last accepted one ages, and an uncapped
        # allowance grew until a runaway FAST-LIO was accepted again, never latched 'keeps
        # jumping'; 22 Nov test_odom_release)
        return self.jump_max + self.max_speed * min(self.DT_CAP, max(0.0, dt))

    def accept(self, t, x, y, z=None):
        gap = t - self.last_rx if self.last_rx is not None else 0.0
        self.last_rx = t
        # (the speed allowance only with no jump pending: during a streak the fixed jump_max
        # as before; the way back is then the three that agree, below)
        lim = self.limit(t - self.last[0]) if self.last is not None and not self.rejected else self.jump_max
        if self.last is not None and gap <= 0.3 and math.hypot(x - self.last[1], y - self.last[2]) > lim:
            self.rejected.append((t, x, y))
            if len(self.rejected) == 1:
                self.events.append((t, f'odom jump of {100 * math.hypot(x - self.last[1], y - self.last[2]):.0f} cm ignored'))
            r = self.rejected[-3:]
            # (and moving smoothly: their second difference within jump_max; with the speed
            # allowance three random runaway samples could lie close enough, 22 Nov)
            z_ok = (self.z_jump_max <= 0 or z is None or self.last_z is None
                    or abs(z - self.last_z) <= self.z_jump_max)
            if len(r) == 3 and z_ok and all(math.hypot(a[1] - b[1], a[2] - b[2]) <= self.limit(b[0] - a[0]) for a, b in zip(r, r[1:])) \
                    and math.hypot(r[2][1] - 2 * r[1][1] + r[0][1], r[2][2] - 2 * r[1][2] + r[0][2]) <= self.jump_max:
                self.events.append((t, 'odom shifted and stayed: accepted'))
            else:
                if len(self.rejected) >= self.bad_n:
                    self.bad = True
                return False
        self.rejected = []
        self.last = (t, x, y)
        if z is not None:
            self.last_z = z
        return True


class Descent:
    def __init__(self, cfg=None, start=SETTLE):
        self.cfg = cfg or Config()
        self.odom = OdomFilter(self.cfg.jump_max, self.cfg.odom_bad_n)
        self.pose = None               # (t, x, y, yaw) accepted
        self.pitch = self.roll = 0.0
        self.min_pitch = 0.0
        self.events = []
        self.reason = ''
        self.level_kept = deque(maxlen=self.cfg.level_keep)   # (t, det, pose) seen while level on top
        self.nose_since = None         # t since steadily nose-down on top (SETTLE)
        self.nose_band = (0.0, 0.0)    # (lowest, highest) pitch since then
        self.snapshot = None           # dict: bottom (x, y), normal (nx, ny), heights, ...
        self.hist = deque()            # (t, q, lat)
        self.started = False
        self.stage = None
        self._new_stage(start, 0.0)

    # ---- inputs -------------------------------------------------------------------------------
    def on_pose(self, t, x, y, yaw, z=None):
        if self.stage in (DONE, GAVE_UP, ABORTED):
            return
        if not self.odom.accept(t, x, y):
            return
        self.pose = (t, x, y, yaw)
        if self.snapshot is not None:
            q, lat = self.progress()
            self.hist.append((t, q, lat))
            while self.hist and self.hist[0][0] < t - 10.0:
                self.hist.popleft()

    def on_imu(self, t, pitch_up_deg, roll_deg):
        self.pitch, self.roll = pitch_up_deg, roll_deg
        self.min_pitch = min(self.min_pitch, pitch_up_deg)
        if self.stage == SETTLE or (self.stage == DESCEND and not self.on_stairs):
            if abs(pitch_up_deg) < self.cfg.level_pitch and abs(roll_deg) < self.cfg.level_roll:
                self.level_since = self.level_since if self.level_since is not None else t
            else:
                self.level_since = None
        if self.stage == SETTLE:
            c = self.cfg
            if c.nose_down_min <= pitch_up_deg <= -c.level_pitch and abs(roll_deg) < c.level_roll:
                lo, hi = self.nose_band
                lo, hi = (min(lo, pitch_up_deg), max(hi, pitch_up_deg)) if self.nose_since is not None \
                    else (pitch_up_deg, pitch_up_deg)
                if self.nose_since is None or hi - lo > c.nose_steady:
                    self.nose_since, lo, hi = t, pitch_up_deg, pitch_up_deg    # (re)start: not steady yet
                self.nose_band = (lo, hi)
            else:
                self.nose_since = None

    def on_detection(self, t, det):
        if self.stage == SETTLE and self.level_since is not None and self.pose is not None:
            self.level_kept.append((t, det, self.pose))

    # ---- state --------------------------------------------------------------------------------
    def _new_stage(self, stage, t, why=''):
        self.stage, self.stage_t = stage, t
        self.level_since = None
        if stage == DESCEND:
            self.on_stairs = False
            self.stairs_t = None
            self.done_since = None
            self.clear_from = None
            self.odom_noted = False
        self.events.append((t, f'{stage}' + (f': {why}' if why else '')))
        if why and stage in (GAVE_UP, ABORTED):
            self.reason = why

    def progress(self):
        """(q = m past the bottom edge along the stairs' direction, sideways offset from the line the
        descent started along, m)."""
        _, x, y, _ = self.pose
        bx, by = self.snapshot['bottom']
        nx, ny = self.snapshot['normal']
        q = (x - bx) * nx + (y - by) * ny
        lx, ly = self.snapshot['start']
        lat = -(x - lx) * ny + (y - ly) * nx
        return q, lat

    def take_snapshot(self, t, level=None):
        """The bottom edge (in odom) and the stairs' direction, from the views kept while level on top.
        Returns None if usable, else the reason to refuse."""
        level = self.level_kept if level is None else level
        c = self.cfg
        n = len(c.steps_down)
        rows, drops, lowers = [], [], []
        for td, det, pose in level:
            seen = det.get('seen_from')
            for e in det.get('edges') or []:
                if e.get('kind') not in ('down', 'drop') or not e.get('via_gap') \
                        or e.get('distance') is None or e.get('height') is None:
                    continue
                if e['distance'] > c.hidden_dist_max or not c.hidden_drop_min <= -e['height'] <= c.hidden_drop_max:
                    continue
                if seen is None or seen > c.lower_seen_max:
                    continue
                _, x, y, yaw = pose
                a = yaw + math.radians(det.get('corridor_turn_deg') or 0.0)
                d = e['distance'] + (n - 1) * c.tread       # -> the bottom edge (log only)
                rows.append((x + d * math.cos(a), y + d * math.sin(a), a))
                drops.append(-e['height'])
                lowers.append(seen)
                break
        if len(rows) < max(c.snap_min, c.level_frac * len(level)):
            return (f'no staircase down seen while level on top: {len(rows)} of {len(level)} views show a '
                    f'drop of {100 * c.hidden_drop_min:.0f}-{100 * c.hidden_drop_max:.0f} cm at the feet with '
                    f'lower ground within {c.lower_seen_max:.2f} m')
        med = lambda v: sorted(v)[len(v) // 2]
        bx, by, a = med([r[0] for r in rows]), med([r[1] for r in rows]), med([r[2] for r in rows])
        _, x, y, yaw = self.pose
        dist = (bx - x) * math.cos(a) + (by - y) * math.sin(a)
        self.snapshot = {'bottom': (bx, by), 'normal': (math.cos(a), math.sin(a)), 'start': (x, y),
                         'dist': dist, 'steps_seen': f'drop {100 * med(drops):.0f} cm at the feet, lower '
                         f'ground from {med(lowers):.2f} m', 'views': len(rows),
                         'turn_deg': math.degrees((a - yaw + math.pi) % (2 * math.pi) - math.pi)}
        return None

    # ---- decide -------------------------------------------------------------------------------
    def step(self, t):
        """(vx, vy, wz) to send now."""
        c = self.cfg
        if not self.started:
            self.started = True
            self.stage_t = t
        self.events.extend(self.odom.events)
        self.odom.events = []
        if self.stage in (DONE, GAVE_UP, ABORTED):
            return 0.0, 0.0, 0.0
        if self.odom.bad and not (self.stage == DESCEND and self.on_stairs):
            self._new_stage(ABORTED, t, f'odom (FAST-LIO) keeps jumping: {len(self.odom.rejected)} updates in a row')
            return 0.0, 0.0, 0.0
        if self.stage == SETTLE:
            if self.level_since is not None and t - self.level_since >= c.settle_s and self.pose is not None:
                self._new_stage(SNAPSHOT_DOWN, t, 'level on top')
            elif c.nose_down_ok and self.nose_since is not None and t - self.nose_since >= c.settle_s \
                    and self.pose is not None:
                self._nose_down_snapshot()
                why = (f'already nose-down on top (pitch {self.pitch:+.1f}, steady {c.settle_s:.0f} s): front legs '
                       f'on the steps down, going straight on (drop check skipped)')
                if c.check_only:
                    self._new_stage(DONE, t, 'check only: ' + why + '; not walking')
                else:
                    self._new_stage(DESCEND, t, why)
            elif t - self.stage_t > c.settle_timeout:
                self._new_stage(GAVE_UP, t, f'not level{" or steadily nose-down" if c.nose_down_ok else ""} on top after {c.settle_timeout:.0f} s '
                                f'(pitch {self.pitch:+.1f}, roll {self.roll:+.1f})')
            return 0.0, 0.0, 0.0
        if self.stage == SNAPSHOT_DOWN:
            why = self.take_snapshot(t)
            if why:
                self._new_stage(GAVE_UP, t, why)
            elif c.check_only:
                s = self.snapshot
                self._new_stage(DONE, t, f'check only: bottom edge {s["dist"]:.2f} m ahead ({s["steps_seen"]}, '
                                f'{s["views"]} views), '
                                f'turn {s["turn_deg"]:+.1f} deg; not walking')
            else:
                s = self.snapshot
                self._new_stage(DESCEND, t, f'bottom edge {s["dist"]:.2f} m ahead ({s["steps_seen"]}, '
                                f'{s["views"]} views), '
                                f'turn {s["turn_deg"]:+.1f} deg')
            return 0.0, 0.0, 0.0
        return self._descend(t)

    def _nose_down_snapshot(self):
        """Nose-down on top: no level views, so the stairs' line is the robot's heading and the bottom
        edge is put (n - 1) treads ahead (for the log only; the descent goes by pitch)."""
        c = self.cfg
        _, x, y, yaw = self.pose
        d = (len(c.steps_down) - 1) * c.tread
        self.snapshot = {'bottom': (x + d * math.cos(yaw), y + d * math.sin(yaw)),
                         'normal': (math.cos(yaw), math.sin(yaw)), 'start': (x, y), 'dist': d,
                         'steps_seen': 'nose-down on top', 'views': 0, 'turn_deg': 0.0}

    def _descend(self, t):
        c = self.cfg
        if abs(self.roll) > c.max_roll:
            self._new_stage(ABORTED, t, f'roll {self.roll:+.1f} deg on the way down')
            return 0.0, 0.0, 0.0
        if self.pitch < c.max_down_pitch:
            self._new_stage(ABORTED, t, f'pitch {self.pitch:+.1f} deg: tipping forwards')
            return 0.0, 0.0, 0.0
        q, lat = self.progress()           # FAST-LIO: trusted on top, only logged on the stairs
        run_t = t - self.stage_t
        vx = c.speed * min(1.0, run_t / 0.5)
        if not self.on_stairs:
            if self.pitch < c.stairs_pitch:
                self.on_stairs, self.stairs_t = True, t
                self.events.append((t, f'on the stairs (pitch {self.pitch:+.1f} at q {q:+.2f} m)'))
            else:
                old = [h[1] for h in self.hist if h[0] <= t - c.not_moving_s]
                if old and run_t > c.not_moving_s and q - old[-1] < 0.02:
                    self._new_stage(GAVE_UP, t, f'not moving on top: {100 * (q - old[-1]):.1f} cm '
                                    f'in {c.not_moving_s:.0f} s')
                    return 0.0, 0.0, 0.0
                return vx, 0.0, 0.0
        if self.odom.bad and not self.odom_noted:
            self.odom_noted = True
            self.events.append((t, 'odom (FAST-LIO) unreliable on the stairs: ignored, going by pitch'))
        if t - self.stairs_t > c.stairs_timeout:
            self._new_stage(ABORTED, t, f'{c.stairs_timeout:.0f} s on the stairs without getting down '
                            f'(pitch {self.pitch:+.1f})')
            return 0.0, 0.0, 0.0
        if self.clear_from is not None:
            if t - self.clear_from >= c.clear_s:
                self._new_stage(DONE, t, f'at the bottom: {t - self.stairs_t:.1f} s on the stairs, '
                                f'q {q:+.2f} m (FAST-LIO, rough), pitch {self.pitch:+.1f}')
                return 0.0, 0.0, 0.0
            return vx, 0.0, 0.0
        if abs(self.pitch) < c.done_pitch and abs(self.roll) < c.level_roll:
            self.done_since = self.done_since if self.done_since is not None else t
            if t - self.done_since >= c.done_level_s:
                self.clear_from = t
                self.events.append((t, f'level again after the stairs (q {q:+.2f} m): '
                                       f'{c.clear_s:.1f} s more to clear the last step'))
        else:
            self.done_since = None
        return vx, 0.0, 0.0
