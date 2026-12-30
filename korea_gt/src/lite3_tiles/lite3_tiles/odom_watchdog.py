"""
FAST-LIO restart when the odometry does not recover (tile_executor fastlio_restart:=true).

17 Nov, the user; off by default. No ROS. The terrain node holds the robot when its odometry
filter latches ('odometry keeps jumping (FAST-LIO lost?)'); since 29dac87 it lets go by itself
once the odometry is steady again within 0.5 m of the last good pose (F3, C6). When it does not
(F4, F5, C4: FAST-LIO ran away to -257 .. -5307 m; C1: steady again but 7.1 m off), the run was
over. This watchdog:

  OK          tracks the last good pose (x, y from /odom, the heading from the IMU, which never
              loses track) while the odometry is fine;
  TROUBLE     the latch holds: wait restart_after_s for the terrain node to let go;
  RESTARTING  still latched: restart FAST-LIO (the caller's `restart`, e.g. ProcessRestarter:
              SIGINT to fastlio_mapping, the launch respawns it), the robot standing still,
              the mission paused (not ended); wait for its first poses in the new frame (FAST-LIO
              starts at (0, 0), yaw 0, where the robot stands);
  SETTLING    those poses steady for steady_s (its IMU init done, the robot still);
  -> OK       returns T_anchor = (tx, ty, yaw): old frame <- new frame, from the last good
              position and the IMU heading now. The caller re-expresses the tile grid in the new
              frame (TileMap and the mission keep their tiles, edges, rooms, stairs, progress),
              clears the height map and the terrain node's memory, and lets the grid snap's wall
              fit correct the last cm. map -> odom becomes the product of all anchors, so poses in
              'map' (findings) stay where they were.
  FAILED      no new odometry within restart_timeout_s, or max_restarts used: stays held.

FAST-LIO stopping by itself (no /odom for stale_s: it died, or was restarted by hand) is
handled the same way from RESTARTING, without a restart of ours: its next poses within
same_frame_m of the last good one were only a gap (carry on); near (0, 0) they are a new frame
(re-anchor). Without this the terrain node's filter would take the new frame for a lasting shift
and the tile map would no longer line up.

The re-anchoring assumes the robot did not move while FAST-LIO was lost (the terrain node holds
it from the latch on); any slide is an error the wall fit corrects only if it is small.
"""

from dataclasses import dataclass
import math
import os
import signal
from typing import Callable, List, Optional, Tuple

import numpy as np

Pose = Tuple[float, float, float]                  # x, y, yaw (rad)

OK, TROUBLE, RESTARTING, SETTLING, FAILED = 'OK', 'TROUBLE', 'RESTARTING', 'SETTLING', 'FAILED'


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def compose(a: Pose, b: Pose) -> Pose:
    """Return a * b (2D rigid transforms as (x, y, yaw)): b first, then a."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2]))


def inverse(a: Pose) -> Pose:
    c, s = math.cos(a[2]), math.sin(a[2])
    return (-(c * a[0] + s * a[1]), s * a[0] - c * a[1], wrap(-a[2]))


@dataclass
class WatchdogParams:
    restart_after_s: float = 10.0     # latched this long without the terrain node letting go
    restart_wait_s: float = 2.0       # after the restart: poses older than this are the old run
    new_frame_max_m: float = 1.0      # a pose this close to (0, 0): FAST-LIO's new frame
    steady_m: float = 0.03            # new poses steady within this ...
    steady_deg: float = 2.0           # ... and this ...
    steady_s: float = 2.0             # ... for this long: re-anchor
    restart_timeout_s: float = 40.0   # no steady new odometry this long after a restart: FAILED
    max_restarts: int = 3
    stale_s: float = 1.5              # no /odom this long: FAST-LIO stopped (not by us) ...
    same_frame_m: float = 0.5         # ... back within this of the last good pose: just a gap
    max_step_m: float = 0.06          # the last good pose follows only steps the robot can
    max_speed: float = 0.6            # ... make (m + m/s since it); further: not taken ...
    shift_s: float = 2.0              # ... unless consistent there this long (relocalised)
    # 21 Nov V60: FAST-LIO's run-away began with a 40 cm drop and a 37 cm sideways jump; the
    # filter ignored some jumps and took others as lasting shifts, and the last good pose
    # followed them 0.55 m (a tile) off before the latch: re-anchored there, the robot walked
    # onto the ladder in the flat gait and fell. Now:
    jump_freeze_s: float = 2.0        # no last-good update this long after a jump ignored
    z_step_m: float = 0.05            # ... nor a pose further up / down than this ...
    z_rate: float = 0.25              # ... plus this m/s since the last good (not climbing),
    z_time_cap_s: float = 0.5         # ... for at most this long (0.175 m in all)
    # 22 Nov review, R6w: restarted with the robot 14 deg nose down on the roller's pipe, the new
    # FAST-LIO frame took that for level; level again, /odom read -15 deg and the floor ahead
    # read as an obstacle (aborted). Now no restart while the body is tilted more than this
    # (deg, from the IMU: held, the restart waits) ...
    restart_level_deg: float = 4.0
    # ... for at most this long (s; 23 Nov review: lost on a ramp or wedge tile, the robot would
    # be held for good): then restarted anyway, and the new frame checked as below. 0: no limit.
    restart_tilt_max_s: float = 30.0
    # ... and a new frame whose roll / pitch disagree with the IMU's by more than this (deg)
    # is restarted again rather than taken. 23 Nov review: measured against the steady offset
    # between the two while the odometry was good (level_off_s, an average), so a fixed offset
    # (the lidar's mount, the IMU's own bias) does not refuse every restart.
    level_err_deg: float = 3.0
    level_off_s: float = 10.0
    # ... learned only from offsets this small (deg): F32 (23 Nov) learned 13 deg from the 15 s
    # FAST-LIO was already diverging (15-21 deg off) before the latch, then refused three new
    # frames that agreed with the IMU to 0.1 deg. And a new frame level with the IMU itself is
    # always taken (the error is the smaller of the two).
    level_off_max_deg: float = 5.0


class OdomWatchdog:
    def __init__(self, restart: Callable[[], str], p: Optional[WatchdogParams] = None):
        self.p = p or WatchdogParams()
        self.restart = restart
        self.state = OK
        self.last_good: Optional[Pose] = None     # x, y (odom), heading (map yaw, from the IMU)
        self.since = 0.0
        self.t_restart = 0.0
        self.restarts = 0
        self.steady: Optional[Tuple[float, Pose]] = None
        self.external = False             # waiting for a restart we did not make
        self.last_good_t = -math.inf
        self.cand = None                  # a pose away from the last good one, since when
        self.good_until = -math.inf       # the last good pose's time when the trouble began
        self.last_good_z: Optional[float] = None
        self.last_jump_t = -math.inf      # the terrain node's filter last ignored a jump (V60)
        self.level_base: Optional[Tuple[float, float]] = None   # /odom - IMU roll, pitch (deg)
        self.level_base_t: Optional[float] = None
        self.tilt_since: Optional[float] = None
        self.log: List[str] = []

    def _z_ok(self, z: Optional[float], ref_t: float, t: float, climbing: bool) -> bool:
        """Tell whether a pose's height may follow the last good one (V60's 40 cm drop)."""
        if z is None or self.last_good_z is None or climbing:
            return True
        p = self.p
        # (the time capped: a height off by 40 cm and steady there never becomes plausible)
        dt = min(max(0.0, t - ref_t), p.z_time_cap_s)
        return abs(z - self.last_good_z) <= p.z_step_m + p.z_rate * dt

    def _track_level(self, t: float, off: Tuple[float, float]) -> None:
        """Average /odom's roll / pitch offset from the IMU's while the odometry is good."""
        b, bt = self.level_base, self.level_base_t
        if b is None or bt is None:
            self.level_base, self.level_base_t = (float(off[0]), float(off[1])), t
            return
        a = min(1.0, max(0.0, t - bt) / max(self.p.level_off_s, 1e-3))
        self.level_base = (b[0] + a * (off[0] - b[0]), b[1] + a * (off[1] - b[1]))
        self.level_base_t = t

    def _track_good(self, t: float, pose: Pose, heading: float, z: Optional[float] = None,
                    climbing: bool = False) -> None:
        """
        Follow the last good pose, continuously only (first course-2 fault sim, 18 Nov).

        A run-away's first jumps can be taken by the terrain node's filter (three that agree are
        a lasting shift) before it latches: as the last good pose they put the re-anchored map a
        tile off. So a pose further from the last good one than the robot can walk is not taken,
        unless the poses stay consistent at the new place for shift_s (a real relocalisation).
        """
        p = self.p
        if t - self.last_jump_t < p.jump_freeze_s and not climbing:
            # V60: right after a jump the filter ignored, the poses it takes may be a
            # run-away's first ones: the last good pose waits (and no relocalisation counts)
            self.cand = None
            return
        lg = self.last_good
        reach = p.max_step_m + p.max_speed * max(0.0, t - self.last_good_t)
        z_ok = self._z_ok(z, self.last_good_t, t, climbing)
        if lg is None or (math.hypot(pose[0] - lg[0], pose[1] - lg[1]) <= reach and z_ok):
            self.last_good, self.last_good_t, self.cand = (pose[0], pose[1], heading), t, None
            self.last_good_z = z
            return
        c = self.cand
        if c is None or math.hypot(pose[0] - c[1][0], pose[1] - c[1][1]) > \
                p.max_step_m + p.max_speed * max(0.0, t - c[2]):
            self.cand = (t, pose, t)            # (since, the latest pose, its time)
            return
        self.cand = (c[0], pose, t)
        # A relocalisation moves x, y; a fall through the floor (V60: 40 cm) is a run-away.
        if t - c[0] >= p.shift_s and z_ok:
            self.last_good, self.last_good_t, self.cand = (pose[0], pose[1], heading), t, None
            self.last_good_z = z

    def carried_to(self, xy, why: str) -> Optional[str]:
        """
        Re-anchor where the robot was carried while lost, not on the last good pose.

        18 Nov course-2 fault sweep (lost at 80-90 s): /climb_stairs carries on over the stairs
        by pitch once committed (lite3_climb), so the robot came down on the landing a tile and
        more from the last good pose; re-anchored there, the map was a tile off and the robot
        walked into the walls. xy: the landing tile's centre (the wall fit corrects the rest).
        """
        if self.state == OK or self.last_good is None:
            return None
        self.last_good = (float(xy[0]), float(xy[1]), self.last_good[2])
        return f'[ODOM] {why}: re-anchoring on ({xy[0]:+.2f}, {xy[1]:+.2f}) instead'

    @property
    def busy(self) -> bool:
        """Tell whether the robot must stand still and the tile map must not be updated."""
        return self.state != OK

    def update(self, t: float, odom_ok: bool, latched: bool, pose: Optional[Pose],
               pose_t: Optional[float], heading: Optional[float],
               climbing: bool = False, z: Optional[float] = None,
               tilt: Optional[float] = None, level_err: Optional[float] = None,
               level_off: Optional[Tuple[float, float]] = None) -> Optional[Pose]:
        """
        One tick; returns T_anchor (old frame <- new frame) when the new odometry is taken.

        odom_ok: the terrain node took the last pose (no jump, no latch); latched: its filter's
        'keeps jumping' latch; pose / pose_t: the last /odom (x, y, yaw) and when it came;
        heading: the robot's heading in the current tile frame from the IMU (map yaw); z: the
        /odom height (a jump up / down is not a good pose, V60); tilt: the body's |roll| or
        |pitch| from the IMU (deg; no restart while over restart_level_deg); level_err: the
        largest difference of /odom's roll / pitch from the IMU's (deg; a new frame that
        disagrees by more than level_err_deg is restarted again). level_off: /odom's roll and
        pitch minus the IMU's (deg, signed); given, level_err is its difference from the
        offset averaged while the odometry was good (a steady offset is not an error).
        """
        p = self.p
        if level_off is not None:
            if self.state == OK and odom_ok and not latched and not climbing \
                    and max(abs(level_off[0]), abs(level_off[1])) <= p.level_off_max_deg:
                self._track_level(t, level_off)
            b = self.level_base or (0.0, 0.0)
            level_err = min(max(abs(level_off[0]), abs(level_off[1])),
                            max(abs(level_off[0] - b[0]), abs(level_off[1] - b[1])))
        if self.state == OK:
            if pose_t is not None and self.last_good is not None and t - pose_t > p.stale_s \
                    and not climbing:
                # FAST-LIO stopped (died, or restarted by someone else): its next poses may be
                # in a new frame, which its filter would take as a lasting shift. Wait for them.
                self.state, self.t_restart, self.steady = RESTARTING, pose_t, None
                self.external, self.good_until = True, self.last_good_t
                self.log.append(f'[ODOM] no odometry for {t - pose_t:.1f} s (FAST-LIO '
                                'stopped?): robot held until it is back')
                return None
            if latched:
                self.state, self.since, self.good_until = TROUBLE, t, self.last_good_t
                self.log.append(f'[ODOM] FAST-LIO lost (the terrain node holds the robot): '
                                f'restart in {p.restart_after_s:.0f} s unless it recovers')
            elif odom_ok and pose is not None and heading is not None:
                self._track_good(t if pose_t is None else pose_t, pose, heading, z, climbing)
            elif not odom_ok and pose is not None:
                self.last_jump_t = t if pose_t is None else pose_t   # a jump ignored (V60)
            return None
        if self.state == TROUBLE:
            if not latched:
                self.state = OK
                self.log.append('[ODOM] the terrain node let go (odometry steady again): '
                                'no restart')
                return None
            if t - self.since < p.restart_after_s or climbing:
                return None
            if tilt is not None and tilt > p.restart_level_deg:
                if self.tilt_since is None:
                    self.tilt_since = t
                    limit = (f', at most {p.restart_tilt_max_s:.0f} s'
                             if p.restart_tilt_max_s > 0 else '')
                    self.log.append(f'[ODOM] FAST-LIO still lost, the body tilted {tilt:.0f} '
                                    f'deg: the restart waits until it is level (within '
                                    f'{p.restart_level_deg:.0f} deg{limit}); robot held')
                if p.restart_tilt_max_s <= 0 or t - self.tilt_since < p.restart_tilt_max_s:
                    return None
                if self.tilt_since > -math.inf:
                    self.log.append(f'[ODOM] still tilted {tilt:.0f} deg after '
                                    f'{t - self.tilt_since:.0f} s (a ramp or wedge tile?): '
                                    'restart anyway')
                    self.tilt_since = -math.inf      # (said once; reset when level or OK)
            else:
                self.tilt_since = None
            if self.restarts >= p.max_restarts or self.last_good is None:
                self.state = FAILED
                self.log.append('[ODOM] FAST-LIO still lost: '
                                + (f'{p.max_restarts} restarts used' if self.last_good else
                                   'no good pose to re-anchor on') + ': held')
                return None
            self.restarts += 1
            self.state, self.t_restart, self.steady = RESTARTING, t, None
            self.external, self.tilt_since = False, None
            self.log.append(f'[ODOM] FAST-LIO still lost after {t - self.since:.0f} s: restart '
                            f'{self.restarts} ({self.restart()}); robot held, mission paused')
            return None
        if self.state in (RESTARTING, SETTLING):
            if t - self.t_restart > p.restart_timeout_s:
                self.state = FAILED
                self.log.append(f'[ODOM] no steady odometry {p.restart_timeout_s:.0f} s after '
                                'the restart: held (restart the stack by hand)')
                return None
            wait = 0.0 if self.external else p.restart_wait_s
            fresh = (pose is not None and pose_t is not None and pose_t > self.t_restart + wait)
            if not fresh:
                return None
            if self.state == RESTARTING:
                if self.external and self.last_good is not None and math.hypot(
                        pose[0] - self.last_good[0], pose[1] - self.last_good[1]) \
                        <= p.same_frame_m:
                    self.state = OK             # only a gap: the same frame
                    self.log.append('[ODOM] odometry back where it was: carry on')
                    return None
                if math.hypot(pose[0], pose[1]) > p.new_frame_max_m:
                    return None                 # still the old run (or not restarted yet)
                self.state = SETTLING
                self.log.append(f'[ODOM] FAST-LIO back ({pose[0]:+.2f}, {pose[1]:+.2f}): '
                                f'waiting {p.steady_s:.0f} s for steady odometry')
            if self.steady is None or math.hypot(pose[0] - self.steady[1][0],
                                                 pose[1] - self.steady[1][1]) > p.steady_m \
                    or abs(wrap(pose[2] - self.steady[1][2])) > math.radians(p.steady_deg):
                self.steady = (t, pose)
                return None
            if t - self.steady[0] < p.steady_s or heading is None:
                return None
            if level_err is not None and level_err > p.level_err_deg:
                # (R6w: a frame started tilted; its map reads level floor as an obstacle)
                if self.restarts >= p.max_restarts:
                    self.state = FAILED
                    self.log.append(f'[ODOM] the new FAST-LIO frame is {level_err:.0f} deg off '
                                    f'the IMU and {p.max_restarts} restarts are used: held '
                                    '(drive it onto level floor by hand, then resume)')
                    return None
                self.restarts += 1
                self.state, self.t_restart, self.steady = RESTARTING, t, None
                self.external = False
                self.log.append(f'[ODOM] the new FAST-LIO frame is {level_err:.0f} deg off the '
                                f'IMU (not level): restart {self.restarts} ({self.restart()})')
                return None
            # Old frame <- new frame: the robot stood still, so its pose now (new frame) is
            # the last good position (old frame), at the IMU's heading now.
            theta = wrap(heading - pose[2])
            c, s = math.cos(theta), math.sin(theta)
            gx, gy = self.last_good[0], self.last_good[1]
            anchor = (gx - (c * pose[0] - s * pose[1]), gy - (s * pose[0] + c * pose[1]), theta)
            self.state, self.steady = OK, None
            self.last_good, self.last_good_z = None, None
            self.log.append(f'[ODOM] re-anchored: the new FAST-LIO frame is ({anchor[0]:+.2f}, '
                            f'{anchor[1]:+.2f}, {math.degrees(anchor[2]):+.1f} deg) in the old '
                            'one; tile map kept, height map cleared, grid re-fit on the walls')
            return anchor
        return None


class ProcessRestarter:
    """Restart FAST-LIO: SIGINT to its process; the launch (respawn=True) starts it again."""

    def __init__(self, name: str = 'fastlio_mapping', proc: str = '/proc'):
        self.name, self.proc = name, proc

    def pids(self) -> List[int]:
        out = []
        for d in os.listdir(self.proc):
            if not d.isdigit() or int(d) == os.getpid():
                continue
            try:
                with open(os.path.join(self.proc, d, 'cmdline'), 'rb') as f:
                    argv = f.read().split(b'\0')
            except OSError:
                continue
            if argv and os.path.basename(argv[0].decode(errors='replace')) == self.name:
                out.append(int(d))
        return out

    def __call__(self) -> str:
        pids = self.pids()
        if not pids:
            return f'no {self.name} process found'
        for pid in pids:
            try:
                os.kill(pid, signal.SIGINT)
            except OSError as e:
                return f'{self.name} pid {pid}: {e}'
        return f'SIGINT to {self.name} pid {", ".join(map(str, pids))}; respawn by the launch'


class MapHistory:
    """
    Snapshots of the tile map while the odometry is good, to undo what a run-away drew.

    18 Nov, course-2 fault sim at 50 s: FAST-LIO's first jumps (taken by the terrain node's
    filter before it latched) put the class map a tile off for a few updates; the tile map read
    the flat floor (1, 2) as blocked, kept it through the re-anchoring, and the mission ended
    'nothing left to explore' before the stairs. When the trouble is over (re-anchored, or the
    terrain node let go), the tile map goes back to a snapshot from before the trouble: nothing
    was learnt while held (no map updates then).

    21 Nov V50: seven FAST-LIO jumps during the arc over the ladder, a height-map clear, and
    1 s after it the map came back live reading (1, 1)-(1, 2) and (0, 2)-(1, 2) as walls and
    (1, 2) blocked; FAST-LIO was lost 0.8 s later. The restore ('16.9 s ago') kept those walls:
    it went back only margin_s = 0.5 s before the last good pose, to a snapshot taken in the
    same tick as the bad update. Now the caller reports every sign of trouble (trouble(): an
    odometry update rejected or a jump, the map frozen for a height jump and the clear after
    it, the watchdog busy; not a freeze for the body rocking or a climb: course-2 fault sim at
    45 s, the climb's freeze joined the loss into one run of trouble and the restore went back
    to before the stairs were found, and over them again); no snapshot is taken within quiet_s
    after one, and the restore goes back to before the first of the run of trouble that led to
    the loss (signs less than quiet_s apart), by margin_s (a run-away's first poses are off
    before the filter notices).
    """

    # (not tm.modules: module_kind.ModuleMap owns it and sets it again on each update)
    FIELDS = ('grid', 'tiles', 'edges', 'suspect', 'blocked', 'passed', 'stairs', 'faced',
              'rooms')

    def __init__(self, period_s: float = 1.0, keep_s: float = 60.0, margin_s: float = 2.5,
                 quiet_s: float = 3.0):
        self.period_s, self.keep_s, self.margin_s, self.quiet_s = (period_s, keep_s, margin_s,
                                                                   quiet_s)
        self.snaps: List[Tuple[float, dict]] = []
        self.last_trouble = -math.inf     # the latest sign of trouble ...
        self.trouble_since = -math.inf    # ... and the first of its run (< quiet_s apart)
        self.fence_t = -math.inf          # never restored to before this (fence())

    def fence(self, t: float) -> None:
        """
        Allow no restore to before t (a re-anchoring, or a tile reached).

        Older snapshots are in the old frame, or from before the robot's own progress.
        21 Nov V57 (course 2): FAST-LIO lost on the slopes, restarted and re-anchored on the
        ladder (1, 1); lost again in the turn there, restarted: the restore went back 56.3 s to
        before the first trouble, a snapshot whose grid was in FAST-LIO's first frame, and the
        robot was put back on (1, 0) with the grid a tile off: it walked into the wall.
        """
        self.fence_t = max(self.fence_t, t)

    def trouble(self, t: float) -> None:
        """Note a sign of trouble at t (odometry rejected / jumping, map frozen or cleared)."""
        if t - self.last_trouble > self.quiet_s:
            self.trouble_since = t
        self.last_trouble = max(self.last_trouble, t)

    def note(self, t: float, tm) -> None:
        """Take a snapshot every period_s, none within quiet_s after a sign of trouble."""
        import copy
        if tm is None or (self.snaps and t - self.snaps[-1][0] < self.period_s) \
                or t - self.last_trouble < self.quiet_s:
            return
        self.snaps.append((t, {k: copy.deepcopy(getattr(tm, k)) for k in self.FIELDS
                               if hasattr(tm, k)}))
        while self.snaps and t - self.snaps[0][0] > self.keep_s:
            self.snaps.pop(0)

    def restore(self, tm, good_until: float, visited=(), now: Optional[float] = None
                ) -> Optional[float]:
        """
        Put back the newest snapshot from before the trouble; returns its time (None: none).

        Before good_until - margin_s and, when a run of trouble was noted (trouble()), before
        its first sign - margin_s (else before that first sign at all: snapshots are only
        taken in quiet times). visited: tiles the mission stood on (its tile_path), kept
        visited (a tile stood on level is the floor whatever the map read: Mission._flat_tile).
        now: the restore's time, a sign of trouble itself (the new run's first maps).
        """
        import copy
        if tm is None:
            return None
        before = good_until - self.margin_s
        snaps = [s for s in self.snaps if s[0] >= self.fence_t]      # (fence(): V57)
        keep = [s for s in snaps if s[0] <= before]
        if self.trouble_since > -math.inf and self.trouble_since >= self.fence_t:
            # (a run of trouble that began before the fence: the fence is the limit itself)
            first = self.trouble_since
            keep = [s for s in keep if s[0] <= first - self.margin_s] or \
                [s for s in snaps if s[0] < first]
        if now is not None:
            self.trouble(now)
        if not keep:
            return None
        t, snap = keep[-1]
        for k, v in snap.items():
            setattr(tm, k, copy.deepcopy(v))
        if visited and hasattr(tm, 'tiles'):
            # (course-2 fault sim at 10 s with the room (0, 1): put back to before the ladder,
            # the edge walked through onto it was 'passed' no more, read as a wall (the ladder's
            # frame), and nothing was reachable from the start: no room photos)
            from .tiles import edge_key, TileInfo
            path = [tuple(t) for t in visited]
            for tile in path:
                tm.tiles.setdefault(tile, TileInfo()).visited = True
            for a, b in zip(path, path[1:]):
                if abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1 and hasattr(tm, 'passed'):
                    tm.passed.add(edge_key(a, b))
                    e = tm.edges.get(edge_key(a, b))
                    if e is not None and e.state == 'wall' and not e.fixed:
                        e.state = 'open'
        self.snaps = [s for s in self.snaps if s[0] <= t]
        return t


def to_new_frame(anchor: Pose, x: float, y: float) -> Tuple[float, float]:
    """Return a point of the old frame in the new one (anchor: old <- new)."""
    q = compose(inverse(anchor), (x, y, 0.0))
    return q[0], q[1]


def reanchor_tile_map(tm, anchor: Pose) -> None:
    """
    Re-express the tile map in FAST-LIO's new frame: the grid and the stored map points.

    Tiles, edges, rooms, stairs, modules and visits are kept as they are (tile indices).
    """
    from .tiles import TileGrid
    g = tm.grid
    x0, y0, yaw = compose(inverse(anchor), (g.x0, g.y0, g.yaw))
    tm.grid = TileGrid(x0, y0, yaw, g.size)
    for e in tm.edges.values():
        if getattr(e, 'gap_xy', None) is not None:
            e.gap_xy = to_new_frame(anchor, *e.gap_xy)


def reset_terrain_node(pipe, base_z: Optional[float], now: Optional[float] = None) -> str:
    """
    Reset the in-process terrain node after a FAST-LIO restart: filter, memory, floor height.

    The floor is again the base height (z now - ground.guess_base_height, else nominal) until
    the map gives it (as at start): the old floor height was in the old frame. Never left None
    (its next tick needs it). A crossing under way (CROSSING / EXIT_CONFIRM, the roller's dash
    among them) is stopped: RUGGED_HOLD, the rugged gait kept, until the executor plans the
    step again on the new map (22 Nov review, R6w: the dash went on at 0.45 m/s right after the
    height map was cleared). Returns a note ('' if nothing was stopped).
    """
    pipe.reset_odometry_filter()
    pipe.reset_memory()
    if base_z is not None:
        g = getattr(pipe.p.ground, 'guess_base_height', 0.0) or pipe.p.robot.nominal_base_height
        pipe.ground_ref = float(base_z) - g
        pipe.ground_source = 'base_height'
        pipe._ground_from_map = False
    sm = getattr(pipe, 'sm', None)
    if sm is None:
        return ''
    from lite3_uneven_terrain.common import GAIT_RUGGED, State
    if sm.state not in (State.CROSSING, State.EXIT_CONFIRM):
        return ''
    was = sm.state.value
    t = now if now is not None else (sm.enter_t or 0.0)
    sm.reset(t)
    sm._reset_gait_flat = False
    sm.state, sm.believed_gait = State.RUGGED_HOLD, GAIT_RUGGED
    sm.last_flat_t = sm.enter_t = t
    return f'terrain node {was} -> RUGGED_HOLD (the crossing planned again on the new map)'


def _shift_turn(turn, anchor: Pose) -> None:
    if turn is None:
        return
    for k in ('goal', 'start_yaw'):
        if getattr(turn, k, None) is not None:
            setattr(turn, k, wrap(getattr(turn, k) - anchor[2]))
    if getattr(turn, 'centre', None) is not None:
        turn.centre = to_new_frame(anchor, *turn.centre)


def known_tiles(mission) -> List[Tuple[int, int]]:
    """Return the tiles the robot may stand on: the last two reached, the step's start / end."""
    if mission is None:
        return []
    out = list(getattr(mission, 'tile_path', [])[-2:])
    ex = getattr(mission, 'ex', None)
    if ex is not None:
        start = getattr(ex, 'tile', None)
        out.append(start)
        # The step's end: the executor's `after` (where the robot is when the routine is done),
        # and the tiles in line between (a CROSS over several, the stairs). Only Walk and
        # SideCross have a `target`: 22 Nov course-2 fault sims, lost during /climb_stairs
        # (60 / 70 s), CROSSED re-anchored on the landing (carried_to), and lost on the ladder
        # in the ARC (10 s, ladder_arc), re-anchored on it: neither tile was known, and the
        # backstop moved the robot back onto the step's start (1.65 / 0.49 m) and the
        # step ran again from there, into the wall (FAILED, 259-701 contact ticks).
        after = getattr(getattr(ex, 'after', None), 'tile', None)
        if after is not None:
            after = tuple(after)
            if start is not None and (start[0] == after[0] or start[1] == after[1]):
                n = abs(after[0] - start[0]) + abs(after[1] - start[1])
                du = (after[0] > start[0]) - (after[0] < start[0])
                dv = (after[1] > start[1]) - (after[1] < start[1])
                out += [(start[0] + k * du, start[1] + k * dv) for k in range(1, n)]
            out.append(after)
        routine = getattr(ex, 'routine', None)
        land = getattr(routine, 'landing', None)    # (a climb's end, as its `after`)
        if land is not None:
            out.append(tuple(land))
        target = getattr(routine, 'target', None)
        tm = getattr(mission, 'tm', None)
        if target is not None and tm is not None:
            try:
                out.append(tm.grid.tile_of((float(target[0]), float(target[1]))))
            except (TypeError, IndexError, ValueError):
                pass
    return [t for t in dict.fromkeys(out) if t is not None]


def anchor_on_tiles(anchor: Pose, pose: Optional[Pose], grid, tiles,
                    inside_m: float = 0.15) -> Tuple[Pose, Optional[str]]:
    """
    Keep a re-anchored robot on a tile it may be on (21 Nov V60, the backstop).

    The robot stands still from the trouble to the re-anchor, so it is on one of `tiles` (the
    last reached, the step's start / end: known_tiles). V60's anchor (a last good pose taken
    from FAST-LIO's run-away) put it on the start tile (0, 0), 0.55 m from where it stood beside
    the ladder; it turned, walked onto the slats in the flat gait and fell. If the anchored
    position is on none of them, it is moved towards the nearest one's centre until inside_m
    within it (the wall fit corrects the rest). Returns (anchor, note or None).
    """
    tiles = [t for t in dict.fromkeys(tiles) if t is not None]
    if not tiles or pose is None or grid is None:
        return anchor, None
    c, s = math.cos(anchor[2]), math.sin(anchor[2])
    x = anchor[0] + c * pose[0] - s * pose[1]
    y = anchor[1] + s * pose[0] + c * pose[1]
    here = grid.tile_of((x, y))
    if here in tiles:
        return anchor, None
    best = min(tiles, key=lambda t: math.hypot(*(np.asarray(grid.centre(t)) - (x, y))))
    cx, cy = (float(v) for v in grid.centre(best))
    d = math.hypot(cx - x, cy - y)
    g = 1.0
    for k in range(1, 101):
        f = k / 100.0
        if grid.tile_of((x + f * (cx - x), y + f * (cy - y))) == best:
            g = min(1.0, f + inside_m / max(d, 1e-9))
            break
    nx, ny = x + g * (cx - x), y + g * (cy - y)
    note = (f'[ODOM] the re-anchor put the robot on {here}, not a tile it can be on '
            f'({", ".join(str(t) for t in tiles)}): moved {math.hypot(nx - x, ny - y):.2f} m '
            f'onto {best}')
    return (anchor[0] + nx - x, anchor[1] + ny - y, anchor[2]), note


def resume_mission(mission, anchor: Pose, pose: Optional[Pose] = None) -> str:
    """
    After the re-anchoring: the running step started again in the new frame.

    The executor's routine holds targets in the old frame: a new executor for the same goal
    (and face), its finished steps kept, from the tile and heading the robot is on now (pose:
    new frame, heading from the IMU; 18 Nov course-2 fault sim: lost mid-crossing onto (1, 1),
    the step restarted from the tile it left, (1, 0), and turned and walked back). A room look's
    headings (and its turn) move by the anchor's yaw. Returns what was done (for the log).
    """
    if mission is None or getattr(mission, 'ex', None) is None:
        return 'no mission'
    tm = getattr(mission, 'tm', None)
    until = getattr(tm, 'protect_until', -math.inf)
    if hasattr(tm, 'doubt') and until > -math.inf:
        # The new run's first maps (21 Nov V50) are doubted: the protect window the caller just
        # set (tm.protect(now + 3 s)), and as long again
        tm.doubt(until - 3.0, until + 3.0)
    rl = getattr(mission, 'room_look', None)
    if rl is not None:
        if rl.get('base') is not None:
            rl['base'] = wrap(rl['base'] - anchor[2])
        _shift_turn(rl.get('turn'), anchor)
    ex = mission.ex
    mission.done_steps += ex.done_steps
    ex.done_steps = []
    goal, face, why = ex.goal, getattr(ex, 'face', None), getattr(ex, 'face_why', 'resume')
    mission.tile, mission.heading = ex.tile, ex.heading
    if pose is not None:
        g = mission.tm.grid
        mission.tile = g.tile_of((pose[0], pose[1]))
        mission.heading = int(round(wrap(pose[2] - g.yaw) / (math.pi / 2.0))) % 4
    stop_on_goal = getattr(ex, 'stop_on_goal', False)
    mission._executor(goal, face=face, why=why)
    mission.ex.stop_on_goal = stop_on_goal         # (a room look's stop on a module)
    return f'step started again from {mission.tile} to {goal}'
