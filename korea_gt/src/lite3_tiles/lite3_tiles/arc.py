"""
ArcCross: over a ladder and round the 90 deg turn after it in one curve (19 Nov, the user).

Off by default (ExecParams.ladder_arc, tile_executor ladder_arc:=false). Used only when the
tile ahead is an identified ladder (module_kind: either way its slots run, cases C and D) and
the plan turns left or right on it next, then walks on into the tile beside it. Everything
else stays as it was (SideCross, CROSS and the turn on the module).

SideCross on the same case turns at the flat tile's centre, switches gait standing, sidesteps
slowly onto the ladder (0.10 m/s), settles, then the terrain node walks it off forward. The
arc instead:

  LINEUP  on the flat tile, in the flat gait: offset `offset` towards the turn side (the
          inside of the turn), facing the ladder; the terrain node in pass-through.
  GAIT    the rugged gait code (rugged_request, as SideCross), standing still gait_s.
  ARC     closed loop on the pose along a fixed path: straight on along the line-up line,
          then a quarter circle of `radius` that ends on the next tile's centre line (less
          exit_offset towards the inside), facing the way out. Forward at `speed` (capped so
          the turn rate speed / radius stays within max_wz), the turn rate from the path's
          curvature plus heading and cross-track corrections. No stop at the end.
  DONE    on the far edge of the ladder facing the way out, the rugged gait held (RUGGED_HOLD,
          keep_rugged): the next step is the terrain node's CROSS off the ladder (and over the
          next module too, if there is one), straight on, no centring: the hand-over after
          SideCross (Executor.after_side).

Stops: before the curve, the line-up and the gait wait can still end the arc (no arc from that
tile again: SideCross next). Once the curve has started (20 Nov, the user, after ARC2-ARC2c
on the robot) nothing stops it, no SLIP pause either, except the odometry jumping
(ExecObs.odom_bad: the arc steers on the pose; FAILED, zero speed, fatal once the front of the
body is over the ladder, as SideCross). Off the path it steers back; a curve not round in
time_s is only logged. ARC2c had stopped on its first step on '0 cm from an obstacle in the
map': the terrain node's obstacle cells under the body's left half just after the rugged gait
code (the legs standing wider), no real obstacle.

The path is checked before it is chosen (path_clearance): the body (body_length x
body_width) swept along it keeps at least min_clear from the walls the tile map knows round
the three tiles (unknown edges count as walls; open edges count as fully open, 20 Nov: no
doorway posts from measured gaps); otherwise no arc.
"""

from dataclasses import dataclass
import math
from typing import Callable, List, Optional, Tuple

import numpy as np

from .routines import _floor, Cmd, DONE, FAILED, Obs, Routine, RUNNING, wrap

# The fastest forward speed this stack has driven the robot at: 1 Nov's manual runs drove at
# 0.25 m/s at most (course_teleop_1 / _2; terrain_speed.py's MAX 1.6 x 0.15 = 0.24 for the
# same reason). The arc never asks more, whatever the parameter says.
MAX_SPEED = 0.25
# ... and the fastest turn rate it sends while walking forward on a module: the terrain node's
# crossing.max_wz (0.35 rad/s) x terrain_speed's MAX 1.6. In the flat gait the turns go to
# 0.8 rad/s (StepParams.turn_flat), but those are on the spot.
MAX_WZ = 0.56


@dataclass
class ArcParams:
    # m towards the turn side on the flat tile before the arc (the user: line up close to the
    # inside edge). Every cm here brings the arc's inside nearer the corner post when the arc
    # ends on the next tile's centre line: 0.08 m keeps ~0.2 m (path_clearance, 1 m tiles,
    # 0.61 x 0.37 m body); 0.20 m left ~0.11 m.
    offset: float = 0.08
    # 21 Nov: through a doorway into the ladder (the edge's mapped gap under
    # ExecParams.door_max_gap), the line-up offset is kept within the mapped gap, the body's
    # sides door_margin inside its ends (door_offset). sim_random seed 2: the 8 cm to the turn
    # side put the body's inside into a 0.56 m doorway's post (46 contact ticks; the path check
    # counts open edges as fully open). Off: the offset as set, as before.
    door_lineup: bool = False
    door_margin: float = 0.03
    # m, the quarter circle. 0.55 m: it starts 5 cm before the ladder's near edge and ends
    # 0.13 m past its far edge (within Executor.tile_hysteresis, so the robot still counts as
    # on the ladder, as after SideCross), the body's inside ~0.2 m from the corner post.
    radius: float = 0.55
    exit_offset: float = 0.0         # m: the arc ends this far inside the next tile's line
    lineup_along: float = 0.0        # m: the line-up point, ahead of the flat tile's centre
    # m/s forward along the path. 0.20 = the terrain node's crossing.max_vx (rugged gait on the
    # modules) and its approach max_vx (flat gait); WALK goes 0.15. On the quarter circle the
    # speed is capped at max_wz x radius (0.35 x 0.55 = 0.19 m/s).
    speed: float = 0.20
    # rad/s feed-forward turn rate on the circle at most: the terrain node's crossing.max_wz,
    # what it turns at in the rugged gait (terrain_speed 1.0).
    max_wz: float = 0.35
    wz_cap: float = 0.50             # rad/s with the corrections (the node's approach max_wz)
    kp_yaw: float = 1.5              # rad/s per rad of heading error (as WALK)
    kp_lat: float = 1.0              # m/s sideways per m off the path (as WALK)
    max_vy: float = 0.08             # m/s sideways at most (the terrain node's sideways cap)
    lat_tol: float = 0.02            # m: no sideways correction inside this
    min_lin: float = 0.05            # gait deadband
    min_ang: float = 0.2
    # 'rugged': the arc in the rugged gait, switched to standing on the flat tile after the
    # line-up (what the ladder has been crossed in since 6 Nov; the robot stays in it over the
    # next module). 'flat': the arc in the flat gait, the rugged gait code standing at its end
    # (not tried on the robot: the flat gait's lower steps over the slots).
    gait: str = 'rugged'
    gait_s: float = 2.0              # s still after the rugged gait code (as SideParams.gait_s)
    end_s: float = 1.0               # s still after the code at the arc's end (gait 'flat')
    # the line-up (flat gait, terrain node in pass-through), as Cross's centring
    lineup_tol: float = 0.03         # m sideways
    lineup_along_tol: float = 0.08   # m fore / aft
    lineup_yaw_tol_deg: float = 3.0
    lineup_speed: float = 0.08       # m/s
    lineup_time: float = 6.0         # s at most, then on from where it is (the arc corrects)
    # the end: heading within yaw_tol_deg of the way out once at the arc's end, else on along
    # the way out at most square_m, then turning on the spot at most square_s
    yaw_tol_deg: float = 8.0
    square_m: float = 0.08
    square_s: float = 4.0
    # stops
    # s standing (after the gait code) for the edge out of the ladder to be seen open, then no
    # arc (the turn on the module next).
    edge_wait_s: float = 4.0
    # ... and after gait_s, standing until the body is calm (SlipMonitor.calm) for at most this
    # long more: the gait_s comes from the bags with every code arriving; when the first of the 3
    # copies is lost the switch starts up to 1 s later and moves the body later (20 Nov review).
    calm_extra_s: float = 1.0
    # On the curve (20 Nov, the user: nothing stops it once started) no tilt, wall, off-path or
    # time stop. Not round in time_s: only logged. No progress_m along the path in stall_s
    # (stuck, e.g. a foot in a slot): the arc hands over from where the robot is (DONE: the
    # executor plans on from the tile and heading it is really on), so the run goes on instead
    # of pushing forever.
    stall_s: float = 8.0
    progress_m: float = 0.10
    time_s: float = 20.0             # s for the arc (~7 s at the default speed); log only
    min_clear: float = 0.10          # m: the planned path must keep this, else no arc
    # The real Lite3's body (the executor's other routines plan with 0.61 m: SideParams.min_gap);
    # the simulator's is 0.548 x 0.37.
    body_length: float = 0.61
    body_width: float = 0.37


class ArcPath:
    """
    The arc's path in the flat tile's frame, mirrored so the turn is always to the left.

    Local frame: origin the flat tile's centre, x along the way in, y towards the turn side
    (side +1: left, -1: right). Straight along y = offset from x = lineup_along to the
    circle's start xs, the quarter circle round (xs, offset + radius), then straight on along
    the way out (x = size - exit_offset).
    """

    def __init__(self, centre_xy, in_yaw: float, side: int, size: float, p: ArcParams):
        self.cx, self.cy = float(centre_xy[0]), float(centre_xy[1])
        self.yaw, self.side, self.size, self.p = float(in_yaw), 1 if side > 0 else -1, size, p
        self.r = p.radius
        self.off = p.offset
        self.x0 = p.lineup_along
        self.xs = size - p.exit_offset - p.radius
        self.yc = p.offset + p.radius
        self.l1 = self.xs - self.x0
        self.end = self.l1 + self.r * math.pi / 2.0
        self.ok = self.l1 >= -1e-9 and self.r > 0.0

    def local(self, x: float, y: float, yaw: Optional[float] = None):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        dx, dy = x - self.cx, y - self.cy
        lx, ly = c * dx + s * dy, self.side * (-s * dx + c * dy)
        if yaw is None:
            return lx, ly
        return lx, ly, self.side * wrap(yaw - self.yaw)

    def world(self, lx: float, ly: float, lyaw: Optional[float] = None):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        ly = self.side * ly
        x, y = self.cx + c * lx - s * ly, self.cy + s * lx + c * ly
        if lyaw is None:
            return x, y
        return x, y, wrap(self.yaw + self.side * lyaw)

    def nearest(self, lx: float, ly: float) -> Tuple[float, float, float, float]:
        """Return (s along the path, m off it towards the turn side, path heading, curvature)."""
        if lx <= self.xs:
            return lx - self.x0, ly - self.off, 0.0, 0.0
        phi = math.atan2(lx - self.xs, self.yc - ly)        # 0 at the circle's start
        if phi <= math.pi / 2.0:
            rr = math.hypot(lx - self.xs, self.yc - ly)
            return self.l1 + self.r * phi, self.r - rr, phi, 1.0 / self.r
        return self.end + (ly - self.yc), (self.xs + self.r) - lx, math.pi / 2.0, 0.0

    def point(self, s: float) -> Tuple[float, float, float]:
        """Local (x, y, heading) at s along the path (past the end: on along the way out)."""
        if s <= self.l1:
            return self.x0 + s, self.off, 0.0
        if s <= self.end:
            phi = (s - self.l1) / self.r
            return self.xs + self.r * math.sin(phi), self.yc - self.r * math.cos(phi), phi
        return self.xs + self.r, self.yc + (s - self.end), math.pi / 2.0

    def poses(self, step: float = 0.02, extra: float = 0.0) -> List[Tuple[float, float, float]]:
        """World poses along the path from the line-up point to its end (+ extra)."""
        n = max(2, int(math.ceil((self.end + extra) / step)) + 1)
        return [self.world(*self.point(k * (self.end + extra) / (n - 1))) for k in range(n)]


def door_offset(path: 'ArcPath', gap_xy, gap: float, p: 'ArcParams') -> float:
    """
    Return the line-up offset (m, to the turn side) that keeps the body inside a doorway.

    The doorway's mapped middle gap_xy (map) and width gap: p.offset limited so both sides of
    the body (body_width) stay door_margin inside the gap; a gap too narrow for that: its
    middle.
    """
    mid = path.local(float(gap_xy[0]), float(gap_xy[1]))[1]
    room = gap / 2.0 - p.body_width / 2.0 - p.door_margin
    if room <= 0.0:
        return mid
    return min(max(p.offset, mid - room), mid + room)


def wall_points(tm, tiles, through=(), step: float = 0.02) -> np.ndarray:
    """
    Points (N x 2, map) along the walls the tile map knows round `tiles`.

    A wall edge, or an unknown one, is its whole length (unknown counts as a wall). An open edge
    adds nothing: 20 Nov ARC2 / ARC2b, the map measured the full-width opening from the start
    tile onto the ladder at 0.68 and then 0.44 m (obstacle cells at the tile's corners), and its
    "posts" (the stretches either side of the measured gap) refused every arc; there are no posts
    there (the user). The edges in `through` (keys: the path's way through) unknown count as
    open: the path goes through them (Executor._arc_check: the way out must be seen open before
    the arc starts).
    """
    from .tiles import DIRS, edge_key
    g = tm.grid
    pts, done = [], set()
    for t in tiles:
        for d, (du, dv, _) in enumerate(DIRS):
            n = (t[0] + du, t[1] + dv)
            k = edge_key(t, n)
            if k in done:
                continue
            done.add(k)
            e = tm.edge(t, n)
            a, b = (np.asarray(v, dtype=float) for v in g.edge_line(t, d))
            length = float(np.linalg.norm(b - a))
            u = (b - a) / max(length, 1e-9)
            spans = []
            if e.state == 'wall' or (e.state == 'unknown' and k not in through):
                spans = [(0.0, length)]
            for s0, s1 in spans:
                if s1 - s0 <= 0.0:
                    continue
                for s in np.arange(max(0.0, s0), min(length, s1) + 1e-9, step):
                    pts.append(a + s * u)
    return np.array(pts).reshape(-1, 2)


def rect_clearance(x: float, y: float, yaw: float, hl: float, hw: float,
                   pts: np.ndarray) -> float:
    """Return the distance (m) from a body rectangle to the nearest of `pts` (0 if inside)."""
    if pts is None or len(pts) == 0:
        return math.inf
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = pts[:, 0] - x, pts[:, 1] - y
    u, v = np.abs(c * dx + s * dy) - hl, np.abs(-s * dx + c * dy) - hw
    d = np.hypot(np.maximum(u, 0.0), np.maximum(v, 0.0))
    return float(d.min())


def path_clearance(path: ArcPath, pts: np.ndarray, p: ArcParams) -> float:
    """Return the least clearance (m) of the body swept along the path to `pts`."""
    hl, hw = p.body_length / 2.0, p.body_width / 2.0
    return min(rect_clearance(x, y, yaw, hl, hw, pts) for x, y, yaw in path.poses())


def mask_clearance(mask: np.ndarray, origin, res: float, x: float, y: float, yaw: float,
                   hl: float, hw: float, reach: float = 0.6) -> Optional[float]:
    """
    Return the distance (m) from the body to the nearest True cell of mask[ix, iy], or None.

    For ExecObs.wall_m: the terrain node's solid obstacle cells (walls, posts), cell (ix, iy)
    centred at origin + (i + 0.5) res. Only cells within reach of the body count (None: none).
    """
    if mask is None:
        return None
    r = math.hypot(hl, hw) + reach
    i0 = max(0, int((x - r - origin[0]) / res))
    i1 = min(mask.shape[0], int((x + r - origin[0]) / res) + 1)
    j0 = max(0, int((y - r - origin[1]) / res))
    j1 = min(mask.shape[1], int((y + r - origin[1]) / res) + 1)
    if i1 <= i0 or j1 <= j0:
        return None
    ii, jj = np.nonzero(mask[i0:i1, j0:j1])
    if len(ii) == 0:
        return None
    pts = np.stack([origin[0] + (ii + i0 + 0.5) * res, origin[1] + (jj + j0 + 0.5) * res], 1)
    d = rect_clearance(x, y, yaw, hl, hw, pts)
    return d if d <= reach else None


def _lift(v: float, floor: float) -> float:
    """Raise a speed just under the gait's deadband to it (a turned body frame shaved it)."""
    return math.copysign(floor, v) if 0.5 * floor <= abs(v) < floor else v


class ArcCross(Routine):
    """Line up, rugged gait, then one curve over the ladder and round the turn; see the module."""

    name = 'ARC'
    hold_on_odom = False         # its own odometry handling (holds and re-bases the path)

    def __init__(self, path: ArcPath, check: Optional[Callable] = None,
                 p: Optional[ArcParams] = None, slip=None):
        super().__init__(slip)
        self.path = path
        self.p = p or path.p
        # check() -> (go, why, walls): go True: the way is seen open and clear; None: not seen
        # yet (wait); False: no (a wall on the way, too close). walls: wall_points now.
        self.check = check or (lambda: (True, '', np.zeros((0, 2))))
        self.walls = self.check()[2]
        self.wait_t: Optional[float] = None      # waiting for the way to be seen open since
        self.out_yaw = path.world(0.0, 0.0, math.pi / 2.0)[2]
        self.phase = 'LINEUP'
        self.phase_t: Optional[float] = None
        self.rugged_request = False              # the caller sends the rugged gait code once
        self.fatal = False
        self.freeze_map, self.freeze_why = False, 'arc over the ladder'
        self.ok_t: Optional[float] = None        # lined up since
        self.best = None                         # (furthest s along the path, when)
        self.arc_t0: Optional[float] = None
        self.square_t: Optional[float] = None
        self.min_clear = math.inf                # least body clearance seen on the arc (log)
        self.max_lat = 0.0
        self.why = ''
        self.said_slow = False                   # 'not round in time_s' logged (no stop)
        self.odom_held = False                   # holding still while the odometry jumps
        self.good_pose = None                    # the last pose before the odometry went bad

    def step(self, o: Obs) -> Tuple[Cmd, str]:
        """As Routine.step, but no SLIP pause once the curve has started (20 Nov, the user)."""
        if self.phase in ('ARC', 'END') and self.status == RUNNING and self.t0 is not None:
            self.slip.add(o)
            cmd, self.status = self._run(o)
            return cmd, self.status
        return super().step(o)

    def _to(self, o: Obs, phase: str):
        self.phase, self.phase_t = phase, o.t

    def after_slip(self, o: Obs):
        if self.best is not None:
            self.best = (self.best[0], o.t)      # the hold is no lack of progress

    def _on_module(self, o: Obs) -> bool:
        """Tell whether the front of the body is past the flat tile's far edge."""
        lx, _ = self.path.local(o.x, o.y)
        return lx + self.p.body_length / 2.0 > self.path.size / 2.0

    def _stop(self, o: Obs, why: str) -> Tuple[Cmd, str]:
        self.fatal = self._on_module(o)
        self.why = why
        self.say(o.t, f'{why}: stop' + (' (the robot is on the ladder)' if self.fatal else ''))
        return Cmd(), FAILED

    def _lineup(self, o: Obs) -> Optional[Cmd]:
        """Speed to the line-up point (body frame), None when there."""
        p = self.p
        lx, ly, lyaw = self.path.local(o.x, o.y, o.yaw)
        ex, ey, eyaw = self.path.x0 - lx, self.path.off - ly, -lyaw
        ytol = math.radians(p.lineup_yaw_tol_deg)
        if abs(ey) <= p.lineup_tol and abs(ex) <= p.lineup_along_tol and abs(eyaw) <= ytol:
            return None
        vx = _floor(p.kp_lat * ex, p.lineup_speed, p.min_lin, p.lineup_along_tol / 2, ex)
        vy = _floor(p.kp_lat * ey, p.lineup_speed, p.min_lin, p.lineup_tol / 2, ey)
        wz = _floor(p.kp_yaw * eyaw, 0.3, p.min_ang, ytol / 2, eyaw)
        c, s = math.cos(eyaw), math.sin(eyaw)               # local axes -> body frame
        bx, by = (_lift(c * vx - s * vy, p.min_lin), _lift(s * vx + c * vy, p.min_lin))
        return Cmd(bx, self.path.side * by, self.path.side * wz)

    def _track(self, o: Obs, speed: float) -> Tuple[Cmd, float, float, float]:
        """Return (command, s, m off the path, heading error) following the path at speed."""
        p = self.p
        lx, ly, lyaw = self.path.local(o.x, o.y, o.yaw)
        s, lat, psi, kappa = self.path.nearest(lx, ly)
        eyaw = wrap(psi - lyaw)
        v = speed if kappa == 0.0 else min(speed, p.max_wz / kappa)
        vy = _floor(-p.kp_lat * lat, p.max_vy, p.min_lin, p.lat_tol, lat)
        wz = max(-p.wz_cap, min(p.wz_cap, kappa * v + p.kp_yaw * eyaw))
        c, si = math.cos(eyaw), math.sin(eyaw)              # path frame -> body frame
        bx, by = c * v - si * vy, si * v + c * vy
        return Cmd(bx, self.path.side * by, self.path.side * wz), s, lat, eyaw

    def _run(self, o: Obs) -> Tuple[Cmd, str]:
        p = self.p
        if self.phase_t is None:
            self.phase_t = o.t
            lx, ly = self.path.local(o.x, o.y)
            self.say(o.t, f'line up {100 * self.path.off:.0f} cm to the turn side (now '
                          f'{100 * ly:+.0f} cm), arc r {self.path.r:.2f} m at '
                          f'{min(p.speed, MAX_SPEED):.2f} m/s, {p.gait} gait')
        if self.phase in ('ARC', 'END'):
            # 20 Nov (the user, after ARC2-ARC2c): once the curve has started nothing stops it
            # (no tilt, wall, map obstacle, off-path or time stop, no SLIP pause). The odometry
            # jumping (one jump ignored, or FAST-LIO lost): hold still, zero speed, still RUNNING
            # (the arc steers on the pose and would follow the jumps). With the FAST-LIO restart
            # (fastlio_restart) the watchdog takes over from there (restart, re-anchor, the step
            # started again from the tile the robot is on); steady again by itself: the path is
            # moved with the odometry's shift (the robot stood still meanwhile), then on along it.
            if getattr(o, 'odom_bad', False):
                if not self.odom_held:
                    self.odom_held = True
                    self.say(o.t, 'odometry jumping (FAST-LIO): holding still')
                return Cmd(), RUNNING
            if self.odom_held:
                self.odom_held = False
                self._rebase(o)
                self.best = None                 # the hold is no lack of progress
            self.good_pose = (o.x, o.y, o.yaw)
        if self.phase == 'LINEUP':
            cmd = self._lineup(o)
            if cmd is not None and o.t - self.phase_t < p.lineup_time:
                self.ok_t = None
                return cmd, RUNNING
            if self.ok_t is None:
                self.ok_t = o.t                  # still for at most settle_max (as Cross)
            if not self.slip.calm(o.t) and o.t - self.ok_t < self.slip.p.settle_max:
                return Cmd(), RUNNING
            lx, ly, lyaw = self.path.local(o.x, o.y, o.yaw)
            self.say(o.t, ('lined up' if cmd is None else 'lining up timed out') +
                     f': {100 * (lx - self.path.x0):+.0f} cm along, '
                     f'{100 * (ly - self.path.off):+.0f} cm to the turn side, '
                     f'{math.degrees(lyaw):+.1f} deg')
            if p.gait == 'rugged':
                self.rugged_request = True
                self.say(o.t, 'rugged gait, standing still')
                self._to(o, 'GAIT')
                return Cmd(), RUNNING
            return self._go(o)
        if self.phase == 'GAIT':
            if o.t - self.phase_t < p.gait_s:
                return Cmd(), RUNNING
            if not self.slip.calm(o.t) and o.t - self.phase_t < p.gait_s + p.calm_extra_s:
                return Cmd(), RUNNING
            return self._go(o)
        if self.phase == 'HOLD':                 # gait 'flat': the rugged gait at the end
            if o.t - self.phase_t < p.end_s:
                return Cmd(), RUNNING
            return self._done(o)
        speed = min(p.speed, MAX_SPEED)
        cmd, s, lat, eyaw = self._track(o, speed)
        self.max_lat = max(self.max_lat, abs(lat))
        # Logged only (no stops on the curve): the nearest tile-map wall, how long it takes.
        hl, hw = p.body_length / 2.0, p.body_width / 2.0
        self.min_clear = min(self.min_clear, rect_clearance(o.x, o.y, o.yaw, hl, hw, self.walls))
        if o.t - self.arc_t0 > p.time_s and not self.said_slow:
            self.said_slow = True
            self.say(o.t, f'arc not round in {p.time_s:.0f} s ({s:.2f} of {self.path.end:.2f} m, '
                          f'{100 * lat:+.0f} cm off it): carrying on')
        if self.best is None or s > self.best[0] + p.progress_m:
            self.best = (s, o.t)
        elif o.t - self.best[1] > p.stall_s:
            self.say(o.t, f'no progress for {p.stall_s:.0f} s at {s:.2f} of {self.path.end:.2f} m '
                          '(stuck?): handing over from here, the plan goes on from this tile')
            return self._done(o)
        yerr = wrap(self.out_yaw - o.yaw)
        if self.phase == 'ARC' and s >= self.path.end:
            if abs(yerr) <= math.radians(p.yaw_tol_deg):
                return self._end(o, s, yerr)
            self._to(o, 'END')
        if self.phase == 'END':
            if abs(yerr) <= math.radians(p.yaw_tol_deg):
                return self._end(o, s, yerr)
            if s < self.path.end + p.square_m:
                return cmd, RUNNING
            if self.square_t is None:
                self.square_t = o.t
                self.say(o.t, f'{math.degrees(yerr):+.0f} deg off the way out at the end of '
                              'the arc: turning square')
            if o.t - self.square_t < p.square_s:
                return Cmd(wz=_floor(p.kp_yaw * yerr, 0.3, p.min_ang, 0.0, yerr)), RUNNING
            return self._end(o, s, yerr)
        return cmd, RUNNING

    def _rebase(self, o: Obs):
        """Steady again after the odometry jumped: move the path with the odometry's shift."""
        if self.good_pose is None:
            return
        x0, y0, a0 = self.good_pose
        da = wrap(o.yaw - a0)
        c, si = math.cos(da), math.sin(da)

        def move(x, y):                          # old frame -> new: about the held pose
            dx, dy = x - x0, y - y0
            return o.x + c * dx - si * dy, o.y + si * dx + c * dy
        q = self.path
        cx, cy = move(q.cx, q.cy)
        self.path = ArcPath((cx, cy), q.yaw + da, q.side, q.size, q.p)
        self.out_yaw = wrap(self.out_yaw + da)
        if len(self.walls):
            self.walls = np.array([move(x, y) for x, y in self.walls]).reshape(-1, 2)
        self.say(o.t, f'odometry steady again, {100 * math.hypot(o.x - x0, o.y - y0):.0f} cm and '
                      f'{math.degrees(da):+.0f} deg from before the jump: the path moved with '
                      'it, on along the arc')

    def _go(self, o: Obs) -> Tuple[Cmd, str]:
        """Start the arc once the way is seen open and clear; wait (standing) or give up."""
        go, why, self.walls = self.check()
        if go is None:
            if self.wait_t is None:
                self.wait_t = o.t
                self.say(o.t, f'{why}: waiting up to {self.p.edge_wait_s:.0f} s')
            if o.t - self.wait_t < self.p.edge_wait_s:
                return Cmd(), RUNNING
            return self._stop(o, f'{why} after {self.p.edge_wait_s:.0f} s: no arc')
        if go is False:
            return self._stop(o, f'{why}: no arc')
        self.arc_t0 = o.t
        self.say(o.t, f'arc: {self.path.end:.2f} m, round to {math.degrees(self.out_yaw):.0f} '
                      f'deg ({why})')
        self._to(o, 'ARC')
        return Cmd(), RUNNING

    def _end(self, o: Obs, s: float, yerr: float) -> Tuple[Cmd, str]:
        lx, ly = self.path.local(o.x, o.y)
        self.say(o.t, f'round in {o.t - self.arc_t0:.1f} s: {math.degrees(yerr):+.1f} deg off '
                      f'the way out, at most {100 * self.max_lat:.0f} cm off the arc, '
                      f'{100 * self.min_clear:.0f} cm from the nearest wall')
        if self.p.gait != 'rugged':
            self.rugged_request = True
            self.say(o.t, 'rugged gait, standing still')
            self._to(o, 'HOLD')
            return Cmd(), RUNNING
        return self._done(o)

    def _done(self, o: Obs) -> Tuple[Cmd, str]:
        self.say(o.t, 'over: forward off the ladder (terrain node), no centring')
        return Cmd(), DONE
