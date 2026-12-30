"""
Grid snap: line the tile grid up with the walls the class map sees (8 Nov).

The grid is set from the robot's pose at the start. The edge checks only look 15 cm either
side of each tile edge, and the doorways leave a few cm each side of the robot, so a start
20 cm off the tile centre or 3 deg off square read walls in the wrong place. The course walls
all stand on a 1 m grid, so the grid can be found from them:

  - take the obstacle cells (walls) within `radius` of the robot;
  - for each candidate heading (the grid's, +-max_yaw in yaw_step steps), project them on
    the two grid axes and histogram the positions modulo 1 m (bin cm): walls pile up at one
    phase per axis; score = the two peaks (each with 2 bins either side);
  - the best heading and the peak phases give the wall lines; tile centres are half a tile
    from them. The grid moves to the nearest such centre, so tile indices don't change. An
    axis without a clear peak (a corridor shows walls one way only) keeps its old position;
    the heading and the other axis are still fitted.

Plain numpy, no OpenCV: the grid spacing is known (1 m), so a small search is enough, and
nothing has to be installed on the robot.

GridSnap decides when to use it: once at the start (before any step, the tile map is rebuilt
on the new grid), then between steps when the fit is clearly better and moves the grid by
more than min_shift / min_yaw (odometry drift), never by more than max_shift / max_yaw.
"""

from dataclasses import dataclass, replace
import math
from typing import Optional, Tuple

import numpy as np

from .tiles import ClassGrid, OBSTACLE, TileGrid


@dataclass
class FitParams:
    radius: float = 2.5             # m around the robot: walls used
    min_cells: int = 40             # wall cells needed to fit
    max_yaw_deg: float = 10.0       # search +- this around the grid's heading
    yaw_step_deg: float = 0.5
    bin_m: float = 0.02             # histogram bin (modulo 1 m)
    min_peak_share: float = 0.25    # an axis is fitted if its peak window holds this share
    # The peak window: this many bins either side (+-4 cm). The map draws walls 8-30 cm thick;
    # +-2 cm split course 2's walls (11 Nov, T3a: peaks 0.21 / 0.20, no fit).
    peak_bins: int = 2
    # Tile centres from the wall faces: each face the robot sees votes for a centre this far
    # behind it (half the inside of a tile, m). Course 2 tiles are 93.5 cm inside (12 Nov).
    # The old rule (centre half a tile from the middle of the wall cells) put the grid 11 cm
    # too far ahead: the map draws a wall 10-25 cm thick, growing away from the robot (T10c:
    # the robot stopped ~10 cm past the centre). 0 = the old rule.
    face_half: float = 0.4675


@dataclass
class Fit:
    grid: TileGrid
    score: float                    # wall cells on the fitted lines: share per axis, summed
    axes: str                       # 'uv', 'u' or 'v': the axes whose position was fitted
    shift: float                    # m the grid origin moved
    dyaw_deg: float
    cells: int


def _peak(phase: np.ndarray, nbins: int, w: int = 2, half: float = 0.08
          ) -> Tuple[float, float]:
    """
    (share in the best (2w+1)-bin window, wall line phase in [0, 1)) of phases in [0, 1).

    The line is the mean of the phases within +-half (a tile fraction) of the peak bin: the
    map draws walls several cells thick, and a 3-bin mean was 3 cm off on a perfect grid.
    """
    h = np.bincount((phase * nbins).astype(int) % nbins, minlength=nbins).astype(float)
    win = sum(np.roll(h, k) for k in range(-w, w + 1))
    k = int(np.argmax(win))
    d = (phase - (k + 0.5) / nbins + 0.5) % 1.0 - 0.5          # signed, circular
    near = np.abs(d) <= half
    centre = (k + 0.5) / nbins + (float(d[near].mean()) if near.any() else 0.0)
    return float(win[k] / max(len(phase), 1)), centre % 1.0


def fit_grid(cls: ClassGrid, grid: TileGrid, robot_xy, p: Optional[FitParams] = None
             ) -> Optional[Fit]:
    """Best grid for the walls in view, near `grid`; None if too few walls or no clear fit."""
    p = p or FitParams()
    rows, cols = np.nonzero(cls.data == OBSTACLE)
    if len(rows) < p.min_cells:
        return None
    xy = np.stack([cls.origin[0] + (cols + 0.5) * cls.res,
                   cls.origin[1] + (rows + 0.5) * cls.res], axis=1)
    rel = xy - np.asarray(robot_xy, dtype=float)
    near = np.hypot(rel[:, 0], rel[:, 1]) <= p.radius
    if near.sum() < p.min_cells:
        return None
    xy = xy[near]
    nbins = int(round(grid.size / p.bin_m))
    best = None
    for d in np.arange(-p.max_yaw_deg, p.max_yaw_deg + 1e-9, p.yaw_step_deg):
        yaw = grid.yaw + math.radians(d)
        u = np.array([math.cos(yaw), math.sin(yaw)])
        v = np.array([-u[1], u[0]])
        su, pu = _peak(((xy @ u) / grid.size) % 1.0, nbins, p.peak_bins)
        sv, pv = _peak(((xy @ v) / grid.size) % 1.0, nbins, p.peak_bins)
        # Walls along u show up in the v histogram and vice versa.
        if max(su, sv) < p.min_peak_share:
            continue
        score = su + sv
        better = best is None or score > best[0] + 1e-9 or (
            abs(score - best[0]) <= 1e-9 and abs(d) < abs(best[1]))
        if better:
            best = (score, d, yaw, pu, pv)
    if best is None:
        return None
    score, d, yaw, pu, pv = best
    u = np.array([math.cos(yaw), math.sin(yaw)])
    v = np.array([-u[1], u[0]])
    # Tile centres sit half a tile from the wall lines; take the one nearest the old origin.
    o = np.array([grid.x0, grid.y0])
    cu = (pu + 0.5) * grid.size
    cv = (pv + 0.5) * grid.size
    ou, ov = float(o @ u), float(o @ v)
    fit_u = _peak(((xy @ u) / grid.size) % 1.0, nbins, p.peak_bins)[0] >= p.min_peak_share
    fit_v = _peak(((xy @ v) / grid.size) % 1.0, nbins, p.peak_bins)[0] >= p.min_peak_share
    if p.face_half > 0:
        (cu, face_u), (cv, face_v) = _face_centres(cls, xy, robot_xy, u, v, grid.size, nbins,
                                                   p, cu, cv)
        fit_u, fit_v = fit_u or face_u, fit_v or face_v
    nu = cu + grid.size * round((ou - cu) / grid.size) if fit_u else ou
    nv = cv + grid.size * round((ov - cv) / grid.size) if fit_v else ov
    new = nu * u + nv * v
    g = TileGrid(float(new[0]), float(new[1]), float(yaw), grid.size)
    axes = ('u' if fit_u else '') + ('v' if fit_v else '')
    return Fit(g, score, axes, float(np.hypot(*(new - o))), float(d), int(len(xy)))


def _face_centres(cls, xy, robot_xy, u, v, size, nbins, p, cu, cv):
    """
    ((centre, found) along u, (centre, found) along v) from the wall faces.

    Where the faces don't show a clear centre, the old cu / cv is kept (found False).

    A face cell is a wall cell with a non-wall cell next to it towards the robot. A face on
    the far side of the robot along an axis is face_half past a tile centre, one on the near
    side face_half before it; each votes for that centre, and the votes' peak is the centre.
    """
    r = np.asarray(robot_xy, dtype=float)
    towards = r - xy
    towards /= np.maximum(np.hypot(towards[:, 0], towards[:, 1]), 1e-6)[:, None]
    face = cls.lookup(xy + towards * 1.5 * cls.res) != OBSTACLE
    out = []
    for axis, old in ((u, cu), (v, cv)):
        proj = xy[face] @ axis
        side = np.sign(proj - r @ axis)
        # only the faces of walls across this axis: the robot looks at them along it
        across = np.abs((towards[face] @ axis)) >= 0.7
        votes = (proj - side * p.face_half)[across]
        if len(votes) < p.min_cells // 2:
            out.append((old, False))
            continue
        share, phase = _peak((votes / size) % 1.0, nbins, p.peak_bins)
        ok = share >= p.min_peak_share
        out.append((phase * size if ok else old, ok))
    return out[0], out[1]


@dataclass
class SnapParams:
    fit: FitParams = None
    # The start snap: within this long after the first map. Not after the grid is set: on
    # 11 Nov the first map came 5.5 s after it, so the start snap never saw a wall.
    start_s: float = 3.0
    max_shift: float = 0.35         # m: never move the grid more than this
    max_yaw_deg: float = 10.0
    min_shift: float = 0.04         # m: between steps, only corrections larger than this ...
    # before the first step: the grid never more than this (m) from the start pose (the robot
    # placed in the middle of the start tile; 22 Nov F6 / F7: false alignments ~30 cm off). 0: off
    start_max_shift: float = 0.20
    min_yaw_deg: float = 1.5        # ... or this
    min_score: float = 0.5          # share of wall cells on the fitted lines (both axes)
    period_s: float = 5.0           # between steps: at most this often
    # On course 2 (12 Nov, T6d) the walls in view fitted -17..0 deg almost equally well
    # (scores 0.51-0.57) and the grid flipped between -11 and -5 deg every 5 s while the
    # robot stood still. A drift fit now turns the grid only if that beats the current
    # heading's fit by min_gain; otherwise only the position is corrected. (A +-3 deg limit
    # tried first kept a wrong start heading for good: T9b, +8.5 deg instead of 0.)
    drift_yaw_deg: float = 10.0
    min_gain: float = 0.08
    # ... and a drift fit turns the grid more than drift_turn_deg only on at least
    # drift_turn_cells wall cells; on fewer, only the position is corrected. 22 Nov RB3 (the
    # roller on open floor, no course walls): a drift fit on 117 cells (fit 0.63, lab objects
    # and the pipe) turned the grid -9.5 deg off the modules, which were square to the start.
    # The lab's real drift turns (72 drift snaps in ~/bags/t1_*.log, 3-6 deg) all had 202 or
    # more cells (most 500-900), and their scores (0.54-0.67) are no different from RB3's.
    drift_turn_deg: float = 3.0
    drift_turn_cells: int = 200
    # The start snap turns the grid only on walls seen both ways (axes 'uv'); one wall
    # direction on the first sparse map turned it +8.5 deg wrong (12 Nov, T9b: 240 cells,
    # axes u). Until then it keeps trying for start_s.
    start_turn_needs_uv: bool = True
    start_turn_deg: float = 2.0
    # ... and on at least start_turn_cells wall cells; on fewer, the start snap corrects the
    # position only (the heading as the robot was put down). 22 Nov R6 (the roller on open
    # floor): a start fit on 52 wall cells (fit 0.71, the roller and the tile edges) turned the
    # grid +9.5 deg; the robot was square to the roller, the crossing came in 9.5 deg off and
    # lurched over the pipe (SLIP: roll 34, pitch 49 deg). The lab's real start turns over 2 deg
    # (~/bags/t1_*.log) all had 167 or more cells.
    start_turn_cells: int = 150

    def __post_init__(self):
        self.fit = self.fit or FitParams()


class GridSnap:
    """When to move the tile grid onto the walls; see the module doc."""

    def __init__(self, t0: float, p: Optional[SnapParams] = None):
        self.p = p or SnapParams()
        self.t0 = t0
        self.started = False        # the start snap is done (or given up)
        self.grid0: Optional[Tuple[float, float]] = None   # the start pose's tile (0, 0) centre
        self.far_said = False
        self.t_map: Optional[float] = None    # the first check, i.e. the first class map
        self.last_t = -math.inf
        self.log = []

    def check(self, tm, cls: ClassGrid, robot_xy, t: float, idle: bool) -> Optional[Fit]:
        """
        Move tm.grid if the walls say so; returns the Fit applied (None: grid unchanged).

        idle: no routine running (between steps), so a routine's targets don't move under it.
        The start snap rebuilds the tile map on the new grid (nothing walked yet); later ones
        keep it (the same tiles, a few cm off).
        """
        p = self.p
        start = not self.started
        if self.grid0 is None:
            self.grid0 = (float(tm.grid.x0), float(tm.grid.y0))
        if self.t_map is None:
            self.t_map = t
        if start and t - self.t_map > p.start_s:
            self.started = True
            self.log.append(f'{t:7.2f} [GRID] no wall fit in the first {p.start_s:.0f} s of '
                            'the map: keeping the start pose grid')
            return None
        if not start and (not idle or t - self.last_t < p.period_s):
            return None
        self.last_t = t
        if start:
            fit = fit_grid(cls, tm.grid, robot_xy, p.fit)
            if fit is not None and abs(fit.dyaw_deg) > p.start_turn_deg \
                    and fit.cells < p.start_turn_cells:
                if t - self.t_map < 0.8 * p.start_s:
                    # 22 Nov review (R6w: 79 wall cells on the first map, 426 five s later):
                    # wait for more wall within start_s before settling for position only
                    return None
                self.log.append(f'{t:7.2f} [GRID] start turn {fit.dyaw_deg:+.1f} deg on only '
                                f'{fit.cells} wall cells (fewer than {p.start_turn_cells}): '
                                'heading kept')
                fit = fit_grid(cls, tm.grid, robot_xy, replace(p.fit, max_yaw_deg=0.0))
        else:
            fit = fit_grid(cls, tm.grid, robot_xy, replace(p.fit, max_yaw_deg=p.drift_yaw_deg))
            if fit is not None and abs(fit.dyaw_deg) >= 0.25:
                here = fit_grid(cls, tm.grid, robot_xy, replace(p.fit, max_yaw_deg=0.0))
                if here is not None and fit.score < here.score + p.min_gain:
                    fit = here                  # not clearly better: keep the heading
                elif abs(fit.dyaw_deg) > p.drift_turn_deg and fit.cells < p.drift_turn_cells:
                    self.log.append(f'{t:7.2f} [GRID] drift turn {fit.dyaw_deg:+.1f} deg on '
                                    f'only {fit.cells} wall cells (fewer than '
                                    f'{p.drift_turn_cells}): heading kept')
                    fit = here                  # too little wall to turn on: position only
        if fit is None or fit.score < p.min_score:
            return None
        if start and p.start_turn_needs_uv and fit.axes != 'uv' \
                and abs(fit.dyaw_deg) > p.start_turn_deg:
            return None                 # wait for walls both ways (within start_s)
        if fit.shift > p.max_shift or abs(fit.dyaw_deg) > p.max_yaw_deg:
            self.log.append(f'{t:7.2f} [GRID] fit {fit.shift:.2f} m / {fit.dyaw_deg:+.1f} deg '
                            'off: too far, ignored')
            return None
        if not start and fit.shift < p.min_shift and abs(fit.dyaw_deg) < p.min_yaw_deg:
            return None
        here = tm.grid.tile_of(robot_xy)
        # (22 Nov F30: the odometry wandered 25 cm back while standing and 'visited' a
        # neighbour, so a 33 cm drift fit before the first step was taken: the robot's tile
        # became (-1, 0). Only an edge walked through is a step.)
        walked = bool(tm.passed)
        if not walked and self.grid0 is not None and p.start_max_shift > 0:
            # 22 Nov F6 / F7, the low start tile with the roller next: two wall alignments ~30
            # cm apart. F6: the start snap 6 cm (right), a drift fit 15 s later 30 cm (wrong);
            # F7: the start snap 32 cm (wrong, 147 cells, fit 0.97). The robot is placed in the
            # middle of the start tile: before the first step the grid stays within
            # start_max_shift of the start pose; after it, drift fits as usual.
            off = math.hypot(fit.grid.x0 - self.grid0[0], fit.grid.y0 - self.grid0[1])
            if off > p.start_max_shift:
                if not self.far_said:
                    self.far_said = True
                    self.log.append(f'{t:7.2f} [GRID] {"start" if start else "drift"} fit '
                                    f'{off * 100:.0f} cm from the start pose (fit '
                                    f'{fit.score:.2f}) before the first step: more than '
                                    f'{p.start_max_shift * 100:.0f} cm (the robot is placed '
                                    'in the middle of the start tile), ignored')
                return None
        if start:
            self.started = True
            if fit.shift < 0.01 and abs(fit.dyaw_deg) < 0.25:
                self.log.append(f'{t:7.2f} [GRID] start pose matches the walls')
                return None
        what = 'start' if start else 'drift'
        # Nothing walked yet (only the robot's own tile visited, no edge passed): rebuild the
        # tile map as at the start. 17 Nov C2: a drift snap 28 cm before the first step kept
        # the tiles and edges read on the wrong grid (those now unseen stayed as they were).
        rebuild = start or not walked
        self.log.append(f'{t:7.2f} [GRID] {what}: grid moved {fit.shift * 100:.0f} cm, '
                        f'{fit.dyaw_deg:+.1f} deg onto the walls ({fit.cells} wall cells, '
                        f'fit {fit.score:.2f}, axes {fit.axes})'
                        + ('' if start or not rebuild else '; nothing walked yet: map rebuilt'))
        if rebuild:
            fixed = {k: e for k, e in tm.edges.items() if e.fixed}
            tm.tiles.clear()
            tm.edges.clear()
            tm.edges.update(fixed)
            # The start tile is marked flat at the first update (TileMap.stood_flat); with the
            # tiles cleared it must be marked again (17 Nov C3: the start snap came after the
            # first update, and the start tile stayed 'unknown' while the robot stood on it).
            tm.__dict__.pop('stood_flat', None)
            tm.__dict__.pop('block_since', None)
        tm.grid = fit.grid
        return fit
