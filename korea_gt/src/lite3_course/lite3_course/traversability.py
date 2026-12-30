"""Which parts of the elevation map the robot can walk on, cross only with a routine, or must avoid.

Pure numpy (no ROS imports), so it can be tested anywhere. Same map layout as
lite3_elevation_mapper's ElevationGrid: `height[ix, iy]` in metres (NaN = unknown), element [0, 0]
is world cell `origin`, cells are `res` metres.

Each cell gets one class:
  FREE     the cruise controller may walk here
  STEP     part of a step up/down the robot can climb (step_min..climb_max): stairs, kerbs. Only a
           climbing routine crosses these; the cruise controller and Nav2 treat them as obstacles
  BLOCKED  a rise/fall above climb_max (walls, the wedge box's sides, the stairs' frames) or a
           slope steeper than max_slope_deg
  UNKNOWN  no data, or too uncertain/stale (std > max_std)

How a cell is judged (window = `reach` cells each way, 5 x 5 by default):
  1. Fit a plane to the window (least squares). A ramp fits well; a step doesn't (two levels).
  2. Planar window (residual rms < step_rms): the cell is a slope. Steeper than max_slope_deg =
     BLOCKED, else FREE. Noise can't fake a step here.
  3. Stepped window AND the cell is right at the edge (>= step_min to one of its 4 direct
     neighbours): the step's height is the gap between the medians of the window's upper and lower
     level (noise can't inflate it). Up to climb_max = STEP, above = BLOCKED.
  4. Stepped window but not at the edge (a tread next to a riser): FREE.
So only a ~2-cell line along each riser is STEP; the treads stay FREE.
Small steps under ~4-5 cm leave the window nearly planar and read as a gentle slope (walkable in
any gait anyway).
"""
import math
import warnings
from dataclasses import dataclass

import numpy as np

FREE, STEP, BLOCKED, UNKNOWN = 0, 1, 2, 3
NAMES = {FREE: 'free', STEP: 'step', BLOCKED: 'blocked', UNKNOWN: 'unknown'}


@dataclass
class Config:
    step_min: float = 0.04       # m; smaller height changes between neighbours are not edges
    climb_max: float = 0.155     # m; H-Step's limit is 15 cm (manual), our 14 cm stairs work
    reach: int = 2               # cells each way: the window for the plane fit and the step height
    step_rms: float = 0.015      # m; plane-fit residual above this = the window holds a step
    max_slope_deg: float = 30.0  # RUG General's slope limit (manual); Grip goes to 40
    min_cells: int = 8           # known cells needed in the window to judge it
    max_std: float = 0.02        # m; less certain cells are UNKNOWN (same as the step detector)


def _shift(a, dx, dy):
    """a moved so out[i, j] = a[i + dx, j + dy] (NaN outside)."""
    out = np.full_like(a, np.nan)
    n0, n1 = a.shape
    src_x = slice(max(dx, 0), n0 + min(dx, 0))
    dst_x = slice(max(-dx, 0), n0 + min(-dx, 0))
    src_y = slice(max(dy, 0), n1 + min(dy, 0))
    dst_y = slice(max(-dy, 0), n1 + min(-dy, 0))
    out[dst_x, dst_y] = a[src_x, src_y]
    return out


def edge_jump(h):
    """Biggest |height difference| to the 4 direct neighbours."""
    best = np.full_like(h, np.nan)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        best = np.fmax(best, np.abs(_shift(h, dx, dy) - h))   # fmax ignores NaN
    return best


def plane_fit(h, res, reach):
    """Per cell: (slope in deg, residual rms in m, known cells) of a least-squares plane through the
    window. Vectorised: sums over the window's shifted copies, then one 3x3 solve per cell."""
    names = ('n', 'su', 'sv', 'suu', 'svv', 'suv', 'sz', 'suz', 'svz', 'szz')
    acc = {k: np.zeros_like(h) for k in names}
    for dx in range(-reach, reach + 1):
        for dy in range(-reach, reach + 1):
            z = _shift(h, dx, dy)
            m = np.isfinite(z)
            z0 = np.where(m, z, 0.0)
            u, v = dx * res, dy * res
            acc['n'] += m
            acc['su'] += m * u
            acc['sv'] += m * v
            acc['suu'] += m * u * u
            acc['svv'] += m * v * v
            acc['suv'] += m * u * v
            acc['sz'] += z0
            acc['suz'] += u * z0
            acc['svz'] += v * z0
            acc['szz'] += z0 * z0
    a = acc
    A = np.stack([np.stack([a['suu'], a['suv'], a['su']], -1),
                  np.stack([a['suv'], a['svv'], a['sv']], -1),
                  np.stack([a['su'], a['sv'], a['n']], -1)], -2)
    b = np.stack([a['suz'], a['svz'], a['sz']], -1)
    ok = np.abs(np.linalg.det(A)) > 1e-12
    A[~ok] = np.eye(3)
    coef = np.linalg.solve(A, b[..., None])[..., 0]
    sse = a['szz'] - (coef * b).sum(-1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        rms = np.sqrt(np.maximum(sse, 0.0) / np.maximum(a['n'], 1))
        slope = np.degrees(np.arctan(np.hypot(coef[..., 0], coef[..., 1])))
    rms[~ok] = np.nan
    slope[~ok] = np.nan
    return slope, rms, a['n']


def step_height(h, cells, reach):
    """Height of the step in the window round each of `cells` (ix, iy): split the window's heights
    at the middle of their range into an upper and a lower level, and take the difference of the
    two levels' medians. (A percentile spread adds ~2.5 noise sigmas: 14 cm stairs read 15.6 cm.)"""
    ix, iy = cells
    if len(ix) == 0:
        return np.zeros(0)
    pad = np.pad(h, reach, constant_values=np.nan)
    d = np.arange(-reach, reach + 1)
    gx = ix[:, None, None] + reach + d[None, :, None]
    gy = iy[:, None, None] + reach + d[None, None, :]
    vals = pad[gx, gy].reshape(len(ix), -1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mid = (np.nanmin(vals, axis=1) + np.nanmax(vals, axis=1))[:, None] / 2
        upper = np.nanmedian(np.where(vals >= mid, vals, np.nan), axis=1)
        lower = np.nanmedian(np.where(vals < mid, vals, np.nan), axis=1)
    return upper - lower


def classify(height, res, cfg=None, std=None):
    """(classes uint8 array, step height array in m: 0 except on step edges) for every cell."""
    cfg = cfg or Config()
    h = np.array(height, dtype=np.float64)
    if std is not None and cfg.max_std > 0:
        h[~(np.asarray(std) <= cfg.max_std)] = np.nan
    unknown = ~np.isfinite(h)
    slope, rms, n = plane_fit(h, res, cfg.reach)
    judged = ~unknown & (n >= cfg.min_cells)
    stepped = judged & (rms >= cfg.step_rms)
    planar = judged & ~stepped
    edge = stepped & (edge_jump(h) >= cfg.step_min)

    size = np.zeros_like(h)
    cells = np.nonzero(edge)
    size[cells] = step_height(h, cells, cfg.reach)

    cls = np.full(h.shape, FREE, np.uint8)
    cls[planar & (slope > cfg.max_slope_deg)] = BLOCKED
    cls[edge & (size <= cfg.climb_max)] = STEP
    cls[edge & (size > cfg.climb_max)] = BLOCKED
    cls[unknown] = UNKNOWN
    return cls, size


def cost_grid(cls, steps_block=True):
    """nav_msgs/OccupancyGrid values: FREE 0, STEP 100 (or 60 if steps_block is False), BLOCKED 100,
    UNKNOWN -1."""
    out = np.zeros(cls.shape, np.int8)
    out[cls == STEP] = 100 if steps_block else 60
    out[cls == BLOCKED] = 100
    out[cls == UNKNOWN] = -1
    return out


def obstacle_points(cls, origin, res, z=0.3, kinds=(STEP, BLOCKED)):
    """Cell centres (N x 3, world frame) of the given classes, all at height z.

    Feed these to a Nav2 ObstacleLayer as a PointCloud2 source: the constant z keeps them inside
    its min/max_obstacle_height band, whatever the real terrain height is."""
    mask = np.isin(cls, kinds)
    ix, iy = np.nonzero(mask)
    pts = np.empty((len(ix), 3), np.float32)
    pts[:, 0] = (ix + origin[0] + 0.5) * res
    pts[:, 1] = (iy + origin[1] + 0.5) * res
    pts[:, 2] = z
    return pts


def corridor(cls, origin, res, pose, ahead=(0.4, 1.6), half_search=1.5, step=0.04,
             block=(BLOCKED,)):
    """Free space to the left and right of the robot's path, for lane keeping.

    Looks at the band `ahead` metres in front of the robot (pose = x, y, yaw) and, for lateral
    offsets out to `half_search`, asks whether any cell in that column is one of `block`.
    Returns (left, right): the nearest blocked offset on each side (+ = left, m), or None if that
    side is open as far as it looked. Steps are not counted by default: they are crossed ahead,
    not walked beside.
    """
    x0, y0, yaw = pose[:3]
    c, s = math.cos(yaw), math.sin(yaw)
    along = np.arange(ahead[0], ahead[1] + 1e-9, step)
    offsets = np.arange(step, half_search + 1e-9, step)

    def blocked_at(off):
        xs = x0 + c * along - s * off
        ys = y0 + s * along + c * off
        ix = np.floor(xs / res).astype(np.int64) - origin[0]
        iy = np.floor(ys / res).astype(np.int64) - origin[1]
        inside = (ix >= 0) & (ix < cls.shape[0]) & (iy >= 0) & (iy < cls.shape[1])
        return bool(np.isin(cls[ix[inside], iy[inside]], block).any())

    left = next((float(o) for o in offsets if blocked_at(o)), None)
    right = next((-float(o) for o in offsets if blocked_at(-o)), None)
    return left, right


def summary(cls):
    """Share of each class among all cells, e.g. {'free': 0.8, ...}."""
    n = max(cls.size, 1)
    return {NAMES[k]: round(float((cls == k).sum()) / n, 3) for k in NAMES}
