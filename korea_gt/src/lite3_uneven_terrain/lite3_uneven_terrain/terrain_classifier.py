"""
Turn the height map into FLAT / UNEVEN / OBSTACLE / UNKNOWN cells.

A known cell is UNEVEN when any of these hold:
    local step      (mapper's step layer: largest jump to a neighbour) > step_threshold
    roughness       (height std in a 3x3 window)       > rough_threshold
    height offset   (|height - floor|)                 > height_threshold
    slope           (16 cm baseline gradient)          > slope_threshold_deg
                    and the cell itself is not level (3x3 step > slope_min_step)

The step test also marks the floor cell right next to a block, so every
region is grown by about one cell. That is deliberate: it keeps the
standoff conservative.

Connected UNEVEN cells form regions. Regions that are too small are noise.
A region's height is a high percentile of its interior (robust_height), not
its highest cell, which is usually the foot of a partly seen wall. Regions
taller than max_region_height are kept in the grid but are not 'eligible' to
trigger this feature, and neither are stairs: a region that is one flat raised
step (is_step) next to a tread-sized raised platform (stairs_platform). On the
lab stairs only the first 14 cm step is below obstacle_min_height, the 26 and
38 cm treads after it are obstacles, so without that check the first step
alone would look like a small patch of uneven ground. Stairs belong to
lite3_climb.
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
import warnings

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .common import (FOOT_FLAT, FOOT_OBSTACLE, FOOT_ROUGH, FOOT_UNEVEN, FOOT_UNKNOWN,
                     TerrainClass)
from .map_input import GridGeometry
from .params import ClassifierParams, GroundParams


@dataclass
class TerrainFeatures:
    elev: np.ndarray          # NaN where unknown or obstacle
    step: np.ndarray
    rough: np.ndarray
    slope_deg: np.ndarray
    obstacle: np.ndarray      # bool
    raw: Optional[np.ndarray] = None   # known heights including obstacle cells (NaN unknown)


@dataclass
class TerrainAnalysis:
    classes: np.ndarray                     # int8, TerrainClass values
    labels: np.ndarray                      # int32, 0 = no region
    region_sizes: Dict[int, int]
    eligible: Set[int]                      # labels allowed to trigger
    too_high: Set[int]                      # labels ignored (taller than limit)
    region_max_height: Dict[int, float]
    ground_ref: float
    features: TerrainFeatures
    noise_regions_removed: int = 0
    stairs: Set[int] = field(default_factory=set)   # too_high because of the stairs check
    region_height: Dict[int, float] = field(default_factory=dict)   # robust, decides too_high

    def count(self, cls: int) -> int:
        return int((self.classes == cls).sum())


@dataclass
class CorridorHit:
    distance: float           # from the leading feet along the travel direction
    xy: Tuple[float, float]   # world position of the first uneven cell hit
    label: int


@dataclass
class FootReport:
    status: List[str] = field(default_factory=list)       # one per foot
    positions: Optional[np.ndarray] = None                # (4, 2) world xy

    def count(self, status: str) -> int:
        return sum(1 for s in self.status if s == status)


def _window(arr: np.ndarray, k: int) -> np.ndarray:
    r = k // 2
    padded = np.pad(arr, r, mode='constant', constant_values=np.nan)
    return sliding_window_view(padded, (k, k))


def window_range(arr: np.ndarray, k: int) -> np.ndarray:
    w = _window(arr, k)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        return np.nanmax(w, axis=(2, 3)) - np.nanmin(w, axis=(2, 3))


def window_std(arr: np.ndarray, k: int) -> np.ndarray:
    w = _window(arr, k)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        return np.nanstd(w, axis=(2, 3))


def slope_degrees(arr: np.ndarray, res: float, span: int = 2) -> np.ndarray:
    """
    Slope from central differences `span` cells either side.

    A 2-cell span (16 cm baseline at 4 cm cells) measures ramps, while a low
    lip or a single step edge, which the step test already covers, does not
    look like a steep slope.
    """
    k = span
    gx = np.full_like(arr, np.nan)
    gy = np.full_like(arr, np.nan)
    gx[k:-k, :] = (arr[2 * k:, :] - arr[:-2 * k, :]) / (2.0 * k * res)
    gy[:, k:-k] = (arr[:, 2 * k:] - arr[:, :-2 * k]) / (2.0 * k * res)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def compute_features(elev: np.ndarray, known: np.ndarray, obstacle: np.ndarray,
                     res: float, cp: ClassifierParams,
                     mapper_step: Optional[np.ndarray] = None) -> TerrainFeatures:
    """
    Per-cell features. mapper_step: lite3_elevation_mapper's 'step' layer.

    The mapper's step is used where the cell and all 8 neighbours are usable
    (known, not obstacle). Elsewhere it is recomputed on the masked map, so the
    floor next to a wall or an unmapped cell is not marked rough.
    """
    raw = np.asarray(elev, dtype=np.float64).copy()
    raw[~known] = np.nan
    e = raw.copy()
    e[obstacle] = np.nan
    step = window_range(e, cp.step_window)
    if mapper_step is not None:
        ms = np.asarray(mapper_step, dtype=np.float64)
        clean = _erode3(~np.isnan(e)) & np.isfinite(ms)
        step = np.where(clean, ms, step)
    return TerrainFeatures(
        elev=e,
        step=step,
        rough=window_std(e, cp.rough_window),
        slope_deg=slope_degrees(e, res),
        obstacle=obstacle.copy(),
        raw=raw,
    )


def estimate_ground(features: TerrainFeatures, geom: GridGeometry, center_xy,
                    cp: ClassifierParams, gp: GroundParams,
                    feet_z: Optional[float] = None) -> Tuple[Optional[float], int]:
    """
    Floor height: the flat level the robot stands on.

    Smooth cells within ring_radius are grouped into level_bin-high bins. Every
    run of bins that, each with its two neighbours, holds min_cells is a level;
    its height is the median of the cells within one bin of the run. The floor
    is the level nearest the feet (feet_z = base z - nominal base height) among
    the levels of at least floor_min_cells (all levels if none is that big), or
    the lowest level when feet_z is None. None if no level has enough cells.

    Not the median of all smooth cells: standing in front of a module
    (wedge_still bag, 5 Nov) its flat top was most of the cells in view and
    became 'the floor' (+0.09 m instead of -0.08 m). Not simply the lowest
    level either: the course stands on a raised platform (manual_1 bag, 6 Nov),
    and the lab floor around it, 13 to 17 cm lower, would make the whole
    platform 'uneven' whenever enough of it is in view.
    """
    r_cells = int(np.ceil(gp.ring_radius / geom.resolution))
    cx, cy, ok = geom.world_to_index(np.array(center_xy))
    if not ok:
        return None, 0
    x0, x1 = max(int(cx) - r_cells, 0), min(int(cx) + r_cells + 1, geom.n)
    y0, y1 = max(int(cy) - r_cells, 0), min(int(cy) + r_cells + 1, geom.n)
    e = features.elev[x0:x1, y0:y1]
    with np.errstate(invalid='ignore'):
        smooth = (~np.isnan(e)
                  & (features.step[x0:x1, y0:y1] <= cp.step_threshold)
                  & (features.rough[x0:x1, y0:y1] <= cp.rough_threshold))
    ii, jj = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1), indexing='ij')
    centres = geom.index_to_world(ii, jj)
    d2 = ((centres[..., 0] - center_xy[0]) ** 2 + (centres[..., 1] - center_xy[1]) ** 2)
    smooth &= d2 <= gp.ring_radius ** 2
    vals = e[smooth]
    if len(vals) < gp.min_cells:
        return None, len(vals)
    b = gp.level_bin
    bins = np.floor(vals / b).astype(np.int64)
    lo = int(bins.min())
    counts = np.bincount(bins - lo)
    window = np.convolve(counts, np.ones(3, dtype=np.int64), mode='same')
    ok_bins = np.nonzero(window >= gp.min_cells)[0]
    if len(ok_bins) == 0:
        return None, int(window.max())
    # Contiguous runs of supported bins are the candidate levels.
    runs = np.split(ok_bins, np.nonzero(np.diff(ok_bins) > 1)[0] + 1)
    levels = []
    for run in runs:
        top = (run[np.argmax(window[run])] + lo + 0.5) * b      # best-supported bin
        sel = np.abs(vals - top) <= 1.5 * b
        levels.append((float(np.median(vals[sel])), int(sel.sum())))
    if feet_z is None:
        return levels[0]
    # A floor is big: a module top the robot stands on (56 cells for the sample
    # patch) must not become the floor; the platform (139 cells at the start of
    # manual_1) and the floor in front of a box (215 on wedge_still) must.
    pool = [lv for lv in levels if lv[1] >= gp.floor_min_cells] or levels
    return min(pool, key=lambda lv: (abs(lv[0] - feet_z), lv[0]))


def label_regions(mask: np.ndarray) -> Tuple[np.ndarray, Dict[int, int]]:
    """8-connected components of a boolean grid. Labels start at 1."""
    labels = np.zeros(mask.shape, dtype=np.int32)
    sizes: Dict[int, int] = {}
    n0, n1 = mask.shape
    current = 0
    for i, j in np.argwhere(mask):
        if labels[i, j]:
            continue
        current += 1
        labels[i, j] = current
        queue = deque([(i, j)])
        size = 0
        while queue:
            a, b = queue.popleft()
            size += 1
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    na, nb = a + da, b + db
                    if 0 <= na < n0 and 0 <= nb < n1 and mask[na, nb] and not labels[na, nb]:
                        labels[na, nb] = current
                        queue.append((na, nb))
        sizes[current] = size
    return labels, sizes


def _erode3(mask: np.ndarray) -> np.ndarray:
    """3 x 3 erosion: keeps cells whose 8 neighbours are all set (outside = unset)."""
    m = np.pad(mask, 1, constant_values=False)
    n0, n1 = mask.shape
    out = mask.copy()
    for da in (-1, 0, 1):
        for db in (-1, 0, 1):
            out &= m[1 + da:1 + da + n0, 1 + db:1 + db + n1]
    return out


def _erode(mask: np.ndarray, k: int) -> np.ndarray:
    """Erode with a k x k window (k odd): keep cells whose whole neighbourhood is set."""
    r = k // 2
    if r <= 1:
        return _erode3(mask)
    m = np.pad(mask, r, constant_values=False)
    n0, n1 = mask.shape
    out = mask.copy()
    for da in range(-r, r + 1):
        for db in range(-r, r + 1):
            out &= m[r + da:r + da + n0, r + db:r + db + n1]
    return out


def stairs_platform(features: TerrainFeatures, ground_ref: float,
                    cp: ClassifierParams) -> np.ndarray:
    """
    Cells of raised platforms: steps or boxes, not walls.

    Obstacle cells lower than stairs_wall_height above the ground, at least
    stairs_platform_cells x stairs_platform_cells across (5 by default). A 1 to
    2 cell wide wall or side frame, or a wall the sensors only saw the lower
    part of, does not survive the erosion; a 20 cm deep stair tread (5 cells)
    survives 3 x 3 and 5 x 5.
    """
    raw = features.raw if features.raw is not None else features.elev
    with np.errstate(invalid='ignore'):
        rise = raw - ground_ref
        # rise > 0: holes and drops (deep cells, also obstacles) are not platforms.
        plat = features.obstacle & (rise > 0.0) & (rise < cp.stairs_wall_height)
    plat = _erode(plat, cp.stairs_platform_cells)
    if cp.stairs_min_platform_cells > 1 and plat.any():
        labels, sizes = label_regions(plat)
        small = [lbl for lbl, size in sizes.items() if size < cp.stairs_min_platform_cells]
        if small:
            plat &= ~np.isin(labels, small)
    return plat


def is_step(height_above: np.ndarray, sel: np.ndarray, interior: np.ndarray,
            cp: ClassifierParams) -> bool:
    """Check whether a region is one flat level raised above the floor (a stair step)."""
    core = sel & interior
    vals = height_above[core] if int(core.sum()) >= cp.min_interior_cells else height_above[sel]
    vals = vals[np.isfinite(vals)]
    raised = vals[vals >= cp.stairs_step_min]
    if len(vals) == 0 or len(raised) == 0:
        return False
    level = float(np.median(raised))
    return float(np.mean(np.abs(vals - level) <= cp.stairs_level_tol)) >= cp.stairs_flat_share


def interior_mask(classes: np.ndarray, fringe_cells: int) -> np.ndarray:
    """
    Cells at least fringe_cells away from any OBSTACLE or UNKNOWN cell.

    The mapper's 0.9 quantile turns the foot of a wall it only partly saw into
    cells 10 to 25 cm high that are not obstacles; they join the module next to
    them. On the manual_1 bag (6 Nov) every module's highest cell was one of
    those (21 to 25 cm), while inside the modules nothing was over 12 cm.
    """
    if fringe_cells <= 0:
        return np.ones(classes.shape, dtype=bool)
    bad = (classes == TerrainClass.OBSTACLE) | (classes == TerrainClass.UNKNOWN)
    return _erode(~bad, 2 * fringe_cells + 1)


def robust_height(hdev: np.ndarray, sel: np.ndarray, interior: np.ndarray,
                  cp: ClassifierParams) -> float:
    """Region height: a high percentile of |height - floor| over its interior cells."""
    core = sel & interior
    vals = hdev[core] if int(core.sum()) >= cp.min_interior_cells else hdev[sel]
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return 0.0
    return float(np.percentile(vals, cp.region_height_percentile))


def _touches(labels: np.ndarray, lbl: int, mask: np.ndarray, reach: int) -> bool:
    """Check whether mask has a cell within `reach` cells of region lbl."""
    idx = np.argwhere(labels == lbl)
    if len(idx) == 0:
        return False
    n0, n1 = labels.shape
    a0, b0 = max(int(idx[:, 0].min()) - reach, 0), max(int(idx[:, 1].min()) - reach, 0)
    a1 = min(int(idx[:, 0].max()) + reach + 1, n0)
    b1 = min(int(idx[:, 1].max()) + reach + 1, n1)
    sub = mask[a0:a1, b0:b1]
    if not sub.any():
        return False
    reg = labels[a0:a1, b0:b1] == lbl
    padded = np.pad(sub, reach, constant_values=False)
    near = sliding_window_view(padded, (2 * reach + 1, 2 * reach + 1)).any(axis=(2, 3))
    return bool((near & reg).any())


def classify(features: TerrainFeatures, ground_ref: float,
             cp: ClassifierParams) -> TerrainAnalysis:
    e = features.elev
    valid = ~np.isnan(e)
    with np.errstate(invalid='ignore'):
        hdev = np.abs(e - ground_ref)
        uneven = valid & ((features.step > cp.step_threshold)
                          | (features.rough > cp.rough_threshold)
                          | (hdev > cp.height_threshold)
                          | ((features.slope_deg > cp.slope_threshold_deg)
                             & (features.step > cp.slope_min_step)))
        too_steep = valid & (features.step > cp.obstacle_step)

    classes = np.full(e.shape, TerrainClass.UNKNOWN, dtype=np.int8)
    classes[valid] = TerrainClass.FLAT
    classes[uneven] = TerrainClass.UNEVEN
    classes[features.obstacle | too_steep] = TerrainClass.OBSTACLE

    labels, sizes = label_regions(classes == TerrainClass.UNEVEN)
    removed = 0
    for lbl, size in list(sizes.items()):
        if size < cp.min_region_cells:
            sel = labels == lbl
            classes[sel] = TerrainClass.FLAT
            labels[sel] = 0
            del sizes[lbl]
            removed += 1

    max_h: Dict[int, float] = {}
    robust_h: Dict[int, float] = {}
    eligible, too_high, stairs = set(), set(), set()
    platform = stairs_platform(features, ground_ref, cp) if cp.stairs_check else None
    has_platform = platform is not None and bool(platform.any())
    reach = cp.stairs_search_cells + cp.stairs_platform_cells // 2   # erosion shrank it
    interior = interior_mask(classes, cp.fringe_cells)
    for lbl in sizes:
        sel = labels == lbl
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            max_h[lbl] = float(np.nanmax(hdev[sel]))
        # Judged by its interior, not by its single highest cell (see interior_mask).
        h = robust_height(hdev, sel, interior, cp)
        robust_h[lbl] = h
        if h > cp.max_region_height:
            too_high.add(lbl)
        elif (has_platform and is_step(e - ground_ref, sel, interior, cp)
              and _touches(labels, lbl, platform, reach)):
            too_high.add(lbl)
            stairs.add(lbl)
        else:
            eligible.add(lbl)

    return TerrainAnalysis(classes=classes, labels=labels, region_sizes=sizes,
                           eligible=eligible, too_high=too_high, region_max_height=max_h,
                           ground_ref=ground_ref, features=features,
                           noise_regions_removed=removed, stairs=stairs,
                           region_height=robust_h)


def solid_obstacles(analysis: TerrainAnalysis) -> np.ndarray:
    """
    OBSTACLE cells that are an obstacle themselves: tall or deep, or remembered.

    Leaves out cells classed OBSTACLE only for a steep edge to a neighbour (local
    step over obstacle_step) while their own height is ordinary floor.
    """
    f = analysis.features
    obst = analysis.classes == TerrainClass.OBSTACLE
    if f is None:
        return obst
    raw = f.raw if f.raw is not None else f.elev
    return obst & (f.obstacle | np.isnan(raw))       # NaN raw: filled in from memory


def _lookup(grid: np.ndarray, geom: GridGeometry, xy: np.ndarray, fill):
    ix, iy, valid = geom.world_to_index(xy)
    out = np.full(ix.shape, fill, dtype=grid.dtype)
    out[valid] = grid[ix[valid], iy[valid]]
    return out


def corridor_scan(analysis: TerrainAnalysis, geom: GridGeometry, start_xy, direction,
                  length: float, half_width: float,
                  eligible_only: bool = True,
                  target: int = TerrainClass.UNEVEN) -> Optional[CorridorHit]:
    """
    First `target` cell (UNEVEN by default) inside a rectangle from start_xy.

    The rectangle runs `length` along `direction` and +- half_width across it.
    eligible_only applies to UNEVEN cells only.
    """
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    p = np.array([-d[1], d[0]])
    step = geom.resolution / 2.0
    s_vals = np.arange(0.0, length + 1e-9, step)
    l_vals = np.arange(-half_width, half_width + 1e-9, step)
    pts = (np.asarray(start_xy, dtype=float)[None, None, :]
           + s_vals[:, None, None] * d[None, None, :]
           + l_vals[None, :, None] * p[None, None, :])
    cls = _lookup(analysis.classes, geom, pts, TerrainClass.UNKNOWN)
    lab = _lookup(analysis.labels, geom, pts, 0)
    hit = cls == target
    if eligible_only and target == TerrainClass.UNEVEN:
        hit &= np.isin(lab, list(analysis.eligible)) if analysis.eligible else False
    rows = np.nonzero(hit.any(axis=1))[0]
    if len(rows) == 0:
        return None
    r = int(rows[0])
    cols = np.nonzero(hit[r])[0]
    c = int(cols[np.argmin(np.abs(l_vals[cols]))])
    xy = pts[r, c]
    return CorridorHit(distance=float(s_vals[r]), xy=(float(xy[0]), float(xy[1])),
                       label=int(lab[r, c]))


def feet_report(analysis: TerrainAnalysis, geom: GridGeometry, feet_xy: np.ndarray,
                radius: float) -> FootReport:
    """
    Classify the ground under each foot (checks a small disc of cells).

    'uneven': on an ELIGIBLE region. 'rough': on a region that is too high but
    is not stairs (rugged is still safer than flat there). 'obstacle': on a
    stairs region or an obstacle cell, so standing next to the stairs never
    forces the rugged gait.
    """
    offs = np.arange(-radius, radius + 1e-9, geom.resolution / 2.0)
    ox, oy = np.meshgrid(offs, offs, indexing='ij')
    disc = np.stack([ox.ravel(), oy.ravel()], axis=1)
    disc = disc[(disc ** 2).sum(axis=1) <= radius ** 2 + 1e-12]
    eligible = list(analysis.eligible)
    rough = [lbl for lbl in analysis.too_high if lbl not in analysis.stairs]
    status = []
    for foot in np.asarray(feet_xy, dtype=float):
        cls = _lookup(analysis.classes, geom, foot[None, :] + disc, TerrainClass.UNKNOWN)
        lab = _lookup(analysis.labels, geom, foot[None, :] + disc, 0)
        uneven = cls == TerrainClass.UNEVEN
        on_eligible = uneven & np.isin(lab, eligible) if eligible else np.zeros_like(uneven)
        on_rough = uneven & np.isin(lab, rough) if rough else np.zeros_like(uneven)
        if on_eligible.any():
            status.append(FOOT_UNEVEN)
        elif on_rough.any():
            status.append(FOOT_ROUGH)
        elif uneven.any() or (cls == TerrainClass.OBSTACLE).any():
            status.append(FOOT_OBSTACLE)
        elif (cls == TerrainClass.FLAT).any():
            status.append(FOOT_FLAT)
        else:
            status.append(FOOT_UNKNOWN)
    return FootReport(status=status, positions=np.asarray(feet_xy, dtype=float))


def min_distance_to_uneven(analysis: TerrainAnalysis, geom: GridGeometry,
                           points_xy: np.ndarray, search_radius: float = 1.0
                           ) -> Optional[float]:
    """Smallest distance from any point to any UNEVEN cell centre (None if none)."""
    pts = np.asarray(points_xy, dtype=float).reshape(-1, 2)
    centre = pts.mean(axis=0)
    r_cells = int(np.ceil(search_radius / geom.resolution))
    cx, cy, _ = geom.world_to_index(centre)
    x0, x1 = max(int(cx) - r_cells, 0), min(int(cx) + r_cells + 1, geom.n)
    y0, y1 = max(int(cy) - r_cells, 0), min(int(cy) + r_cells + 1, geom.n)
    if x0 >= x1 or y0 >= y1:
        return None
    sub = analysis.classes[x0:x1, y0:y1] == TerrainClass.UNEVEN
    idx = np.argwhere(sub)
    if len(idx) == 0:
        return None
    cells = geom.index_to_world(idx[:, 0] + x0, idx[:, 1] + y0)
    d = np.linalg.norm(pts[:, None, :] - cells[None, :, :], axis=2)
    return float(d.min())


def region_points(analysis: TerrainAnalysis, geom: GridGeometry,
                  label: int) -> Tuple[np.ndarray, np.ndarray]:
    """(M, 2) cell centres and (M,) heights of one region."""
    idx = np.argwhere(analysis.labels == label)
    if len(idx) == 0:
        return np.zeros((0, 2)), np.zeros(0)
    xy = geom.index_to_world(idx[:, 0], idx[:, 1])
    h = analysis.features.elev[idx[:, 0], idx[:, 1]]
    return xy, h


def summarize(analysis: TerrainAnalysis) -> Dict[str, object]:
    return {
        'flat': analysis.count(TerrainClass.FLAT),
        'uneven': analysis.count(TerrainClass.UNEVEN),
        'obstacle': analysis.count(TerrainClass.OBSTACLE),
        'unknown': analysis.count(TerrainClass.UNKNOWN),
        'regions': len(analysis.region_sizes),
        'eligible_regions': sorted(analysis.eligible),
        'too_high_regions': sorted(analysis.too_high),
        'stairs_regions': sorted(analysis.stairs),
        'noise_removed': analysis.noise_regions_removed,
        'ground_ref': round(analysis.ground_ref, 4),
    }


# ------------------------------------------------------------------ lane / zone
def lane_uneven_s(analysis: TerrainAnalysis, geom: GridGeometry, origin_xy, heading: float,
                  half_width: float, s_min: float, s_max: float) -> np.ndarray:
    """
    Sorted distances along `heading` (from origin_xy) of ELIGIBLE uneven cells.

    Only cells within +- half_width of the lane line through origin_xy count.
    """
    if not analysis.eligible:
        return np.zeros(0)
    d = np.array([np.cos(heading), np.sin(heading)])
    p = np.array([-d[1], d[0]])
    o = np.asarray(origin_xy, dtype=float)
    reach = max(abs(s_min), abs(s_max)) + half_width
    r_cells = int(np.ceil(reach / geom.resolution)) + 1
    cx, cy, _ = geom.world_to_index(o)
    x0, x1 = max(int(cx) - r_cells, 0), min(int(cx) + r_cells + 1, geom.n)
    y0, y1 = max(int(cy) - r_cells, 0), min(int(cy) + r_cells + 1, geom.n)
    if x0 >= x1 or y0 >= y1:
        return np.zeros(0)
    sub = np.isin(analysis.labels[x0:x1, y0:y1], list(analysis.eligible))
    idx = np.argwhere(sub)
    if len(idx) == 0:
        return np.zeros(0)
    c = geom.index_to_world(idx[:, 0] + x0, idx[:, 1] + y0) - o
    s, lat = c @ d, c @ p
    keep = (np.abs(lat) <= half_width) & (s >= s_min) & (s <= s_max)
    return np.sort(s[keep])


def split_runs(s_sorted: np.ndarray, max_gap: float) -> List[Tuple[float, float]]:
    """Group sorted positions into (start, end) runs; gaps above max_gap split them."""
    runs: List[Tuple[float, float]] = []
    for v in np.asarray(s_sorted, dtype=float):
        if runs and v - runs[-1][1] <= max_gap:
            runs[-1] = (runs[-1][0], float(v))
        else:
            runs.append((float(v), float(v)))
    return runs
