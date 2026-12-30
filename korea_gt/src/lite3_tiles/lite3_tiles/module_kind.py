"""
Which module a tile is (ladder / blocks / ramps / stairs). No ROS.

Also which way a ladder's slots run and which way the stairs climb.

The course's modules (sample course, 5 Nov photos; sim_helpers.py measurements):
  ladder  a box with 4 long slots (17 cm wide, 10 cm deep) between 5 cm rungs, slot pitch
          22 cm: its height changes in steps along ONE tile axis only (across the slots) and
          stays level along the other (along the slots).
  blocks  12 x 12 cm blocks, 1-10 cm high: steps along both axes, no smooth parts.
  ramps   four 46 cm wedges at 15 deg (the "slope" tile, a pinwheel): smooth slopes along both
          axes, steps only at the four wedges' high ends.
  stairs  risers 14 / 12 / 12 cm, 20 cm treads, an 18 cm top (and down again): level terraces
          one riser apart along ONE tile axis, straight across the other (stairs_shape, on the
          patch masked against its own lowest level, stairs_mask).
  roller  (22 Nov, docs/PLAN_roller.md; KindParams.roller_detect, on by default) a pipe ~15 cm
          across, its top ~20 cm above the floor, lying across the tile on two end brackets:
          one raised band across ONE tile axis, level ground on both sides.
Tiles are snapped to the grid, so a ladder's slots run along tile axis u or v (`slots`, the
axis the slots' long side runs along); a roller's pipe too (`slots` again: the pipe's axis).

Input: a tile's heights on its own axes (patch[iu, iv], NaN = unseen), 4 cm cells, the inner
part of the tile (walls and seams left out; mask_patch: walls from the feet). The absolute
height is not used (on the robot's map the ladder's top reads above or level with the floor
depending on which level was taken for the floor), only the steps between neighbouring cells and
how they line up.
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

KINDS = ('ladder', 'blocks', 'ramps', 'stairs', 'flat', 'unsure', 'roller')


@dataclass
class KindParams:
    inner: float = 0.72            # tile patch side (m): leaves out walls and seams (grid +-10 cm)
    wall_above: float = 0.22       # cells this far above the feet are walls (modules <= 15 cm)
    hole_below: float = 0.30       # ... this far below: holes / unseen depths
    min_cover: float = 0.35        # share of the patch seen, else 'unsure'
    min_profile: int = 8           # cells per profile row/column for a profile value
    step: float = 0.04             # a step between neighbouring cells (m)
    gentle: tuple = (0.004, 0.03)  # a slope between neighbours: 15 deg is ~1 cm per 4 cm cell
    flat_range: float = 0.03       # 5-95 % height range under this: 'flat'
    # 16 Nov (all 95 bags): a straight-line rise of the row or column profile over the patch
    # of >= 0.20 m with a 5-95 % range of >= 0.15 m: too high for a module (ladder max 0.05,
    # ramps max 0.16, flat 0.13). 21 Nov: the room props (survivor pictures, boxes, QR stands)
    # rise more than that too (V runs: median 0.27 m vs the stairs' 0.23), so such a patch is
    # 'stairs' only when it has their shape (stairs_shape below), else 'unsure'.
    stairs_rise: float = 0.20
    stairs_range: float = 0.15
    # The stairs' shape (lab and course stairs, 4 Nov: risers 14 / 12 / 12 cm, 20 cm treads, an
    # 18 cm top, straight across the tile; the 16-21 Nov bags read 11-15 cm risers, treads level
    # within 1-2 cm), on a patch masked against its own lowest level (stairs_mask): seen from
    # the low tile before them (13 cm down) the risers are 27-51 cm above the feet, which the
    # module mask (wall_above) throws away.
    stairs_wall: float = 0.55      # stairs_mask: walls this far above the patch's lowest level
    stairs_low: float = 0.05       # ... that level: this quantile of the cells (not the holes)
    tread_cells: int = 8           # a column along the climb axis: this many cells seen
    tread_tol: float = 0.025       # a tread: its cells within this of its median (m): level
    tread_rows: int = 2            # ... at least this many cells (the ends may be cut off)
    tread_depth: tuple = (0.14, 0.38)   # a tread between two risers: this deep (m)
    riser_h: tuple = (0.09, 0.21)  # a riser: this high (m), all the same way
    riser_gap: int = 3             # ... the height changes within this many cells (sharp; the
    #                                bags: 1-3, the edge smeared or the grid a few degrees off)
    riser_line: float = 1.0        # ... in a line across the columns, within this many rows
    riser_skew: float = 0.2        # ... at most this many rows off per column (~11 deg)
    stairs_risers: int = 2         # risers in a row for 'stairs' (a box edge is one)
    stairs_cols: int = 6           # columns with that flight: at least this many (24 cm) ...
    stairs_share: float = 0.5      # ... and this share of the columns seen
    stairs_down: bool = False      # 'stairs' also when they go down from the viewer
    # ladder: one profile swings (slot / rung), the other stays level, little left over
    # (thresholds from 87 bags, 15 Nov: ladder views ratio p5 2.9, amplitude p5 1.5 cm; blocks,
    # ramps and flat tiles ratio p95 1.3 / 1.3 / 1.6)
    ladder_amp: float = 0.012      # detrended std of the profile across the slots (m)
    ladder_ratio: float = 2.6      # mean |step| across the slots / along them (neighbour cells)
    #                                (22 Nov F29: 2.2 -> 2.6: the slope (1, 1) read 'ladder' at
    #                                2.22-2.29, kept, and the robot fell sliding off it; the
    #                                real ladder's views in F17 / F20 replays: 2.85-6.6)
    ladder_diff: float = 0.014     # mean |step| across the slots, at least (m; ladder views p1
    #                                1.5 cm; the dead end's slight tilt 0.6-1.0 cm)
    ladder_res: float = 0.6        # leftover (median |residual|) / that profile, at most
    ladder_swings: int = 2         # sign changes of that profile (4 slots: up to ~8)
    ladder_trend: float = 0.05     # its straight-line rise over the patch, at most (m): the
    #                                stairs swing too, but climb 15-18 cm a step
    iso_ratio: float = 1.7         # blocks / ramps change about as much both ways: ratio below
    # The rest from a plane fitted to each quarter of the patch (the ramps tile is four 46 cm
    # wedges, one per quarter; the mapper smooths the blocks' edges, so they read as bumpy
    # planes, not as steps). Quarters less than quad_cover seen are left out.
    quad_cover: float = 0.4
    ramp_slope: float = 0.17       # a wedge quarter: slope at least this (15 deg = 0.27) ...
    ramp_rms: float = 0.015        # ... and this close to its plane (m)
    rough_rms: float = 0.018       # a blocks quarter: further than this from any plane
    flat_slope: float = 0.10       # a flat quarter: less slope than this ...
    flat_rms: float = 0.010        # ... and this close to its plane
    ramps_quads: int = 2           # wedge quarters for 'ramps' (and at most ramps_rough bumpy)
    ramps_rough: int = 2           # (the grid can be 10 cm off: a quarter then holds 2 wedges)
    blocks_quads: int = 2          # blocks quarters for 'blocks' (and no wedge quarter)
    blocks_resid: float = 0.008    # ... and this much left after the row / column profiles
    flat_quads: int = 3            # flat quarters for 'flat'
    # The roller (22 Nov, docs/PLAN_roller.md): one raised band across the tile, tested before
    # the ladder. OFF by default: with it off classify() is exactly as before.
    roller_detect: bool = True    # 22 Nov: on by default (the competition's surprise module)
    # TUNE ON THE ROLLER BAGS (docs/PLAN_roller.md): placeholders from the photo and the
    # simulator's roller_field, not measured on the robot's maps yet.
    roller_height: tuple = (0.10, 0.25)  # the band's top above the level ground beside it (m)
    roller_width: tuple = (0.08, 0.20)   # the band's width at half its height (m)
    roller_other: float = 0.05     # nothing else on the profile this far above that ground (m)
    # The ground each side of the band at one level (median of the profile before and after
    # it, within this, m), both sides seen: a stairs' riser has a low side and a high one (22 Nov:
    # the reviewer's synthetic stairs and the L-course blocks read 'roller' without it).
    roller_side_tol: float = 0.04
    roller_level_tol: float = 0.03  # a level piece beside the band: its mean this close to it
    roller_quads: int = 2          # level pieces beside the band (each side x each half along
    #                                the pipe: up to 4, the "level quarters")
    roller_piece_cells: int = 6    # ... each with at least this many cells seen
    roller_ratio: float = 1.3      # mean |step| across the pipe / along it (like ladder_ratio;
    #                                lower: on a map at 30 deg to the grid the pipe's edges are
    #                                jagged along it: 1.5-2 in the 22 Nov synthetic maps) ...
    roller_cols: float = 0.7       # ... and this share of the lines across it with the band in
    #                                the same place (within roller_col_tol cells): straight
    roller_col_tol: float = 1.5
    roller_cells: int = 10         # cells of the profile across the pipe seen, at least
    # One side of the band may be unseen to the patch's edge (the pipe's shadow seen from one
    # side; 22 Nov review: on every R6 view the floor ~24 cm behind the pipe was unseen).
    roller_one_side: bool = True
    roller_piece_reach: float = 0.32   # level pieces from this far either side of the band (m)
    tile_size: float = 1.0         # m: for the band's position as a fraction of the tile
    # ... and with the roller on, the ladder test also needs its profile's top at most this far
    # above the profile's median (a ladder's rungs are level with the floor, its slots ~10 cm
    # down: the 15 Nov bag patches 1.4-9.4 cm; the roller's top 15-25 cm above its floor).
    # Relative to the patch, not the feet: on a low tile the feet are 13 cm below the floor.
    ladder_above: float = 0.12


@dataclass
class KindResult:
    kind: str                      # one of KINDS
    slots: Optional[str] = None    # ladder only: 'u' or 'v', the axis the slots run along
    cover: float = 0.0
    why: str = ''
    rises: Optional[str] = None    # stairs only: the way they climb, '+u', '-u', '+v', '-v'
    #                                ('+-u', '+-v': up and down again, seen from the side)
    extra: dict = field(default_factory=dict)
    # roller only: the pipe's position across the tile, 0-1 along the tile axis across it
    # (+u if the pipe runs along v, +v if along u; 0.5 the tile's centre line)
    at: Optional[float] = None


def mask_patch(patch, feet, p: KindParams = KindParams()):
    """Walls (> feet + wall_above) and holes (< feet - hole_below) to NaN."""
    h = np.array(patch, dtype=np.float64)
    bad = np.isfinite(h) & ((h > feet + p.wall_above) | (h < feet - p.hole_below))
    h[bad] = np.nan
    return h


def stairs_mask(patch, feet, p: KindParams = KindParams()):
    """
    Mask a patch for the stairs' shape: holes (< feet - hole_below) and walls to NaN.

    Walls are measured from the patch's own lowest level (the stairs_low quantile of the rest),
    not from the feet: > that + stairs_wall. Seen from the floor or from the low tile before
    them the stairs' treads stay (up to 38 cm above their floor), the arena walls (45-70 cm
    above the floor) mostly go.
    """
    h = np.array(patch, dtype=np.float64)
    with np.errstate(invalid='ignore'):
        h[h < feet - p.hole_below] = np.nan
    ok = np.isfinite(h)
    if ok.any():
        low = float(np.quantile(h[ok], p.stairs_low))
        with np.errstate(invalid='ignore'):
            h[h > low + p.stairs_wall] = np.nan
    return h


def _runs(x, p):
    """
    Find the level treads along a column x (heights by row, NaN unseen).

    Seen cells in a row within tread_tol of the run's mean (one unseen or stray cell may sit
    inside). Returns [(first row, last row, height)] of the runs of at least tread_rows cells.
    """
    out, cur = [], None            # cur: [first, last, sum, cells]
    for i, z in zip(*np.nonzero(np.isfinite(x)), x[np.isfinite(x)].tolist()):
        if cur is not None and i - cur[1] <= 2 and abs(z - cur[2] / cur[3]) <= p.tread_tol:
            cur[1], cur[2], cur[3] = i, cur[2] + z, cur[3] + 1
            continue
        if cur is not None:
            out.append(cur)
        cur = [i, i, z, 1]
    if cur is not None:
        out.append(cur)
    return [(int(a), int(b), sm / n) for a, b, sm, n in out if n >= p.tread_rows]


def _riser(a, b, p):
    """Tell the riser between treads a and b (from _runs): its sign (+1 up to b), 0 if none."""
    dh = b[2] - a[2]
    if p.riser_h[0] <= abs(dh) <= p.riser_h[1] and b[0] - a[1] - 1 <= p.riser_gap:
        return 1 if dh > 0 else -1
    return 0


def _flights(lv, p, step):
    """
    Find the flights of steps in the treads lv (from _runs).

    Consecutive treads one riser apart (_riser, all the same way), those between two risers
    tread_depth deep. Returns [(first tread, last tread, sign)] (sign +1: up towards the higher
    rows), longest first; a flight up and one down sharing their top tread (the lab's stairs
    seen from the side: up 3, an 18 cm top, down 3) also as one, sign 0, if more than
    stairs_risers risers in all (a ladder's rung is one up, one down).
    """
    rows = [0.5 * (lv[k][1] + lv[k + 1][0]) + 0.5 for k in range(len(lv) - 1)]
    sg = [_riser(lv[k], lv[k + 1], p) for k in range(len(lv) - 1)]

    def deep(k):                  # tread k between risers k - 1 and k
        return p.tread_depth[0] <= (rows[k] - rows[k - 1]) * step <= p.tread_depth[1]
    out, k = [], 0
    while k < len(sg):
        if not sg[k]:
            k += 1
            continue
        e = k
        while e + 1 < len(sg) and sg[e + 1] == sg[k] and deep(e + 1):
            e += 1
        out.append((k, e + 1, sg[k]))
        k = e + 1
    peaks = [(a[0], b[1], 0) for a, b in zip(out, out[1:])
             if a[2] > 0 > b[2] and a[1] == b[0] and deep(a[1])
             and b[1] - a[0] > p.stairs_risers]    # a ladder's rung: up, down
    return sorted(out + peaks, key=lambda f: f[0] - f[1])


def stairs_shape(h, p: KindParams = KindParams(), step: float = 0.04):
    """
    Whether a patch (stairs_mask'ed) has the stairs' shape, and which way they climb.

    Terraces along one tile axis, column by column (a column: the heights along that axis):
    at least stairs_risers sharp risers in a row (riser_h, all up the same way, or up and then
    down over a top; _flights), between level treads (_runs), each tread between two risers
    tread_depth deep. Most of the columns seen must show the same flight (stairs_share, at
    least stairs_cols of them: the risers run across the patch, not a blob), each riser at a
    height common to them and in a straight line across (riser_line rows from it; up to
    riser_skew rows per column off square: the grid's yaw a few degrees off). Room props
    (blobs, single boxes, uneven heights) and ramps don't. Returns None, or a dict: rises
    ('+u', '-u', '+v', '-v'; '+-u' / '+-v' up and down), risers, heights (each riser's, in
    row order), columns (with the flight, seen).
    """
    best = None
    ok = np.isfinite(h)
    if not ok.any() or np.ptp(h[ok]) < p.stairs_risers * p.riser_h[0]:
        return None
    for axis in (0, 1):
        hh = h if axis == 0 else h.T
        seen, cols = 0, []
        for j in range(hh.shape[1]):
            x = hh[:, j]
            if np.isfinite(x).sum() < p.tread_cells:
                continue
            seen += 1
            lv = _runs(x, p)
            fl = _flights(lv, p, step)
            if fl and fl[0][1] - fl[0][0] >= p.stairs_risers:
                cols.append((j, lv, fl[0]))
        if not cols:
            continue
        signs = [c[2][2] for c in cols]
        sign = max(set(signs), key=signs.count)
        cols = [c for c in cols if c[2][2] == sign]
        if len(cols) < max(p.stairs_cols, p.stairs_share * seen):
            continue
        # every riser of those columns: (up or down, its mid height, height, column, row),
        # grouped by the way and the mid height
        rs = sorted((np.sign(lv[k + 1][2] - lv[k][2]), 0.5 * (lv[k][2] + lv[k + 1][2]),
                     abs(lv[k + 1][2] - lv[k][2]), j, 0.5 * (lv[k][1] + lv[k + 1][0]))
                    for j, lv, (k0, k1, _) in cols for k in range(k0, k1))
        groups, cur = [], [rs[0]]
        for r in rs[1:]:
            if r[0] != cur[-1][0] or r[1] - cur[-1][1] > p.tread_tol * 1.5:
                groups.append(cur)
                cur = []
            cur.append(r)
        groups.append(cur)
        need = max(p.stairs_cols, p.stairs_share * len(cols))
        risers = [g for g in groups if len({r[3] for r in g}) >= need]
        if len(risers) < p.stairs_risers:
            continue
        straight = True
        for g in risers:
            j = np.array([r[3] for r in g], float)
            i = np.array([r[4] for r in g], float)
            a = np.polyfit(j, i, 1) if np.ptp(j) > 0 else np.array([0.0, i.mean()])
            if abs(a[0]) > p.riser_skew or np.median(np.abs(i - np.polyval(a, j))) \
                    > p.riser_line:
                straight = False
        if not straight or (best is not None and len(risers) <= best['risers']):
            continue
        risers.sort(key=lambda g: np.median([r[4] for r in g]))     # by row
        best = {'rises': {1: '+', -1: '-', 0: '+-'}[sign] + 'uv'[axis],
                'risers': len(risers), 'columns': (len(cols), seen),
                'heights': [round(float(np.median([r[2] for r in g])), 3) for g in risers]}
    return best


def _profile(h, axis, p):
    """Median along the other axis, NaN where fewer than min_profile cells."""
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            prof = np.nanmedian(h, axis=1 - axis)
    n = np.isfinite(h).sum(axis=1 - axis)
    prof[n < p.min_profile] = np.nan
    return prof


def _detrended_std(x):
    """(std after a straight-line fit, sign changes of the clear swings, the line's rise)."""
    i = np.nonzero(np.isfinite(x))[0]
    if len(i) < 6:
        return float('nan'), 0, float('nan')
    y = x[i]
    a = np.polyfit(i, y, 1)
    r = y - np.polyval(a, i)
    sig = r[np.abs(r) > 0.015]         # sign changes of the clear swings only
    swings = int(np.sum(np.diff(np.sign(sig)) != 0)) if len(sig) > 1 else 0
    return float(np.std(r)), swings, float(abs(a[0]) * (len(x) - 1))


def quarters(h, step=0.04, min_cover=0.4):
    """Per quarter of the patch: (slope, rms from the plane, slope direction deg) or None."""
    n = h.shape[0]
    k = n // 2
    out = []
    for qa in (slice(0, k), slice(n - k, n)):
        for qb in (slice(0, k), slice(n - k, n)):
            q = h[qa, qb]
            ok = np.isfinite(q)
            if ok.mean() < min_cover:
                out.append(None)
                continue
            i, j = np.nonzero(ok)
            z = q[ok]
            a = np.c_[i * step, j * step, np.ones(len(z))]
            c, *_ = np.linalg.lstsq(a, z, rcond=None)
            rms = float(np.sqrt(np.mean((z - a @ c) ** 2)))
            out.append((float(np.hypot(c[0], c[1])), rms,
                        float(np.degrees(np.arctan2(c[1], c[0])))))
    return out


def _level_piece(q, base, p) -> bool:
    """Tell whether a piece of the patch beside a roller's band is level ground at `base`."""
    ok = np.isfinite(q)
    if ok.sum() < p.roller_piece_cells:
        return False
    i, j = np.nonzero(ok)
    z = q[ok]
    a = np.c_[i * 0.04, j * 0.04, np.ones(len(z))]
    c, *_ = np.linalg.lstsq(a, z, rcond=None)
    rms = float(np.sqrt(np.mean((z - a @ c) ** 2)))
    return (float(np.hypot(c[0], c[1])) < p.flat_slope and rms <= p.flat_rms
            and abs(float(np.mean(z)) - base) <= p.roller_level_tol)


def _grow(f, i, d, half):
    """Walk from cell i along d while the profile f is >= `half` (one unseen cell bridged)."""
    def high(k):
        return 0 <= k < len(f) and np.isfinite(f[k]) and f[k] >= half
    while True:
        if high(i + d):
            i += d
        elif 0 <= i + d < len(f) and not np.isfinite(f[i + d]) and high(i + 2 * d):
            i += 2 * d
        else:
            return i


def roller_band(h, p: KindParams = KindParams(), step: float = 0.04, toward=None):
    """
    Find a roller in a patch (mask_patch'ed): one raised band across the tile.

    For each tile axis, the profile across it (_profile: the median along the other axis):
    exactly one band, roller_height above the level ground beside it (the profile's median
    outside the band) and roller_width wide at half its height, nothing else on the profile
    roller_other above that ground, at least roller_quads level pieces beside it (each side of
    the band x each half along it; _level_piece), the heights changing roller_ratio times
    more across the band than along it and the band in the same place on roller_cols of the
    lines across it (a straight bar along the other axis). Returns None, or a dict: axis (the
    tile axis the pipe runs along, 'u' / 'v'), at (its centre across the tile, 0-1), height,
    width (m), level (pieces), ratio, lines (with the band in place, seen). THRESHOLDS:
    KindParams.roller_* (TUNE ON THE ROLLER BAGS). toward (classify's): the viewer; one side
    unseen (roller_one_side) only on the side away from it (the pipe's shadow).
    """
    best = None
    for axis in (0, 1):                   # axis: the heights change along it (across the pipe)
        f = _profile(h, axis, p)
        ok = np.isfinite(f)
        if ok.sum() < p.roller_cells:
            continue
        top = int(np.nanargmax(f))
        base = float(np.median(f[ok]))
        i0, i1 = top, top
        for _ in range(2):                # the band round the top, then the ground without it
            half = base + 0.5 * (float(f[top]) - base)

            i0, i1 = _grow(f, top, -1, half), _grow(f, top, 1, half)
            out = ok.copy()
            out[max(0, i0 - 1):i1 + 2] = False
            if out.sum() < 3:
                break
            base = float(np.median(f[out]))
        if out.sum() < 3:
            continue
        height = float(f[top]) - base
        width = (i1 - i0 + 1) * step
        if not (p.roller_height[0] <= height <= p.roller_height[1]
                and p.roller_width[0] <= width <= p.roller_width[1]):
            continue
        if np.any(f[out] - base > p.roller_other):
            continue                      # a second band (or a rise): not one pipe
        sides = [f[:max(0, i0)], f[i1 + 1:]]
        sides = [x[np.isfinite(x)] for x in sides]
        seen = [len(x) >= 1 for x in sides]
        if not any(seen):
            continue
        if all(seen):
            if abs(float(np.median(sides[0])) - float(np.median(sides[1]))) > p.roller_side_tol:
                continue                  # not one level both sides (a riser, a slope)
        else:
            # The shadow: cells of the patch past the band, all unseen, on the side away from
            # the viewer (22 Nov: the reviewer's stairs going down read a 'band' at the
            # patch's near edge, the lower treads beyond, the unseen side empty)
            un = f[i1 + 1:] if seen[0] else f[:max(0, i0)]
            t = None if toward is None else np.asarray(toward, dtype=np.float64)
            t_ax = 0.0 if t is None else float(t[axis])
            away = (t is None or abs(t_ax) < 0.3 * max(float(np.hypot(*t)), 1e-6)
                    or (t_ax < 0) == bool(seen[0]))
            if not p.roller_one_side or not len(un) or np.isfinite(un).any() or not away:
                continue
        # (22 Nov review: one side may be unseen - the pipe's shadow, ~24 cm behind it on every
        # R6 view - when the profile past the band is unseen to its end; the seen side must then
        # be level, the quads below count only its pieces)
        hh = h if axis == 0 else h.T      # hh[across, along]
        n = hh.shape[1]
        k = n // 2
        # (the ground next to the band only, roller_piece_reach: 22 Nov review, R6v - the pipe
        # near the patch's far edge, the near side reaching over the raised base's own edge,
        # 10 cm down, so no piece read level)
        r_ = max(1, int(round(p.roller_piece_reach / step)))
        a0 = max(0, i0 - 1)
        pieces = [hh[max(0, a0 - r_):a0, :k], hh[max(0, a0 - r_):a0, n - k:],
                  hh[i1 + 2:i1 + 2 + r_, :k], hh[i1 + 2:i1 + 2 + r_, n - k:]]
        level = sum(_level_piece(q, base, p) for q in pieces)
        if level < p.roller_quads:
            continue
        d_across = np.diff(hh, axis=0).ravel()
        d_along = np.diff(hh, axis=1).ravel()
        d_across, d_along = d_across[np.isfinite(d_across)], d_along[np.isfinite(d_along)]
        if not len(d_across) or not len(d_along):
            continue
        ratio = float(np.mean(np.minimum(np.abs(d_across), 0.15))) / max(
            float(np.mean(np.minimum(np.abs(d_along), 0.15))), 1e-4)
        if ratio < p.roller_ratio:
            continue
        mid = 0.5 * (i0 + i1)
        lines = same = 0
        for j in range(n):                # each line across the pipe: its band's middle
            x = hh[:, j]
            if np.isfinite(x).sum() < p.roller_cells:
                continue
            lines += 1
            hi = np.nonzero(np.isfinite(x) & (x >= half))[0]
            same += bool(len(hi)) and abs(0.5 * (hi.min() + hi.max()) - mid) <= p.roller_col_tol
        if lines == 0 or same < p.roller_cols * lines:
            continue
        centre = (0.5 * (i0 + i1) + 0.5) * step - 0.5 * len(f) * step     # m from the centre
        r = {'axis': 'v' if axis == 0 else 'u', 'height': height, 'width': width,
             'at': float(np.clip(0.5 + centre / p.tile_size, 0.0, 1.0)), 'level': level,
             'ratio': ratio, 'lines': (same, lines)}
        if best is None or height > best['height']:
            best = r
    return best


def classify(patch: np.ndarray, p: KindParams = KindParams(), stairs=None,
             toward=None) -> KindResult:
    """
    Classify a tile patch (mask_patch'ed): its module kind.

    stairs: the same patch stairs_mask'ed, for the stairs' shape (default: the patch itself).
    toward: the viewer from the tile's centre (u, v; any length): stairs climbing towards it go
    down from it, 'unsure' unless stairs_down.
    """
    h = np.asarray(patch, dtype=np.float64)
    ok = np.isfinite(h)
    cover = float(ok.mean()) if h.size else 0.0
    hs = h if stairs is None else np.asarray(stairs, dtype=np.float64)
    cover_s = float(np.isfinite(hs).mean()) if hs.size else 0.0
    if max(cover, cover_s) < p.min_cover:
        return KindResult('unsure', cover=max(cover, cover_s), why=f'seen {cover:.0%}')
    st = stairs_shape(hs, p) if cover_s >= p.min_cover else None
    if st is not None:
        r = KindResult('stairs', cover=cover_s, rises=st['rises'], extra={'stairs': st})
        steps = '/'.join(f'{x * 100:.0f}' for x in st['heights'])
        r.why = (f"{st['risers']} risers {steps} cm up {st['rises']} (columns "
                 f"{st['columns'][0]}/{st['columns'][1]})")
        if toward is not None and not p.stairs_down and len(st['rises']) == 2:
            d = np.array([1.0, 0.0] if st['rises'][1] == 'u' else [0.0, 1.0])
            d *= 1.0 if st['rises'][0] == '+' else -1.0
            t = np.asarray(toward, dtype=np.float64)
            if float(d @ t) > 0.3 * max(float(np.hypot(*t)), 1e-6):
                r.kind, r.rises = 'unsure', None
                r.why = 'stairs going down from here: ' + r.why
        return r
    if cover < p.min_cover:
        return KindResult('unsure', cover=cover, why=f'seen {cover:.0%}')
    vals = h[ok]
    rng = float(np.percentile(vals, 95) - np.percentile(vals, 5))
    m = float(np.median(vals))
    fu, fv = _profile(h, 0, p), _profile(h, 1, p)
    au, swu, tru = _detrended_std(fu - m)
    av, swv, trv = _detrended_std(fv - m)
    with np.errstate(invalid='ignore'):
        res = h - m - np.nan_to_num(fu - m)[:, None] - np.nan_to_num(fv - m)[None, :]
    resid = float(np.nanmedian(np.abs(res)))
    d2 = np.concatenate([(h[2:, :] - 2 * h[1:-1, :] + h[:-2, :]).ravel(),
                         (h[:, 2:] - 2 * h[:, 1:-1] + h[:, :-2]).ravel()])
    d2 = d2[np.isfinite(d2)]
    rough = float(np.median(np.abs(d2))) if len(d2) else float('nan')
    du = (h[1:, :] - h[:-1, :]).ravel()
    dv = (h[:, 1:] - h[:, :-1]).ravel()
    du, dv = du[np.isfinite(du)], dv[np.isfinite(dv)]
    su = float(np.mean(np.abs(du) >= p.step)) if len(du) else 0.0
    sv = float(np.mean(np.abs(dv) >= p.step)) if len(dv) else 0.0
    both = np.abs(np.concatenate([du, dv]))
    gentle = float(np.mean((both >= p.gentle[0]) & (both < p.gentle[1]))) if len(both) else 0.0
    ex = {'range': rng, 'amp_u': au, 'amp_v': av, 'swings_u': swu, 'swings_v': swv,
          'resid': resid, 'rough': rough, 'steps_u': su, 'steps_v': sv, 'gentle': gentle}
    r = KindResult('unsure', cover=cover, extra=ex)
    if p.roller_detect and stairs is not None and cover_s >= p.min_cover:
        # (22 Nov review: before 'flat'. A pipe on a raised base has its top over feet +
        # wall_above: cut from this patch, the base alone read 'flat' and was voted so)
        rb = roller_band(hs, p, toward=toward)
        if rb is not None:
            r.kind, r.slots, r.at, r.cover = 'roller', rb['axis'], rb['at'], max(cover, cover_s)
            ex['roller'] = rb
            r.why = (f"band {rb['height'] * 100:.0f} cm high, {rb['width'] * 100:.0f} cm wide "
                     f"at {rb['at']:.2f}, {rb['level']} level pieces, ratio {rb['ratio']:.1f}")
            return r
    if rng < p.flat_range:
        r.kind, r.why = 'flat', f'range {rng * 100:.1f} cm'
        return r
    au0, av0 = (0.0 if np.isnan(au) else au), (0.0 if np.isnan(av) else av)
    # Which way the heights change: mean |difference| between neighbours along u and along v
    # (clipped: a wall cell left at the edge must not decide it). Across a ladder's slots it is
    # several times what it is along them; the blocks and ramps change about as much both ways.
    mu = float(np.mean(np.minimum(np.abs(du), 0.15))) if len(du) else 0.0
    mv = float(np.mean(np.minimum(np.abs(dv), 0.15))) if len(dv) else 0.0
    ratio = max(mu, mv) / max(min(mu, mv), 1e-4)
    across_u = mu >= mv
    amp, sw, trend = (au0, swu, tru) if across_u else (av0, swv, trv)   # across the slots
    ex.update(diff_u=mu, diff_v=mv, ratio=ratio, trend=trend)
    above_ok = True
    if p.roller_detect:
        # The roller (docs/PLAN_roller.md), before the ladder: one raised band across the tile
        # (a single bar meets ladder_swings 2 as flat-bump-flat). On the stairs patch when
        # there is one: its walls are cut from the patch's own floor, not from the feet, so a
        # 24 cm pipe (or one seen from a low tile, 13 cm down) keeps its top (wall_above 0.22).
        rb = roller_band(h, p, toward=toward) if stairs is None else None   # (hs: above)
        if rb is not None:
            r.kind, r.slots, r.at = 'roller', rb['axis'], rb['at']
            ex['roller'] = rb
            r.why = (f"band {rb['height'] * 100:.0f} cm high, {rb['width'] * 100:.0f} cm wide "
                     f"at {rb['at']:.2f}, {rb['level']} level pieces, ratio {rb['ratio']:.1f}")
            return r
        # ... and a ladder rises nothing above its floor (its rungs are level with it, its
        # slots sunk): its profile's top at most ladder_above over the profile's median.
        fa = fu if across_u else fv
        if np.isfinite(fa).any():
            above = float(np.nanmax(fa)) - float(np.nanmedian(fa))
            ex.update(above=above)
            above_ok = above <= p.ladder_above
    if amp >= p.ladder_amp and ratio >= p.ladder_ratio and max(mu, mv) >= p.ladder_diff \
            and resid <= p.ladder_res * amp and above_ok \
            and sw >= p.ladder_swings and not trend > p.ladder_trend:
        r.kind = 'ladder'
        r.slots = 'v' if across_u else 'u'      # heights change along u: the slots run along v
        r.why = (f'across {amp * 100:.1f} cm, {sw} swings, steps {max(mu, mv) * 100:.1f}/'
                 f'{min(mu, mv) * 100:.1f} cm across/along')
        return r
    rise = max(0.0 if np.isnan(tru) else tru, 0.0 if np.isnan(trv) else trv)
    ex.update(rise=rise)
    if rise >= p.stairs_rise and rng >= p.stairs_range:
        r.why = f"rises {rise * 100:.0f} cm one way, not the stairs' shape"
        return r
    qs = [q for q in quarters(h, min_cover=p.quad_cover) if q is not None]
    n_ramp = sum(q[0] >= p.ramp_slope and q[1] <= p.ramp_rms for q in qs)
    n_rough = sum(q[1] >= p.rough_rms for q in qs)
    n_flat = sum(q[0] < p.flat_slope and q[1] <= p.flat_rms for q in qs)
    ex.update(quads=len(qs), q_ramp=n_ramp, q_rough=n_rough, q_flat=n_flat)
    iso = ratio <= p.iso_ratio
    if iso and (n_ramp >= p.ramps_quads or (n_ramp == 1 and n_rough <= 1)) \
            and n_rough <= p.ramps_rough:
        r.kind, r.why = 'ramps', f'{n_ramp} sloping quarters'
        return r
    if iso and n_rough >= p.blocks_quads and n_ramp == 0 and resid >= p.blocks_resid:
        r.kind, r.why = 'blocks', f'{n_rough} bumpy quarters'
        return r
    if n_flat >= p.flat_quads:
        r.kind, r.why = 'flat', f'{n_flat} level quarters'
        return r
    r.why = (f'profile {au0 * 100:.1f}/{av0 * 100:.1f}, ratio {ratio:.1f}, quarters '
             'ramp/rough/flat '
             f'{n_ramp}/{n_rough}/{n_flat} of {len(qs)}')
    return r


def tile_patch(height, origin, res, centre, yaw, inner=0.72, step=0.04):
    """
    Cut a tile's heights out of a map grid, on the tile's own axes.

    A tile's heights on its own axes from a map grid (height[ix, iy], cell (ix, iy) at
    ((origin[0] + ix + 0.5) * res, (origin[1] + iy + 0.5) * res), as msg_to_grid / ClassGrid).

    `centre` the tile centre (map frame), `yaw` the grid's u axis; the `inner` x `inner` m square
    around the centre, sampled every `step` m (nearest cell). Returns patch[iu, iv].
    """
    n = int(round(inner / step))
    s = (np.arange(n) + 0.5) * step - inner / 2
    U, V = np.meshgrid(s, s, indexing='ij')
    c, sn = np.cos(yaw), np.sin(yaw)
    X = centre[0] + U * c - V * sn
    Y = centre[1] + U * sn + V * c
    ix = np.floor(X / res).astype(int) - origin[0]
    iy = np.floor(Y / res).astype(int) - origin[1]
    h = np.asarray(height)
    ok = (ix >= 0) & (ix < h.shape[0]) & (iy >= 0) & (iy < h.shape[1])
    out = np.full(U.shape, np.nan)
    out[ok] = h[ix[ok], iy[ok]]
    return out


@dataclass
class VoteParams:
    window: int = 10               # the last this many usable verdicts per tile ...
    need: int = 5                  # ... a kind needs at least this many of them ...
    share: float = 0.7             # ... and this share (a ladder: all with the same slots)
    min_cover: float = 0.5         # verdicts from patches seen less than this don't count
    max_dist: float = 2.2          # ... nor from further than this (tiles, centre to robot)
    # A kind once held is kept while it still has this many of the window (and no other kind
    # wins): 17 Nov C2 / C3 / C6, a tile at 7 of 10 dropped to 'unknown' at the next stray
    # verdict and came back a second later (C6 replay: 41 changes, ladder / unknown / blocks /
    # unknown / ladder on (1, 1)); the plan read the kind at whatever moment it planned.
    keep: int = 4


class KindVotes:
    """
    Vote on each tile's kind over the last verdicts.

    Per tile, the last `window` usable verdicts ('unsure', poorly seen or far ones skipped); the
    tile's kind is the one with at least `need` of them and `share` of the window, else None.
    It can change while the robot looks (a far, half-hidden view first, a clear one later);
    freeze() keeps it once the robot steps on (the map under the feet is remembered, not live).
    """

    def __init__(self, p: VoteParams = VoteParams()):
        self.p = p
        self.hist = {}         # tile -> [(kind, slots), ...]
        self.kinds = {}        # tile -> (kind, slots)
        self.frozen = set()

    def add(self, tile, r: KindResult, dist: float):
        """Count one verdict; returns the tile's (kind, slots) or None."""
        if tile in self.frozen:
            return self.kinds.get(tile)
        if r.kind == 'unsure' or r.cover < self.p.min_cover or dist > self.p.max_dist:
            return self.kinds.get(tile)
        h = self.hist.setdefault(tile, [])
        h.append((r.kind, r.slots))
        del h[:-self.p.window]
        best, n = max(((k, h.count(k)) for k in set(h)), key=lambda x: x[1])
        held = self.kinds.get(tile)
        if n >= self.p.need and n >= self.p.share * len(h):
            self.kinds[tile] = best
        elif held is not None and h.count(held) >= self.p.keep:
            pass                       # hysteresis: no other kind won, the held one stays
        else:
            self.kinds.pop(tile, None)
        return self.kinds.get(tile)

    def get(self, tile):
        return self.kinds.get(tile)

    def freeze(self, tile):
        self.frozen.add(tile)

    def drop(self, tile):
        """Forget a tile's verdicts and kind (the map marked it stairs or blocked)."""
        self.hist.pop(tile, None)
        return self.kinds.pop(tile, None)


def ladder_case(slots: Optional[str], heading: int) -> Optional[str]:
    """
    Tell the ladder case of a route entering it.

    How a route entering a ladder in grid `heading` (DIRS index: 0 +u, 1 +v, 2 -u, 3 -v) meets
    its slots: 'C' entering across them (course 2: the sideways crossing L5f-L5i), 'D' along them.
    None if the slots are not known.
    """
    if slots not in ('u', 'v'):
        return None
    entry = 'u' if heading % 2 == 0 else 'v'
    return 'D' if slots == entry else 'C'


class ModuleMap:
    """
    Keep the module kind of the tiles around the robot.

    The module kind of the tiles around the robot, from the live height map: every update, each
    tile within `reach` (Manhattan) of the robot's (not its own) is cut out on the grid's axes,
    masked against the floor, classified and voted on (KindVotes). The robot's own tile is frozen
    with the kind it had when the robot stepped on.
    """

    def __init__(self, kp: KindParams = KindParams(), vp: VoteParams = VoteParams(),
                 reach: int = 2):
        self.kp, self.reach = kp, reach
        self.votes = KindVotes(vp)
        self.last = {}          # tile -> KindResult (the latest verdict)
        self.blind = set()      # tiles frozen with no kind while the robot stands on them
        self.start = None       # the first tile stood on (the start tile)
        self.at = {}            # tile -> the last roller verdicts' positions (roller_detect)
        # tile -> its floor level (m, map frame: the median of its seen cells), the robot's own
        # tile too (22 Nov, the user: a ladder turn on the higher of the tiles before / beside
        # it, not the low floor; Executor._turn_tile_rank)
        self.levels = {}

    def update(self, height, variance, origin, res, grid, robot_xy, floor,
               max_std: float = 0.05, skip=()):
        """
        One height map (height[ix, iy], origin cell, res as MapSnapshot). Returns notes.

        skip: tiles the tile map already knows are not modules (stairs, blocked): no verdicts,
        and a kind they had is dropped (16 Nov K2: the stairs labelled 'blocks').
        """
        h = np.asarray(height, dtype=np.float64)
        if variance is not None and max_std > 0:
            var = np.asarray(variance, dtype=np.float64)
            with np.errstate(invalid='ignore'):
                h = np.where(np.isfinite(var) & (var <= max_std ** 2), h, np.nan)
        here = grid.tile_of(robot_xy)
        uv = grid.to_local(robot_xy)
        notes = []
        for t in skip:
            if t not in self.votes.frozen and self.votes.drop(t) is not None:
                notes.append(f'tile {t}: not a module (the map: stairs or blocked)')
        # A tile stepped on before it had a kind was frozen with none for good (the map under
        # the feet is not live): once the robot is off it, it is voted on again from outside.
        for t in list(self.blind):
            if t != here:
                self.blind.discard(t)
                self.votes.frozen.discard(t)
        if here not in self.votes.frozen:
            self.votes.freeze(here)
            k = self.votes.get(here)
            if k is not None:
                notes.append(f'tile {here}: stepped on as {describe(k, self.roller_at(here))}')
            elif self.start is not None:
                self.blind.add(here)      # (not the start tile: flat floor by rule, stood_flat)
        if self.start is None:
            self.start = here
        for a in range(here[0] - self.reach, here[0] + self.reach + 1):
            for b in range(here[1] - self.reach, here[1] + self.reach + 1):
                t = (a, b)
                if abs(a - here[0]) + abs(b - here[1]) > self.reach:
                    continue
                c = grid.centre(t)
                raw = tile_patch(h, origin, res, c, grid.yaw, inner=self.kp.inner)
                seen = raw[np.isfinite(raw)]
                if seen.size >= 0.3 * raw.size:
                    self.levels[t] = float(np.median(seen))
                if t == here or t in self.votes.frozen or t in skip:
                    continue
                r = classify(mask_patch(raw, floor, self.kp), self.kp,
                             stairs=stairs_mask(raw, floor, self.kp),
                             toward=(uv[0] - a, uv[1] - b))
                self.last[t] = r
                before = self.votes.get(t)
                dist = float(np.hypot(a - uv[0], b - uv[1]))
                if r.kind == 'roller' and r.at is not None and r.cover >= self.votes.p.min_cover \
                        and dist <= self.votes.p.max_dist:
                    pos = self.at.setdefault(t, [])
                    pos.append(r.at)
                    del pos[:-self.votes.p.window]
                after = self.votes.add(t, r, dist)
                if after != before:
                    notes.append(f'tile {t}: {describe(after, self.roller_at(t))}'
                                 + (f' ({r.why})' if after is not None else ''))
        return notes

    def get(self, tile):
        return self.votes.get(tile)

    def roller_at(self, tile) -> Optional[float]:
        """Return a roller tile's pipe position (0-1 across it, the median verdict) or None."""
        k = self.votes.get(tile)
        pos = self.at.get(tile)
        if k is None or k[0] != 'roller' or not pos:
            return None
        return float(np.median(pos))

    @property
    def kinds(self):
        return dict(self.votes.kinds)

    @property
    def rollers(self):
        """Return {tile: pipe position} of the tiles voted 'roller' (roller_detect)."""
        out = {}
        for t, k in self.votes.kinds.items():
            if k and k[0] == 'roller':
                at = self.roller_at(t)
                if at is not None:
                    out[t] = at
        return out


def describe(k, at: Optional[float] = None) -> str:
    if k is None:
        return 'module kind unknown'
    kind, slots = k
    if kind == 'roller':
        return f'roller, axis {slots}' + (f', at {at:.2f}' if at is not None else '')
    return f'ladder, slots along {slots}' if kind == 'ladder' else kind


def roller_case(axis: Optional[str], heading: int) -> Optional[str]:
    """
    Tell how a route entering a roller in grid `heading` meets its pipe (as ladder_case).

    'C' across the pipe (the way over it), 'D' along it (in through a bracket's side). None if
    the axis is not known. The pipe's axis plays the ladder's slots: the same cases.
    """
    return ladder_case(axis, heading)
