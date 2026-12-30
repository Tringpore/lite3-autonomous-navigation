"""Find steps up, steps down, walls and blind spots in a corridor ahead of the robot.

Pure numpy (no ROS imports), so it can be tested anywhere.

Input: a 2.5D elevation map as an array `height[ix, iy]` (metres, NaN = unknown) whose element
[0, 0] is world cell `origin` (cells are `res` metres, cell i covers [i*res, (i+1)*res)), the same
layout as lite3_elevation_mapper's ElevationGrid. Plus the robot pose (x, y, yaw) in that map, and
optionally each cell's height std-dev: cells that are too uncertain (or stale, see Config.max_std)
are treated as unknown.

How it works:
  1. Sample the map along `n_slices` lines straight ahead of the robot, spread across the
     corridor (the robot's width), every `sample` metres from `x_min` to `x_max`.
  2. Merge them into one height profile: at each distance, the median of the slices that see it.
  3. Walk the profile outwards. The first flat stretch is the ground the robot is about to step
     on. Every time the height changes by more than `step_min` and settles on a new flat level,
     that is an edge; its height is new level minus old level. Heights are always measured
     between neighbouring levels, never as absolute map heights, so a slow drift or jump in the
     odometry height affects them little.
  4. Unknown cells: short holes are skipped. A long hole followed by data counts as an edge at
     the start of the hole (conservative: it could be a drop hidden behind an edge). A hole that
     runs to the end of the corridor is reported as 'unknown' at its start: NEVER assume it's flat.
  0. First, a rough angle: the first edge on each line of a wider strip, robust line fit. If the
     edges look turned by 3-45 deg, the corridor is turned to face them squarely, so steps 1-5 run
     along the stairs' normal and distances are square to the edges (the corridor straight ahead
     of a turned robot crosses the edges at a slant and drifts off the side of the stairs).
  5. The edges' angle (for a step up/down ahead): find the step edges again on each line of a
     wider strip, keep only those matching the centre's edges, and fit their slope robustly.
"""
import math
from dataclasses import asdict, dataclass, field, replace

import numpy as np

UP, DOWN, WALL, DROP, UNKNOWN = 'up', 'down', 'wall', 'drop', 'unknown'


@dataclass
class Config:
    x_min: float = 0.25          # m ahead of base_link where the corridor starts
    x_max: float = 2.0           # ... and ends
    sample: float = 0.02         # m between samples along the corridor
    half_width: float = 0.15     # m either side of the centre line (robot ~0.3 m wide)
    n_slices: int = 7            # lines across the corridor
    min_known_frac: float = 0.4  # share of slices that must see a distance to trust it
    step_min: float = 0.04       # m; smaller height changes count as the same level
    max_step: float = 0.22       # m; bigger rises are walls, bigger falls are drops
    level_tol: float = 0.025     # m; samples within this of each other form a flat level
    level_len: float = 0.06      # m of flat profile needed to accept a new level
    max_riser: float = 0.10      # m; the height may take up to this long to reach a new level
    gap_bridge: float = 0.06     # m; unknown holes up to this long are ignored
    level_window: float = 0.15   # m of each level used to measure its height, once edges are found
    max_std: float = 0.02        # m; cells less sure than this count as unknown. Cells nobody has
                                 # seen for a while grow uncertain (the mapper's process_noise), so
                                 # this also drops stale memory: with the mapper's defaults a cell
                                 # passes ~2 cm about 3-4 s after it was last seen. <= 0 = off.
    angle_half_width: float = 0.35  # m; the edge angle is fitted across this wider strip
    angle_slices: int = 15
    align_min_deg: float = 3.0      # if the stairs look turned by more than this (and less than
    align_max_deg: float = 45.0     # this), turn the corridor to face them squarely before measuring
    body_height: float = 0.345      # m, base_link above the ground the robot stands on (normal
                                    # standing, measured on 4 bags: 0.334-0.354). 0 = check off
    hidden_step_tol: float = 0.07   # m; first visible ground this far from (base z - body_height)
                                    # = a step hidden between the robot and what the camera sees
    body_check_max_pitch: float = 5.0  # deg; only trust base z - body_height while the body is this
                                       # level (pitching the body moves base_link: 27 Oct, -14 deg
                                       # pitch on top gave a false 'hidden -9 cm')
    max_near_blind: float = 0.65    # m; if nothing is seen closer than this, report 'unknown' right
                                    # in front (the camera normally sees the ground from ~0.45-0.57 m)
    frame_min: float = 0.45         # m above the ground in front: the stairs' side frames (lab stairs:
                                    # 0.5-0.6 m tall, inner faces ~0.9 m apart; treads only up to 0.38)
    frame_search: float = 1.2       # m either side of the centre line to look for them
    frame_rows: tuple = (0.1, 0.7)  # m past the first riser: the rows across the stairs that are read
    frame_need: int = 3             # rows that must see a frame on each side


@dataclass
class Edge:
    kind: str            # up / down / wall / drop / unknown
    distance: float      # m ahead of base_link, on the centre line
    height: float        # m, level after minus level before (NaN for 'unknown')
    level_before: float  # map heights of the two levels (m)
    level_after: float
    via_gap: bool = False  # True if the edge was placed at the start of an unknown hole


@dataclass
class Detection:
    edges: list = field(default_factory=list)  # nearest first; stops after a wall/drop/unknown
    ground: float = math.nan       # height of the level right in front of the robot
    seen_from: float = math.nan    # first distance with data
    seen_to: float = math.nan      # last distance with data
    yaw_to_square_deg: float = math.nan  # turn by this (+ = left) to face the step edges squarely
    angle_slices: int = 0          # how many edge points the angle fit used
    corridor_turn_deg: float = 0.0  # the corridor was turned by this to face the edges squarely, so
                                    # distances are measured square to the edges, not along the robot
    ground_from_body: float = math.nan  # base z - body_height: the ground under the robot's feet
    frame_left: float = math.nan   # m (+ = left of the centre line): inner face of the stairs' left
    frame_right: float = math.nan  # and right side frames, read across the steps (NaN = not seen)
    stairs_centre: float = math.nan  # m: where the stairs' middle is, across the robot (+ = to its
                                     # left). Only trust it when the robot is square (|yaw_to_square| < 3)
    stairs_width: float = math.nan   # m between the frames

    @property
    def first(self):
        return self.edges[0] if self.edges else None

    def to_dict(self):
        """Plain dict for JSON, with NaN (unknown) turned into None/null at every level."""
        def clean(v):
            if isinstance(v, float) and math.isnan(v):
                return None
            if isinstance(v, dict):
                return {k: clean(x) for k, x in v.items()}
            if isinstance(v, list):
                return [clean(x) for x in v]
            return v
        return clean(asdict(self))


def sample_map(height, origin, res, xs, ys):
    """Heights at world points (nearest cell); NaN outside the map or unknown."""
    ix = np.floor(xs / res).astype(np.int64) - origin[0]
    iy = np.floor(ys / res).astype(np.int64) - origin[1]
    inside = (ix >= 0) & (ix < height.shape[0]) & (iy >= 0) & (iy < height.shape[1])
    out = np.full(xs.shape, np.nan)
    out[inside] = height[ix[inside], iy[inside]]
    return out


def corridor(height, origin, res, pose, cfg):
    """(distances ahead, per-slice heights [slice, distance], slice offsets)."""
    x0, y0, yaw = pose
    ahead = np.arange(cfg.x_min, cfg.x_max + 1e-9, cfg.sample)
    side = np.linspace(-cfg.half_width, cfg.half_width, cfg.n_slices)
    A, S = np.meshgrid(ahead, side)  # [slice, distance], robot frame
    c, s = math.cos(yaw), math.sin(yaw)
    wx, wy = x0 + c * A - s * S, y0 + s * A + c * S
    return ahead, sample_map(height, origin, res, wx, wy), side


def side_frames(height, origin, res, pose, first_dist, ground, cfg):
    """The stairs' side frames, from rows across the steps just past the first riser, read in the
    ROBOT's frame (pose = the robot's own heading). On each row a frame's inner face is the first
    point out from the centre line where the map is frame_min above the ground for two samples in a
    row (lab stairs: frames 0.5-0.6 m tall, faces ~0.9 m apart; single rows are noisy by ~5 cm).
    Returns (left, right): the median face positions (m, + = left of the robot's centre line); NaN
    if a frame is seen on fewer than frame_need rows.

    **Only meaningful when the robot is square to the stairs** (within ~3 deg): the rows run along
    the robot's heading, so a turned robot shifts the reading by (distance x angle), ~10 cm per 5
    deg at 1 m. 27 Oct: square robot (`climb_teleop`, within 1.5 deg) -> centre -0.5..-6 cm, steady;
    robot turned 5-9 deg (`still_01`) -> 0..17 cm. (Fitting a line along each frame was tried and was
    worse: over 0.6 m of noisy faces its direction wobbled +-5 deg.) So: square up first."""
    x0, y0, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    out = ([], [])
    ys = np.arange(cfg.sample, cfg.frame_search + 1e-9, cfg.sample)
    for d in np.arange(first_dist + cfg.frame_rows[0], first_dist + cfg.frame_rows[1] + 1e-9, 0.1):
        for k, sign in enumerate((1.0, -1.0)):
            S = sign * ys
            h = sample_map(height, origin, res, x0 + c * d - s * S, y0 + s * d + c * S)
            tall = np.isfinite(h) & (h - ground >= cfg.frame_min)
            hit = np.where(tall[:-1] & tall[1:])[0]
            if len(hit):
                out[k].append(S[hit[0]])
    return tuple(float(np.median(v)) if len(v) >= cfg.frame_need else math.nan for v in out)


def merge(slices, cfg):
    known = np.isfinite(slices)
    enough = known.sum(axis=0) >= max(1, math.ceil(cfg.min_known_frac * slices.shape[0]))
    prof = np.full(slices.shape[1], np.nan)
    if enough.any():
        prof[enough] = np.nanmedian(slices[:, enough], axis=0)
    return prof


def _classify(dh, cfg):
    if dh >= cfg.max_step:
        return WALL
    if dh >= cfg.step_min:
        return UP
    if dh <= -cfg.max_step:
        return DROP
    return DOWN


def _flat_run(prof, start, k, tol):
    """Median of prof[start:start+k] if all known and within tol of each other, else None."""
    run = prof[start:start + k]
    if len(run) < k or not np.all(np.isfinite(run)) or run.max() - run.min() > tol:
        return None
    return float(np.median(run))


def find_edges(xs, prof, cfg, max_edges=10):
    """Walk the profile outwards. Returns (edges, ground level, first known x, last known x)."""
    n = len(prof)
    k = max(2, int(round(cfg.level_len / cfg.sample)))
    known = np.flatnonzero(np.isfinite(prof))
    if len(known) == 0:
        return [Edge(UNKNOWN, float(xs[0]), math.nan, math.nan, math.nan)], math.nan, math.nan, math.nan
    seen_from, seen_to = float(xs[known[0]]), float(xs[known[-1]])

    # Ground: the first flat stretch.
    i = known[0]
    level = None
    while i < n and level is None:
        level = _flat_run(prof, i, k, cfg.level_tol)
        i += 1
    if level is None:
        return [Edge(UNKNOWN, seen_from, math.nan, math.nan, math.nan)], math.nan, seen_from, seen_to
    ground = level
    i += k - 1
    recent = [level]
    edges = []
    max_riser = int(round(cfg.max_riser / cfg.sample))
    gap_bridge = int(round(cfg.gap_bridge / cfg.sample))

    while i < n and len(edges) < max_edges:
        if not np.isfinite(prof[i]):
            g = i
            while g < n and not np.isfinite(prof[g]):
                g += 1
            if g - i <= gap_bridge:
                i = g
                continue
            if g >= n:  # blind from here on: could be anything, e.g. the drop behind a top step
                edges.append(Edge(UNKNOWN, float(xs[i]), math.nan, level, math.nan, True))
                break
            new = None
            j = g
            while j < min(n, g + max_riser) and new is None:
                new = _flat_run(prof, j, k, cfg.level_tol)
                j += 1
            if new is None or abs(new - level) < cfg.step_min:
                i = g
                continue
            dh = new - level
            edges.append(Edge(_classify(dh, cfg), float(xs[i]), dh, level, new, True))
            level, recent, i = new, [new], j + k - 1
            if edges[-1].kind in (WALL, DROP):
                break
            continue

        if abs(prof[i] - level) < cfg.step_min:   # still on the same level: let it follow slowly
            recent.append(float(prof[i]))
            level = float(np.median(recent[-k:]))
            i += 1
            continue

        # The height left the level: does it settle on a new one within max_riser?
        new, j = None, i
        while j < min(n, i + max_riser) and new is None:
            cand = _flat_run(prof, j, k, cfg.level_tol)
            if cand is not None and abs(cand - level) >= cfg.step_min:
                new = cand
            j += 1
        if new is None:          # a spike or a slope, not a step: skip this sample
            i += 1
            continue
        j -= 1                   # start of the new level
        dh = new - level
        # Edge position: where the profile crosses halfway between the two levels.
        mid = level + dh / 2
        x_edge = float(xs[j])
        for c in range(i, j + 1):
            if np.isfinite(prof[c]) and (prof[c] - mid) * dh >= 0:
                p = c - 1
                if p >= 0 and np.isfinite(prof[p]) and prof[c] != prof[p]:
                    t = (mid - prof[p]) / (prof[c] - prof[p])
                    x_edge = float(xs[p] + t * (xs[c] - xs[p]))
                else:
                    x_edge = float(xs[c])
                break
        edges.append(Edge(_classify(dh, cfg), x_edge, dh, level, new))
        level, recent, i = new, [new], j + k
        if edges[-1].kind in (WALL, DROP):
            break
    return edges, ground, seen_from, seen_to


def refine_levels(xs, prof, edges, cfg):
    """Re-measure each edge's two levels over up to level_window of profile on each side (the
    edge search only looks at a few samples), staying 4 cm clear of the edges themselves."""
    bounds = [e.distance for e in edges]
    for i, e in enumerate(edges):
        if e.kind == UNKNOWN or e.via_gap:
            continue
        lo = bounds[i - 1] + 0.04 if i > 0 else -np.inf
        before = (xs < e.distance - 0.04) & (xs > max(lo, e.distance - 0.04 - cfg.level_window))
        hi = bounds[i + 1] - 0.04 if i + 1 < len(bounds) else np.inf
        after = (xs > e.distance + 0.04) & (xs < min(hi, e.distance + 0.04 + cfg.level_window))
        b, a = prof[before & np.isfinite(prof)], prof[after & np.isfinite(prof)]
        if len(b) >= 2 and len(a) >= 2:
            e.level_before, e.level_after = float(np.median(b)), float(np.median(a))
            e.height = e.level_after - e.level_before


def edge_angle(height, origin, res, pose, edges, cfg):
    """Angle of the edges ahead, from a wider strip of lines.

    Each centre-line step edge (up to 3; a staircase's edges are parallel) is looked for on every
    line; a line's edge only counts if it has the same kind, lies within 10 cm and has a height
    within 4 cm of the centre's, so side frames and handrails (much taller "edges") drop out.
    The slope is the median of all pairwise slopes within each edge (Theil-Sen), pooled over the
    edges. Returns (yaw to square up in degrees, number of edge points used)."""
    wide = replace(cfg, half_width=cfg.angle_half_width, n_slices=cfg.angle_slices)
    xs, slices, side = corridor(height, origin, res, pose, wide)
    targets = [e for e in edges[:3] if e.kind in (UP, DOWN) and not e.via_gap]
    found = [[] for _ in targets]
    for row, y in zip(slices, side):
        row_edges, _, _, _ = find_edges(xs, row, cfg)
        for t, target in enumerate(targets):
            for e in row_edges:
                if (e.kind == target.kind and abs(e.distance - target.distance) < 0.10
                        and abs(e.height - target.height) < 0.04):
                    found[t].append((y, e.distance))
                    break
    slopes, used = [], 0
    for pts in found:
        if len(pts) < 3:
            continue
        y, x = np.array(pts).T
        i, j = np.triu_indices(len(y), 1)
        slopes.append((x[j] - x[i]) / (y[j] - y[i]))
        used += len(pts)
    if used < 4:
        return math.nan, used
    b = float(np.median(np.concatenate(slopes)))
    # Edge line x = a + b*y; its normal is (1, -b). Turning by atan2(-b, 1) faces it squarely.
    return math.degrees(math.atan2(-b, 1.0)), used


def rough_angle(height, origin, res, pose, cfg):
    """How turned the edges ahead look, without needing a clean centre profile (which falls apart
    when the robot is turned: its straight-ahead corridor crosses the edges at a slant and drifts
    off the side of the stairs). Takes the first step edge on each line of the wide strip and fits
    a line through them, ignoring points more than 4 cm off it. Returns (yaw deg, points used)."""
    wide = replace(cfg, half_width=cfg.angle_half_width, n_slices=cfg.angle_slices)
    xs, slices, side = corridor(height, origin, res, pose, wide)
    pts = []
    for row, y in zip(slices, side):
        for e in find_edges(xs, row, cfg, max_edges=3)[0]:
            if e.kind in (UP, DOWN) and not e.via_gap:
                pts.append((y, e.distance))
                break
    if len(pts) < 5:
        return math.nan, len(pts)
    y, x = np.array(pts).T

    def theil_sen(y, x):
        i, j = np.triu_indices(len(y), 1)
        b = float(np.median((x[j] - x[i]) / (y[j] - y[i])))
        return float(np.median(x - b * y)), b
    a, b = theil_sen(y, x)
    inliers = np.abs(x - (a + b * y)) < 0.04   # lines that caught a different riser drop out
    if inliers.sum() < 5:
        return math.nan, int(inliers.sum())
    a, b = theil_sen(y[inliers], x[inliers])
    return math.degrees(math.atan2(-b, 1.0)), int(inliers.sum())


def detect(height, origin, res, pose, cfg=None, std=None):
    """Run the whole detector. pose = (x, y, yaw[, z[, pitch_deg]]) of base_link in the map frame
    (with z, a step hidden right in front can be noticed while the body is level, see
    Config.body_height). std: optional
    per-cell height std-dev (sqrt of the mapper's 'variance' layer), same shape as height."""
    cfg = cfg or Config()
    if std is not None and cfg.max_std > 0:
        height = np.where(std <= cfg.max_std, height, np.nan)
    # If the edges ahead are clearly turned, measure along their normal instead of straight ahead.
    turn, _ = rough_angle(height, origin, res, pose[:3], cfg)
    if not (math.isfinite(turn) and cfg.align_min_deg <= abs(turn) <= cfg.align_max_deg):
        turn = 0.0
    robot_yaw = pose[2]
    pose = (pose[0], pose[1], pose[2] + math.radians(turn)) + tuple(pose[3:])
    xs, slices, side = corridor(height, origin, res, pose[:3], cfg)
    prof = merge(slices, cfg)
    edges, ground, seen_from, seen_to = find_edges(xs, prof, cfg)
    refine_levels(xs, prof, edges, cfg)
    # Re-measuring over the whole treads can change an edge's height: re-label it, and if it shrank
    # below step_min it wasn't a step.
    for e in edges:
        if e.kind != UNKNOWN and not e.via_gap:
            e.kind = _classify(e.height, cfg)
    edges = [e for e in edges if e.kind == UNKNOWN or e.via_gap or abs(e.height) >= cfg.step_min]
    if edges and math.isfinite(edges[0].level_before):
        ground = edges[0].level_before

    # The first visible ground isn't necessarily the ground the robot stands on: the stretch right
    # in front can be hidden (camera blind zone, or behind an edge when looking down from the top).
    # Never let a hidden stretch count as flat.
    ground_from_body = math.nan
    level = len(pose) < 5 or abs(pose[4]) <= cfg.body_check_max_pitch
    if len(pose) > 3 and cfg.body_height > 0 and level:
        ground_from_body = pose[3] - cfg.body_height
    hidden = None
    if math.isfinite(ground_from_body) and math.isfinite(ground) \
            and abs(ground - ground_from_body) >= cfg.hidden_step_tol:
        dh = ground - ground_from_body
        hidden = Edge(_classify(dh, cfg), cfg.x_min, dh, ground_from_body, ground, True)
    elif not math.isfinite(seen_from) or seen_from > cfg.max_near_blind:
        hidden = Edge(UNKNOWN, cfg.x_min, math.nan, ground_from_body, math.nan, True)
    if hidden is not None:
        edges = [hidden] + edges
        ground = ground_from_body
    det = Detection(edges=edges, ground=ground, seen_from=seen_from, seen_to=seen_to,
                    corridor_turn_deg=turn, ground_from_body=ground_from_body)
    if edges and edges[0].kind in (UP, DOWN) and not edges[0].via_gap:
        rest, det.angle_slices = edge_angle(height, origin, res, pose[:3], edges, cfg)
        det.yaw_to_square_deg = turn + rest   # the corridor's own turn + what's left after it
    if edges and edges[0].kind == UP and not edges[0].via_gap and math.isfinite(edges[0].level_before):
        dist = edges[0].distance * math.cos(math.radians(turn))   # ahead of the robot itself
        det.frame_left, det.frame_right = side_frames(
            height, origin, res, (pose[0], pose[1], robot_yaw), dist, edges[0].level_before, cfg)
        if math.isfinite(det.frame_left) and math.isfinite(det.frame_right):
            det.stairs_centre = (det.frame_left + det.frame_right) / 2
            det.stairs_width = det.frame_left - det.frame_right
    return det


def describe(det):
    """One line of plain text, e.g. for logs."""
    if not det.edges:
        return f'flat ahead (seen {det.seen_from:.2f}-{det.seen_to:.2f} m)'
    parts = []
    for e in det.edges:
        hidden_front = e.via_gap and e.distance <= det.seen_from and math.isfinite(det.seen_from) \
            and e is det.edges[0] and e.level_before == det.ground_from_body
        if e.kind == UNKNOWN:
            parts.append(f'unknown from {e.distance:.2f} m'
                         + (f' (nothing seen closer than {det.seen_from:.2f} m)' if hidden_front else ''))
        elif hidden_front:
            parts.append(f'{e.kind} {100 * e.height:+.1f} cm HIDDEN somewhere before {det.seen_from:.2f} m')
        else:
            parts.append(f'{e.kind} {100 * e.height:+.1f} cm at {e.distance:.2f} m'
                         + (' (behind a blind spot)' if e.via_gap else ''))
    s = '; '.join(parts)
    if math.isfinite(det.yaw_to_square_deg):
        s += f' | square up: turn {det.yaw_to_square_deg:+.1f} deg ({det.angle_slices} pts)'
    if det.corridor_turn_deg:
        s += f' [measured square to the edges, corridor turned {det.corridor_turn_deg:+.0f} deg]'
    return s
