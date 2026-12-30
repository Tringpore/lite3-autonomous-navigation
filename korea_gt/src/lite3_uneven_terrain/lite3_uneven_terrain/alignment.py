"""
Choose where to enter the uneven patch and drive to that pose.

Entry planning, step by step:
  1. Edge direction. Across the travel corridor, take the nearest region cell
     in each lateral bin: that is the contour the front feet will meet first.
     Fit a straight line through it (two-point RANSAC, then least squares on the inliers).
     The robot will face along the line normal ('squarely'), so both front
     feet meet the terrain at about the same time. Small angles are snapped
     to the travel heading, large ones are clamped, and a contour that is not
     line-like falls back to the travel heading.
  2. Lane choice. Candidate lanes are slid along the edge, +- lateral_search
     around the module centre (the middle of the region across the lane).
     Along each foot track (left and right, strip_half_width wide) the
     mapper's elevation is sampled over lane_depth past the edge, and scored:
         entry   worst |height - current foot height| in the first entry_depth
                 ('the cells closest to where the feet are now')
         lane    worst step between neighbouring samples along the track
         unknown share of unmapped samples
         offset  distance from the module centre
     The H-Step gait does not plan footholds, so matching only the first row
     would help one step; the whole-lane term is what keeps the feet off the
     tallest blocks. Lanes whose body corridor touches obstacle cells (walls)
     are rejected; lanes passing within clearance_soft of one pay for it (an
     inflation cost, as in dddmr_navigation's perception layer), so the robot
     keeps to the middle of a walled module. If the best lane does not beat the centre lane by
     centre_margin, the centre is used (the ladder frame, where every offset
     is the same, always gets the centre).
  3. The staging pose puts the front feet `standoff` metres before the local
     detected edge, facing it. The detected edge is up to one map cell before
     the real edge (see terrain_classifier), so the real gap is slightly larger.
"""

from dataclasses import dataclass
import math
from typing import Optional, Tuple
import warnings

import numpy as np

from .common import Cmd, TerrainClass
from .geometry import perp, wrap_angle
from .map_input import GridGeometry
from .params import AlignParams, RobotParams
from .terrain_classifier import region_points, TerrainAnalysis


@dataclass
class EntryPlan:
    staging_xy: Tuple[float, float]
    heading: float                     # yaw to face into the terrain
    entry_xy: Tuple[float, float]      # point on the local edge
    normal: Tuple[float, float]        # unit, from the terrain toward the robot
    entry_step_height: float           # worst first step vs the current foot height
    lateral_offset: float              # sideways shift from where the robot would arrive
    edge_quality: str                  # 'line', 'snapped' or 'fallback'
    edge_angle_deg: float              # edge normal vs travel direction
    feasible: bool                     # body corridor free of obstacles
    label: int
    lane: str = 'centre'               # 'lane' (scored best) or 'centre' (fallback)
    lane_worst_step: float = 0.0       # worst step along the chosen foot tracks
    lane_cost: float = 0.0
    centre_offset: float = 0.0         # chosen lane vs module centre, along the edge

    def describe(self) -> str:
        return (f'staging=({self.staging_xy[0]:+.3f}, {self.staging_xy[1]:+.3f}) '
                f'heading={math.degrees(self.heading):+.1f}deg '
                f'entry_step={self.entry_step_height:.3f}m '
                f'lane={self.lane}({self.centre_offset:+.3f}m from centre, worst step '
                f'{self.lane_worst_step:.3f}m) shift={self.lateral_offset:+.3f}m '
                f'edge={self.edge_quality}({self.edge_angle_deg:+.1f}deg) '
                f'feasible={self.feasible}')


@dataclass
class EdgeEstimate:
    anchor: np.ndarray        # point on the edge line, in line with the hit
    facing: np.ndarray        # unit vector pointing into the terrain
    quality: str
    angle_deg: float


def _ransac_inliers(lat: np.ndarray, s: np.ndarray, tol: float) -> np.ndarray:
    """
    Exhaustive two-point RANSAC (few points, so try every pair).

    Keeps the largest set of contour samples on one straight line, so a
    corner or a side edge of the patch does not bend the front edge fit.
    """
    best, best_err = None, math.inf
    n = len(lat)
    for i in range(n):
        for j in range(i + 1, n):
            if abs(lat[j] - lat[i]) < 1e-9:
                continue
            k = (s[j] - s[i]) / (lat[j] - lat[i])
            r = np.abs(s - (s[i] + k * (lat - lat[i])))
            inl = r <= tol
            err = float(r[inl].sum())
            better = best is None or inl.sum() > best.sum()
            tie = best is not None and inl.sum() == best.sum() and err < best_err
            if better or tie:
                best, best_err = inl, err
    return best if best is not None else np.ones(n, dtype=bool)


def estimate_edge(pts: np.ndarray, hit, travel_dir, resolution: float,
                  ap: AlignParams) -> EdgeEstimate:
    """Fit the near contour of a region, seen along travel_dir."""
    d = np.asarray(travel_dir, dtype=float)
    d = d / np.linalg.norm(d)
    p = perp(d)
    hit = np.asarray(hit, dtype=float)
    fallback = EdgeEstimate(hit.copy(), d.copy(), 'fallback', 0.0)
    rel = pts - hit
    s = rel @ d
    lat = rel @ p
    sel = (np.abs(lat) <= ap.edge_radius) & (s >= -ap.edge_radius) & (s <= ap.edge_radius)
    if sel.sum() < 4:
        return fallback
    bin_w = resolution
    bins = np.floor(lat[sel] / bin_w).astype(int)
    s_sel, l_sel = s[sel], lat[sel]
    cl, cs = [], []
    for b in np.unique(bins):
        m = bins == b
        k = int(np.argmin(s_sel[m]))
        cl.append(l_sel[m][k])
        cs.append(s_sel[m][k])
    cl, cs = np.array(cl), np.array(cs)
    if len(cl) < ap.min_edge_bins or np.ptp(cl) < 4.0 * resolution:
        return fallback
    inl = _ransac_inliers(cl, cs, tol=1.0 * resolution)
    if inl.sum() < ap.min_edge_bins:
        inl = np.ones(len(cl), dtype=bool)
    slope, icpt = np.polyfit(cl[inl], cs[inl], 1)
    resid = cs[inl] - (slope * cl[inl] + icpt)
    if float(np.std(resid)) > ap.max_edge_residual:
        return fallback
    angle = math.degrees(math.atan(slope))
    if abs(angle) > 45.0:
        # The fit found a side of the patch; the perpendicular side is squarer.
        angle -= math.copysign(90.0, angle)
    anchor = hit + icpt * d
    if abs(angle) < ap.snap_angle_deg:
        return EdgeEstimate(anchor, d.copy(), 'snapped', angle)
    angle_c = max(-ap.max_edge_angle_deg, min(ap.max_edge_angle_deg, angle))
    facing = d - math.tan(math.radians(angle_c)) * p
    facing = facing / np.linalg.norm(facing)
    quality = 'line' if angle_c == angle else 'clamped'
    return EdgeEstimate(anchor, facing, quality, angle)


def raised_points(analysis: TerrainAnalysis, geom: GridGeometry, center, radius: float,
                  min_height: float) -> np.ndarray:
    """Centres of known cells higher than floor + min_height near center."""
    r_cells = int(np.ceil(radius / geom.resolution))
    cx, cy, _ = geom.world_to_index(np.asarray(center, dtype=float))
    x0, x1 = max(int(cx) - r_cells, 0), min(int(cx) + r_cells + 1, geom.n)
    y0, y1 = max(int(cy) - r_cells, 0), min(int(cy) + r_cells + 1, geom.n)
    if x0 >= x1 or y0 >= y1:
        return np.zeros((0, 2))
    e = analysis.features.elev[x0:x1, y0:y1]
    with np.errstate(invalid='ignore'):
        mask = ~np.isnan(e) & (e - analysis.ground_ref > min_height)
    idx = np.argwhere(mask)
    if len(idx) == 0:
        return np.zeros((0, 2))
    pts = geom.index_to_world(idx[:, 0] + x0, idx[:, 1] + y0)
    return pts[np.linalg.norm(pts - np.asarray(center, dtype=float), axis=1) <= radius]


def _track_profile(raw: np.ndarray, geom: GridGeometry, start, facing, tangent,
                   lat: float, length: float, half: float) -> np.ndarray:
    """Highest known height across a foot track, sampled every half cell along it."""
    step = geom.resolution / 2.0
    s_vals = np.arange(0.0, length + 1e-9, step)
    l_vals = np.array([lat - half, lat, lat + half])
    pts = (np.asarray(start)[None, None, :]
           + s_vals[:, None, None] * facing[None, None, :]
           + l_vals[None, :, None] * tangent[None, None, :])
    ix, iy, ok = geom.world_to_index(pts)
    vals = np.full(ix.shape, np.nan)
    vals[ok] = raw[ix[ok], iy[ok]]
    with np.errstate(invalid='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        return np.nanmax(vals, axis=1)


def _score_track(prof: np.ndarray, n_entry: int, foot_z: float) -> Tuple[float, float, float]:
    """(entry, worst step, unknown share) of one track profile."""
    known = ~np.isnan(prof)
    unknown = 1.0 - float(known.mean()) if len(prof) else 1.0
    head = prof[:n_entry]
    head = head[~np.isnan(head)]
    entry = float(np.abs(head - foot_z).max()) if len(head) else 0.0
    vals = prof[known]
    worst = float(np.abs(np.diff(vals)).max()) if len(vals) > 1 else 0.0
    return entry, worst, unknown


def plan_entry(analysis: TerrainAnalysis, geom: GridGeometry, label: int,
               hit_xy, robot_xy, travel_dir, rp: RobotParams,
               ap: AlignParams, foot_z: Optional[float] = None,
               prefer_xy=None) -> Optional[EntryPlan]:
    """
    Entry plan for region `label`, first hit at hit_xy. foot_z: current foot height.

    prefer_xy: entry point of the plan already locked. The lane nearest to it
    gets lane_hysteresis off its cost, so near-equal lanes do not flip-flop.

    None if the region has no cells or no candidate lane meets it.
    """
    pts, _ = region_points(analysis, geom, label)
    if len(pts) == 0:
        return None
    robot = np.asarray(robot_xy, dtype=float)
    foot_z = analysis.ground_ref if foot_z is None else float(foot_z)
    raw = analysis.features.raw if analysis.features.raw is not None else analysis.features.elev

    # 1. Edge direction and the heading that faces it squarely. The contour
    #    uses every raised cell (lower threshold than 'uneven'), so a low base
    #    board or lip defines the patch outline even where it is not uneven.
    raised = raised_points(analysis, geom, hit_xy, 1.5 * ap.edge_radius,
                           ap.edge_detect_height)
    edge = estimate_edge(raised if len(raised) >= 4 else pts, hit_xy, travel_dir,
                         geom.resolution, ap)
    facing = edge.facing
    lh = getattr(ap, 'line_heading', None)
    if getattr(ap, 'line_xy', None) is not None and lh is not None:
        fl = np.array([math.cos(lh), math.sin(lh)])
        ang = math.degrees(math.atan2(float(np.cross(fl, facing)), float(fl @ facing)))
        if abs(ang) <= getattr(ap, 'line_snap_deg', 12.0):
            facing = fl                      # along the tile line, not squared to the edge
    normal = -facing
    anchor = edge.anchor
    tangent = perp(facing)
    heading = math.atan2(facing[1], facing[0])

    # 2. Module centre across the lane: middle of the region's cells within
    #    lane_depth past the edge, and within max_shift of the robot's own line:
    #    back-to-back modules can be one region far wider than the corridor
    #    (the L-shaped course of the manual_1 bag: 2.7 m across), and its middle
    #    can be behind a wall.
    rel = pts - anchor
    s_all, lat_all = rel @ facing, rel @ tangent
    half_track = rp.foot_y
    robot_off = float((robot - anchor) @ tangent)
    reach = np.abs(lat_all - robot_off) <= ap.max_shift + half_track + ap.strip_half_width
    if not reach.any():
        reach = np.ones(len(lat_all), dtype=bool)
    s0 = float(s_all[reach].min())
    near = reach & (s_all >= s0 - 1e-9) & (s_all <= s0 + ap.lane_depth)
    centre = 0.5 * (float(lat_all[near].min()) + float(lat_all[near].max()))
    # The lane the lateral term and centre_margin aim at: the module's middle, moved by
    # lane_bias towards the side the plan turns to next, never closer than a foot track to
    # the module's side.
    lo, hi = float(lat_all[near].min()) + half_track, float(lat_all[near].max()) - half_track
    target = centre + ap.lane_bias if lo <= hi else centre
    target = min(max(target, lo), hi) if lo <= hi else centre

    obst_idx = np.argwhere(analysis.classes == TerrainClass.OBSTACLE)
    obst_pts = (geom.index_to_world(obst_idx[:, 0], obst_idx[:, 1])
                if len(obst_idx) else np.zeros((0, 2)))
    k = int(round(ap.lateral_search / geom.resolution))
    offsets = centre + geom.resolution * np.arange(-k, k + 1)
    aim = centre
    if getattr(ap, 'line_xy', None) is not None:
        # the tile's centre line (the tile executor's centre lane), whatever the module's
        # middle reads
        line = float((np.asarray(ap.line_xy, dtype=float) - anchor) @ tangent)
        offsets = np.array([line])
        aim = line
    offsets = offsets[np.abs(offsets - robot_off) <= ap.max_shift + 1e-9]
    if len(offsets) == 0:
        offsets = np.array([robot_off + max(-ap.max_shift, min(ap.max_shift,
                                                               aim - robot_off))])
    n_entry = max(1, int(round(ap.entry_depth / (geom.resolution / 2.0))) + 1)

    cands = []
    for off in offsets:
        c = anchor + off * tangent
        lane = np.abs(lat_all - off) <= half_track + ap.strip_half_width
        if not lane.any():
            continue
        s_edge = float(s_all[lane].min())
        edge_pt = c + facing * s_edge
        # Score and clear the lane only as deep as the module is along it: a wall
        # right behind a short module (the ladder in the manual_1 bag) is not in
        # the way of crossing it.
        depth = min(ap.lane_depth, float(s_all[lane].max()) - s_edge)
        scores = [_score_track(_track_profile(raw, geom, edge_pt, facing, tangent,
                                              side * half_track, depth,
                                              ap.strip_half_width), n_entry, foot_z)
                  for side in (1.0, -1.0)]
        entry = max(sc[0] for sc in scores)
        worst = max(sc[1] for sc in scores)
        unknown = max(sc[2] for sc in scores)
        # Both foot tracks must meet the region, or the robot skirts its side.
        both_on = all((np.abs(lat_all[lane] - (off + side * half_track))
                       <= ap.strip_half_width + geom.resolution).any()
                      for side in (1.0, -1.0))
        staging = edge_pt - facing * (ap.standoff + rp.foot_x)
        span = {'back': rp.body_length / 2.0, 'forward': ap.standoff + rp.foot_x + depth}
        feasible = _corridor_free(obst_pts, staging, facing, tangent,
                                  half_width=rp.body_width / 2.0 + ap.body_clearance, **span)
        # Room beside the body over the approach and the entry (to entry_depth past the
        # edge): when no lane is clear over the whole module, the lanes with the most room
        # there come first, in steps of one cell (17 Nov C6: the start room's way out is a
        # 44 cm doorway between 42 cm posts, narrower than the corridor, so no lane was
        # 'feasible'; ranked by steps alone the lane ran 8 cm from a post, the robot shifted
        # 15 cm onto it, was blocked 0.20 m in and steered back to the middle).
        near = _corridor_margin(obst_pts, staging, facing, tangent, back=span['back'],
                                forward=ap.standoff + rp.foot_x + ap.entry_depth,
                                half_width=rp.body_width / 2.0)
        room = math.inf if feasible else math.floor(near / geom.resolution)
        gap = _corridor_clearance(obst_pts, staging, facing, tangent,
                                  half_width=rp.body_width / 2.0, **span)
        base = (ap.entry_weight * entry + ap.lane_weight * worst
                + ap.unknown_weight * unknown
                + ap.clearance_weight * max(0.0, ap.clearance_soft - gap))
        cost = base + (ap.bias_weight if ap.lane_bias else ap.lateral_weight) * abs(off - target)
        cands.append({'off': float(off), 'edge_pt': edge_pt, 'staging': staging,
                      'entry': entry, 'worst': worst, 'cost': cost, 'base': base,
                      'feasible': feasible, 'room': room, 'both_on': both_on})
    if not cands:
        return None
    if ap.lane_bias and not any(c['feasible'] for c in cands):
        # No lane is clear (a doorway narrower than the corridor): the bias towards the turn
        # side only pulls the robot further into the post. Aim at the middle instead (16 Nov
        # K4 rerun: feasible=False, staging 25 cm to the turn side, then 'blocked 1.29 m
        # before the target'; random courses seed 46).
        target = centre
        for c in cands:
            c['cost'] = c['base'] + ap.lateral_weight * abs(c['off'] - centre)
    if prefer_xy is not None:
        pref = float((np.asarray(prefer_xy, dtype=float) - anchor) @ tangent)
        keep = min(cands, key=lambda c: abs(c['off'] - pref))
        if abs(keep['off'] - pref) <= 1.5 * geom.resolution:
            keep['cost'] -= ap.lane_hysteresis
    rank = [(not c['feasible'], -c['room'], not c['both_on'], c['cost']) for c in cands]
    best = cands[min(range(len(cands)), key=lambda i: rank[i])]
    mid = min(cands, key=lambda c: abs(c['off'] - target))
    choice = 'lane'
    if (mid['feasible'] and mid['both_on']
            and mid['cost'] - best['cost'] < ap.centre_margin):
        best, choice = mid, 'centre'
    return EntryPlan(staging_xy=(float(best['staging'][0]), float(best['staging'][1])),
                     heading=heading,
                     entry_xy=(float(best['edge_pt'][0]), float(best['edge_pt'][1])),
                     normal=(float(normal[0]), float(normal[1])),
                     entry_step_height=float(best['entry']),
                     lateral_offset=float(best['off'] - robot_off),
                     edge_quality=edge.quality, edge_angle_deg=float(edge.angle_deg),
                     feasible=bool(best['feasible']), label=int(label),
                     lane=choice, lane_worst_step=float(best['worst']),
                     lane_cost=float(best['cost']), centre_offset=float(best['off'] - centre))


def _corridor_free(obst_pts: np.ndarray, origin, facing, tangent, back: float,
                   forward: float, half_width: float) -> bool:
    if len(obst_pts) == 0:
        return True
    rel = obst_pts - origin
    s = rel @ facing
    lat = rel @ tangent
    inside = (s >= -back) & (s <= forward) & (np.abs(lat) <= half_width)
    return not bool(inside.any())


def _corridor_margin(obst_pts: np.ndarray, origin, facing, tangent, back: float,
                     forward: float, half_width: float) -> float:
    """Signed sideways room from the body's sides to the nearest obstacle along the corridor."""
    if len(obst_pts) == 0:
        return math.inf
    rel = obst_pts - origin
    s = rel @ facing
    along = (s >= -back) & (s <= forward)
    if not along.any():
        return math.inf
    return float((np.abs(rel[along] @ tangent) - half_width).min())


def _corridor_clearance(obst_pts: np.ndarray, origin, facing, tangent, back: float,
                        forward: float, half_width: float) -> float:
    """Sideways gap between the body corridor's edges and the nearest obstacle beside it."""
    if len(obst_pts) == 0:
        return math.inf
    rel = obst_pts - origin
    s = rel @ facing
    lat = np.abs(rel @ tangent)
    along = (s >= -back) & (s <= forward)
    if not along.any():
        return math.inf
    return float(max(0.0, (lat[along] - half_width).min()))


@dataclass
class AlignError:
    ex: float        # target ahead of the robot (base frame), metres
    ey: float        # target to the left
    eyaw: float      # heading error, radians
    distance: float

    def within(self, pos_tol: float, yaw_tol_rad: float) -> bool:
        # Same per-axis tolerance the controller uses, so 'aligned' means stopped.
        axis_tol = pos_tol / math.sqrt(2.0)
        return (abs(self.ex) <= axis_tol and abs(self.ey) <= axis_tol
                and abs(self.eyaw) <= yaw_tol_rad)


def align_error(robot_xy, robot_yaw: float, plan: EntryPlan) -> AlignError:
    dx = plan.staging_xy[0] - robot_xy[0]
    dy = plan.staging_xy[1] - robot_xy[1]
    c, s = math.cos(robot_yaw), math.sin(robot_yaw)
    ex = c * dx + s * dy
    ey = -s * dx + c * dy
    return AlignError(ex=ex, ey=ey, eyaw=wrap_angle(plan.heading - robot_yaw),
                      distance=math.hypot(dx, dy))


def align_command(err: AlignError, ap: AlignParams) -> Cmd:
    """Holonomic P controller with a velocity floor to beat the gait deadband."""
    yaw_tol = math.radians(ap.yaw_tolerance_deg)
    # Above rotate_first_deg, turn on the spot first. (Scaling the linear command
    # down instead would push it under the gait deadband, where it does nothing.)
    rotate_first = abs(err.eyaw) > math.radians(ap.rotate_first_deg)

    def axis(e, kp, lim, floor, tol):
        if abs(e) <= tol:
            return 0.0
        v = kp * e
        v = math.copysign(max(abs(v), floor), v)
        return max(-lim, min(lim, v))

    # Per-axis tolerance so a diagonal error still converges.
    lin_tol = ap.pos_tolerance / math.sqrt(2.0)
    vx = 0.0 if rotate_first else axis(err.ex, ap.kp_lin, ap.max_vx, ap.min_lin_cmd, lin_tol)
    vy = 0.0 if rotate_first else axis(err.ey, ap.kp_lin, ap.max_vy, ap.min_lin_cmd, lin_tol)
    wz = axis(err.eyaw, ap.kp_yaw, ap.max_wz, ap.min_ang_cmd, yaw_tol)
    return Cmd(vx, vy, wz)
