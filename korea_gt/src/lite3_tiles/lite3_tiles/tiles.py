"""
The course as 1 x 1 m tiles: the tile grid and the tile map. Pure Python + numpy, no ROS.

Tile grid: the robot starts at a tile centre, facing along the tiles. That pose (x, y, yaw in
the map frame) is tile (0, 0); +i is ahead of it, +j to its left. Tile (i, j)'s centre is the
start pose moved by (i, j) tile sizes along those axes.

Tile map: for every tile in view, from the terrain node's class map (an OccupancyGrid in the
map / odom frame: -1 unknown, 0 flat, 60 uneven, 100 obstacle), what kind of tile it is
(flat / uneven / blocked / unknown) and, for each of its four edges, whether it is a wall,
an opening (a gap at least min_gap wide, e.g. a doorway) or unknown.

The tile the robot stands on is never re-classified: the sensors can't see under the body
and the map keeps old cells there (ladder_3, 6 Nov: flat floor read as uneven).
"""

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

UNKNOWN, FLAT, UNEVEN, OBSTACLE = -1, 0, 60, 100     # class map values (uneven_terrain_node)

KINDS = ('unknown', 'flat', 'uneven', 'blocked')
EDGE_STATES = ('unknown', 'open', 'wall')

# Edge directions in the tile frame: (du, dv) of the neighbour, name.
DIRS = ((1, 0, 'ahead'), (0, 1, 'left'), (-1, 0, 'behind'), (0, -1, 'right'))

Tile = Tuple[int, int]
EdgeKey = Tuple[Tile, Tile]       # the two tiles, sorted


@dataclass
class TileParams:
    size: float = 1.0               # m, the course's tiles
    sample: float = 0.04            # m between sample points (the class map's cell size)
    interior_margin: float = 0.12   # m left out along the tile's edges (walls stand there)
    min_known: float = 0.4          # share of the interior seen before the tile has a kind
    core: float = 0.25              # m: the tile's centre square (half side) the robot stands in
    blocked_share: float = 0.3      # obstacle share of the known centre square: blocked. Walls
    #                                 inside a tile (a 0.6 m passage, ladder_6) don't block it
    uneven_share: float = 0.06      # uneven share of the known free middle: uneven ...
    uneven_cells: int = 15          # ... or at least this many uneven samples
    # The uneven test leaves out this much along the edges (more than interior_margin). On
    # course 2 (11 Nov) a flat tile read as a module from two strips in its outer 20 cm: a
    # neighbouring ladder's edge, and the first ~15 cm the depth camera sees (always mapped
    # 3-7 cm high). A module fills its tile, so its middle 0.6 m still reads 90 %+ uneven.
    uneven_margin: float = 0.20
    # ... and leaves out uneven cells this close to an obstacle: the map draws a wall's foot
    # as an uneven fringe 4-12 cm deep (12 Nov, T10b: 12-17 cells along the far wall, the
    # flat tile ahead flickered flat / uneven around uneven_cells).
    wall_fringe: float = 0.12
    edge_band: float = 0.15         # m either side of an edge line searched for walls
    min_gap: float = 0.30           # m: a free run this long along an edge is an opening. The
    #                                 0.56 m doorway into the ladder maps 0.48 m wide at first
    #                                 and 0.36 m later (walls grow as they're seen from more
    #                                 angles, ladder_6), and the 0.37 m robot walked through it
    wall_share: float = 0.3         # share of an edge blocked (and no opening): a wall
    edge_min_known: float = 0.5     # share of an edge's samples seen before it has a state
    view_radius: float = 3.0        # m: tiles (centres) this close to the robot are updated
    # Head-on views (stairs, 13 Nov L1b): the step detector only recognises stairs square on,
    # so a module / blocked tile counts as faced along an axis once the robot has stood on the
    # tile next to it, facing it within face_max_deg, for face_s (3 views at ~1 Hz).
    face_max_deg: float = 25.0
    # A module next to the robot turns 'blocked' only after reading so for this long (14 Nov
    # L4v: after a 0.5 s odometry gap the ladder being stepped onto read blocked once and the
    # mission ended with 'nothing left to explore').
    block_hold_s: float = 3.0
    face_s: float = 2.0  # (was 3.5: /stairs_status runs at ~10 Hz, not ~1 Hz)
    # A wall beside a module only from this close (13 Nov L4b/L4c: from the start tile, 1.8 m
    # away across the ladder, the raised side of module (1, 1) read as a wall on its far seam,
    # open from close up in L1b / L4; the run ended at the start). Further: stays unknown.
    module_wall_radius: float = 1.3
    # ... solid walls (blocked share >= solid_share, not openings) from a little further: the
    # far end of the module right ahead, one tile away (course 2's ladder end wall, 1.5 m from
    # the start tile's centre; 14 Nov L5e: unseen, the plan went straight over the ladder and
    # turned on it). Solid only: replaying 80 robot bags (14 Nov), the real far walls read
    # 85-100 % blocked, the false ones (the blocks' raised far side (1, 1)-(1, 2), which the
    # robot then walked through in L1b, L4i, L4n, L4p, L5b) 31-77 %; the only solid false ones
    # came from runs whose odometry was lost. Openings keep module_wall_radius (L4w: a false
    # 'open' there at 1.5 m walked the robot into that wall).
    module_wall_radius_wall: float = 1.6
    edge_radius: float = 2.0        # m: edges (middles) this close are updated; further ones
    #                                 are seen too sparsely (random courses: walls read open)
    robot_clear: float = 0.35       # m: edges whose middle is this close to the robot are kept
    solid_share: float = 0.85       # blocked share of a wall seen whole: a solid wall ...
    reopen_s: float = 5.0           # ... opens only once the opening is seen this long without a
    #                                 break. Seen from some headings a solid wall shows a 0.4 m
    #                                 hole in the class map for 1-2 s; each time the plan flipped
    #                                 through it and back (random course 36: 9 Nov, a 3-minute
    #                                 shuttle on one tile)
    # An edge seen open turns wall (or a wall that isn't solid turns open) only when read so
    # this many map updates in a row. 17 Nov replay of 84 bags: 57 open / wall flips that
    # went back within 10 s, most after one or two updates, on module seams (course 2's stairs
    # riser, the room door off the blocks, L5f's blocks side, T6b's ladder edge: 28); each one
    # on the route made the plan change. 1: no confirmation (as before).
    confirm_n: int = 2
    # The tile the robot stands on is never re-classified (its own body hides it). 21 Nov, the
    # low floor: a low flat tile read 'uneven' from afar (the floor was the start tile's,
    # 13 cm higher) stayed 'uneven' while the robot stood on it after the terrain node had
    # taken the low floor as the new level: the plan from it was a module's (no SideCross,
    # no arc: onto the ladder and the SideOff, sim_lowcourse 'side'). True: a tile read
    # 'uneven' that module_kind identified as flat becomes 'flat' once the class map over it
    # reads flat again.
    relabel_flat_here: bool = True
    # ... and such a tile's edges are not a module's sides (module_wall_radius): course 3 with
    # the start tile alone high (sim_lowcourse): the room (0, 1) beside the blocks read its far
    # wall 24 s later than on a level course (from close up only), after the robot had
    # climbed the stairs away from it: no photos.
    low_flat_walls: bool = True


@dataclass
class TileGrid:
    x0: float
    y0: float
    yaw: float
    size: float = 1.0

    def axes(self) -> Tuple[np.ndarray, np.ndarray]:
        u = np.array([math.cos(self.yaw), math.sin(self.yaw)])
        return u, np.array([-u[1], u[0]])

    def centre(self, tile: Tile) -> np.ndarray:
        u, v = self.axes()
        return np.array([self.x0, self.y0]) + self.size * (tile[0] * u + tile[1] * v)

    def to_local(self, xy) -> np.ndarray:
        """Map xy (..., 2) -> grid coordinates in tiles (tile centres at integers)."""
        u, v = self.axes()
        rel = np.asarray(xy, dtype=float) - np.array([self.x0, self.y0])
        return np.stack([rel @ u, rel @ v], axis=-1) / self.size

    def tile_of(self, xy) -> Tile:
        g = self.to_local(xy)
        return int(math.floor(g[0] + 0.5)), int(math.floor(g[1] + 0.5))

    def to_world(self, tile: Tile, uv) -> np.ndarray:
        """Points (..., 2) in metres in tile `tile`'s frame (centre origin) -> map xy."""
        u, v = self.axes()
        uv = np.asarray(uv, dtype=float)
        return self.centre(tile) + uv[..., :1] * u + uv[..., 1:2] * v

    def corners(self, tile: Tile) -> np.ndarray:
        h = self.size / 2.0
        return self.to_world(tile, np.array([[h, h], [-h, h], [-h, -h], [h, -h]]))

    def edge_line(self, tile: Tile, d: int) -> np.ndarray:
        """Return the two end points (map) of the tile's edge in direction DIRS[d]."""
        du, dv, _ = DIRS[d]
        h = self.size / 2.0
        a = np.array([du * h + dv * h, dv * h - du * h])     # rotate +90: along the edge
        b = np.array([du * h - dv * h, dv * h + du * h])
        return self.to_world(tile, np.array([a, b]))


@dataclass
class ClassGrid:
    """The terrain class map: data[row, col] with row along +y, col along +x (OccupancyGrid)."""

    data: np.ndarray
    origin: Tuple[float, float]
    res: float

    def lookup(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=float)
        c = np.floor((xy[..., 0] - self.origin[0]) / self.res).astype(int)
        r = np.floor((xy[..., 1] - self.origin[1]) / self.res).astype(int)
        h, w = self.data.shape
        ok = (c >= 0) & (c < w) & (r >= 0) & (r < h)
        out = np.full(xy.shape[:-1], UNKNOWN, dtype=int)
        out[ok] = self.data[r[ok], c[ok]]
        return out


@dataclass
class TileInfo:
    kind: str = 'unknown'
    known: float = 0.0              # share of the interior seen
    uneven: float = 0.0             # share of the known free interior (flat + uneven)
    obstacle: float = 0.0
    seen_t: Optional[float] = None
    visited: bool = False


@dataclass
class EdgeInfo:
    state: str = 'unknown'
    gap: float = 0.0                # longest free run along the edge, m
    blocked: float = 0.0            # share of the edge blocked
    seen_t: Optional[float] = None
    fixed: bool = False             # set by hand (close_edge): the map never changes it
    gap_xy: Optional[Tuple[float, float]] = None   # middle of the widest gap (map frame)
    checked: bool = False           # a wall the camera looked at: not a curtain
    solid: bool = False             # once seen as a solid wall (see TileParams.solid_share)
    open_since: Optional[float] = None   # a solid wall read open since then (not yet believed)
    open_last: Optional[float] = None    # ... and last read open then (a gap restarts the wait)
    flip_to: Optional[str] = None        # read as this other state (open / wall) ...
    flip_n: int = 0                      # ... this many map updates in a row (confirm_n)
    # A wall set by hand that the lidar may not see so (close_edge): 'start' (the start room's
    # virtual walls), 'curtain' (the exit curtain named by hand, curtain_last); '' otherwise.
    # Never a room wall on that alone (rooms.py; 21 Nov V58). `read`: what the map itself read
    # there last ('wall' / 'open'; 'unknown' never), kept under the fixed state.
    virtual: str = ''
    read: str = 'unknown'


def edge_key(a: Tile, b: Tile) -> EdgeKey:
    return (a, b) if a <= b else (b, a)


def classify_tile(grid: TileGrid, cls: ClassGrid, tile: Tile, p: TileParams) -> TileInfo:
    h = grid.size / 2.0 - p.interior_margin
    s = np.arange(-h, h + 1e-9, p.sample)
    uu, vv = np.meshgrid(s, s, indexing='ij')
    vals = cls.lookup(grid.to_world(tile, np.stack([uu, vv], axis=-1)))
    total = vals.size
    known = int((vals != UNKNOWN).sum())
    info = TileInfo(known=known / total)
    if known == 0 or info.known < p.min_known:
        return info
    mid = (np.abs(uu) <= grid.size / 2.0 - p.uneven_margin) & \
        (np.abs(vv) <= grid.size / 2.0 - p.uneven_margin)
    near_wall = _near(cls, grid, tile, s, p) if p.wall_fringe > 0 else np.zeros_like(mid)
    n_uneven = int(((vals == UNEVEN) & mid & ~near_wall).sum())
    n_free = int((((vals == FLAT) | (vals == UNEVEN)) & mid).sum())
    info.uneven = n_uneven / n_free if n_free else 0.0
    info.obstacle = int((vals == OBSTACLE).sum()) / known
    core = (np.abs(uu) <= p.core) & (np.abs(vv) <= p.core)
    core_known = core & (vals != UNKNOWN)
    core_obst = core & (vals == OBSTACLE)
    if n_free == 0 or (core_known.sum() and core_obst.sum() / core_known.sum() >= p.blocked_share):
        info.kind = 'blocked'
    elif info.uneven >= p.uneven_share or n_uneven >= p.uneven_cells:
        info.kind = 'uneven'
    else:
        info.kind = 'flat'
    return info


def _near(cls: ClassGrid, grid: TileGrid, tile: Tile, s: np.ndarray, p: TileParams
          ) -> np.ndarray:
    """Mark the samples (s x s interior grid) within p.wall_fringe of an obstacle sample."""
    k = int(round(p.wall_fringe / p.sample))
    full = np.arange(s[0] - k * p.sample, s[-1] + k * p.sample + 1e-9, p.sample)
    uu, vv = np.meshgrid(full, full, indexing='ij')
    obst = cls.lookup(grid.to_world(tile, np.stack([uu, vv], axis=-1))) == OBSTACLE
    out = np.zeros_like(obst)
    for du in range(-k, k + 1):
        for dv in range(-k, k + 1):
            if du * du + dv * dv <= k * k:
                out |= np.roll(np.roll(obst, du, axis=0), dv, axis=1)
    n = len(s)
    return out[k:k + n, k:k + n]


def _longest_run(flags: np.ndarray) -> Tuple[int, int]:
    """Return (length, index of the run's first element) of the longest run of True."""
    best = run = 0
    start = best_start = 0
    for k, f in enumerate(flags):
        if f:
            if run == 0:
                start = k
            run += 1
            if run > best:
                best, best_start = run, start
        else:
            run = 0
    return best, best_start


def classify_edge(grid: TileGrid, cls: ClassGrid, tile: Tile, d: int, p: TileParams) -> EdgeInfo:
    """Edge of `tile` in direction DIRS[d]: wall, opening (gap >= min_gap) or unknown."""
    du, dv, _ = DIRS[d]
    h = grid.size / 2.0
    t = np.arange(-h, h + 1e-9, p.sample)                  # along the edge
    w = np.arange(-p.edge_band, p.edge_band + 1e-9, p.sample)   # across it
    tt, ww = np.meshgrid(t, w, indexing='ij')
    # Edge line at distance h along (du, dv); 'along' is (du, dv) rotated by +90 deg.
    u = (h + ww) * du - tt * dv
    v = (h + ww) * dv + tt * du
    vals = cls.lookup(grid.to_world(tile, np.stack([u, v], axis=-1)))   # (len t, len w)
    blocked = (vals == OBSTACLE).any(axis=1)
    known = (vals != UNKNOWN).mean(axis=1) >= 0.5
    free = known & ~blocked
    n, k0 = _longest_run(free)
    info = EdgeInfo(gap=n * p.sample, blocked=float(blocked.mean()))
    if n:
        tm = t[k0] + (n - 1) * p.sample / 2.0           # the gap's middle along the edge
        mid = grid.to_world(tile, np.array([h * du - tm * dv, h * dv + tm * du]))
        info.gap_xy = (float(mid[0]), float(mid[1]))
    if (known | blocked).mean() < p.edge_min_known:
        return info
    if info.gap >= p.min_gap:
        info.state = 'open'
    elif info.blocked >= p.wall_share:
        # Posts seen, but a stretch between them long enough for a doorway not seen: that's a
        # doorway whose floor is out of view (close beside the robot), not a wall (random
        # courses, 7 Nov: every start tile with a side doorway read it as a wall).
        if _longest_run(~blocked)[0] * p.sample < p.min_gap:
            info.state = 'wall'
    return info


def leading_risers(edges, min_h: float = 0.06, max_h: float = 0.18,
                   spacing=(0.12, 0.40)) -> int:
    """
    How many risers up in a row the step detector sees, nearest first.

    `edges` is its detection's edge list (dicts: kind, distance, height). Stairs read as up,
    up, up about 0.2 m apart (3-4 Nov climbs: 77-98 % of views show all three); course 2's
    ladder reads as a 4-5 cm rail, then down into the gap (13 Nov L1: never 3).
    """
    return stairs_view(edges, min_h, max_h, spacing)[0]


def stairs_view(edges, min_h: float = 0.06, max_h: float = 0.18, spacing=(0.12, 0.40),
                hidden_max_h: float = 0.30, step: float = 0.20):
    """
    (risers in a row, first riser distance, its height, hidden) from the step detector's view.

    Close to the stairs the camera can't see the floor in front of the first riser: the
    detector then reports it as an `up` edge `via_gap` at a placeholder distance (0.25 m),
    its height merged with the unseen floor (14 Nov L4i, from 0.56 m: +17.7 cm at "0.25 m",
    then +11 cm at 0.76 m and 0.96 m). Such a first edge counts as a riser when clear risers
    follow it; its distance is then estimated one riser spacing before the first clear one
    (the spacing of the clear ones, else `step`), its height taken from the first clear one.
    """
    es = list(edges or [])
    hidden = False
    if es and es[0].get('kind') == 'up' and es[0].get('via_gap'):
        h0 = es[0].get('height')
        if h0 is None or not min_h <= h0 <= hidden_max_h:
            return 0, None, None, False
        hidden, es = True, es[1:]
    n, last, ds, hs = 0, None, [], []
    for e in es:
        h, d = e.get('height'), e.get('distance')
        if (e.get('kind') != 'up' or e.get('via_gap') or h is None or d is None
                or not min_h <= h <= max_h):
            break
        if last is not None and not spacing[0] <= d - last <= spacing[1]:
            break
        n, last = n + 1, d
        ds.append(d)
        hs.append(h)
    if not hidden:
        return n, (ds[0] if ds else None), (hs[0] if hs else None), False
    if n == 0:
        return 0, None, None, False
    if n >= 3:
        # 14 Nov L4j: course 2's stairs (3 risers) after a low tile (~7 cm lower): the hidden
        # edge is the low tile's, the first clear riser is the stairs' first.
        return n, ds[0], hs[0], False
    gap = ds[1] - ds[0] if n >= 2 else step
    return n + 1, ds[0] - gap, hs[0], True


def stairs_tile(grid: TileGrid, pose, distance: float, turn_deg: float = float('nan'),
                max_turn_deg: float = 25.0, beyond: float = 0.15
                ) -> Optional[Tuple[Tile, int]]:
    """
    (tile, heading) of stairs whose first riser is `distance` m ahead of `pose` (x, y, yaw).

    The tile holding a point `beyond` past the riser, climbed in the grid heading nearest the
    robot's. None when the robot is well off square to them (|turn_deg| > max_turn_deg: wait
    for a straighter view) or the riser is in the robot's own tile.
    """
    if distance != distance or (turn_deg == turn_deg and abs(turn_deg) > max_turn_deg):
        return None
    x, y, yaw = pose
    tile = grid.tile_of((x + (distance + beyond) * math.cos(yaw),
                         y + (distance + beyond) * math.sin(yaw)))
    if tile == grid.tile_of((x, y)):
        return None
    heading = int(round(math.degrees(math.atan2(math.sin(yaw - grid.yaw),
                                                math.cos(yaw - grid.yaw))) / 90.0)) % 4
    return tile, heading


@dataclass
class TileMap:
    grid: TileGrid
    p: TileParams = field(default_factory=TileParams)
    tiles: Dict[Tile, TileInfo] = field(default_factory=dict)
    edges: Dict[EdgeKey, EdgeInfo] = field(default_factory=dict)
    suspect: set = field(default_factory=set)   # edge keys to avoid if there is another way
    blocked: Dict[EdgeKey, int] = field(default_factory=dict)  # times the node was held there
    passed: set = field(default_factory=set)   # edges the robot walked through: never walls
    # Stairs: tile -> the heading (DIRS index) they are climbed in, from the step detector
    # (/stairs_status). The class map can't tell stairs from a wall (risers over 25 cm).
    stairs: Dict[Tile, int] = field(default_factory=dict)
    # Head-on views: tile -> axes (0: along i, 1: along j) it was faced along (note_view).
    faced: Dict[Tile, set] = field(default_factory=dict)
    facing: Optional[Tuple[Tile, int, float]] = None   # (target, heading, since) being faced
    protect_until: float = -math.inf    # after a map freeze: tiles / edges seen before it ...
    protected: Tuple[set, set] = (set(), set())   # ... keep their state until then
    # Module kind per tile from the height map (module_kind.ModuleMap, tile_executor parameter
    # ladder_detect): tile -> (kind, slots), kind 'ladder' / 'blocks' / 'ramps' / 'flat', slots
    # the axis ('u' = i, 'v' = j) a ladder's slots run along. Tiles not in it: not known.
    modules: Dict[Tile, Tuple[str, Optional[str]]] = field(default_factory=dict)
    # ... a roller's (kind 'roller', module_kind roller_detect; slots: the pipe's axis): the
    # pipe's position across the tile, 0-1 (ModuleMap.rollers). Empty with the roller off.
    roller_at: Dict[Tile, float] = field(default_factory=dict)
    # Rooms (rooms.RoomFinder): tile -> the tile it opens to. Kept once found.
    rooms: Dict[Tile, Tile] = field(default_factory=dict)
    # Walls / blocked tiles read in FAST-LIO trouble (21 Nov V50: right after the clear that
    # followed the jumps, the map read (1, 1)-(1, 2) and (0, 2)-(1, 2) as walls, (1, 2) blocked).
    # When each edge turned wall / each tile blocked; doubted when that was within 3 s of a jump,
    # or in the 3 s after a height-jump clear or a re-anchoring (doubt(); not after a freeze for
    # the body rocking on a module: the odometry was fine). The mission
    # re-reads the doubted ones once before it gives up (Mission._recheck_doubtful).
    wall_t: Dict[EdgeKey, float] = field(default_factory=dict)
    blocked_t: Dict[Tile, float] = field(default_factory=dict)
    doubt_edges: set = field(default_factory=set)
    doubt_tiles: set = field(default_factory=set)
    doubt_until: float = -math.inf
    # Curtains the camera found (21 Nov, the YOLO model): the far tile is drawn flat at once
    # (tile -> (curtain edge, what the map held there before)), kept flat until the robot has
    # stood on it (the curtain hides it from the lidar); the edges found by the camera (their
    # crossing proves them: Executor, CurtainWalk); those the crossing proved not a curtain;
    # free photos per wall that saw no curtain (curtains.candidate_walls).
    curtain_flat: Dict[Tile, Tuple[EdgeKey, Optional[TileInfo]]] = field(default_factory=dict)
    camera_curtains: set = field(default_factory=set)
    not_curtains: set = field(default_factory=set)
    curtain_free_asks: Dict[EdgeKey, int] = field(default_factory=dict)
    curtain_hits: Dict[EdgeKey, int] = field(default_factory=dict)     # frames that saw one
    curtain_frames: Dict[EdgeKey, int] = field(default_factory=dict)   # frames asked in all
    curtain_proof_fails: Dict[EdgeKey, int] = field(default_factory=dict)

    def tile(self, t: Tile) -> TileInfo:
        return self.tiles.get(t, TileInfo())

    def _module_side(self, t: Tile) -> bool:
        """Tell whether t's edges are a module's sides (walls and openings only from close)."""
        if self.tile(t).kind != 'uneven':
            return False
        m = self.modules.get(t) if self.p.low_flat_walls else None
        return not (m and m[0] == 'flat')

    def module(self, t: Tile) -> Optional[Tuple[str, Optional[str]]]:
        """Return the tile's module kind (kind, slots) from module_kind, or None."""
        return self.modules.get(t)

    def stairs_next_to(self, tile: Tile, heading: int) -> bool:
        """Tell whether stairs along `heading`'s axis (either way) are marked one tile along it."""
        du, dv, _ = DIRS[heading]
        return any(t in self.stairs and self.stairs[t] % 2 == heading % 2
                   for t in ((tile[0] - du, tile[1] - dv), (tile[0] + du, tile[1] + dv)))

    def stairs_seen_from(self, tile: Tile, heading: int) -> bool:
        """
        Note the stairs on `tile` seen ahead facing `heading` (the step detector); True if new.

        stairs_ways: tile -> the headings they were confirmed in (the one marked first, and the
        other way along the axis once seen from the other side). Both ways are crossed alike.
        """
        if tile not in self.stairs or self.stairs[tile] % 2 != heading % 2:
            return False
        ways = self.__dict__.setdefault('stairs_ways', {}).setdefault(tile, {self.stairs[tile]})
        if heading % 4 in ways:
            return False
        ways.add(heading % 4)
        return True

    def faced_along(self, t: Tile, heading: int) -> bool:
        """Tell whether tile t was seen head-on along heading's axis (or stood on)."""
        return self.tile(t).visited or t in self.stairs or heading % 2 in self.faced.get(t, ())

    def needs_face(self, t: Tile, heading: int) -> bool:
        """Tell whether t is a module / blocked tile not seen head-on along this axis (stairs?)."""
        return self.tile(t).kind in ('uneven', 'blocked') and not self.faced_along(t, heading)

    def note_view(self, xy, yaw: float, t: float) -> Optional[Tile]:
        """
        Track what the robot faces; returns a tile when it becomes faced along an axis.

        The robot faces the tile next to its own when its heading is within face_max_deg of
        a grid direction and that edge isn't a wall (the camera can't see through it), or is
        a wall that isn't fixed in front of a module / blocked tile (stairs read so).
        """
        here = self.grid.tile_of(xy)
        rel = math.atan2(math.sin(yaw - self.grid.yaw), math.cos(yaw - self.grid.yaw))
        d = int(round(rel / (math.pi / 2))) % 4
        off = abs(math.atan2(math.sin(rel - d * math.pi / 2), math.cos(rel - d * math.pi / 2)))
        du, dv, _ = DIRS[d]
        target = (here[0] + du, here[1] + dv)
        e = self.edge(here, target)
        # Not through a wall, except one in front of a module / blocked tile that isn't fixed:
        # the stairs' risers can read as a wall on that edge (random courses, 13 Nov).
        kind = self.tile(target).kind
        through = e.state != 'wall' or (not e.fixed and kind in ('uneven', 'blocked'))
        if math.degrees(off) > self.p.face_max_deg or not through:
            self.facing = None
            return None
        if self.facing is None or self.facing[:2] != (target, d):
            self.facing = (target, d, t)
            return None
        axes = self.faced.setdefault(target, set())
        if d % 2 in axes or t - self.facing[2] < self.p.face_s:
            return None
        axes.add(d % 2)
        return target

    def set_stairs(self, first: Tile, heading: int, n: int = 1) -> List[Tile]:
        """Mark n stairs tiles from `first` on, climbed in `heading` (side edges: fixed walls)."""
        du, dv, _ = DIRS[heading]
        new = []
        for k in range(n):
            t = (first[0] + k * du, first[1] + k * dv)
            if self.stairs.get(t) != heading:
                self.stairs[t] = heading
                new.append(t)
                # The stairs module has rails along both sides (16 Nov, the user): its side
                # edges are walls the map never opens (rooms.py counts them; the map read them
                # either way before).
                for side in ((dv, du), (-dv, -du)):
                    n = (t[0] + side[0], t[1] + side[1])
                    if n not in self.stairs:
                        self.close_edge(t, n)
        return new

    def edge(self, a: Tile, b: Tile) -> EdgeInfo:
        return self.edges.get(edge_key(a, b), EdgeInfo())

    def update(self, cls: ClassGrid, t: float, robot_xy) -> List[str]:
        """Re-classify the tiles and edges in view; returns change notes."""
        notes = []
        self.__dict__['update_t'] = t       # (the executor's suspect re-look: the map is live)
        robot = np.asarray(robot_xy, dtype=float)
        here = self.grid.tile_of(robot)
        cur = self.tiles.setdefault(here, TileInfo())
        cur.visited = True
        if self.curtain_flat.pop(here, None) is not None:
            notes.append(f'tile {here}: stood on (drawn flat behind a curtain until now)')
        # 16 Nov K4/B1: the start tile is never classified (the robot stands on it) and later
        # read 'uneven' (the ladder's frame at its edge, seen from the ladder): the dead-end
        # rule then took the robot's way in for a module, and photos skipped it ('unknown').
        # The start tile is flat ground and stays flat (stood_flat). Only the start tile: a
        # module read 'flat' from afar and then stood on must not be locked flat.
        stood = self.__dict__.setdefault('stood_flat', set())
        if not stood and cur.kind in ('unknown', 'flat'):
            cur.kind = 'flat'
            stood.add(here)
            notes.append(f'tile {here}: start tile, flat')
        m = self.modules.get(here) if self.p.relabel_flat_here else None
        if m and m[0] == 'flat' and cur.kind == 'uneven' \
                and classify_tile(self.grid, cls, here, self.p).kind == 'flat':
            cur.kind = 'flat'
            notes.append(f'tile {here}: uneven -> flat (identified flat, the map reads it flat '
                         'again under the robot)')
            self.__dict__['last_change_t'] = t
            self.__dict__['last_change_at'] = here
        r = int(math.ceil(self.p.view_radius / self.grid.size))
        for i in range(here[0] - r, here[0] + r + 1):
            for j in range(here[1] - r, here[1] + r + 1):
                tile = (i, j)
                if np.linalg.norm(self.grid.centre(tile) - robot) > self.p.view_radius:
                    continue
                guard = t < self.protect_until
                if tile != here:
                    info = classify_tile(self.grid, cls, tile, self.p)
                    if guard and tile in self.protected[0]:
                        info = TileInfo()          # seen before the freeze: keep it
                    if tile in self.curtain_flat:
                        info = TileInfo()          # behind a curtain: drawn flat (above)
                    if info.kind != 'unknown':
                        old = self.tiles.get(tile)
                        info.seen_t, info.visited = t, bool(old and old.visited)
                        near = max(abs(i - here[0]), abs(j - here[1])) <= 1
                        hold = self.__dict__.setdefault('block_since', {})
                        if near and old is not None and old.kind == 'uneven' \
                                and info.kind == 'blocked':
                            since = hold.setdefault(tile, t)
                            if t - since < self.p.block_hold_s:
                                info = old        # not yet: one glitchy map is not a wall
                        else:
                            hold.pop(tile, None)
                        if tile in stood and info.kind in ('uneven', 'blocked'):
                            info.kind = 'flat'    # stood on it as flat ground (see above)
                        elif info.visited and info.kind == 'blocked':
                            # The robot stood on it: something is there (junk the mapper
                            # still holds, e.g. a curtain over the sensors, 8 Nov), but it
                            # is passable.
                            info.kind = 'uneven'
                        if old is None or old.kind != info.kind:
                            notes.append(f'tile {tile}: {old.kind if old else "-"} -> '
                                         f'{info.kind}')
                            self.__dict__['last_change_t'] = t
                            self.__dict__['last_change_at'] = tile
                            if info.kind == 'blocked':
                                self._note_doubt(tile, t, self.blocked_t,
                                                 self.doubt_tiles)
                        self.tiles[tile] = info
                for d, (du, dv, _) in enumerate(DIRS[:2]):     # each edge once: ahead, left
                    nb = (i + du, j + dv)
                    mid = self.grid.edge_line(tile, d).mean(axis=0)
                    dist = np.linalg.norm(mid - robot)
                    if dist < self.p.robot_clear or dist > self.p.edge_radius:
                        continue
                    e = classify_edge(self.grid, cls, tile, d, self.p)
                    key = edge_key(tile, nb)
                    old = self.edges.get(key)
                    # (14 Nov L4w: openings too: the far end of course 2's ladder read 'open' from
                    # the start tile, the plan went straight on and walked into its end wall.)
                    far = (self.p.module_wall_radius_wall
                           if e.state == 'wall' and e.blocked >= self.p.solid_share
                           else self.p.module_wall_radius)
                    if (e.state in ('wall', 'open') and dist > far
                            and (self._module_side(tile) or self._module_side(nb))
                            and key not in self.passed):
                        if old is not None and old.state != 'unknown':
                            continue              # keep what was seen (from closer)
                        e.state = 'unknown'       # a module's side, maybe: look closer
                    if old is not None and old.fixed and e.state in ('wall', 'open'):
                        old.read = e.state        # (a wall set by hand: what the lidar sees)
                    if old is not None and (old.fixed or e.state == 'unknown'
                                            and old.state != 'unknown'):
                        continue                  # never forget a seen edge
                    if guard and key in self.protected[1]:
                        continue                  # seen before the freeze: keep it
                    e.checked = bool(old and old.checked)     # the camera's verdict stays
                    e.solid = bool(old and old.solid) or (e.state == 'wall'
                                                          and e.blocked >= self.p.solid_share)
                    if (e.state == 'open' and old is not None and old.state == 'wall'
                            and old.solid and key not in self.passed):
                        since = old.open_since
                        if since is None or old.open_last is None or t - old.open_last > 1.0:
                            since = t                 # first open read, or after a break
                        if t - since < self.p.reopen_s:
                            old.open_since, old.open_last = since, t   # not yet: keep the wall
                            continue
                    elif (old is not None and old.state in ('open', 'wall')
                          and e.state in ('open', 'wall') and e.state != old.state
                          and key not in self.passed and self.p.confirm_n > 1):
                        # Open <-> wall only when read so confirm_n map updates in a row
                        # (an unseen update doesn't break the run): see TileParams.confirm_n.
                        n = old.flip_n + 1 if old.flip_to == e.state else 1
                        if n < self.p.confirm_n:
                            old.flip_to, old.flip_n = e.state, n
                            continue
                    if e.state == 'wall' and key in self.passed:
                        e.state = 'open'          # the robot walked through it
                    if e.state == 'unknown':
                        self.edges[key] = e       # partly seen: keep its blocked share
                        continue
                    if e.state != 'unknown':
                        e.seen_t = t
                        if old is None or old.state != e.state:
                            notes.append(f'edge {key}: {old.state if old else "-"} -> '
                                         f'{e.state}')
                            if e.state == 'wall':
                                self._note_doubt(key, t, self.wall_t, self.doubt_edges)
                        self.edges[key] = e
        return notes

    def _note_doubt(self, k, t: float, when: dict, doubted: set):
        """Note when edge / tile k turned wall / blocked; doubted if in trouble then (V50)."""
        when[k] = t
        if t <= self.doubt_until:
            doubted.add(k)

    def doubt(self, t0: float, t1: float):
        """
        FAST-LIO trouble from t0 to t1 (a jump at t0 + 3 s, say): doubt what is read then.

        Walls and blocked tiles read since t0 are doubted now, those read until t1 as they come.
        """
        self.doubt_until = max(self.doubt_until, t1)
        self.doubt_edges |= {k for k, tw in self.wall_t.items() if tw >= t0}
        self.doubt_tiles |= {k for k, tb in self.blocked_t.items() if tb >= t0}

    def close_edge(self, a: Tile, b: Tile, virtual: str = ''):
        """
        Set a wall the map never overwrites, e.g. behind the start.

        The robot enters the course facing in, and the lidar never sees behind it, so that
        side would stay 'unknown' and look cheap to explore (ladder_4). `virtual`: what the
        wall stands for, if it is not one the lidar is sure to see (EdgeInfo.virtual).
        """
        self.edges[edge_key(a, b)] = EdgeInfo(state='wall', fixed=True, virtual=virtual)

    def close_start(self, start_room: bool = True, close_behind: bool = True,
                    edge_row: int = 0) -> list:
        """
        Close the start tile's virtual walls; return the closed edges.

        start_room: the start is a room (the organisers, 16 Nov: walls left, right and
        behind, the only way out is ahead, never a survivor or QR code), so all three edges
        of (0, 0) but the one ahead are fixed walls. Otherwise close_behind: only the edge
        behind (the course entrance, as before).
        edge_row (22 Nov F27, the user: the start is always at the arena's edge): the edges
        behind the tiles beside the start, edge_row each way, are the arena's outer wall
        (virtual 'arena', a room wall: the lidar never sees behind the robot, so the rooms
        (0, 1) / (0, -1) beside the start never had their third wall read and were missed).
        """
        if start_room:
            edges = [((0, 0), (0, 1)), ((0, 0), (0, -1)), ((0, 0), (-1, 0))]
        elif close_behind:
            edges = [((0, 0), (-1, 0))]
        else:
            edges = []
        for a, b in edges:
            self.close_edge(a, b, virtual='start')
        # 22 Nov, the user: the start tile's walls are never curtains (no checks, no free-photo
        # asks), and the start is a room that is never photographed (Mission.room_done)
        self.__dict__['start_room_tile'] = (0, 0)
        for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            self.not_curtains.add(edge_key((0, 0), d))
        if start_room or close_behind:
            for j in range(1, max(0, int(edge_row)) + 1):
                for jj in (j, -j):
                    a, b = (0, jj), (-1, jj)
                    if not self.edge(a, b).fixed:
                        self.close_edge(a, b, virtual='arena')
                        edges.append((a, b))
        return edges

    def set_curtain(self, key: EdgeKey, virtual: Optional[str] = None):
        """
        Mark a curtain where the map sees a wall: passable, never changed back by the map.

        The lidar sees hanging fabric as a wall; the camera check (curtains.py) says it isn't.
        """
        a, b = key
        d = [k for k, (du, dv, _) in enumerate(DIRS) if (a[0] + du, a[1] + dv) == b][0]
        mid = self.grid.edge_line(a, d).mean(axis=0)
        old = self.edges.get(key)
        self.edges[key] = EdgeInfo(state='curtain', fixed=True, gap=self.grid.size,
                                   gap_xy=(float(mid[0]), float(mid[1])),
                                   virtual=(old.virtual if old is not None else '')
                                   if virtual is None else virtual)

    def draw_flat(self, far: Tile, key: EdgeKey) -> bool:
        """
        Draw the tile behind a curtain the camera found as flat floor (not visited yet).

        The curtain blocks the lidar until the robot is through: planned as a walk through it.
        22 Nov, the user: the tiles each side are not always flat (17 Nov: they were): a tile
        drawn here is flat for the plan only, never known flat (Executor._known_flat): the
        step through goes in the rugged gait (Executor._curtain_rugged_wait).
        False (nothing drawn) if the map holds something else there already.
        """
        old = self.tiles.get(far)
        if old is not None and (old.visited or old.kind not in ('unknown', 'flat')):
            return False
        if far not in self.curtain_flat:
            self.curtain_flat[far] = (key, None if old is None else TileInfo(**vars(old)))
        self.tiles[far] = TileInfo(kind='flat', known=1.0, seen_t=old.seen_t if old else None)
        return True

    def undraw_flat(self, key: EdgeKey) -> List[Tile]:
        """Take back the flat drawing behind `key` (not a curtain after all); returns tiles."""
        out = []
        for far, (k, old) in list(self.curtain_flat.items()):
            if k != key:
                continue
            del self.curtain_flat[far]
            if old is None:
                self.tiles.pop(far, None)
            else:
                self.tiles[far] = old
            out.append(far)
        return out

    def protect(self, until: float):
        """Keep what is mapped now until `until` (the map may hold junk from a freeze)."""
        self.protect_until = until
        self.protected = ({k for k, v in self.tiles.items() if v.kind != 'unknown'},
                          {k for k, v in self.edges.items() if v.state != 'unknown'})

    def walls_of(self, tile: Tile) -> Dict[str, str]:
        """Edge states of a tile by direction name (ahead / left / behind / right)."""
        return {name: self.edge(tile, (tile[0] + du, tile[1] + dv)).state
                for du, dv, name in DIRS}

    def summary(self) -> List[dict]:
        out = []
        for tile in sorted(self.tiles):
            info = self.tiles[tile]
            out.append({'i': tile[0], 'j': tile[1], 'kind': info.kind,
                        'visited': info.visited, 'walls': self.walls_of(tile),
                        'known': round(info.known, 2), 'uneven': round(info.uneven, 2),
                        'obstacle': round(info.obstacle, 2)})
            m = self.modules.get(tile)
            if m is not None:
                out[-1]['module'] = m[0] + (f'/{m[1]}' if m[1] else '')
        return out
