#!/usr/bin/env python3
"""
Random tile courses in the terrain teammate's simulator: the tile mission end to end.

  python3 sim_random.py --seeds 0-49 --mode explore goal [--jobs 20] [--out DIR]
  python3 sim_random.py --show 7 --mode explore           # one course, full log + picture

Each course: a random maze of 1 x 1 m tiles (default 5 x 4), 0.6 m walls on the closed tile
edges, a few extra openings (loops), some openings narrowed to 0.56 m doorways, and modules on
about a third of the tiles (the measured block field, crossed wedges, slotted ladder across or
along, or the simulator's random "unknown terrain"), each in a random orientation. The robot
starts at the centre of tile (0, 0), facing +x. The start tile is a room, as in the competition
(organisers, 16 Nov): walls left, right and behind, open ahead onto (1, 0), no module; the
mission closes the same three edges as virtual walls (start_room). --open-start: the old
courses (the start's sides as the maze made them) and only the wall behind closed.
Per tick, as on the robot:
  sim robot -> lidar scan -> elevation map -> terrain node -> class map -> tile map ->
  mission (goal or explore) -> /cmd_vel_nav -> terrain node -> sim robot.

Per run it records: the outcome, time, wall-contact ticks, terrain node aborts, rugged zones,
exploration coverage (reachable tiles seen or visited), revisits, and how the tile map compares
with the true course (tile kinds; walls seen as open = dangerous, openings seen as walls).
Failures get a picture. Results: <out>/results.json and a summary on stdout.
"""

import argparse
from collections import deque
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
from sim_l_course import add_paths, DEFAULT_PKG, simulate  # noqa: E402

WALL_H = 0.6
DOOR = 0.56
NBR = ((1, 0), (-1, 0), (0, 1), (0, -1))


def ekey(a, b):
    return (a, b) if a <= b else (b, a)


def add_near_zone(world, r0=0.15, r1=0.65, min_z=0.15):
    """
    Let the simulated lidar see tall things close by, in any direction.

    The simulator's scan sees 0.65-4.5 m in a +-70 deg cone (plus a far ring), which leaves
    walls next to the robot unseen. The real Mid-360 is 360 deg and sees walls 0.3-0.5 m away
    (ladder bags); only the floor close in stays unseen (tilted lidar, body in the way). So add
    points r0-r1 m away that are higher than min_z, in any direction.
    """
    import numpy as np
    base_scan = world.scan

    def scan(x, y, yaw, noise=0.006):
        pts = base_scan(x, y, yaw, noise)
        allp = np.vstack([world.ground_pts, world.wall_pts])
        r = np.hypot(allp[:, 0] - x, allp[:, 1] - y)
        near = allp[(r >= r0) & (r < r1) & (allp[:, 2] > min_z)].copy()
        near[:, 2] += world.rng.normal(0.0, noise, len(near))
        return np.vstack([pts, near])
    world.scan = scan
    return world


def add_occlusion(world, bins=1440, margin=0.03, push_r=0.3):
    """
    Let the course walls block the simulated sensors' view (line of sight, 8 Nov).

    The simulator's scan returns every point within range, through walls: a wall in front
    hid nothing behind it, so the map saw the whole course from the start and exploration
    looked far better than the robot will do. Now a point is kept only if no wall is nearer
    along its bearing from the robot: per 0.25 deg bin, the distance to the nearest wall
    segment; a point further than that (+ margin, the wall's two point layers) is dropped.
    The distance is the largest of the bin's two edge rays and its centre ray: a wall seen
    at a grazing angle spans a long stretch within one bin, and its own far points must stay
    (with the centre ray only, outer walls seen along their length lost points and flipped
    between wall and open, random course 3).
    The walls (0.6 m) stand above the lidar (~0.45 m), so a wall in between always hides what
    is behind it. Modules (<= 0.15 m) hide nothing here.

    Curtains (world.curtains, [(edge key, (x0, y0, x1, y1))]): hanging fabric the lidar sees as
    a wall (points, and it hides what is behind it), except within push_r of the robot: then
    it is pushed aside, and lies over the sensors (junk points close round the robot).
    """
    import numpy as np
    walls = np.array([s[:4] for s in world.wall_segs], dtype=float).reshape(-1, 4)
    curtains = np.array([c[1] for c in getattr(world, 'curtains', [])],
                        dtype=float).reshape(-1, 4)
    sheet, sheet_id = [], []                           # curtain points, and whose they are
    for ci, (x0, y0, x1, y1) in enumerate(curtains):
        n = int(math.hypot(x1 - x0, y1 - y0) / 0.02)
        for k in range(n):
            for zz in np.arange(0.05, 0.6, 0.03):
                sheet.append((x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n, zz))
                sheet_id.append(ci)
    sheet_pts = np.array(sheet, dtype=float).reshape(-1, 3)
    sheet_id = np.array(sheet_id, dtype=int)
    base_scan = world.scan

    def seg_dist(x, y, c):
        p0, p1 = c[:, :2], c[:, 2:]
        d = p1 - p0
        t = np.clip(((x - p0[:, 0]) * d[:, 0] + (y - p0[:, 1]) * d[:, 1])
                    / np.maximum((d ** 2).sum(axis=1), 1e-9), 0.0, 1.0)
        return np.hypot(p0[:, 0] + t * d[:, 0] - x, p0[:, 1] + t * d[:, 1] - y)

    def hanging(x, y):
        """Curtains not pushed aside by the robot (bool per curtain)."""
        if not len(curtains):
            return np.zeros(0, dtype=bool)
        return seg_dist(x, y, curtains) > push_r
    world.curtain_hanging = hanging
    ang = np.arange(2 * bins) * (math.pi / bins) - math.pi       # bin edges and centres
    dirs = np.stack([np.cos(ang), np.sin(ang)], axis=1)                 # (bins, 2)

    def wall_depth(x, y):
        """Distance to the nearest wall per bearing bin (inf: none), see above."""
        segs = np.vstack([walls, curtains[hanging(x, y)]]) if len(curtains) else walls
        if not len(segs):
            return np.full(bins, np.inf)
        p = segs[:, :2] - [x, y]                                         # (S, 2)
        e = segs[:, 2:] - segs[:, :2]                                    # (S, 2)
        # ray r*d = p + s*e  ->  r * d x e = p x e ; s * d x e = p x d  (2D cross)
        dxe = dirs[:, :1] * e[None, :, 1] - dirs[:, 1:] * e[None, :, 0]  # (B, S)
        pxe = p[None, :, 0] * e[None, :, 1] - p[None, :, 1] * e[None, :, 0]
        pxd = p[None, :, 0] * dirs[:, 1:] - p[None, :, 1] * dirs[:, :1]
        with np.errstate(divide='ignore', invalid='ignore'):
            r = pxe / dxe
            sp = pxd / dxe
        hit = (np.abs(dxe) > 1e-9) & (r > 0.0) & (sp >= 0.0) & (sp <= 1.0)
        ray = np.where(hit, r, np.inf).min(axis=1)                     # (2 * bins,)
        return np.maximum(np.maximum(ray[0::2], ray[1::2]), np.roll(ray[0::2], -1))

    def scan(x, y, yaw, noise=0.006):
        pts = base_scan(x, y, yaw, noise)
        if len(curtains):
            up = hanging(x, y)
            cp = sheet_pts[up[sheet_id]]
            r = np.hypot(cp[:, 0] - x, cp[:, 1] - y)
            ang = np.abs((np.arctan2(cp[:, 1] - y, cp[:, 0] - x) - yaw + math.pi)
                         % (2 * math.pi) - math.pi)
            cp = cp[((r >= 0.65) & (r <= 4.5) & (ang <= math.radians(70)))
                    | ((r >= 0.15) & (r < 0.65))]
            pts = np.vstack([pts, cp + np.column_stack([np.zeros((len(cp), 2)),
                                                        world.rng.normal(0, noise, len(cp))])])
            if not up.all():                     # fabric over the sensors: junk close round
                k = 300
                a = world.rng.uniform(-math.pi, math.pi, k)
                rr = world.rng.uniform(0.15, 0.4, k)
                junk = np.column_stack([x + rr * np.cos(a), y + rr * np.sin(a),
                                        world.rng.uniform(0.2, 0.6, k)])
                pts = np.vstack([pts, junk])
        depth = wall_depth(x, y)
        dx, dy = pts[:, 0] - x, pts[:, 1] - y
        k = ((np.arctan2(dy, dx) + math.pi) / (2.0 * math.pi) * bins).astype(int) % bins
        keep = np.hypot(dx, dy) <= depth[k] + margin
        if len(curtains) and not hanging(x, y).all():
            keep |= np.hypot(dx, dy) < 0.45                  # the junk is on the sensors
        return pts[keep]
    world.scan = scan

    def curtain_detect(x, y, yaw, fov_deg=35.0, range_m=3.0, noise_deg=1.0, ahead=0.25,
                       halves=True):
        """
        Fake the curtain detector: [(bearing rad, + left, confidence, range m)] in view.

        Seen from the camera `ahead` m in front of the body's centre (the Lite3's colour camera,
        ~25 cm): the part of a curtain in its field and not hidden. Bearings and ranges from
        the body's centre, as curtain_detector gives them (pitch corrected, range_m from depth).
        halves: as the robot's detector on C11-C16, two detections of one curtain (its two
        halves, ~15-25 deg apart at one range) when enough of it is in view.
        """
        out = []
        if not len(curtains):
            return out
        hang = hanging(x, y)
        bx, by = x, y
        x, y = x + ahead * math.cos(yaw), y + ahead * math.sin(yaw)
        depth = wall_depth(x, y)

        def body(px, py, sd):
            rel = math.atan2(py - by, px - bx)
            b = math.atan2(math.sin(rel - yaw), math.cos(rel - yaw))
            return (b + math.radians(world.rng.normal(0.0, noise_deg)), 0.9,
                    round(math.hypot(px - bx, py - by) + world.rng.normal(0.0, sd), 3))
        for c, up in zip(curtains, hang):
            if not up:
                continue
            # Points along the curtain: the camera sees the part in view and not hidden (a
            # doorway post can hide the middle); the box centre is the middle of that part.
            seen = []
            for f in np.linspace(0.1, 0.9, 5):
                mx, my = c[0] + f * (c[2] - c[0]), c[1] + f * (c[3] - c[1])
                d = math.hypot(mx - x, my - y)
                rel = math.atan2(my - y, mx - x)
                b = math.atan2(math.sin(rel - yaw), math.cos(rel - yaw))
                k = int((rel + math.pi) / (2.0 * math.pi) * bins) % bins
                if d <= range_m and abs(b) <= math.radians(fov_deg) and depth[k] >= d - 0.05:
                    seen.append((mx, my))
            if len(seen) >= 4 and halves:
                h = len(seen) // 2
                for part in (seen[:h], seen[h:]):
                    out.append(body(sum(p[0] for p in part) / len(part),
                                    sum(p[1] for p in part) / len(part), 0.03))
            elif len(seen) >= 2:
                out.append(body((seen[0][0] + seen[-1][0]) / 2, (seen[0][1] + seen[-1][1]) / 2,
                                0.03))
        return out
    world.curtain_detect = curtain_detect
    world.wall_depth = wall_depth
    return world


def make_course(seed, ni=5, nj=4, p_module=0.35, p_loop=0.15, p_door=0.3, pkg=DEFAULT_PKG,
                door_offset=0.05, occlusion=True, p_curtain=0.0, p_stairs=0.0,
                start_room=True):
    """
    Return (world, truth): truth has tiles {tile: kind}, edges {key: 'wall'|'open'}.

    start_room: (0, 0) opens only onto (1, 0) (walls left, right and behind); False: the old
    courses, the maze from (0, 0) in any direction.
    """
    add_paths(pkg)
    import numpy as np
    from sim_helpers import cube_field, FnWorld, random_module, slot_ladder, wedge_field
    rng = np.random.default_rng(seed)
    j0 = -int(rng.integers(0, nj))
    tiles = [(i, j) for i in range(ni) for j in range(j0, j0 + nj)]
    tile_set = set(tiles)
    # Maze: randomised depth-first search from the start tile, then a few loops.
    opened, seen, stack = set(), {(0, 0)}, [(0, 0)]
    if start_room:                  # the start room's one way out, then the maze from (1, 0)
        opened, seen, stack = {ekey((0, 0), (1, 0))}, {(0, 0), (1, 0)}, [(1, 0)]
    while stack:
        cur = stack[-1]
        nbrs = [(cur[0] + di, cur[1] + dj) for di, dj in NBR]
        nbrs = [n for n in nbrs if n in tile_set and n not in seen]
        if not nbrs:
            stack.pop()
            continue
        nxt = nbrs[int(rng.integers(len(nbrs)))]
        opened.add(ekey(cur, nxt))
        seen.add(nxt)
        stack.append(nxt)
    for t in tiles:
        for di, dj in ((1, 0), (0, 1)):
            n = (t[0] + di, t[1] + dj)
            if start_room and (0, 0) in (t, n):
                continue
            if n in tile_set and ekey(t, n) not in opened and rng.random() < p_loop:
                opened.add(ekey(t, n))
    edges, segs, curtains = {}, [], []
    for t in tiles:
        for di, dj in NBR:
            n = (t[0] + di, t[1] + dj)
            k = ekey(t, n)
            if k in edges:
                continue
            # the edge line: x = i + di/2 (for di != 0) or y = j + dj/2
            if di:
                x = t[0] + di * 0.5
                a, b = (x, t[1] - 0.5), (x, t[1] + 0.5)
            else:
                y = t[1] + dj * 0.5
                a, b = (t[0] - 0.5, y), (t[0] + 0.5, y)
            if k in opened:
                edges[k] = 'open'
                if rng.random() < p_curtain:        # a curtain across the whole opening
                    curtains.append((k, (a[0], a[1], b[0], b[1])))
                elif rng.random() < p_door:           # a doorway: wall stubs either side
                    # doorway middle off the tile line by up to door_offset (the measured
                    # ladder doorway: ~4 cm; 0.1 leaves a 0.37 m robot no room in 0.56 m)
                    off = rng.uniform(-door_offset, door_offset)
                    lo, hi = off - DOOR / 2, off + DOOR / 2
                    if di:
                        segs += [(a[0], t[1] - 0.5, a[0], t[1] + lo, WALL_H),
                                 (a[0], t[1] + hi, a[0], t[1] + 0.5, WALL_H)]
                    else:
                        segs += [(t[0] - 0.5, a[1], t[0] + lo, a[1], WALL_H),
                                 (t[0] + hi, a[1], t[0] + 0.5, a[1], WALL_H)]
            else:
                edges[k] = 'wall'
                segs.append((a[0], a[1], b[0], b[1], WALL_H))
    # Modules
    kinds = {t: 'flat' for t in tiles}
    mods = []
    for t in tiles:
        if t == (0, 0) or rng.random() >= p_module:
            continue
        kind = rng.choice(['blocks', 'wedges', 'ladder', 'ladder_along', 'random'])
        if kind == 'blocks':
            w, x0, x1 = cube_field(0.0, seed=int(rng.integers(1000)), walls=False)
        elif kind == 'wedges':
            w, x0, x1 = wedge_field(0.0, walls=False)
        elif kind == 'ladder':
            w, x0, x1 = slot_ladder(0.0, walls=False)
        elif kind == 'ladder_along':
            w, x0, x1 = slot_ladder(0.0, along=True, length=0.9, walls=False)
        else:
            w, x0, x1 = random_module(int(rng.integers(1000)), x0=0.0, length=0.9, walls=False)
        rot = int(rng.integers(4))
        mods.append((t, rot, w, (x0 + x1) / 2.0, kind))
        kinds[t] = 'uneven'

    def local(x, y, t, rot, xc):
        u, v = x - t[0], y - t[1]
        for _ in range(rot):
            u, v = v, -u
        return u + xc, v

    # Stairs (p_stairs): one flat tile with open edges only to two opposite flat neighbours
    # becomes a stairs block, 0.30 m high in the height map (the real risers 13 / 26 / 38 cm
    # read as obstacles above 25 cm), crossed straight through. Own random stream, so the
    # courses without stairs stay the same.
    stairs = []
    srng = np.random.default_rng(seed + 9000)
    if p_stairs > 0 and srng.random() < p_stairs:
        cands = []
        for t in tiles:
            if t == (0, 0) or kinds[t] != 'flat':
                continue
            for di, dj in ((1, 0), (0, 1)):
                a, b = (t[0] - di, t[1] - dj), (t[0] + di, t[1] + dj)
                # (the course: the tiles before and after the stairs are always flat)
                ends_open = all(n in tile_set and edges.get(ekey(t, n)) == 'open'
                                and kinds.get(n) == 'flat' and n != (0, 0) for n in (a, b))
                sides = [(t[0] + dj, t[1] + di), (t[0] - dj, t[1] - di)]
                if ends_open and all(edges.get(ekey(t, n)) != 'open' for n in sides):
                    cands.append((t, (di, dj)))
        if cands:
            t, axis = cands[int(srng.integers(len(cands)))]
            stairs.append((t, axis))
            kinds[t] = 'stairs'

    def fn(x, y):
        h = np.zeros(np.broadcast(x, y).shape)
        for t, rot, w, xc, _ in mods:
            near = (np.abs(x - t[0]) < 0.5) & (np.abs(y - t[1]) < 0.5)
            if near.any():
                u, v = local(x, y, t, rot, xc)
                h = np.where(near, w.fn(u, v), h)
        for t, _ in stairs:
            h = np.where((np.abs(x - t[0]) < 0.45) & (np.abs(y - t[1]) < 0.45), 0.30, h)
        return h

    def footprint(x, y):
        on = np.zeros(np.broadcast(x, y).shape, dtype=bool)
        for t, rot, w, xc, _ in mods:
            near = (np.abs(x - t[0]) < 0.5) & (np.abs(y - t[1]) < 0.5)
            if near.any():
                u, v = local(x, y, t, rot, xc)
                on |= near & w.footprint(u, v)
        return on
    extent = ((-1.6, ni + 0.6), (j0 - 1.6, j0 + nj + 0.6))
    world = FnWorld(fn, footprint, segs, seed=seed, extent=extent)
    world.curtains = curtains
    world.stairs = stairs
    world.edges = edges
    add_near_zone(world)
    if occlusion:
        add_occlusion(world)
    # Reachable tiles and BFS distance from the start (through open edges).
    dist, q = {(0, 0): 0}, deque([(0, 0)])
    while q:
        c = q.popleft()
        for di, dj in NBR:
            n = (c[0] + di, c[1] + dj)
            if n in tile_set and n not in dist and edges.get(ekey(c, n)) == 'open':
                dist[n] = dist[c] + 1
                q.append(n)
    truth = {'tiles': kinds, 'edges': edges, 'dist': dist, 'size': (ni, nj, j0),
             'modules': {str(t): (k, rot) for t, rot, _, _, k in mods},
             'curtains': [c[0] for c in curtains],
             'stairs': [list(t) for t, _ in stairs]}
    return world, truth


def score(out, truth):
    """Compare the run with the true course."""
    tm, ex = out['tm'], out['ex']
    reach = set(truth['dist'])
    known = {t for t, i in tm.tiles.items() if i.kind != 'unknown' or i.visited}
    visited_seq = [(0, 0)] + [eval(s.split('->')[1]) for s in ex.done_steps
                              if s.split('->')[0] in ('WALK', 'CROSS', 'CLIMB')]
    kind_err = [(t, i.kind, truth['tiles'].get(t)) for t, i in tm.tiles.items()
                if i.kind in ('flat', 'uneven') and t in truth['tiles']
                and i.kind != truth['tiles'][t]]
    false_open, false_wall = [], []
    for k, e in tm.edges.items():
        tr = truth['edges'].get(k)
        if tr is None or e.fixed:
            continue
        if e.state == 'open' and tr == 'wall':
            false_open.append(k)
        if e.state == 'wall' and tr == 'open':
            false_wall.append(k)
    return {
        'coverage': len(known & reach) / max(1, len(reach)),
        'reachable': len(reach), 'visited': len(set(visited_seq)),
        'moves': len(visited_seq) - 1, 'revisits': len(visited_seq) - len(set(visited_seq)),
        'kind_errors': len(kind_err), 'kind_error_list': [str(k) for k in kind_err][:6],
        'false_open': len(false_open), 'false_wall': len(false_wall),
        'false_open_list': [str(k) for k in false_open][:6],
        # 16 Nov: false walls, solid or not, and whether a module is on either side (would
        # an 'ignore tiles outside the walls' filter drop a real module?)
        'false_wall_list': [[str(k), bool(tm.edges[k].solid),
                             any(str(t) in truth['modules'] for t in k)] for k in false_wall],
        'goals': len(ex.goals), 'failed_goals': sum(1 for g in ex.goals if g[1] != 'ARRIVED'),
        'curtains': len(truth.get('curtains', [])),
        'curtains_found': sum(1 for k in truth.get('curtains', [])
                              if tm.edges.get(k) is not None and tm.edges[k].state == 'curtain'),
        'false_curtains': sum(1 for k, e in tm.edges.items() if e.state == 'curtain'
                              and k not in truth.get('curtains', [])),
        'stairs': len(truth.get('stairs', [])),
        'stairs_marked': sum(1 for t in truth.get('stairs', []) if tuple(t) in tm.stairs),
        'false_stairs': sum(1 for t in tm.stairs if list(t) not in truth.get('stairs', [])),
        'climbs': sum(1 for s in ex.done_steps if s.startswith('CLIMB')),
    }


def one(args):
    seed, mode, pkg, out_dir, ni, nj, door_offset = args[:7]
    always_png = len(args) > 7 and args[7]
    bridge = args[8] if len(args) > 8 else None
    occlusion = args[9] if len(args) > 9 else True
    start_err = args[10] if len(args) > 10 else None     # (m, deg): start pose off the centre
    snap = args[11] if len(args) > 11 else True
    p_curtain = args[12] if len(args) > 12 else 0.0
    p_stairs = args[13] if len(args) > 13 else 0.0
    start_room = args[14] if len(args) > 14 else True
    t0 = time.time()
    world, truth = make_course(seed, ni=ni, nj=nj, pkg=pkg, door_offset=door_offset,
                               occlusion=occlusion, p_curtain=p_curtain, p_stairs=p_stairs,
                               start_room=start_room)
    goal = None
    if mode == 'goal':
        far = max(truth['dist'].items(), key=lambda kv: (kv[1], kv[0]))
        goal = far[0]
    from lite3_tiles.executor import ExecParams
    params = ExecParams(curtain_checks=occlusion,     # the fake detector needs the occlusion
                        stairs_looks=p_stairs > 0)  # face modules seen from the side
    if bridge is not None:
        params.rugged_bridge = bridge
    # LITE3_SIDE_MIN_GAP: as side_min_gap:= (SideCross and, since 21 Nov, SideOff)
    params.side.min_gap = float(os.environ.get('LITE3_SIDE_MIN_GAP', '0') or 0)
    if os.environ.get('LITE3_SIDE_CROSS', '0') == '1':   # SideCross, as side_cross:=true
        params.side_cross = True
        if os.environ.get('LITE3_LADDER_DETECT', '0') == '1':     # as ladder_detect:=true
            params.side.cases = os.environ.get('LITE3_SIDE_CASES', 'C').upper()
    start = (0.0, 0.0, 0.0)
    if start_err:
        import numpy as np
        r = np.random.default_rng(seed + 7000)
        m, d = start_err
        start = (float(r.uniform(-m, m)), float(r.uniform(-m, m)),
                 math.radians(float(r.uniform(-d, d))))
    out = simulate(world, start, goal, seed=seed, pkg=pkg,
                   duration=400.0 if mode == 'goal' else 1200.0, params=params,
                   snap=snap, start_room=start_room)
    sc = score(out, truth)
    res = {'seed': seed, 'mode': mode, 'goal': list(goal) if goal else None,
           'start': [round(start[0], 3), round(start[1], 3), round(math.degrees(start[2]), 1)],
           'grid': [round(out['tm'].grid.x0, 3), round(out['tm'].grid.y0, 3),
                    round(math.degrees(out['tm'].grid.yaw), 1)],
           'status': out['status'],
           't': round(out['t'], 1), 'contact': out['contact'],
           'aborted': 'ABORTED' in out['states'],
           'rugged_zones': out['states'].count('SWITCH_TO_RUGGED'),
           'rugged_holds': out['states'].count('RUGGED_HOLD'),
           'steps': out['ex'].done_steps, 'cpu_s': round(time.time() - t0, 1),
           'modules': truth['modules'],
           'modules_found': {str(k): list(v) for k, v in out['tm'].modules.items()}, **sc}
    res['ok'] = bool((out['status'] == 'ARRIVED' if mode == 'goal'
                      else out['status'] == 'EXPLORED' and sc['coverage'] >= 0.95)
                     and out['contact'] == 0 and not res['aborted'])
    if (not res['ok'] or always_png) and out_dir:
        res['picture'] = draw(out, truth, world, os.path.join(out_dir, f'{mode}_{seed}.png'), res)
        with open(os.path.join(out_dir, f'{mode}_{seed}.log'), 'w') as f:
            f.write('\n'.join(out['ex'].log))
    if out_dir:                       # one line per run as it finishes: a pause loses nothing
        with open(os.path.join(out_dir, 'results.jsonl'), 'a') as f:
            f.write(json.dumps(res) + '\n')
    return res


def draw(out, truth, world, path, res):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    ni, nj, j0 = truth['size']
    xs = np.arange(-0.7, ni - 0.3, 0.02)
    ys = np.arange(j0 - 0.7, j0 + nj - 0.3, 0.02)
    xx, yy = np.meshgrid(xs, ys)
    fig, ax = plt.subplots(figsize=(ni * 1.6 + 1, nj * 1.6 + 1))
    ax.imshow(world.fn(xx, yy) * 100, origin='lower', extent=(xs[0], xs[-1], ys[0], ys[-1]),
              cmap='Greys', vmin=-12, vmax=20)
    for s in world.wall_segs:
        ax.plot([s[0], s[2]], [s[1], s[3]], color='black', lw=3)
    tm = out['tm']
    colours = {'flat': '#2b8a3e', 'uneven': '#e8590c', 'blocked': '#c92a2a'}
    for t, info in tm.tiles.items():
        if info.kind in colours:
            c = tm.grid.corners(t)
            ax.fill(c[:, 0], c[:, 1], color=colours[info.kind], alpha=0.18)
    for k, e in tm.edges.items():
        tr = truth['edges'].get(k)
        if e.state == 'unknown' or e.fixed or tr is None:
            continue
        a, b = k
        d = [i for i, (du, dv, _) in enumerate(((1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0)))
             if (a[0] + du, a[1] + dv) == b][0]
        line = tm.grid.edge_line(a, d)
        wrong = (e.state == 'open') != (tr == 'open')
        ax.plot(line[:, 0], line[:, 1], color='#f03e3e' if wrong else '#1c7ed6',
                lw=4 if wrong else 1.5, alpha=0.9 if wrong else 0.5)
    tr_xy = np.array([(r[1], r[2]) for r in out['trace']])
    ax.plot(tr_xy[:, 0], tr_xy[:, 1], color='#7048e8', lw=2)
    ax.plot(0, 0, 'o', color='#7048e8')
    ax.set_title(f"random course {res['seed']}, {res['mode']}: {res['status']} in "
                 f"{res['t']:.0f} s, "
                 f"wall contact {res['contact']}, coverage {res['coverage']:.0%}\n"
                 'purple: path; tiles: green flat / orange module (tile map); blue: edges as '
                 'mapped (thick red: wrong)', fontsize=9)
    ax.set_aspect('equal')
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return path


def seeds_of(text):
    out = []
    for part in text.split(','):
        if '-' in part:
            a, b = part.split('-')
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--mode', nargs='+', default=['explore', 'goal'])
    ap.add_argument('--jobs', type=int, default=20)
    ap.add_argument('--size', type=int, nargs=2, default=[5, 4])
    ap.add_argument('--terrain-pkg', default=DEFAULT_PKG)
    ap.add_argument('--out', default='/tmp/tiles_random')
    ap.add_argument('--show', type=int, help='run one seed, print its full log')
    ap.add_argument('--door-offset', type=float, default=0.05,
                    help='doorway middle up to this far off the tile line (m)')
    ap.add_argument('--rugged-bridge', type=int, default=None,
                    help='ExecParams.rugged_bridge (0: never keep the rugged gait between '
                         'modules, for comparison)')
    ap.add_argument('--start-error', type=float, nargs=2, default=None, metavar=('M', 'DEG'),
                    help='start pose up to M metres and DEG degrees off the tile centre')
    ap.add_argument('--no-snap', action='store_true', help='no grid snap onto the walls')
    ap.add_argument('--curtains', type=float, default=0.0,
                    help='chance that an opening (without a doorway) has a curtain across')
    ap.add_argument('--stairs', type=float, default=0.0,
                    help='chance that a course gets a stairs block (a straight-through tile)')
    ap.add_argument('--no-occlusion', action='store_true',
                    help='sensors see through walls (the 7 Nov runs), for comparison')
    ap.add_argument('--open-start', action='store_true',
                    help='the old courses: start sides as the maze made them, only the wall '
                         'behind the start closed (default: a 3-walled start room)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ni, nj = a.size
    if a.show is not None:
        r = one((a.show, a.mode[0], a.terrain_pkg, a.out, ni, nj, a.door_offset, True,
                 a.rugged_bridge, not a.no_occlusion, a.start_error, not a.no_snap,
                 a.curtains, a.stairs, not a.open_start))
        print(json.dumps({k: v for k, v in r.items() if k != 'steps'}, indent=1))
        print('steps:', ', '.join(r['steps']))
        return
    jobs = [(s, m, a.terrain_pkg, a.out, ni, nj, a.door_offset, False, a.rugged_bridge,
             not a.no_occlusion, a.start_error, not a.no_snap, a.curtains, a.stairs,
             not a.open_start)
            for s in seeds_of(a.seeds) for m in a.mode]
    from multiprocessing import Pool
    with Pool(min(a.jobs, len(jobs))) as pool:
        results = pool.map(one, jobs, chunksize=1)
    with open(os.path.join(a.out, 'results.json'), 'w') as f:
        json.dump(results, f, indent=1)
    for mode in a.mode:
        rs = [r for r in results if r['mode'] == mode]
        ok = [r for r in rs if r['ok']]
        print(f'\n== {mode}: {len(ok)}/{len(rs)} ok')
        for r in rs:
            if not r['ok']:
                print(f"  seed {r['seed']:3d}: {r['status']:9s} t={r['t']:6.1f} contact="
                      f"{r['contact']} aborted={r['aborted']} coverage={r['coverage']:.0%} "
                      f"false_open={r['false_open']} false_wall={r['false_wall']} "
                      f"kind_err={r['kind_errors']} goals={r['goals']}/{r['failed_goals']}")
        if rs:
            import statistics as st
            print(f"  time median {st.median(r['t'] for r in rs):.0f} s; tile kind errors "
                  f"{sum(r['kind_errors'] for r in rs)}; false open edges "
                  f"{sum(r['false_open'] for r in rs)}; false walls "
                  f"{sum(r['false_wall'] for r in rs)}; revisits "
                  f"{sum(r['revisits'] for r in rs)}")


if __name__ == '__main__':
    main()
