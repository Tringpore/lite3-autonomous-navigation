"""
Curtains and map freezes (8 Nov): the camera check, and when the tile map stops updating.

CURTAINS. The course has curtains; the lidar sees hanging fabric as a wall, so a curtain on
the only way would end the run ('no way', or EXPLORED early). The scene teammate's model
recognises curtains in a camera image. It is not run on a stream (CPU, and the course bridge):
the executor asks for one photo only when it matters:

  after a step, the walls in the camera's view (ahead +-fov_deg, within range) that the
  camera has not checked yet and that border a tile the robot has not been on (also unseen
  edges with part of a wall in view); and when LOOK can't see the next tile, that edge.

Then CHECK: stand still (settle_s), ask for one check (Executor.curtain_request; tile_executor
calls the detector's service, the simulators answer with a fake detector), wait up to
timeout_s. Each detection is a bearing (from the image box), a confidence and, when the
detector measured it from depth, a range (curtain_detector's range_m, from the body centre; 21
Nov). The wall the bearing hits first (a ray through the tile grid) is a curtain only if the ray
meets it within range_tol of that range (21 Nov C12: a curtain 1.0-1.18 m off to the right was
pinned to the unread edge 0.5 m straight ahead, which the ray crossed first; without a range,
the first wall, as before). That wall becomes a curtain (TileMap.set_curtain: passable,
never back to a wall); the other walls asked about are marked checked and not asked again.
A curtain edge costs a little more to plan through (PlanParams.curtain_edge_cost) and is
walked through slowly, aimed at its middle, with the tile map frozen.

21 Nov (the YOLO model; the competition has no curtain_last: the robot finds them itself; a
curtain is always between two flat tiles, usually INSIDE the course; the lidar reads it as a
wall, so the camera is the only signal). With the mission (Mission._curtain_sides etc.):
  candidates   an edge the lidar reads as a wall, or not read with part of a wall in view, or
               an opening narrower than narrow_open_m (a curtain drawn part way); not set by
               hand, not checked, not walked through; floor on the robot's side (identified
               flat / stood on level) and, behind it, flat floor or a tile not seen yet (never
               a module, stairs, blocked, a room); with the arena known, the far tile still
               possibly in the course (some placement of the arena round the course known).
               A room's own walls are asked from its doorway (the tile before a curtain often
               reads as a room: its side walls and the curtain). Boundary walls (far tile
               outside every placement) are left to the end-of-run exit search.
  evidence     need_hits frames that saw a curtain on the wall (k of n, over the run:
               TileMap.curtain_hits), the detections pinned by a ray from the camera (~25 cm
               ahead of the body's centre) to the first wall.
  free checks  where the robot stands still anyway (after a step or a face turn, the room
               photos): the candidates in view; a hit is asked again at once; misses from close
               (free_near_m) counted, at most free_asks, never 'checked'.
  targeted     nothing reachable left: the robot goes to face the best candidate whose far tile
               it cannot reach otherwise (inside every placement first, then not seen yet, then
               the cheapest): from the tile before the near one (~1.5 m: from the near tile's
               centre the camera, pitched down, sees only the curtain's bottom), then closer,
               targeted_frames frames each; a wall without need_hits is asked once more at the
               end (rounds_max rounds), then checked. Before one-way stairs too.
  a curtain    far tile inside every placement (or no arena): TileMap.set_curtain and the far
               tile drawn flat (TileMap.draw_flat, kept until stood on): exploring goes on
               through it. Inside some placements only: kept as a wall until the placements
               pin it or nothing else is left, then opened (inside) or the exit curtain.
  the proof    the crossing (Executor, CurtainWalk) must make good prove_share of what it is
               told over prove_m at the curtain line, and not pitch: else back off; once more
               (prove_retries), then a wall again (not fixed: asked again in the final round;
               fixed after prove_fixed_after failures).
  exit search  the inside explored, rooms done, no way out known: boundary walls, nearest
               first; a curtain is the exit curtain, crossed, EXITED beyond it.
  no detector  tile_executor asks the service per check; one that is down answers nothing at
               once (CheckCurtain.give(None)) and is said in T1.

Requirements for the curtain model (the scene teammate):
  1. a ROS service, std_srvs/Trigger on /curtain_detector/check: on a call, take ONE colour
     frame from the RealSense, run the model, answer;
  2. response.message = JSON {"detections": [{"bearing_deg": b, "confidence": c}, ...]}:
     b = the horizontal angle of the curtain's middle from the camera axis, + to the left
     (from the box centre and the camera's horizontal field of view); success = false if no
     frame or the model failed; optionally "range_m": the horizontal distance from the body
     centre to the curtain (curtain_detector sends it when depth gave one, 21 Nov);
  3. under ~1 s per call on the robot's computer, not slowing the rest down;
  4. no answer for a frame without curtains: an empty list.

MAP FREEZE. The tile map is not updated while the readings can't be trusted:
  - a routine that says so (freeze_map): going through a curtain (the fabric over the
    sensors), climbing stairs (big pitch, risers that look like walls);
  - the body tilted more than tilt_deg, or rocking faster than rate_dps (roll / pitch).
It stays frozen after_s longer (a curtain swinging back), and after it, what the map held
before is kept for protect_s (TileMap.protect): the elevation map may still hold junk from
the freeze. Only the tile map freezes: the terrain node keeps its live map. Coming out from
under a curtain, `curtain_done` is set: the caller then clears the height map within
clear_r of the robot (lite3_elevation_mapper ~/clear) and the terrain node's cell memory. The
fabric seen right beside the body stays in the map as tall cells otherwise (later floor readings
are gated out, and the floor that close is out of view): walls that aren't there (8 Nov).
"""

from dataclasses import dataclass
import math
from typing import List, Optional, Sequence, Set, Tuple

from .routines import Cmd, DONE, Obs, Routine, RUNNING
from .tiles import DIRS, edge_key, EdgeInfo, EdgeKey, TileMap


@dataclass
class CurtainParams:
    fov_deg: float = 35.0           # camera half field of view used
    range_m: float = 2.5            # walls further than this: not checked
    settle_s: float = 0.5           # stand still before the photo
    timeout_s: float = 4.0          # no answer: give up (the walls stay unchecked)
    min_conf: float = 0.5
    min_blocked: float = 0.1        # an unseen edge with this share of wall in view counts
    # m/s through a curtain (21 Nov: was 0.10; 23 Nov, the user: 0.24, the flat walk's speed)
    speed: float = 0.24
    # 17 Nov, the user: the tiles before and after a curtain are always flat. Only walls
    # between tiles not known as terrain are checked (not the edge of a module).
    # 22 Nov, the user: the terrain before and after a curtain is not necessarily flat ground:
    # off, a module's edge may be a curtain too.
    flat_only: bool = False
    # 22 Nov: through a curtain in the rugged gait unless both sides are known flat floor
    # (the tile behind it is never seen before: the lidar stops at the cloth). The terrain
    # node holds the rugged gait (RUGGED_HOLD) standing, rugged_settle_s for the gait switch
    # (at most rugged_wait_max_s for the hold, else on as before); the crossing's proof then
    # stops for a pitch only over terrain_tilt_deg (a module behind it tilts the body).
    # 23 Nov layout study, class D (runs 2, 8, 10, 19, 21): a module, the stairs' end or a low
    # tile either side pitched the body 12-34 deg through real curtains, rejected ('body
    # pitched'). Was 25; 90: there the proof is the distance made good only (a wall stops the
    # robot), the terrain crossed in the rugged hold.
    rugged_unless_flat: bool = True
    # 23 Nov, the user: always in the rugged gait before going through, both sides flat too
    rugged_always: bool = True
    rugged_settle_s: float = 1.5
    rugged_wait_max_s: float = 6.0
    terrain_tilt_deg: float = 90.0
    # 21 Nov (the YOLO model; the mission's candidate rules, Mission._curtain_sides). A wall is
    # a curtain once need_hits frames saw it (k of n, over the run: TileMap.curtain_hits); a
    # free photo (the robot standing still anyway) asks a wall at most free_asks frames that
    # miss, a hit asked again at once; a targeted check (the robot gone to face the wall: from
    # the tile before, ~1.5 m, then from the near tile) asks up to targeted_frames per stop;
    # a wall faced in rounds_max rounds of those (the second only once nothing else is left)
    # without need_hits is checked (never asked again).
    free_asks: int = 2
    free_near_m: float = 1.6        # ... misses from this close count whole, further half
    free_min_m: float = 0.45        # ... from the camera nearer than this: not at all
    # no free photo this long after the height map round the robot was cleared (a curtain
    # walked through, a height jump: TileMap.cleared_t), nor while the freeze before it lasts
    free_after_clear_s: float = 4.0
    # a wall is in view with view_min of its 5 points seen (curtains.view_points); a free
    # photo's miss counts only with view_miss_min of them (most of the wall in the picture)
    view_min: int = 2
    view_miss_min: int = 3
    # 23 Nov curtain review (R8): a wall a targeted check faced well (head-on within
    # faced_deg, from free_near_m at most, a frame answered, no detection doubted on it) is
    # not asked again in the final round
    faced_deg: float = 15.0
    # A detection with a range (curtain_detector's range_m, body centre to the fabric) pins
    # the wall its ray meets only that close to the range (curtain_detect 6f74e65, C11 / C12);
    # otherwise 'not it' and that wall is not counted as a miss (a curtain further on: checked
    # again from closer, the targeted round's next stop).
    range_tol: float = 0.35
    # the colour camera ~25 cm ahead of the body's centre (HANDOFF): what is in view is seen
    # from there (the view test); the detector's bearings and ranges are from the body's
    # centre (curtain_detector corrects them), so the rays to pin them start there
    camera_ahead_m: float = 0.25
    stand_back_m: float = 0.25      # a targeted check steps back this far first (0: off)
    # after walking through a curtain, stand still this long (the map frozen for it, then the
    # clear and a new map: MapFreeze after_s + after_clear_s and an update) before the next step
    after_cross_s: float = 3.0
    # (21 Nov, the teammates' detector votes 2 of 3 frames within one call: one call with a
    # pinned detection is a curtain; was 2 hits)
    need_hits: int = 1
    targeted_frames: int = 1
    rounds_max: int = 2
    # at most this many targeted rounds per run, and per tile behind the walls (a walled-off
    # block inside the arena has many walls round it)
    max_targeted: int = 12
    walls_per_tile: int = 2
    # an opening narrower than this may be a curtain drawn part way (a candidate too)
    narrow_open_m: float = 0.45
    # The crossing proves it (Executor, CurtainWalk): over the first prove_m commanded from
    # prove_lead_m before the body's front meets the curtain line, less than prove_share of it
    # made good (odometry), or the body pitched over the WALK tilt limit (ExecParams
    # walk_tilt_deg for walk_tilt_s): not a curtain; back off at most back_m, the edge a wall.
    prove_m: float = 0.40
    prove_share: float = 0.35
    prove_lead_m: float = 0.05
    prove_retries: int = 1          # a failed proof is tried again once before the wall
    # proofs failed (in all) before the wall is fixed for good (a wall again before that, but
    # its flat drawing kept out and asked once more at the end)
    prove_fixed_after: int = 4
    body_front_m: float = 0.31      # m, body centre to its front (the Lite3 is 0.61 m long)
    back_m: float = 0.30
    back_speed: float = 0.10
    # 23 Nov curtain review (R0): a CROSS through a camera curtain (every curtain step after
    # the rugged hold, terrain either side) is proved the same way, by the distance made good
    # only; not through the curtain line this long after its start: not a curtain either
    # (sim_curtain_course false_wall: 90 s pushes into the wall, over and over, to the end).
    cross_prove_s: float = 30.0
    # 23 Nov layout study (the user: through a curtain, the tile behind may be the roller):
    # the WALK through a curtain onto a tile not known flat floor stops where its proof would
    # start (the body's front prove_lead_m before the curtain line) and the rest of the step
    # is a CROSS by the terrain node, which proves the curtain itself (R0), the roller's dash
    # armed; held right past the cloth, the push through is the dash (stand, then the roller
    # speed straight on). Runs 1017 / 1408: the WALK went on onto the pipe 0.4 s after the
    # proof, nose up 38 deg.
    roller_handover: bool = True
    # The end-of-run exit search (Mission._exit_search): at most this many walls faced.
    max_exit_checks: int = 8


@dataclass
class FreezeParams:
    tilt_deg: float = 12.0
    rate_dps: float = 90.0
    after_s: float = 1.0
    protect_s: float = 3.0
    clear_r: float = 0.9            # m around the robot cleared after a curtain
    after_clear_s: float = 1.0      # ... and frozen this much longer, for a map made after it
    # Odometry height jumps (17 Nov C2: turning in place on the slope, FAST-LIO's z rose 43 cm
    # in 1.5 s and fell back, x / y ~5 cm; the height map drew the floor ahead 40 cm high, the
    # slope-ladder edge read a solid wall and explore ended). z changing more than z_jump_m
    # within z_window_s (not climbing): frozen until z is steady (within z_steady_m for
    # z_steady_s), then the height map is cleared round the robot as after a curtain. Walking
    # up a 15 deg slope at 0.15 m/s changes z ~2 cm in 0.5 s; FAST-LIO's z wobbles ~5 cm in
    # the rugged gait even on flat floor (C2 568-578 s: 7 cm in 0.6 s), its false jumps on
    # the slope were 35-60 cm (C2 580, 587, 595, 599 s).
    z_jump_m: float = 0.15
    z_window_s: float = 0.5
    z_steady_m: float = 0.06
    z_steady_s: float = 1.0
    # A real step is no odometry jump (18 Nov D1: stepping down into the ladder's bed and onto
    # the floor tile before the curtain, both 7-14 cm low, z fell over z_jump_m with the gait's
    # bounce; each time the height map was cleared within 3 m and module kinds forgotten, the
    # map needed to get off the ladder gone). A z change of the sign of a step the step
    # detector saw within step_recent_s (up or down, step_min_m or more), no more than
    # step_match_m from its size and no more than step_max_m in all (FAST-LIO's false jumps
    # were 35-60 cm), with the odometry's x / y not latched as jumping, is that step.
    step_recent_s: float = 8.0
    step_min_m: float = 0.06
    step_match_m: float = 0.10
    # 22 Nov F2 / F19: FAST-LIO's z rose 15-30 cm with the robot standing still and the step
    # detector seeing the step ahead: taken for that step (no clear), the map drawn 30 cm off,
    # 'nothing left to explore'. A real step moves the body (21-26 cm in the second before on
    # F8 / F13 / F20): it explains a z change only with this much travel in step_move_s.
    step_move_m: float = 0.04
    step_move_s: float = 1.0
    step_max_m: float = 0.30


def _edge_dir(a, b) -> int:
    return [k for k, (du, dv, _) in enumerate(DIRS) if (a[0] + du, a[1] + dv) == b][0]


def _terrain(tm: TileMap, t) -> bool:
    """Say if the tile is known terrain: the identifier's kind if any, else the map's."""
    mod = tm.module(t) if hasattr(tm, 'module') else None
    if mod:
        return mod[0] != 'flat'
    return tm.tile(t).kind in ('uneven', 'blocked', 'stairs') or t in tm.stairs


MODULES = ('ladder', 'blocks', 'ramps', 'stairs', 'roller')    # module_kind's terrain kinds


def default_floor(tm: TileMap, t) -> bool:
    """Say if tile t is floor without the mission's view: stood on as flat, or the map's flat."""
    if t in tm.stairs:
        return False
    mod = tm.module(t) if hasattr(tm, 'module') else None
    if mod:
        return mod[0] == 'flat'
    info = tm.tile(t)
    return info.kind == 'flat' or (info.visited and info.kind == 'unknown') \
        or t in tm.__dict__.get('stood_flat', ())


def far_ok(tm: TileMap, t, terrain_ok: bool = False) -> bool:
    """
    Say if tile t may lie behind a curtain: flat floor or not seen yet, never stood on.

    Never a module (the identifier's ladder / blocks / ramps / stairs), the map's 'uneven' /
    'blocked' (a low flat tile the identifier calls flat is floor), stairs, a room or a tile
    reading as one (the tiles each side of a curtain are always flat floor, 21 Nov, the user).
    terrain_ok (22 Nov, the user: not always flat): a module or the map's 'uneven' too, never
    the stairs, 'blocked', a room.
    """
    info = tm.tile(t)
    if info.visited or t in tm.stairs:
        return False
    rooms = set(getattr(tm, 'rooms', {})) | set(getattr(tm, 'room_candidates', {})) \
        | set(getattr(tm, 'room_off_limits', ()))
    if t in rooms:
        return False
    mod = tm.module(t) if hasattr(tm, 'module') else None
    if mod and mod[0] in MODULES:
        return terrain_ok and mod[0] != 'stairs' and info.kind != 'blocked'
    if info.kind in ('unknown', 'flat'):
        return True
    return info.kind == 'uneven' and (terrain_ok or bool(mod) and mod[0] == 'flat')


def curtain_like(e: EdgeInfo, narrow: float = 0.45, min_blocked: float = 0.1) -> bool:
    """
    Say if an edge may hide a curtain.

    A wall, or (21 Nov review) an edge not read with part of a wall in view, or an opening
    narrower than `narrow` (a curtain drawn part way).
    """
    if e.state == 'wall':
        return True
    if e.state == 'unknown':
        return e.blocked >= min_blocked
    return e.state == 'open' and 0.0 < e.gap < narrow


def curtain_sides(tm: TileMap, key: EdgeKey, floor=None, rooms_ok: bool = False,
                  terrain_ok: bool = False):
    """
    Return (near, far) if edge `key` may be a curtain, else None (21 Nov, the YOLO model).

    A wall the lidar reads (not a wall set by hand: the start room's virtual walls, the exit
    curtain named by hand; not checked by the camera, not walked through) with floor on the
    near side (`floor(t)`, default_floor without the mission) and far_ok on the other, neither
    side a room (rooms_ok: a room's own walls too, from the room's side: the photos from its
    doorway ask them). The far side not seen yet first (a curtain hides what is behind it).
    terrain_ok (22 Nov, the user: the terrain each side is not always flat): the near side a
    module too (not a ladder or the stairs), the far side as far_ok's terrain_ok.
    """
    e = tm.edges.get(key)
    if e is None or e.fixed or e.checked or e.virtual or key in tm.passed \
            or key in tm.not_curtains or not curtain_like(e):
        return None
    floor = floor or (lambda t: default_floor(tm, t))
    rooms = set(getattr(tm, 'rooms', {})) | set(getattr(tm, 'room_candidates', {}))
    if any(t in rooms for t in key) and not rooms_ok:
        return None
    a, b = key

    def near_ok(n):
        # a room's own tile (seen, not stood on) only with rooms_ok: its back / side walls from
        # its doorway (the tile before a curtain often has two side walls: a 'room')
        # (23 Nov curtain review, R7: a room on terrain too, with terrain_ok, as any tile)
        if n in rooms and not rooms_ok:
            return False
        if floor(n) or (n in rooms and tm.tile(n).kind == 'flat'):
            return True
        if not terrain_ok or n in tm.stairs:
            return False
        mod = tm.module(n) if hasattr(tm, 'module') else None
        return (tm.tile(n).kind == 'uneven' or bool(mod)) and not (
            mod and mod[0] in ('ladder', 'stairs'))
    out = [(n, f) for n, f in ((a, b), (b, a)) if near_ok(n) and far_ok(tm, f, terrain_ok)
           and f not in rooms]
    if not out:
        return None
    out.sort(key=lambda nf: (tm.tile(nf[1]).kind != 'unknown', not tm.tile(nf[0]).visited))
    return out[0]


VIEW_SAMPLES = (0.2, 0.35, 0.5, 0.65, 0.8)   # points along a wall for the view test


def view_points(tm: TileMap, key: EdgeKey, x: float, y: float, yaw: float, p: CurtainParams
                ) -> int:
    """
    Return how many of the wall's VIEW_SAMPLES points the camera at (x, y, yaw) sees.

    Seen = in the camera's field and range, and nothing mapped in front of it (8 Nov: a
    curtain behind another wall was marked 'checked, no curtain' from a photo that couldn't
    see it). 23 Nov curtain review (R2b): the middle alone was the test; at 0.4 m a 16 deg yaw
    put the middle out of the field with half the curtain in the picture (sim seed 3).
    """
    a, b = key
    line = tm.grid.edge_line(a, _edge_dir(a, b))
    seen = 0
    for f in VIEW_SAMPLES:
        px, py = line[0] + f * (line[1] - line[0])
        dx, dy = px - x, py - y
        dist = math.hypot(dx, dy)
        if dist > p.range_m or dist < 0.15:      # (from the camera, ~25 cm ahead)
            continue
        rel = math.atan2(dy, dx) - yaw
        bearing = math.atan2(math.sin(rel), math.cos(rel))
        if abs(bearing) <= math.radians(p.fov_deg) and \
                wall_at_bearing(tm, x, y, yaw, bearing, dist + 0.1, first=True) == key:
            seen += 1
    return seen


def _in_view(tm: TileMap, key: EdgeKey, x: float, y: float, yaw: float, p: CurtainParams
             ) -> bool:
    """Say if the camera at (x, y, yaw) sees wall `key`: p.view_min of its points (R2b)."""
    return view_points(tm, key, x, y, yaw, p) >= p.view_min


def candidate_walls(tm: TileMap, x: float, y: float, yaw: float,
                    p: Optional[CurtainParams] = None, sides=None) -> List[EdgeKey]:
    """
    Unchecked walls in the camera's view that may be curtains.

    sides: the mission's rule (key -> (near, far) or None: Mission._curtain_sides): then a
    wall is asked in free photos at most p.free_asks times. None: as before 21 Nov (walls,
    or unseen edges partly blocked, bordering a tile not visited, flat_only).
    """
    p = p or CurtainParams()
    out = []
    for key, e in tm.edges.items():
        if sides is not None:
            if tm.curtain_free_asks.get(key, 0) >= p.free_asks or sides(key) is None:
                continue
        else:
            wallish = e.state == 'wall' or (e.state == 'unknown' and e.blocked >= p.min_blocked)
            if not wallish or e.fixed or e.checked:
                continue
            a, b = key
            if all(tm.tile(t).visited for t in (a, b)):
                continue
            if p.flat_only and any(_terrain(tm, t) for t in (a, b)):
                continue
        a = p.camera_ahead_m
        if _in_view(tm, key, x + a * math.cos(yaw), y + a * math.sin(yaw), yaw, p):
            out.append(key)
    return sorted(out)


def _through_gap(e, px: float, py: float, margin: float = 0.05) -> bool:
    """
    Return True if the ray crosses an open edge inside the free run the map measured there.

    The ray passes floor the lidar saw, so the camera sees past it too (9 Nov: the doorway in
    front of a curtain hid it from every check, as its far tile was never visited; the map then
    flipped the curtain between wall and a 0.4 m hole, and the robot shuttled for minutes).
    Never through an edge once seen as a solid wall: that is a curtain read open.
    """
    if e.state != 'open' or e.solid or e.gap_xy is None:
        return False
    return math.hypot(px - e.gap_xy[0], py - e.gap_xy[1]) <= e.gap / 2.0 - margin


def wall_at_bearing(tm: TileMap, x: float, y: float, yaw: float, bearing: float,
                    range_m: float = 3.0, targets=(), first: bool = False
                    ) -> Optional[EdgeKey]:
    """Return the first wall / curtain edge a ray along yaw + bearing hits (cast_to_wall)."""
    return cast_to_wall(tm, x, y, yaw, bearing, range_m, targets, first)[0]


def cast_to_wall(tm: TileMap, x: float, y: float, yaw: float, bearing: float,
                 range_m: float = 3.0, targets=(), first: bool = False
                 ) -> Tuple[Optional[EdgeKey], float]:
    """
    Return the first wall / curtain edge (or one of `targets`) a ray along yaw + bearing hits.

    first=True: the first edge the ray crosses that could hide a curtain: it passes only edges
    the robot walked through, open edges between two tiles it has been on, and open edges where
    it crosses inside the free run the map measured (_through_gap). A curtain
    detection is pinned to that edge only, and a wall is 'in view' only if it is that edge:
    past an edge the map calls open, the ray once reached the outer wall behind a curtain
    whose edge read 'open', and that wall became the 'curtain' (random course 41, 8 Nov: the
    robot walked out through it). A curtain further away is checked from closer (Mission).
    """
    g = tm.grid
    a = yaw + bearing
    c, s = math.cos(a), math.sin(a)
    prev = g.tile_of((x, y))
    r = 0.0
    while r < range_m:
        r += 0.02
        cur = g.tile_of((x + r * c, y + r * s))
        if cur == prev:
            continue
        if abs(cur[0] - prev[0]) + abs(cur[1] - prev[1]) != 1:   # through a corner: skip
            if first:
                return None, math.inf
            prev = cur
            continue
        key = edge_key(prev, cur)
        if first:
            # A known curtain still hangs there: the camera can't see past it (8 Nov: walked
            # through once, it let the ray on to the wall behind, which became a 'curtain').
            e = tm.edge(prev, cur)
            st = e.state
            known_free = st != 'curtain' and (key in tm.passed or (st == 'open' and all(
                tm.tile(t).visited for t in key)) or _through_gap(e, x + r * c, y + r * s))
            if not known_free:
                return key, r - 0.01            # the crossing, to the middle of the last step
        elif key in targets or tm.edge(prev, cur).state in ('wall', 'curtain'):
            return key, r - 0.01
        prev = cur
    return None, math.inf


def cast_to_range(tm: TileMap, x: float, y: float, yaw: float, bearing: float, rng: float,
                  tol: float, ok) -> Tuple[Optional[EdgeKey], float]:
    """
    Return (edge, |r - rng|): the edge a ray crosses nearest rng (within tol), if ok(edge).

    23 Nov curtain review (R1): a detection whose ray first met a wall not asked about (or
    none) was dropped, though its range said where the fabric is. The crossing nearest that
    range is it, if the mission's rule (ok) allows a curtain there. None if a wall the map
    reads (or a known curtain) stands in front of it (nearer than rng - tol: the camera can't
    see past it), or the ray goes through a corner: (None, inf).
    """
    g = tm.grid
    a = yaw + bearing
    c, s = math.cos(a), math.sin(a)
    prev = g.tile_of((x, y))
    r = 0.0
    near = []                                # (|r - rng|, key) of the crossings within tol
    while r < rng + tol:
        r += 0.02
        cur = g.tile_of((x + r * c, y + r * s))
        if cur == prev:
            continue
        if abs(cur[0] - prev[0]) + abs(cur[1] - prev[1]) != 1:
            return None, math.inf            # (through a corner: not sure which edge)
        key = edge_key(prev, cur)
        e = tm.edges.get(key)
        if abs(r - rng) <= tol:
            near.append((abs(r - rng), key))
        elif e is not None and e.state in ('wall', 'curtain'):
            return None, math.inf            # a wall (or a known curtain) in front of it
        prev = cur
    if not near:
        return None, math.inf
    d, best = min(near)
    return (best, d) if ok(best) else (None, math.inf)


class CheckCurtain(Routine):
    """
    Stand still, ask for curtain checks of `walls`, wait for the answers (see above).

    One frame by default (as before 21 Nov): a detection on a wall makes it a curtain, the
    others are checked. confirm=True (the mission's checks, 21 Nov): every frame's hits and
    frames per wall are kept over the run (TileMap.curtain_hits / curtain_frames), and
    p.need_hits hits make a curtain (k of n); walls in `targeted` (the robot went there to face
    them) are asked p.targeted_frames frames, then checked only if check_after (the LOOK's
    photo; the mission decides itself after its rounds); the others (a free photo, the robot
    standing still anyway) get one more frame at once after a hit, and a stop without one is
    counted (TileMap.curtain_free_asks), never checked. found(key, far, notes): what a curtain
    does (Mission._curtain_found); default TileMap.set_curtain and the far tile drawn flat
    (TileMap.draw_flat). give(None): no detector: nothing learnt, at once.
    """

    name = 'CHECK'

    def __init__(self, walls: Sequence[EdgeKey], p: Optional[CurtainParams] = None,
                 confirm: bool = False, targeted: Sequence[EdgeKey] = (), found=None,
                 settle_s: Optional[float] = None, tm: Optional[TileMap] = None,
                 check_after: bool = False, sides=None):
        super().__init__(None)
        # the mission's curtain rule (key -> (near, far) or None): a detection pinning no wall
        # asked about may pin one at its range that the rule allows (_pin, R1); None: never
        self.sides = sides
        self.walls: Set[EdgeKey] = set(walls) | set(targeted)
        self.p = p or CurtainParams()
        self.confirm = confirm
        self.targeted: Set[EdgeKey] = set(targeted)
        self.found_cb = found
        self.settle_s = self.p.settle_s if settle_s is None else settle_s
        self.asked = False
        # (bearing rad, conf) or (bearing rad, conf, range m or None)
        self.answer: Optional[List[Tuple]] = None
        self.pose: Optional[Tuple[float, float, float]] = None
        self.found: List[EdgeKey] = []
        self.frames = 0                      # frames answered so far
        self.hits: dict = {}                 # wall -> hits in a row
        self.asking: Set[EdgeKey] = set(self.walls)   # walls the next frame is for
        self.t_ask: Optional[float] = None
        self.tm = tm                         # (confirm: the map, to pin the detections)
        self.check_after = check_after
        self.doubted: Set[EdgeKey] = set()   # pointed at, not at its range / not the best pin
        self.unpinned = False                # a detection that pinned no wall asked about
        self.notes: List[str] = []
        self.timed_out = False

    @property
    def request(self) -> Optional[Set[EdgeKey]]:
        """Return the walls to check while the routine waits for an answer (the caller asks)."""
        return self.asking if self.asked and self.answer is None else None

    def give(self, detections: Optional[List[Tuple[float, float]]]):
        if detections is None:              # no detector up: nothing learnt (as a timeout)
            self.answer, self.timed_out = [], True
            if not self.confirm:
                self.walls = set()
            return
        self.answer = list(detections)

    def _pin(self, tm: TileMap) -> Set[EdgeKey]:
        """
        Return the wall asked about that this call's detections pin (at most one), from the body.

        A detection pins the first wall its ray meets, if that is a wall asked about and (with a
        range) within range_tol of it. 21 Nov (C11-C16): every call that saw the curtain gave
        two detections 15-25 deg apart at one range, its two halves; one usually meets no wall
        asked about: one curtain, the best pin (closest range, else most confident) is it, the
        walls the others point at are only 'doubted' (not a miss). Detections that pin nothing
        set self.unpinned (the round's next stop is closer).
        """
        x, y, yaw = self.robot_xy[0], self.robot_xy[1], self.pose[2]
        pins = []
        for det in self.answer or []:
            bearing, conf = det[0], det[1]
            rng = det[2] if len(det) > 2 else None
            if conf < self.p.min_conf:
                continue
            key, dist = cast_to_wall(tm, x, y, yaw, bearing, first=True)
            if rng is not None and self.sides is not None and (
                    key is None or key not in self.asking or abs(dist - rng) > self.p.range_tol):
                # (R1) the ray's first crossing is not it: the crossing at the detection's
                # range, if nothing the map reads stands in front and the rule allows one there
                k2, d2 = cast_to_range(tm, x, y, yaw, bearing, rng, self.p.range_tol,
                                       lambda k: k in self.asking or self.sides(k) is not None)
                if k2 is not None:
                    if k2 not in self.asking:
                        self.asking.add(k2)
                        self.walls.add(k2)
                        self.notes.append(f'curtain at {math.degrees(bearing):+.0f} deg, '
                                          f'{rng:.2f} m: on {k2} (not asked about, at its range)')
                    pins.append((d2, -conf, k2))
                    continue
            if key is None or key not in self.asking:
                self.unpinned = True
                self.notes.append(f'curtain at {math.degrees(bearing):+.0f} deg: no wall '
                                  'asked about there')
                continue
            if rng is not None and abs(dist - rng) > self.p.range_tol:
                self.unpinned = True
                self.doubted.add(key)
                self.notes.append(f'curtain at {math.degrees(bearing):+.0f} deg, {rng:.2f} m: '
                                  f'{key} that way is {dist:.2f} m away: not it')
                continue
            pins.append((abs(dist - rng) if rng is not None else 0.0, -conf, key))
        if not pins:
            return set()
        best = min(pins)[2]
        self.doubted |= {k for _, _, k in pins if k != best}
        return {best}

    def _run(self, o: Obs) -> Tuple[Cmd, str]:
        if o.t - self.t0 < self.settle_s:
            return Cmd(), RUNNING
        if not self.asked:
            self.asked = True
            a = self.p.camera_ahead_m
            self.pose = (o.x + a * math.cos(o.yaw), o.y + a * math.sin(o.yaw), o.yaw)
            self.robot_xy = (o.x, o.y)
            self.t_ask = o.t
            self.say(o.t, f'photo for {len(self.walls)} wall(s): curtain? '
                          f'{" ".join(str(k) for k in sorted(self.walls))}')
        if self.answer is None:
            if o.t - self.t_ask > self.p.timeout_s:
                self.say(o.t, 'no answer from the curtain detector: walls stay unchecked')
                self.answer = []
                self.walls = set() if not self.frames else self.walls
                self.timed_out = True
                return Cmd(), DONE
            return Cmd(), RUNNING
        if not self.confirm or self.tm is None or self.timed_out:
            return Cmd(), DONE
        self.frames += 1
        tm = self.tm
        hit = self._pin(tm)
        for k in self.asking:
            tm.curtain_frames[k] = tm.curtain_frames.get(k, 0) + 1
            if k in hit:
                tm.curtain_hits[k] = tm.curtain_hits.get(k, 0) + 1
                self.hits[k] = self.hits.get(k, 0) + 1
        need = self.p.need_hits
        nxt = set()
        for k in self.asking:
            if tm.curtain_hits.get(k, 0) >= need:
                continue                                   # a curtain
            if k in self.targeted:
                if self.frames < self.p.targeted_frames:   # faced on purpose: all its frames
                    nxt.add(k)
            elif k in hit and self.frames < need:
                nxt.add(k)                                 # a hit: ask again at once
        if hit:
            self.say(o.t, f'frame {self.frames}: curtain on '
                          + ' '.join(f'{k} ({tm.curtain_hits[k]} of {tm.curtain_frames[k]} '
                                     'frames)' for k in sorted(hit))
                          + (f'; {need} make a curtain' if nxt else ''))
        if nxt:
            self.asking, self.answer = nxt, None
            a = self.p.camera_ahead_m
            self.pose = (o.x + a * math.cos(o.yaw), o.y + a * math.sin(o.yaw), o.yaw)
            self.robot_xy = (o.x, o.y)
            self.t_ask = o.t
            return Cmd(), RUNNING
        return Cmd(), DONE

    def apply(self, tm: TileMap, t: float) -> List[str]:
        """Mark the walls: curtains where detected, checked elsewhere; returns notes."""
        notes = []
        if self.pose is None:
            return notes
        if self.confirm:
            return self._apply_confirmed(tm, notes)
        x, y = getattr(self, 'robot_xy', self.pose[:2])     # (bearings from the body)
        yaw = self.pose[2]
        doubted: Set[EdgeKey] = set()       # pointed at, but not at its range: not 'checked'
        for det in self.answer or []:
            bearing, conf = det[0], det[1]
            rng = det[2] if len(det) > 2 else None
            if conf < self.p.min_conf:
                continue
            key, dist = cast_to_wall(tm, x, y, yaw, bearing, first=True)
            e = tm.edges.get(key) if key is not None else None
            # Only the walls the photo was taken for (8 Nov: a detection of a curtain
            # elsewhere in the picture was pinned to another wall, which became passable).
            if key is None or key not in self.walls or (e is not None and e.state == 'curtain'):
                notes.append(f'curtain at {math.degrees(bearing):+.0f} deg: no wall there')
                continue
            # ... and only if the curtain is as far away as that wall (21 Nov C12: one 1.18 m
            # off was pinned to the unread edge 0.52 m ahead). A curtain further on is checked
            # again from closer (its wall was not asked about, so it stays unchecked); the wall
            # pointed at is not marked checked either, so a wrong range is not final.
            if rng is not None and abs(dist - rng) > self.p.range_tol:
                notes.append(f'curtain at {math.degrees(bearing):+.0f} deg, {rng:.2f} m: the '
                             f'wall asked about that way, {key}, is {dist:.2f} m away: not it')
                doubted.add(key)
                continue
            if key not in self.found:
                self._found(tm, key, conf, notes)
        for key in self.walls - set(self.found) - doubted:
            e = tm.edges.setdefault(key, EdgeInfo())
            if e.state in ('wall', 'unknown'):
                e.checked = True
        if not self.found and self.walls:
            notes.append(f'{len(self.walls)} wall(s) checked: no curtain')
        return notes

    def _dist(self, tm: TileMap, key: EdgeKey) -> float:
        """Return the distance from where the photo was taken to the wall's middle."""
        a, b = key
        mid = tm.grid.edge_line(a, _edge_dir(a, b)).mean(axis=0)
        return math.hypot(mid[0] - self.pose[0], mid[1] - self.pose[1])

    def _faced_well(self, tm: TileMap, key: EdgeKey) -> bool:
        """
        Say if the photo faced wall `key` well: head-on, from free_near_m at most (R8).

        Head-on: the camera's heading square to the wall (within faced_deg) and the wall's
        middle within faced_deg of it.
        """
        a, b = key
        line = tm.grid.edge_line(a, _edge_dir(a, b))
        mid = line.mean(axis=0)
        x, y, yaw = self.pose
        wx, wy = line[1] - line[0]
        lim = math.radians(self.p.faced_deg)
        along = abs(math.cos(yaw) * wx + math.sin(yaw) * wy) / max(math.hypot(wx, wy), 1e-9)
        rel = math.atan2(mid[1] - y, mid[0] - x) - yaw
        bearing = abs(math.atan2(math.sin(rel), math.cos(rel)))
        return along <= math.sin(lim) and bearing <= lim \
            and self._dist(tm, key) <= self.p.free_near_m

    def _far(self, tm: TileMap, key: EdgeKey):
        """Return the side of `key` away from where the photo was taken."""
        x, y = getattr(self, 'robot_xy', self.pose[:2])
        here = tm.grid.tile_of((x, y))
        a, b = key
        if here in key:
            return b if here == a else a
        da = math.hypot(*(tm.grid.centre(a) - (x, y)))
        db = math.hypot(*(tm.grid.centre(b) - (x, y)))
        return a if da > db else b

    def _found(self, tm: TileMap, key: EdgeKey, conf: float, notes: List[str]):
        self.found.append(key)
        far = self._far(tm, key)
        if self.found_cb is not None:
            self.found_cb(key, far, notes)
            return
        tm.set_curtain(key)
        tm.camera_curtains.add(key)
        drawn = tm.draw_flat(far, key)
        notes.append(f'edge {key}: curtain ({conf:.2f}), passable'
                     + (f'; {far} drawn flat behind it' if drawn else ''))

    def _apply_confirmed(self, tm: TileMap, notes: List[str]) -> List[str]:
        need = self.p.need_hits
        notes += self.notes
        for key in self.targeted:
            tm.__dict__.setdefault('curtain_unpinned', {})[key] = self.unpinned
            # (R8) faced well: a frame answered head-on from close, nothing doubted on it; a
            # detection ever doubted on it keeps it in the final round
            if key in self.doubted:
                tm.__dict__.setdefault('curtain_doubted', set()).add(key)
            elif self.frames and self._faced_well(tm, key):
                tm.__dict__.setdefault('curtain_faced', set()).add(key)
        for key in sorted(self.walls):
            if tm.curtain_hits.get(key, 0) >= need:
                self._found(tm, key, 1.0, notes)
                continue
            if not self.frames or key in self.doubted:
                continue                                   # no answer / not at its range
            if key in self.targeted:
                n, h = tm.curtain_frames.get(key, 0), tm.curtain_hits.get(key, 0)
                if self.check_after:
                    e = tm.edges.setdefault(key, EdgeInfo())
                    if e.state in ('wall', 'unknown'):
                        e.checked = True
                notes.append(f'edge {key}: faced, {self.frames} frame(s) here, {h} hit(s) in '
                             f'{n}: no curtain' + (': checked' if self.check_after else ''))
            elif not self.hits.get(key):
                # a miss from close counts whole, one from afar half (it says less, but every
                # stop would ask it again: random 5 x 4 courses, 36 checks a run)
                dist = self._dist(tm, key)
                # (and none from too close: the curtain mostly out of the camera's field, e.g.
                # the start room's way out at 0.25 m from the lens)
                w = 0.0 if dist < self.p.free_min_m else (
                    1.0 if dist <= self.p.free_near_m else 0.5)
                # (R2b: and only with most of the wall in the picture: a corner of it says
                # little about a curtain on the rest)
                if w and view_points(tm, key, *self.pose, self.p) < self.p.view_miss_min:
                    w = 0.0
                tm.curtain_free_asks[key] = tm.curtain_free_asks.get(key, 0) + w
        if not self.found and self.walls and not self.targeted:
            notes.append(f'{len(self.walls)} wall(s) in a free photo: no curtain '
                         f'({self.frames} frame(s))')
        return notes


class MapFreeze:
    """When the tile map must not take new readings; see the module doc."""

    def __init__(self, p: Optional[FreezeParams] = None):
        self.p = p or FreezeParams()
        self.until = -math.inf
        self.frozen = False
        self.why = ''
        self.curtain_done = False   # just came out from under a curtain (the caller clears it)
        self.cleared = False
        self.log: List[str] = []
        self.zs: List[Tuple[float, float]] = []     # (t, odometry z), the last z_steady_s
        self.xys: List[Tuple[float, float, float]] = []   # (t, x, y): the travel (F2)
        self.z_jump = False         # odometry height jump: frozen until z is steady again
        self.steps: List[Tuple[float, float]] = []  # (t, signed height) of steps seen ahead
        self.step_ok_until = -math.inf  # a z change explained by a real step: no jump till then
        self.step_z0, self.step_h = 0.0, 0.0    # ... z where it started, the step's height
        self.odom_bad = False       # the odometry's x / y latched as jumping (the caller)
        self.z_why = ''
        self.clear_why = ''         # what the clear after the freeze is for
        self.clear_for = ''         # ... the last one asked (kept after the caller's clear)
        self.pending = ''           # ... noted while frozen (curtain / height jump), not yet asked

    def note_step(self, t: float, height: float) -> None:
        """Note a step the step detector sees ahead (signed: + up, - down; m)."""
        if abs(height) >= self.p.step_min_m:
            self.steps.append((t, float(height)))
        self.steps = [s for s in self.steps if s[0] >= t - self.p.step_recent_s]

    def _real_step(self, t: float, dz: float) -> Optional[float]:
        """Return the size of a recently seen step that explains the z change dz, else None."""
        p = self.p
        if self.odom_bad or abs(dz) > p.step_max_m:
            return None
        pts = [q for q in self.xys if q[0] >= t - p.step_move_s]
        if pts and p.step_move_m > 0:
            moved = max(math.hypot(q[1] - pts[0][1], q[2] - pts[0][2]) for q in pts)
            if moved < p.step_move_m:
                return None             # standing still: not a step, a height jump
        for ts, h in reversed(self.steps):
            if ts >= t - p.step_recent_s and h * dz > 0 \
                    and abs(abs(h) - abs(dz)) <= p.step_match_m:
                return h
        return None

    def _z_check(self, t: float, z: Optional[float], climbing: bool) -> str:
        """Track odometry z; returns a freeze reason while a height jump lasts, else ''."""
        p = self.p
        if z is None or climbing:
            self.zs = []
            self.z_jump = False
            return ''
        self.zs.append((t, float(z)))
        keep = max(p.z_window_s, p.z_steady_s)
        while self.zs and self.zs[0][0] < t - keep:
            self.zs.pop(0)
        win = [(tt, v) for tt, v in self.zs if tt >= t - p.z_window_s]
        vals = [v for _, v in win]
        jump = max(vals) - min(vals)
        if jump > p.z_jump_m and not self.z_jump and t < self.step_ok_until:
            # Within the step's size from where it started: still that step.
            if abs(vals[-1] - self.step_z0) <= abs(self.step_h) + p.step_match_m:
                return ''
            self.step_ok_until = -math.inf
        if jump > p.z_jump_m and not self.z_jump:
            # signed: the latest z against the extreme furthest from it in the window
            dz = vals[-1] - (min(vals) if vals[-1] - min(vals) > max(vals) - vals[-1]
                             else max(vals))
            h = self._real_step(t, dz)
            if h is not None:
                self.step_ok_until = t + p.z_window_s + p.z_steady_s
                self.step_z0, self.step_h = vals[-1] - dz, h
                self.log.append(f'{t:7.2f} [MAP] odometry z {dz * 100:+.0f} cm in '
                                f'{p.z_window_s} s: the step {h * 100:+.0f} cm seen ahead, '
                                'not a height jump (no clear)')
                return ''
        if jump > p.z_jump_m:
            if not self.z_jump:
                self.z_why = f'odometry height jump ({jump * 100:.0f} cm in {p.z_window_s} s)'
            self.z_jump = True
        elif self.z_jump:
            steady = [v for tt, v in self.zs if tt >= t - p.z_steady_s]
            span = self.zs[-1][0] - self.zs[0][0] if self.zs else 0.0
            if span >= p.z_steady_s * 0.9 and max(steady) - min(steady) <= p.z_steady_m:
                self.z_jump = False
        return self.z_why if self.z_jump else ''

    def update(self, t: float, tilt_deg: float, rates_dps, routine, tm: TileMap,
               z: Optional[float] = None, climbing: bool = False, xy=None) -> bool:
        """
        Tell whether the map is frozen now (call once per tick, before TileMap.update).

        z: the odometry height (m), for the height-jump check; climbing: the stairs (z rises
        on purpose): no height-jump check.
        """
        p = self.p
        why = ''
        if xy is not None:
            self.xys.append((t, float(xy[0]), float(xy[1])))
            self.xys = [q for q in self.xys if q[0] >= t - max(p.step_move_s, 2.0)]
        zwhy = self._z_check(t, z, climbing)
        if zwhy:
            why = zwhy
        elif routine is not None and getattr(routine, 'freeze_map', False):
            why = f'{routine.name} ({getattr(routine, "freeze_why", "")})'
        elif tilt_deg > p.tilt_deg:
            why = f'body tilted {tilt_deg:.0f} deg'
        elif max(rates_dps[0], rates_dps[1]) > p.rate_dps:
            why = f'body rocking {max(rates_dps[0], rates_dps[1]):.0f} deg/s'
        if why:
            self.until = t + p.after_s
            self.why = why
            self.cleared = False
            # Remember what the clear at the end is for: a later reason in the same freeze
            # (rocking on a module right after a height jump) must not drop it.
            if 'curtain' in why:
                self.pending = 'a curtain'
            elif 'height jump' in why and not self.pending:
                self.pending = 'an odometry height jump'
        frozen = t < self.until
        if self.frozen and not frozen and self.pending and not self.cleared:
            # Ask for the clear now, and stay frozen until a map made after it has come in.
            # (A height jump drew everything round the robot too high or low: same clear.)
            self.clear_why, self.pending = self.pending, ''
            self.clear_for = self.clear_why
            self.curtain_done, self.cleared = True, True
            self.until = t + p.after_clear_s
            frozen = True
        if frozen and not self.frozen:
            self.log.append(f'{t:7.2f} [MAP] frozen: {self.why}')
        if self.frozen and not frozen:
            tm.protect(t + p.protect_s)
            if self.cleared and 'height jump' in self.clear_for \
                    and hasattr(tm, 'doubt'):
                # 21 Nov V50: 1 s after the clear that followed FAST-LIO's height jumps the map
                # read walls that were not there: doubt what is read in the next protect_s
                tm.doubt(t, t + p.protect_s)
            self.log.append(f'{t:7.2f} [MAP] live again; what was mapped before is kept for '
                            f'{p.protect_s:.0f} s')
        self.frozen = frozen
        return frozen


__all__ = ['candidate_walls', 'CheckCurtain', 'curtain_sides', 'CurtainParams', 'default_floor',
           'far_ok', 'FreezeParams', 'MapFreeze', 'wall_at_bearing', 'cast_to_wall']
