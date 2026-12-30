"""Turn what the CV sees into the fields of lite3_interfaces/msg/Finding. No ROS (plain dicts), so it
is testable anywhere; the ROS node copies the dict into a Finding message and publishes /findings.

Finding fields: header(stamp = photo time, frame_id 'map'), id, kind, label, position (x, y),
position_known, position_sigma, confidence, evidence, photo, source.
kind: survivor | room | hazard | object | qr | person | curtain | other

The Finding message has no scene_type field (the booklet's scoring needs one for objects, hazards and
survivors). So it travels at the front of `evidence`: "scene_type=market | VLM: ...", and
scene_of(evidence) reads it back. Changing Finding.msg would be a contract change for everyone.

Room photos (18 Nov): tile_executor's room photo triggers name the room tile (room, room_xy). Survivors,
QR codes, hazards and objects are only in rooms, and a report's pos is the centre of the cell that
holds the target: everything such a photo finds is placed at the room tile's centre (position_known,
sigma ROOM_SIGMA) and tagged "cell=i,j" (the room's tile, i ahead and j left of the start tile) after the
scene tag: "scene_type=market | cell=0,1 | VLM: ...". cell_of(evidence) reads it back; report.py takes
pos from it (cell x 1.02 m), not from the map point.

19 Nov V2: the room is photographed from the tile it opens to, centre then 45 deg left and right, and the
side photos also see past the room: room (0, 2)'s left photo looked back into room (0, 1) and filed its
market and 2 survivors under (0, 2). So an item is in the room only if the ray it was seen along (the
photo's yaw + its x_frac through the colour camera's intrinsics) passes through the room's cell
(seen_in_room); anything else is placed by depth like a photo without a room, with no cell. And only
the centre view names the room ('room' finding, scene_type tag): items a side view files in the room get
the room's scene in report.py (room_scenes), items outside it get none.
"""
import math
import os
import re
import time

from lite3_course.geometry import ZoneMemory
from lite3_course.prompts import SCENE_TYPES

KINDS = ('survivor', 'room', 'hazard', 'object', 'qr', 'person', 'curtain', 'other')
LABEL_KINDS = ('hazard', 'object')       # one thing per label (and scene), not per place
WALL_KINDS = ('survivor', 'hazard', 'qr', 'curtain')   # printed on a wall: the cell is in front of it
SCENE_TAG = 'scene_type='
CELL_TAG = 'cell='
CELL_RE = re.compile(r'(?:^|\| )cell=(-?\d+),(-?\d+)(?: \||$)')
ROOM_SIGMA = 0.3               # m: 'somewhere in the room's cell'
ROOM_HALF = 0.51               # m: half a cell (1.02 m)
QR_OUTSIDE = 0.3               # m beyond the room's cell: a QR code read in a room look is not in it
OUTSIDE_KINDS = ('curtain',)   # never in a room (the course): placed by depth even in a room photo
# 19 Nov V2: is an item in the photographed room? (seen_in_room)
COLOUR_FX, COLOUR_CX, COLOUR_W = 459.4, 321.4, 640   # the robot's /camera/color/camera_info (tiles_F3),
                                                     # until cv_findings has the real one
ROOM_MARGIN = 0.05             # m beyond the room's cell: a poster on its own wall, the ray just grazing it
ROOM_RANGE = 4.0               # m: a ray that only reaches the room's cell further away does not count
# 21 Nov V52: several survivors in one room, told apart by where on its walls they are (FindingIds).
# 22 Nov: OFF. Booklet v6.2 FAQ 7: each scene cell holds at most one survivor, so a split can only make
# a phantom second person in the same cell (audit 5: 0.699 m against 0.7 m), which M05 could then report.
# One survivor per room cell again; SPOT_KINDS = ('survivor',) brings the split back.
SPOT_KINDS = ()
SPOT_APART = 0.7               # m between two wall spots: another person. V52 (room (0, 1)): the same
                               # poster 0.30 m apart in two views, the other person 1.02 m; V2 (19 Nov,
                               # the same room, 45 deg views): the seated person 0.58 m apart


def scene_type_of(sc, min_conf=0.6, min_evidence=2):
    """The booklet scene_type of a scene answer, or None when it is not safe to report.
    Needs a room type from the fixed list and evidence for it: at least `min_evidence` named objects,
    or a scene confidence of at least `min_conf` (with at least one named object).
    22 Nov (audit 2): min_conf 0.8 -> 0.6. A room left unnamed loses every report in it, and a wrong
    room type scores the same 0 as no report (no penalty), so one named object at 0.6 is enough."""
    room = sc.get('room_type')
    if room not in SCENE_TYPES:
        return None
    ev = sc.get('room_evidence') or []
    if not ev:
        return None
    if len(ev) >= min_evidence or float(sc.get('confidence', 0.0) or 0.0) >= min_conf:
        return room
    return None


def tag_scene(evidence, scene):
    return f'{SCENE_TAG}{scene} | {evidence}' if scene else evidence


def scene_of(evidence):
    """The scene_type tagged at the front of a Finding's evidence, or None."""
    if isinstance(evidence, str) and evidence.startswith(SCENE_TAG):
        return evidence[len(SCENE_TAG):].split(' |', 1)[0].strip() or None
    return None


def tag_cell(evidence, cell):
    return f'{CELL_TAG}{int(cell[0])},{int(cell[1])} | {evidence}' if cell is not None else evidence


def cell_of(evidence):
    """The room cell (i, j) tagged in a Finding's evidence, or None."""
    m = CELL_RE.search(evidence) if isinstance(evidence, str) else None
    return (int(m.group(1)), int(m.group(2))) if m else None


def room_of(trigger):
    """((i, j), (x, y)) of the room a trigger names (room tile, its centre in map), or None."""
    if not isinstance(trigger, dict):
        return None
    room, xy = trigger.get('room'), trigger.get('room_xy_map') or trigger.get('room_xy')
    try:
        cell = (int(room[0]), int(room[1]))
        place = (float(xy[0]), float(xy[1]))
    except (TypeError, ValueError, IndexError, KeyError):
        return None
    return cell, place


def colour_intrinsics(K=None, width=None):
    """(fx, cx, width) of the colour image from its 3x3 K and width (camera_info), or the robot's values
    when either is missing or odd."""
    try:
        fx, cx, w = float(K[0][0]), float(K[0][2]), int(width)
        if fx > 0 and w > 1 and math.isfinite(fx) and math.isfinite(cx):
            return fx, cx, w
    except (TypeError, ValueError, IndexError, KeyError, OverflowError):
        pass
    return COLOUR_FX, COLOUR_CX, COLOUR_W


def bearing(yaw, x_frac, intr=None):
    """The direction (rad, same frame as yaw) of something at x_frac in a colour photo taken facing yaw.
    intr: colour_intrinsics(). x_frac 0 (left edge) is to the left: a larger angle."""
    fx, cx, w = intr or (COLOUR_FX, COLOUR_CX, COLOUR_W)
    return yaw + math.atan((cx - x_frac * (w - 1)) / fx)


def _ray_span(px, py, angle, cx, cy, half, max_range):
    """(t_in, t_out): where the ray from (px, py) at `angle` enters and leaves the square of half-size
    `half` round (cx, cy), cut to [0, max_range]; None if it misses (slab test)."""
    dx, dy = math.cos(angle), math.sin(angle)
    t0, t1 = 0.0, max_range
    for p, d, c in ((px, dx, cx), (py, dy, cy)):
        lo, hi = c - half, c + half
        if abs(d) < 1e-12:
            if not lo <= p <= hi:
                return None
            continue
        a, b = (lo - p) / d, (hi - p) / d
        t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
        if t0 > t1:
            return None
    return t0, t1


def ray_hits_square(px, py, angle, cx, cy, half, max_range=ROOM_RANGE):
    """Does the ray from (px, py) at `angle` pass through the square of half-size `half` round (cx, cy)
    within max_range metres? (slab test; a ray starting inside counts)"""
    return _ray_span(px, py, angle, cx, cy, half, max_range) is not None


def ray_exit_square(px, py, angle, cx, cy, half, max_range=ROOM_RANGE):
    """(x, y) where the ray leaves the square (its far wall, or max_range out), or None if it misses."""
    span = _ray_span(px, py, angle, cx, cy, half, max_range)
    if span is None:
        return None
    return px + span[1] * math.cos(angle), py + span[1] * math.sin(angle)


def photo_view(res):
    """((x, y, yaw), (x, y)): a room photo's pose and its room's centre in ONE frame, 'map' (pose_map,
    room_xy_map) when the trigger has both (FAST-LIO restarted), else odom (pose, room_xy). None if
    there is no usable pair."""
    tr = res.get('trigger') if isinstance(res, dict) else None
    if not isinstance(tr, dict):
        return None
    for pose, xy in ((tr.get('pose_map'), tr.get('room_xy_map')), (res.get('pose'), tr.get('room_xy'))):
        try:
            p = (float(pose[0]), float(pose[1]), float(pose[2]))
            c = (float(xy[0]), float(xy[1]))
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        if all(math.isfinite(v) for v in p + c):
            return p, c
    return None


def seen_in_room(view, x_frac, intr=None, half=ROOM_HALF + ROOM_MARGIN, max_range=ROOM_RANGE):
    """19 Nov V2: was the item at x_frac seen in the room? view: photo_view(). True if the ray from the
    photo's pose along the item's bearing passes through the room's cell (+ ROOM_MARGIN) within
    max_range; None if it cannot be told (no view, no x_frac)."""
    try:
        xf = float(x_frac)
    except (TypeError, ValueError):
        return None
    if view is None or not 0.0 <= xf <= 1.0:
        return None
    (px, py, yaw), (cx, cy) = view
    return ray_hits_square(px, py, bearing(yaw, xf, intr), cx, cy, half, max_range)


def wall_spot(view, x_frac, intr=None, half=ROOM_HALF, max_range=ROOM_RANGE):
    """21 Nov V52: where on the room's walls an item at x_frac is: the point where its ray leaves the
    room's cell (a printed person hangs on a wall). Comparable across the room's three views (centre,
    +/-30 deg, all taken from one tile). None if it cannot be told."""
    try:
        xf = float(x_frac)
    except (TypeError, ValueError):
        return None
    if view is None or not 0.0 <= xf <= 1.0:
        return None
    (px, py, yaw), (cx, cy) = view
    return ray_exit_square(px, py, bearing(yaw, xf, intr), cx, cy, half, max_range)


def nudged(x, y, robot_xy, d):
    """(x, y) moved `d` metres towards the robot. A sign, a picture or a QR code is on a wall: the depth
    point lies on the wall, which is the edge of the room's cell, so the cell it belongs to is the one in
    front. Not moved if the robot is closer than `d` (no overshoot past the robot)."""
    if not robot_xy or d <= 0:
        return x, y
    dx, dy = robot_xy[0] - x, robot_xy[1] - y
    n = math.hypot(dx, dy)
    if n <= d or n < 1e-6:
        return x, y
    return x + dx / n * d, y + dy / n * d


class FindingIds:
    """Stable ids, so the same thing seen again merges instead of making a new finding.
    QR codes: the text is the key. Hazards and objects: label + scene type (the scoring takes one per
    task, and two signs of one kind in one room are the same answer). Everything else (survivors, rooms):
    sightings within merge_radius are one thing; from a room photo (cell known), one per room cell, kept
    apart from sightings elsewhere (18 Nov tiles_F3 replay: a survivor seen from the corridor 0.27 m from
    the room's centre took the room survivor's id, and the reporter lost its room and scene).
    21 Nov V52: survivors in a room cell are told apart by their wall spot (wall_spot: where the ray
    leaves the cell): spots more than spot_apart from every earlier one are another person,
    '<kind>_cell<i>_<j>_2', _3 ...; the first keeps '<kind>_cell<i>_<j>'. A sighting without a spot
    goes to the first. (V52: the left view's seated person was 1.0 m from the centre view's person on
    the right wall, the right view's 0.3 m from it: two people, one had been reported.)"""

    def __init__(self, merge_radius=0.8, min_hits=1, spot_apart=SPOT_APART):
        self.mem = {}
        self.hits = {}
        self.spots = {}                      # room key -> [[id, spot or None], ...]
        self.merge_radius, self.min_hits, self.spot_apart = merge_radius, min_hits, spot_apart

    def _spot_key(self, base, spot):
        """The id of the person at `spot` in the room `base` (a new one if far from all so far)."""
        seen = self.spots.setdefault(base, [])
        if spot is None:
            if not seen:
                seen.append([base, None])
            return seen[0][0]
        near = [(math.hypot(spot[0] - s[0], spot[1] - s[1]), k) for k, s in seen if s is not None]
        if near and min(near)[0] <= self.spot_apart:
            return min(near)[1]
        for entry in seen:
            if entry[1] is None:             # seen first without a spot: take it as this one
                entry[1] = (float(spot[0]), float(spot[1]))
                return entry[0]
        key = base if not seen else f'{base}_{len(seen) + 1}'
        seen.append([key, (float(spot[0]), float(spot[1]))])
        return key

    def assign(self, kind, label, x, y, t, scene=None, cell=None, spot=None):
        if kind == 'qr':
            return f'qr_{label}', 1
        if cell is not None and kind not in LABEL_KINDS:
            key = f'{kind}_cell{int(cell[0])}_{int(cell[1])}'
            if kind in SPOT_KINDS:
                key = self._spot_key(key, spot)
            self.hits[key] = self.hits.get(key, 0) + 1
            return key, self.hits[key]
        if kind in LABEL_KINDS:
            # 19 Nov V2: a side view's items carry no scene; in a room, the room's cell keeps them apart
            where = scene or (f'cell{int(cell[0])}_{int(cell[1])}' if cell is not None else 'any')
            key = f'{kind}_{label}@{where}'
            self.hits[key] = self.hits.get(key, 0) + 1
            return key, self.hits[key]
        m = self.mem.setdefault(kind, ZoneMemory(self.merge_radius, self.min_hits))
        z = m.add(x, y, t)
        return f'{kind}_{m.zones.index(z) + 1}', z.hits


def make_finding(kind, label, confidence, stamp, source, robot_xy, located=None,
                 evidence='', photo='', ids=None, scene_type=None, nudge=0.0, room=None, spot=None):
    """located: localise.Located or None. With None the finding is 'seen from the robot's pose':
    position_known False and position = the robot's pose (the contract's fallback).
    nudge: metres to move a located point towards the robot_xy (see nudged).
    room: ((i, j), (x, y)) from room_of(): placed at the room's centre, tagged with its cell.
    spot: wall_spot() of a survivor in that room (tells two people in one room apart, FindingIds)."""
    if kind not in KINDS:
        kind = 'other'
    sigma = 0.0
    if room is not None:
        known, (x, y), sigma = True, room[1], ROOM_SIGMA
        evidence = tag_cell(evidence, room[0])
    elif located is not None:
        known, sigma = True, float(located.sigma)
        x, y = nudged(located.x, located.y, robot_xy, nudge) if kind in WALL_KINDS else (located.x, located.y)
    else:
        known = False
        x, y = robot_xy[0], robot_xy[1]
    ident, hits = (ids.assign(kind, label, x, y, stamp, scene_type, room[0] if room else None,
                              spot if room else None) if ids
                   else (f'{kind}_{label}', 1))
    return {'id': ident, 'kind': kind, 'label': label, 'x': float(x), 'y': float(y),
            'position_known': known, 'position_sigma': float(sigma),
            'confidence': float(max(0.0, min(1.0, confidence))), 'evidence': tag_scene(evidence, scene_type),
            'photo': photo, 'source': source, 'stamp': float(stamp), 'hits': hits}


def from_scene_result(res, locate, ids, fallback_xy=None, photo_dir='', wall_nudge=0.25, min_conf=0.6,
                      min_evidence=2, K_colour=None, colour_w=None):
    """A /scene/result dict from scene_node -> a list of Finding dicts.
    locate(x_frac, wall_t) -> localise.Located or None (the node supplies it: depth + TF at the photo).
    Position comes from the trigger's pose if given, else fallback_xy; with neither and no depth the
    item is skipped. A survivor / hazard / object / curtain carries its own confidence when the model
    gave one (prompts.py asks for it); otherwise, and for the room, it is the scene-level confidence.
    The room (and the scene_type tagged on every other finding) is only reported when
    scene_type_of() accepts it: a fixed-list type with evidence. Objects: one per label per photo (the
    most confident; in a room photo one in the room and one outside it).
    Room photos (19 Nov V2): an item is placed in the room only if seen_in_room() (its ray through the
    room's cell; K_colour / colour_w: the colour camera_info's K and width, the robot's if None), else
    by depth as without a room. The room finding and the scene_type tag come from the 'centre' view
    only, and the tag only on items in the room."""
    if not res.get('ok'):
        return []
    sc = res.get('scene') or {}
    stamp = float(res.get('photo_stamp') or 0.0)
    pose = res.get('pose')
    xy = (float(pose[0]), float(pose[1])) if pose else fallback_xy
    conf = float(sc.get('confidence', 0.0))
    photo = os.path.join(photo_dir, res['image']) if res.get('image') else ''
    scene = scene_type_of(sc, min_conf, min_evidence)
    trigger = res.get('trigger')
    room = room_of(trigger)                  # a room photo: what it sees along the room's cell is in it
    view_name = trigger.get('view') if isinstance(trigger, dict) else None
    centre = view_name in (None, 'centre')   # (a room photo without a view: one photo facing the room)
    if room is not None and not centre:
        scene = None                         # 19 Nov V2: a side view sees past the room, its type is not the room's
    view = photo_view(res) if room is not None else None
    intr = colour_intrinsics(K_colour, colour_w)
    out = []

    def in_room(x_frac):
        if room is None:
            return False
        hit = seen_in_room(view, x_frac, intr)
        # no pose or no position in the photo (the room itself): only the centre view faces the room
        return centre if hit is None else hit

    def add(kind, label, x_frac, why, item_conf=None):
        c = conf if item_conf is None else item_conf
        here = room if kind not in OUTSIDE_KINDS and in_room(x_frac) else None
        # 19 Nov V2: seen outside the photographed room: not this room's scene either
        tag = scene if room is None or here is not None or kind in OUTSIDE_KINDS else None
        loc = locate(x_frac, stamp) if x_frac is not None and here is None else None
        if loc is None and xy is None and here is None:
            return
        spot = wall_spot(view, x_frac, intr) if here is not None and kind in SPOT_KINDS else None
        out.append(make_finding(kind, label, c, stamp, 'scene_node', xy or (0.0, 0.0), loc,
                                'VLM: ' + why, photo, ids, scene_type=tag,
                                nudge=wall_nudge if kind in WALL_KINDS else 0.0, room=here, spot=spot))

    if scene:
        add('room', scene, None, ', '.join(sc['room_evidence']))
    for s in sc.get('survivors') or []:
        add('survivor', s.get('description') or 'survivor', s.get('x_frac'), s.get('description', ''), s.get('confidence'))
    hz = sc.get('hazard')
    if hz:
        add('hazard', hz.get('type', 'other'), hz.get('x_frac'), hz.get('description', ''), hz.get('confidence'))
    best = {}
    for o in sc.get('objects') or []:
        lab = o.get('label')
        c = o.get('confidence')
        key = (lab, in_room(o.get('x_frac')))     # 19 Nov V2: the best in the room and the best outside it
        if lab and (key not in best or (c or 0.0) > (best[key].get('confidence') or 0.0)):
            best[key] = o
    for (lab, _), o in best.items():
        add('object', lab, o.get('x_frac'), f'{lab} in view', o.get('confidence'))
    cu = sc.get('curtain')
    if cu:
        add('curtain', 'curtain', cu.get('x_frac'), 'hanging curtain', cu.get('confidence'))
    return out


SIDE_NAMED = 'room named from its side views'    # in a CentreFallback finding's evidence (is_side_named)


def is_side_named(f):
    """A 'room' finding made by CentreFallback (not by the room's own centre photo)."""
    return SIDE_NAMED in str(f.get('evidence') or '') or str(f.get('id') or '').endswith('_sides')


class CentreFallback:
    """22 Nov (audit 2): a room whose centre photo brought no answer still gets a room type, from its
    side views, when they name one and none disagrees. Only the centre photo names a room normally, so a
    lost one used to lose every report from the room.
    When (23 Nov): the centre photo dropped by scene_node or with no camera frame ('no_image'): at once;
    otherwise no centre answer `wait_s` (25 s) after the room's first result: scene_node only drops a
    centre photo after 8 tries, 5-9 minutes later, usually after the run. tick(now) checks the wait.
    The side-view name is provisional: its finding has its own id (room_cell<i>_<j>_sides, so task_reporter
    keeps it apart from the centre photo's room_cell<i>_<j>), and report.room_scenes prefers any centre
    name over it, whatever the confidences. So a centre answer that comes late still wins.
    A centre photo that was answered before the side views named the room is never overruled, whatever it
    said (even 'other'): a side view is turned 45 deg and also sees past the room (19 Nov V2: room
    (0, 2)'s left photo saw (0, 1)'s market).
    add(res) for every /scene/result returns a 'room' finding to publish (once per room) or None; tick(now)
    returns the list of those due by the wait."""

    def __init__(self, ids, min_conf=0.6, min_evidence=2, scale=0.8, wait_s=25.0):
        self.ids, self.min_conf, self.min_evidence, self.scale = ids, min_conf, min_evidence, scale
        self.wait_s = wait_s
        self.side = {}                   # cell -> [(scene or None, confidence, stamp, photo), ...]
        self.room_xy = {}                # cell -> the room from room_of()
        self.first = {}                  # cell -> monotonic time of the room's first result
        self.why = {}                    # cell -> why the centre counts as lost
        self.answered, self.lost, self.named = set(), set(), set()

    def add(self, res, photo_dir='', now=None):
        now = time.monotonic() if now is None else now
        trigger = res.get('trigger') if isinstance(res, dict) else None
        room = room_of(trigger)
        if room is None:
            return None
        cell = room[0]
        self.room_xy[cell] = room
        self.first.setdefault(cell, now)
        if trigger.get('view') in (None, 'centre'):
            if res.get('ok'):
                self.answered.add(cell)
            elif res.get('status') in ('dropped', 'no_image'):
                self.lost.add(cell)
                self.why[cell] = ('the centre photo was lost' if res.get('status') == 'dropped'
                                  else 'the centre photo had no camera frame')
        elif res.get('ok'):
            sc = res.get('scene') or {}
            photo = os.path.join(photo_dir, res['image']) if res.get('image') else ''
            self.side.setdefault(cell, []).append((scene_type_of(sc, self.min_conf, self.min_evidence),
                                                   float(sc.get('confidence') or 0.0),
                                                   float(res.get('photo_stamp') or 0.0), photo))
        return self.check(cell, now)

    def tick(self, now=None):
        """The side-view rooms due now because their centre photo has had no answer for wait_s."""
        now = time.monotonic() if now is None else now
        return [r for r in (self.check(cell, now) for cell in list(self.first)) if r is not None]

    def scene_for(self, cell):
        """(scene, confidence) the side views agree on, or None (none named, or they disagree)."""
        named = [(s, c) for s, c, _, _ in self.side.get(cell, []) if s]
        if not named or len({s for s, _ in named}) > 1:
            return None
        return named[0][0], max(self.min_conf, round(self.scale * min(c for _, c in named), 2))

    def check(self, cell, now=None):
        now = time.monotonic() if now is None else now
        if cell in self.answered or cell in self.named:
            return None
        waited = now - self.first.get(cell, now)
        if cell not in self.lost and waited < self.wait_s:
            return None
        got = self.scene_for(cell)
        if got is None:
            return None
        self.named.add(cell)
        scene, conf = got
        _, _, stamp, photo = self.side[cell][-1]
        why = self.why.get(cell) or f'no centre answer after {waited:.0f} s'
        f = make_finding('room', scene, conf, stamp, 'scene_node', self.room_xy[cell][1], None,
                         f'{SIDE_NAMED} ({why})', photo, None, scene_type=scene, room=self.room_xy[cell])
        f['id'] = f'room_cell{int(cell[0])}_{int(cell[1])}_sides'
        return f


def from_qr(q, locate, ids, fallback_xy=None, photo='', wall_nudge=0.25):
    """A /scene/qr dict {text, x_frac, stamp, trigger?} -> a Finding dict, or None if it cannot be placed
    at all. Read during a room's photos (trigger names the room): placed in that room."""
    room = room_of(q.get('trigger'))
    loc = locate(q.get('x_frac'), float(q.get('stamp') or 0.0))
    if room is not None and loc is not None:
        # 19 Nov: from the doorway the camera also sees codes outside the room. Depth says where:
        # clearly outside the room's cell, keep the depth point instead of the room.
        dx, dy = loc.x - room[1][0], loc.y - room[1][1]
        if max(abs(dx), abs(dy)) > ROOM_HALF + QR_OUTSIDE:
            room = None
    if room is not None:
        loc = None
    if loc is None and fallback_xy is None and room is None:
        return None
    return make_finding('qr', q['text'], 1.0, float(q.get('stamp') or 0.0), str(q.get('source') or 'qr_reader'),
                        fallback_xy or (0.0, 0.0), loc, 'decoded by OpenCV', photo, ids, nudge=wall_nudge,
                        room=room)
