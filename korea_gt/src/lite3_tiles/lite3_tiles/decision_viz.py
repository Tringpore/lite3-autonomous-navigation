"""
What the robot is deciding, for RViz (21 Nov, the user).

The goal and why, the plan, the step now, the rooms' states, the arena box, and a tile cost
map. No ROS here except the message types (to_ros).

  /tiles/decision  visualization_msgs/MarkerArray  namespaces (each a checkbox in RViz):
      goal   the tile it is heading for, highlighted, with why (explore, stairs look, room photos,
             junction look, curtain check, exit curtain, goal)
      plan   a line through the plan's tile centres and each step's action (CROSS, TURN, ...)
      now    a text above the robot: the step running and the terrain node's state
      rooms  'room?' (being confirmed, with seconds left), 'room: off-limits', 'room: photos done'
      arena  the course's size box round the tiles walked (arena, e.g. 3x5), when it can only be
             one way round / placed
      curtains  on the walls the camera judged: 'curtain' (found, passable), 'curtain (kept)'
             (found, inside or out not known yet), 'exit curtain', 'not a curtain' (the
             crossing proved it a wall), 'checked' (faced, no curtain)
  /tiles/cost      nav_msgs/OccupancyGrid, one cell per tile: the planner's cost to get there from
             the robot's tile and heading (1 cheap .. 98 dear), 100 for a tile it can't reach
             (walls, off-limits rooms), -1 where nothing is known. RViz Map, colour scheme
             'costmap'.

DecisionState is filled by tile_executor from the mission, or by tools/decision_replay.py from a
run's log, so a bag can be replayed with the same picture.
"""
from dataclasses import dataclass, field
import math
import re
from typing import List, Optional, Tuple

import numpy as np

from .planner import from_tile_map, plan, PlanParams
from .tiles import TileMap

Tile = Tuple[int, int]
ACTION = {'forward': 'CROSS', 'left': 'TURN L', 'right': 'TURN R'}


@dataclass
class DecisionState:
    robot_tile: Optional[Tile] = None
    heading: int = 0
    robot_xy: Optional[Tuple[float, float]] = None
    goal: Optional[Tile] = None
    why: str = ''                        # explore / stairs look / room photos / ...
    steps: List[Tuple[str, Tile]] = field(default_factory=list)    # (action, tile after it)
    now: str = ''                        # the step running, the terrain node's state
    node: str = ''                       # the terrain node's state (replays)
    photographed: set = field(default_factory=set)
    arena: Tuple[int, int] = (0, 0)


def mission_state(mission, robot_xy=None, node_state: str = '') -> DecisionState:
    """Read a lite3_tiles Mission (tile_executor) into a DecisionState."""
    s = DecisionState()
    if mission is None:
        return s
    s.robot_tile, s.heading = getattr(mission, 'tile', None), getattr(mission, 'heading', 0)
    s.robot_xy = robot_xy
    ex = getattr(mission, 'ex', None)
    s.goal = getattr(ex, 'goal', None) if ex is not None else None
    s.why = why_of(mission)
    pl = getattr(ex, 'last_plan', None) if ex is not None else None
    if pl is not None:
        s.steps = [(st.action, st.tile) for st in pl.steps]
    r = getattr(ex, 'routine', None) if ex is not None else None
    # (no '·': RViz's font has no glyph for it; the goal's why is on the goal's own label)
    s.now = ' '.join(x for x in (type(r).__name__.upper() if r is not None else 'idle',
                                 f'-> {s.goal}' if s.goal is not None else '') if x)
    s.photographed = set(getattr(mission, 'room_done', ()))
    a = getattr(getattr(mission, 'p', None), 'arena', None)
    s.arena = tuple(a) if a else (0, 0)
    return s


def why_of(mission) -> str:
    """Say why the mission's executor goes where it goes."""
    if getattr(mission, 'status', 'RUNNING') != 'RUNNING':
        return str(mission.status).lower()
    if getattr(mission, 'room_look', None) is not None or getattr(mission, 'room_wait', None):
        return 'room photos'
    if getattr(mission, 'stairs_looking', None) is not None:
        return 'stairs look'
    if getattr(mission, 'junction', None) is not None:
        return 'junction look'
    if getattr(mission, 'exit_beyond', None) is not None:
        return 'exit curtain'
    ex = getattr(mission, 'ex', None)
    fw = getattr(ex, 'face_why', '') if ex is not None else ''
    if fw and fw != 'resume':
        return fw
    if getattr(mission, 'looking', False):
        return 'look'
    return 'goal' if getattr(mission, 'mode', 'EXPLORE') == 'GOAL' else 'explore'


def tile_costs(tm: TileMap, start: Tile, heading: int, p: Optional[PlanParams] = None,
               margin: int = 1):
    """Return ({tile: plan cost from (start, heading)}, (i0, i1, j0, j1)); None: no way there."""
    known = list(tm.tiles) + [start]
    i0, i1 = min(t[0] for t in known) - margin, max(t[0] for t in known) + margin
    j0, j1 = min(t[1] for t in known) - margin, max(t[1] for t in known) + margin
    kind, edge = from_tile_map(tm)
    out = {}
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            if (i, j) == start:
                out[(i, j)] = 0.0
                continue
            pl = plan(kind, edge, start, heading, (i, j), known=known, p=p)
            out[(i, j)] = None if pl is None else pl.cost
    return out, (i0, i1, j0, j1)


def cost_grid(tm: TileMap, s: DecisionState, p: Optional[PlanParams] = None):
    """Return (width, height, origin (x, y, yaw), resolution, data) for an OccupancyGrid."""
    if s.robot_tile is None or tm is None:
        return None
    costs, (i0, i1, j0, j1) = tile_costs(tm, s.robot_tile, s.heading, p)
    finite = [c for c in costs.values() if c is not None]
    top = max(finite) if finite else 1.0
    w, h = i1 - i0 + 1, j1 - j0 + 1
    data = [-1] * (w * h)
    off = set(getattr(tm, 'room_off_limits', ()))
    for (i, j), c in costs.items():
        k = (j - j0) * w + (i - i0)
        if c is not None:
            data[k] = 1 + int(round(97 * c / top)) if top > 0 else 1
        elif (i, j) in tm.tiles or (i, j) in off:
            data[k] = 100
    g = tm.grid
    u, v = g.axes()
    c0 = g.centre((i0, j0))
    corner = c0 - 0.5 * g.size * (u + v)
    return w, h, (float(corner[0]), float(corner[1]), float(g.yaw)), float(g.size), data


def arena_box(tm: TileMap, s: DecisionState):
    """Return the arena's corners (map) if the tiles walked pin its placement down, else None."""
    a = s.arena
    if not a or not a[0] or not a[1]:
        return None
    walked = [t for t, i in tm.tiles.items() if i.visited]
    if not walked and s.robot_tile is not None:
        walked = [s.robot_tile]
    if not walked:
        return None
    i0, i1 = min(t[0] for t in walked), max(t[0] for t in walked)
    j0, j1 = min(t[1] for t in walked), max(t[1] for t in walked)
    for di, dj in ((a[0], a[1]), (a[1], a[0])):
        if i1 - i0 + 1 == di and j1 - j0 + 1 == dj:
            g = tm.grid
            u, v = g.axes()
            lo = g.centre((i0, j0)) - 0.5 * g.size * (u + v)
            return [lo, lo + di * g.size * u, lo + di * g.size * u + dj * g.size * v,
                    lo + dj * g.size * v, lo]
    return None


def _m(**kw) -> dict:
    """Return one marker item (markers())."""
    return kw


TUPLE = re.compile(r'\((-?\d+), (-?\d+)\)')


def short(text: str, n: int = 32) -> str:
    """
    Return a label RViz can show: the first part, tiles without spaces, at most n characters.

    RViz 2's text markers leave a gap several letters wide for every space (22 Nov, the V54
    replay: 'arrived at (1, 1) | done at -0.3 deg off' ran across three tiles), so labels are
    kept to a few words: what comes before a ' | ', with '(1, 1)' written '(1,1)'.
    """
    text = TUPLE.sub(r'(\1,\2)', str(text).split(' | ')[0]).strip()
    return text if len(text) <= n else text[:n - 3].rstrip() + '...'


def markers(tm: TileMap, s: DecisionState, now_t: float = 0.0):
    """Return a list of plain dicts (ns, type, pose, scale, colour, points, text): ROS-free."""
    out = []
    if tm is None:
        return out
    g = tm.grid

    def centre(t):
        c = g.centre(t)
        return float(c[0]), float(c[1])

    def edge(t, dv):
        # A label's spot on a tile: towards its left (+) or right (-) edge in the grid's frame, so
        # the goal, the room's state and the tile's own kind (tile_executor's /tiles/markers, at
        # the centre) don't sit on top of each other (22 Nov, the V54 replay).
        c = g.to_world(t, np.array([0.0, dv * g.size]))
        return float(c[0]), float(c[1])
    if s.goal is not None:
        x, y = centre(s.goal)
        out.append(_m(ns='goal', type='cube', xy=(x, y), z=0.04, yaw=g.yaw,
                      scale=(g.size * 0.9, g.size * 0.9, 0.04), rgba=(0.1, 0.6, 1.0, 0.45)))
        out.append(_m(ns='goal', type='text', xy=edge(s.goal, 0.3), z=0.7, scale=(0, 0, 0.15),
                      rgba=(0.2, 0.7, 1.0, 1.0), text=f'goal: {s.why}'))
    if s.steps and s.robot_tile is not None:
        pts = [centre(s.robot_tile)] + [centre(t) for _, t in s.steps]
        out.append(_m(ns='plan', type='line', points=pts, z=0.12, scale=(0.04, 0, 0),
                      rgba=(1.0, 0.55, 0.1, 0.9)))
        labels = []
        for act, t in s.steps:
            a = ACTION.get(act, act.upper())
            if labels and labels[-1][1] == t:
                labels[-1] = (labels[-1][0] + ', ' + a, t)
            else:
                labels.append((a, t))
        for text, t in labels:
            x, y = centre(t)
            out.append(_m(ns='plan', type='text', xy=(x, y), z=0.35, scale=(0, 0, 0.12),
                          rgba=(1.0, 0.7, 0.3, 1.0), text=text))
    if s.robot_xy is not None and s.now:
        out.append(_m(ns='now', type='text', xy=s.robot_xy, z=0.9, scale=(0, 0, 0.13),
                      rgba=(1.0, 1.0, 1.0, 1.0), text=short(s.now)))
    cands = getattr(tm, 'room_candidates', {})
    hold = getattr(tm, 'room_hold_s', 3.0)
    for room, (door, t0) in cands.items():
        x, y = centre(room)
        left = max(0.0, hold - (now_t - t0)) if now_t else hold
        out.append(_m(ns='rooms', type='text', xy=edge(room, -0.3), z=0.55, scale=(0, 0, 0.13),
                      rgba=(1.0, 0.85, 0.3, 1.0), text=f'room? {left:.0f} s'))
    off = set(getattr(tm, 'room_off_limits', ()))
    for room in getattr(tm, 'rooms', {}):
        x, y = centre(room)
        state = 'photos done' if room in s.photographed else 'photos to take'
        out.append(_m(ns='rooms', type='text', xy=edge(room, -0.3), z=0.55, scale=(0, 0, 0.13),
                      rgba=(1.0, 0.6, 0.9, 1.0),
                      text=state + (', off-limits' if room in off else '')))
    for key, e in tm.edges.items():
        text = None
        if key in getattr(tm, 'not_curtains', ()):
            text, rgba = 'not a curtain', (1.0, 0.3, 0.3, 1.0)
        elif e.virtual == 'curtain_pending':
            text, rgba = 'curtain (kept)', (1.0, 0.8, 0.2, 1.0)
        elif e.virtual == 'curtain':
            text, rgba = 'exit curtain', (0.3, 1.0, 0.6, 1.0)
        elif e.state == 'curtain':
            text, rgba = 'curtain', (0.3, 1.0, 0.6, 1.0)
        elif e.checked and e.state == 'wall':
            text, rgba = 'checked', (0.7, 0.7, 0.7, 0.8)
        if text is not None:
            (ax, ay), (bx, by) = centre(key[0]), centre(key[1])
            out.append(_m(ns='curtains', type='text', xy=((ax + bx) / 2, (ay + by) / 2),
                          z=0.45, scale=(0, 0, 0.12), rgba=rgba, text=text))
    box = arena_box(tm, s)
    if box is not None:
        out.append(_m(ns='arena', type='line', points=[(float(p[0]), float(p[1])) for p in box],
                      z=0.02, scale=(0.06, 0, 0), rgba=(0.6, 0.9, 0.6, 0.8)))
    return out


def to_ros(items, frame: str, stamp, grid=None):
    """Return (MarkerArray, OccupancyGrid or None) for markers() items and a cost_grid() tuple."""
    from geometry_msgs.msg import Point
    from nav_msgs.msg import OccupancyGrid
    from visualization_msgs.msg import Marker, MarkerArray
    ma = MarkerArray()
    clear = Marker()
    clear.action = Marker.DELETEALL
    ma.markers.append(clear)
    for k, it in enumerate(items):
        m = Marker()
        m.header.frame_id, m.header.stamp = frame, stamp
        m.ns, m.id, m.action = it['ns'], k, Marker.ADD
        m.pose.orientation.w = 1.0
        m.color.r, m.color.g, m.color.b, m.color.a = it['rgba']
        m.scale.x, m.scale.y, m.scale.z = (float(v) for v in it['scale'])
        if it['type'] == 'line':
            m.type = Marker.LINE_STRIP
            m.points = [Point(x=float(x), y=float(y), z=float(it['z'])) for x, y in it['points']]
        else:
            m.pose.position.x, m.pose.position.y = (float(v) for v in it['xy'])
            m.pose.position.z = float(it['z'])
            if it['type'] == 'cube':
                m.type = Marker.CUBE
                yaw = float(it.get('yaw', 0.0))
                m.pose.orientation.z, m.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            else:
                m.type = Marker.TEXT_VIEW_FACING
                m.text = short(it['text'], 40)
        ma.markers.append(m)
    og = None
    if grid is not None:
        w, h, (x, y, yaw), res, data = grid
        og = OccupancyGrid()
        og.header.frame_id, og.header.stamp = frame, stamp
        og.info.resolution, og.info.width, og.info.height = res, w, h
        og.info.origin.position.x, og.info.origin.position.y = x, y
        og.info.origin.orientation.z = math.sin(yaw / 2)
        og.info.origin.orientation.w = math.cos(yaw / 2)
        og.data = [int(v) for v in data]
    return ma, og
