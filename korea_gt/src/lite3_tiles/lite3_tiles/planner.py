"""
Tile planner: the route from tile to tile, as robot actions. Pure Python, no ROS.

State = (tile, heading), heading 0..3 = DIRS (0: +i 'ahead' of the start pose, 1: +j left,
2: -i, 3: -j). Actions:
  forward   to the neighbouring tile the robot faces, through an edge that isn't a wall
  left      turn 90 deg on the spot (heading + 1)
  right     turn 90 deg on the spot (heading - 1)
Costs (PlanParams): per tile entered by kind (flat 1, uneven 3, stairs 5, unknown 4, blocked
never), an unknown edge costs extra (a 'suspect' one, looked at and still unseen, much more),
and a turn costs more on uneven ground (feet in the ladder's slots, ladder_6) than on flat.
On uneven ground a turn is planned only where the terrain node stops (a wall or an impassable
tile ahead) or where the robot already stands. A* over that; the result is a list of Steps
the executor runs one by one, re-planning after each as the map grows.

The tile frontier (frontier_goal) is the exploration: the cheapest unseen tile reachable
through edges that aren't walls.
"""

from dataclasses import dataclass, field
import heapq
import itertools
from typing import Callable, Dict, List, Optional, Tuple

from .tiles import DIRS, edge_key, Tile, TileMap

# module_kind's terrain kinds ('roller' only with roller_detect on)
MODULE_KINDS = ('ladder', 'blocks', 'ramps', 'stairs', 'roller')

KindFn = Callable[[Tile], str]
EdgeFn = Callable[[Tile, Tile], str]


@dataclass
class PlanParams:
    tile_cost: Dict[str, float] = field(default_factory=lambda: {
        'flat': 1.0, 'uneven': 3.0, 'stairs': 5.0, 'unknown': 4.0})
    # Unseen costs more than a known module, so a known route over the ladder beats a
    # detour through unseen tiles (the terrain simulator's L-course, 7 Nov).
    unknown_edge_cost: float = 1.0   # added for crossing an edge nobody has seen yet
    suspect_edge_cost: float = 8.0   # ... and one the robot looked at and still couldn't see
    curtain_edge_cost: float = 2.0   # through a curtain: slow, and the sensors are blinded
    # Added for leaving the robot's own tile sideways or backwards through an edge nobody has
    # seen: the sensors only look ahead, so the sides of the tile it stands on start unseen.
    # Explore turned to look at them first, found walls and turned back (12 Nov, T7b-T9c:
    # ~15 s each run); seen from the next tiles or looked at last, they cost nothing extra.
    # 2.0: an unseen tile one flat step ahead wins (T9c: 5.5-6.5 vs 7.5), but a look to the
    # side still beats crossing a module to explore past it (8.0).
    side_unseen_cost: float = 2.0
    turn_cost: float = 0.5           # a 90 deg turn on a flat tile ...
    turn_cost_uneven: float = 2.0    # ... and on an uneven one (or stairs)
    # ... and on a tile identified as a ladder (now or once this run, TileMap.ladder_seen) other
    # than the robot's own: no turns on the slats (the executor sidesteps / backs off there
    # instead, or stops), so the plan goes another way where it can (21 Nov review: V57 / V61
    # turned on the slats).
    turn_cost_ladder: float = 6.0
    # SideCross (ExecParams.side_cross): the robot stops on a module it entered from a flat
    # tile by itself (sideways), so a turn on it is possible with a way on ahead too (14 Nov
    # L5g: the ladder's far end unseen, the plan went round unseen tiles instead).
    side_turns: bool = False
    # ... and only through an opening mapped at least this wide (ExecParams.side.min_gap: the
    # executor goes sideways only there; elsewhere the node would carry the robot through).
    side_min_gap: float = 0.0
    # ... and only on a tile identified as the ladder (module_kind), entered as one of these
    # cases ('C': across its slots, 'D': along them; ExecParams.side.cases); '' = any module.
    side_cases: str = ''
    # ... and from a module tile too (ExecParams.side_from_module, 20 Nov: course 2's ramp tile
    # before the ladder), onto an identified ladder only.
    side_from_module: bool = False
    # 22 Nov (sim_random35 seed 9): the start's way out was a module with the course going on
    # to the side and a room ahead; no turn could be planned on the module (the node carries the
    # robot through: random course 36, 9 Nov), so half the course was never reached. The
    # executor can stop a CROSS on a module (Cross.stop_on, as for the room photos): a turn
    # there with a way on ahead is planned at this extra cost (0: never, as before). Not on a
    # ladder (no turns on the slats) nor stairs.
    module_stop_cost: float = 8.0
    # 22 Nov, the roller (docs/PLAN_roller.md; module_kind roller_detect, off by default): how
    # a roller tile is crossed (ExecParams.roller_strategy, copied here by the Executor), which
    # sets where a turn may be planned on it (never by default):
    #   'forward'   no turn on a roller tile (other than the robot's own): straight over only
    #   'side_in'   only as SideCross (the turn on the tile before, sideways over the pipe),
    #               entered across the pipe from a flat tile (or a module, side_from_module)
    #   'side_off'  as on any module (the CROSS stops on it), taken off it by SideOff
    # A turn there costs turn_cost_ladder at least. Without a roller on the map: no change.
    roller_strategy: str = 'forward'
    margin: int = 3                  # search this many tiles past the known area and the goal
    max_expansions: int = 20000


@dataclass
class Step:
    action: str        # 'forward' | 'left' | 'right'
    tile: Tile         # where the robot stands after the step
    heading: int       # which way it faces after the step
    kind: str          # kind of `tile` (for 'forward': the tile it walks into)

    def __str__(self):
        return f'{self.action:7s} -> {self.tile} facing {DIRS[self.heading][2]} ({self.kind})'


@dataclass
class Plan:
    steps: List[Step]
    cost: float

    def turns(self) -> int:
        return sum(1 for s in self.steps if s.action != 'forward')


def from_tile_map(tm: TileMap) -> Tuple[KindFn, EdgeFn]:
    """Kind and edge functions for a TileMap; visited tiles of unknown kind count as flat."""
    stairs = dict(tm.stairs)
    # The tile the stairs lead onto: the course's stairs always end on flat floor. Seen from
    # afar it often reads blocked (the stairs' top or far half; 14 Nov L4n read (-1, 2) blocked
    # from the start tile, so explore never climbed): unseen until the robot is there.
    # 21 Nov review: the stairs go up and down the other side, the same both ways, and have
    # flat floor at both ends: crossed either way along their axis, so both ends are landings.
    landings = set()
    for t, h in stairs.items():
        du, dv, _ = DIRS[h]
        for end in ((t[0] + du, t[1] + dv), (t[0] - du, t[1] - dv)):
            if end not in stairs:
                landings.add(end)

    stood = getattr(tm, 'stood_flat', ())
    tilted = getattr(tm, 'tilt_marked', ())

    def kind(t: Tile) -> str:
        if t in stairs:
            return 'stairs'
        info = tm.tiles.get(t)
        if t in tilted and t not in stood and (info is None or info.kind != 'blocked'):
            # 21 Nov gait audit (finding 5): a WALK in the flat gait tilted the body there
            # (Executor._walk_tilt_stop): a module whatever the map reads, crossed from now on.
            return 'uneven'
        if info is None:
            return 'unknown'
        if t in landings and info.kind == 'blocked' and not info.visited:
            return 'unknown'
        # A module the identifier recognises is crossed as one even when the map reads the
        # tile 'flat' at that moment (else the plan walks onto it in the flat gait). The
        # start tile, stood on as flat, keeps its kind; an identifier 'flat' on a map-'uneven'
        # tile (course 2's low tile) is left to the map.
        # 21 Nov gait audit (finding 2): also before the 'visited, so flat' rule below. The
        # tile under the robot is never classified (TileMap.update marks it visited only), so
        # a module first stood on unmapped (V31: the arc's end tile, the blocks round the
        # ladder's corner) was 'flat' here from then on, and the flat gait went on it.
        if (info.kind == 'flat' or info.kind == 'unknown' and info.visited) and t not in stood:
            m = tm.module(t) if hasattr(tm, 'module') else None
            if m and m[0] in MODULE_KINDS:
                return 'uneven'
        if info.kind == 'unknown' and info.visited:
            return 'flat'
        return info.kind

    def along(t: Tile, other: Tile) -> bool:
        du, dv, _ = DIRS[stairs[t]]
        return (other[0] - t[0], other[1] - t[1]) in ((du, dv), (-du, -dv))

    def edge(a: Tile, b: Tile) -> str:
        # Stairs are climbed straight through: their side edges are walls, the bottom and top
        # edges open (the risers read as walls in the class map).
        for t, o in ((a, b), (b, a)):
            if t in stairs:
                e = tm.edge(a, b)
                closed = e.fixed and e.state == 'wall'      # a climb failed there
                return 'open' if along(t, o) and not closed else 'wall'
        state = tm.edge(a, b).state
        if state != 'wall' and edge_key(a, b) in tm.suspect:
            return 'suspect'
        return state
    kind.stairs_dir = stairs
    # Rooms (and rooms being confirmed) are never stepped into (rooms.RoomFinder.off_limits)
    kind.off_limits = set(getattr(tm, 'room_off_limits', ())) - set(stairs)
    edge.gap = lambda a, b: tm.edge(a, b).gap        # mapped opening width (side_min_gap)
    edge.module = tm.module                            # module kind (side_cases)
    seen = tm.__dict__.get('ladder_seen', ()) if hasattr(tm, '__dict__') else ()
    edge.ladder = lambda t: t in seen or (tm.module(t) or ('',))[0] == 'ladder'
    edge.roller = lambda t: is_roller(tm, t)
    edge.roller_at = lambda t: getattr(tm, 'roller_at', {}).get(t)   # (the pipe's place)
    return kind, edge


def is_roller(tm, t: Tile) -> bool:
    """
    Tell whether tile t is a roller: identified now, or by the run's votes (roller_seen).

    Only with module_kind's roller_detect on (no 'roller' verdicts otherwise): kept as the
    ladder is (Mission keeps roller_seen as ladder_seen), so a later misread keeps the rules.
    """
    seen = tm.__dict__.get('roller_seen', ()) if hasattr(tm, '__dict__') else ()
    m = tm.module(t) if hasattr(tm, 'module') else None
    return t in seen or (m is not None and m[0] == 'roller')


def is_no_turn_module(tm, t: Tile) -> bool:
    """Tell whether t is a module never turned on: a ladder (or once one), or a roller."""
    seen = tm.__dict__.get('ladder_seen', ()) if hasattr(tm, '__dict__') else ()
    m = tm.module(t) if hasattr(tm, 'module') else None
    return t in seen or (m is not None and m[0] == 'ladder') or is_roller(tm, t)


PLAN_ATTRS = ('stairs_dir', 'off_limits', 'gap', 'module', 'ladder', 'roller', 'roller_at')


def carry_attrs(fn, base):
    """
    Give a wrapped kind / edge function the attributes the search reads from the base one.

    22 Nov review: Mission._inside_frontier's kind wrapper kept only stairs_dir, so the rooms
    (off_limits) were no walls in its plans, and its edge wrapper lost the ladder test (turn
    cost on the slats), the opening widths and the module kinds (SideCross cases).
    """
    for name in PLAN_ATTRS:
        if hasattr(base, name):
            setattr(fn, name, getattr(base, name))
    return fn


def neighbour(tile: Tile, heading: int) -> Tile:
    du, dv, _ = DIRS[heading]
    return tile[0] + du, tile[1] + dv


def _bounds(tiles, extra: List[Tile], margin: int):
    pts = list(tiles) + extra
    i0 = min(t[0] for t in pts) - margin
    i1 = max(t[0] for t in pts) + margin
    j0 = min(t[1] for t in pts) - margin
    j1 = max(t[1] for t in pts) + margin
    return i0, i1, j0, j1


def _search(kind: KindFn, edge: EdgeFn, start: Tile, heading: int, bounds,
            p: PlanParams, goal_test, heuristic, goal: Optional[Tile] = None):
    """Search (tile, heading) by A* / Dijkstra; return (state, cost, parents) at the goal."""
    i0, i1, j0, j1 = bounds
    tie = itertools.count()
    s0 = (start, heading)
    stairs_dir = getattr(kind, 'stairs_dir', {})
    # Rooms: as walls (the start tile excepted, and a goal given as that tile: goal mode's
    # dead end; exploring never picks a room, a seen tile, as its goal)
    off_limits = set(getattr(kind, 'off_limits', ())) - {goal}
    best = {s0: 0.0}
    parent: Dict = {s0: None}
    heap = [(heuristic(start), next(tie), 0.0, s0)]
    n = 0
    while heap and n < p.max_expansions:
        _, _, g, s = heapq.heappop(heap)
        if g > best.get(s, float('inf')) + 1e-9:
            continue
        n += 1
        tile, h = s
        if goal_test(s):
            return s, g, parent
        here = kind(tile)
        rough = here in ('uneven', 'stairs')
        turn = p.turn_cost_uneven if rough else p.turn_cost
        roller = tile != start and hasattr(edge, 'roller') and edge.roller(tile)
        if roller or (tile != start and hasattr(edge, 'ladder') and edge.ladder(tile)):
            # (not on the ladder the robot stands on: a turn there is taken off the slats by
            # BackOff / SideOff whichever way; costed so a turn round, straight back the way
            # it came, lost to a sidestep into unseen tiles: sim_random35 seed 10)
            turn = max(turn, p.turn_cost_ladder)
        moves = []
        nb = neighbour(tile, h)
        ahead_ok = False
        if i0 <= nb[0] <= i1 and j0 <= nb[1] <= j1:
            e = edge(tile, nb)
            k = kind(nb)
            # Stairs only along their axis (either way: up and down the other side, the same
            # both ways), never onto them from the side.
            up = k != 'stairs' or stairs_dir.get(nb, h) % 2 == h % 2
            prev_s = parent.get(s)
            off_roller = 0.0
            lad, rol = hasattr(edge, 'ladder') and hasattr(edge, 'roller'), False
            if lad:
                lad, rol = edge.ladder(tile), edge.roller(tile) and not edge.ladder(tile)
            if (up and (lad or rol) and prev_s is not None and prev_s[1] in ('left', 'right')
                    and ((edge.roller(nb) and p.roller_strategy != 'side_in')
                         or (rol and edge.ladder(nb)))
                    and not (lad and _side_turn(kind, edge, p, parent, prev_s[0]))):
                # 23 Nov layouts 3, 1557 (class G): a ladder in a corner by the roller (or the
                # roller by a ladder): the turn there taken by SideOff, which never steps
                # sideways onto a roller (only with 'side_in') nor a ladder (Executor.
                # _off_rank): the run stopped on it. From the tile the robot stands on, or a
                # roller: not planned; before a ladder (the arc may take the turn off the
                # slats, course 2): a last resort. Not a SideCross turn (the turn on the floor
                # before, the robot facing the roller once on the ladder: the CROSS onto it,
                # layout 1559, which looped on the ladder at (1, 0) with this costed).
                if tile == start or rol:
                    up = False
                off_roller = 2.0 * p.turn_cost_ladder
            if e != 'wall' and k in p.tile_cost and up and nb not in off_limits:
                c = p.tile_cost[k] + {'unknown': p.unknown_edge_cost,
                                      'suspect': p.suspect_edge_cost,
                                      'curtain': p.curtain_edge_cost}.get(e, 0.0)
                if tile == start and h != s0[1] and e == 'unknown':
                    c += p.side_unseen_cost
                c += off_roller
                moves.append(('forward', (nb, h), c))
                ahead_ok = True
        # On a module the terrain node stops only at a wall (or what it can't cross): with a
        # way on ahead it carries the robot through, and a turn planned there never happens
        # (9 Nov, random course 36: CROSS to the module, overshoot to either side, re-plan the
        # same turn, for 10 minutes). Turns there only where it stops, or where the robot is.
        side_ok = _side_turn(kind, edge, p, parent, s)
        stop_turn = (p.module_stop_cost > 0 and here == 'uneven' and ahead_ok
                     and not (s == s0 or side_ok)
                     and not (hasattr(edge, 'ladder') and edge.ladder(tile)))
        turns_ok = not rough or not ahead_ok or s == s0 or side_ok or stop_turn
        sides = None                    # (the turns allowed: both)
        if roller and p.roller_strategy != 'side_off':
            # (the roller: no turn on it, 'side_in' only as SideCross; PlanParams above.
            # 23 Nov layouts 11, 15, 17, 23: a roller in a corner (no way on ahead) left
            # everything behind it unreached. There the CROSS stops on it at the wall, and the
            # executor takes the turn from the robot's own tile off it sideways (_step_off,
            # SideOff / BackOff), never a turn on the pipe: planned as for any module.
            # Entered along the pipe, only the turn whose sidestep off goes away from the pipe
            # (layouts 12, 18: towards it, over the pipe sideways, 31 deg roll, FAILED).)
            corner = not ahead_ok
            # 23 Nov layouts 6, 23 (the roller the start's way out, a room past it): straight
            # over into the room, everything to the side never reached. Entered across the
            # pipe (its place known), the CROSS stops on the roller clear of it (before or past
            # it, roller_stop_spot) and the turn is taken off it sideways, along the pipe: a
            # module stop turn (module_stop_cost) with a way on ahead too.
            # (From flat floor read level only: layout 1555, from a low tile 13 cm down the
            # dash's pipe search lost the pipe, 0.45 m/s onto it, pitch 37 deg, ABORTED.)
            entered = (parent.get(s) is not None and parent.get(s)[1] == 'forward'
                       and kind(parent.get(s)[0][0]) == 'flat')
            clear = (ahead_ok and entered and p.module_stop_cost > 0
                     and p.roller_strategy == 'forward'
                     and roller_stop_spot(edge, tile, h) is not None)
            turns_ok = corner or clear or (p.roller_strategy == 'side_in' and roller_side_ok(
                kind, edge, p, parent.get(s), tile, h))
            if corner and roller_along(edge, tile, h):
                away = roller_away(edge, tile)
                sides = [w for w, d in (('left', (h + 1) % 4), ('right', (h - 1) % 4))
                         if away is not None and DIRS[d][0] * away[0] + DIRS[d][1] * away[1] > 0]
        elif (tile == start and hasattr(edge, 'roller') and edge.roller(tile)
              and not (hasattr(edge, 'ladder') and edge.ladder(tile))
              and roller_along(edge, tile, h)):
            # 23 Nov layout 1558: the same on the roller the robot stands on (the CROSS along
            # the pipe stopped at its far wall): the plan from there turned towards the pipe,
            # SideOff over it, 31 deg roll, FAILED. Only away from it (its place unknown: both).
            away = roller_away(edge, tile)
            if away is not None:
                sides = [w for w, d in (('left', (h + 1) % 4), ('right', (h - 1) % 4))
                         if DIRS[d][0] * away[0] + DIRS[d][1] * away[1] > 0]
        if turns_ok and (here != 'stairs' or s == s0):
            # (no turns on the stairs: the climb routine goes straight over them)
            if stop_turn:
                turn += p.module_stop_cost      # the CROSS stops on the module for it
            moves += [(w, (tile, (h + dh) % 4), turn) for w, dh in (('left', 1), ('right', -1))
                      if sides is None or w in sides]
        for action, s2, c in moves:
            g2 = g + c
            if g2 < best.get(s2, float('inf')) - 1e-9:
                best[s2] = g2
                parent[s2] = (s, action)
                heapq.heappush(heap, (g2 + heuristic(s2[0]), next(tie), g2, s2))
    return None, None, parent


def _side_turn(kind, edge, p: PlanParams, parent, s) -> bool:
    """
    Say whether a turn planned on tile s[0] (entered in heading s[1]) is a SideCross.

    The step onto the module forward from a flat tile (or a module, side_from_module), through
    an opening at least side_min_gap wide, as one of side_cases: the executor turns on the
    tile before and goes sideways onto the module, facing the turned way once on it.
    """
    tile, h = s
    prev = parent.get(s)
    return (p.side_turns and kind(tile) == 'uneven' and prev is not None
            and prev[1] == 'forward'
            and (kind(prev[0][0]) == 'flat'
                 or (p.side_from_module and p.side_cases
                     and kind(prev[0][0]) == 'uneven'))
            and (p.side_min_gap <= 0.0 or not hasattr(edge, 'gap')
                 or edge.gap(prev[0][0], tile) >= p.side_min_gap)
            and side_case_ok(edge, p.side_cases, tile, h))


def roller_along(edge, tile: Tile, heading: int) -> bool:
    """Tell whether a route entering roller `tile` in `heading` goes along its pipe ('D')."""
    from .module_kind import roller_case
    m = edge.module(tile) if hasattr(edge, 'module') else None
    return roller_case(m[1] if m is not None and m[0] == 'roller' else None, heading) == 'D'


# Where the robot stands on a roller clear of its pipe (roller_stop_spot): the feet this far
# (in tiles, 1 m) from the pipe's middle: its half width 0.08, the feet 0.195 from the body's
# centre (the hips' 0.175 and the foot), a 0.025 margin; the body's centre within this of the
# tile's middle (the body's half length 0.30: inside the tile, clear of the posts beside it).
ROLLER_CLEAR = 0.30
ROLLER_SPOT_MAX = 0.20


def roller_stop_spot(edge, tile: Tile, heading: int) -> Optional[float]:
    """
    Return where a robot entering roller `tile` in `heading` stands clear of its pipe, or None.

    The place 0-1 from the edge it entered by, the body's centre: entering across the pipe
    (roller_case 'C'), its place known (roller_at, 0-1 along +u / +v), ROLLER_CLEAR before
    the pipe if it lies past the tile's middle, else past it; None when that is more than
    ROLLER_SPOT_MAX off the middle (a pipe near the middle: no such place), along the pipe or
    not a roller.
    """
    from .module_kind import roller_case
    m = edge.module(tile) if hasattr(edge, 'module') else None
    at = edge.roller_at(tile) if hasattr(edge, 'roller_at') else None
    if m is None or m[0] != 'roller' or at is None or roller_case(m[1], heading) != 'C':
        return None
    at_e = at if heading % 4 in (0, 1) else 1.0 - at
    spot = at_e - ROLLER_CLEAR if at_e >= 0.5 else at_e + ROLLER_CLEAR
    return spot if abs(spot - 0.5) <= ROLLER_SPOT_MAX + 1e-9 else None


def roller_away(edge, tile: Tile):
    """
    Return the grid direction (du, dv) from a roller's pipe to the tile's far side, or None.

    The pipe along u at `at` (0-1 along +v, tm.roller_at) of the tile: away from it is -v if
    it lies on the +v half, else +v (and the same along v). None: its axis or place unknown.
    """
    m = edge.module(tile) if hasattr(edge, 'module') else None
    at = edge.roller_at(tile) if hasattr(edge, 'roller_at') else None
    if m is None or m[0] != 'roller' or m[1] not in ('u', 'v') or at is None:
        return None
    sign = -1 if at > 0.5 else 1
    return (0, sign) if m[1] == 'u' else (sign, 0)


def roller_side_ok(kind, edge, p: PlanParams, prev, tile: Tile, heading: int) -> bool:
    """
    Say whether a turn on roller `tile` may be planned as SideCross ('side_in').

    The step onto it forward from a flat tile (or a module tile with side_from_module), across
    the pipe (module_kind.roller_case 'C'), through an opening at least side_min_gap wide.
    """
    from .module_kind import roller_case
    if prev is None or prev[1] != 'forward':
        return False
    before = prev[0][0]
    if not (kind(before) == 'flat' or (p.side_from_module and kind(before) == 'uneven')):
        return False
    if p.side_min_gap > 0.0 and hasattr(edge, 'gap') and edge.gap(before, tile) < p.side_min_gap:
        return False
    m = edge.module(tile) if hasattr(edge, 'module') else None
    return m is not None and m[0] == 'roller' and roller_case(m[1], heading) == 'C'


def side_case_ok(edge, cases: str, tile: Tile, heading: int) -> bool:
    """
    Say whether SideCross may go onto `tile` entered in `heading`.

    Any module ('' cases), else only an identified ladder met as one of `cases`
    (module_kind.ladder_case).
    """
    if not cases:
        return True
    from .module_kind import ladder_case
    m = edge.module(tile) if hasattr(edge, 'module') else None
    return m is not None and m[0] == 'ladder' and ladder_case(m[1], heading) in cases


def _unwind(kind: KindFn, parent, state) -> List[Step]:
    steps = []
    while parent.get(state) is not None:
        prev, action = parent[state]
        steps.append(Step(action, state[0], state[1], kind(state[0])))
        state = prev
    return steps[::-1]


def plan(kind: KindFn, edge: EdgeFn, start: Tile, heading: int, goal: Tile,
         goal_heading: Optional[int] = None, known=(), p: Optional[PlanParams] = None
         ) -> Optional[Plan]:
    """Cheapest steps from (start, heading) to goal (and goal_heading if given); None: no way."""
    p = p or PlanParams()
    bounds = _bounds(known, [start, goal], p.margin)
    cheapest = min(p.tile_cost.values())

    def h(t: Tile) -> float:                      # admissible: Manhattan x cheapest tile
        return cheapest * (abs(t[0] - goal[0]) + abs(t[1] - goal[1]))

    def done(s) -> bool:
        return s[0] == goal and (goal_heading is None or s[1] == goal_heading)
    state, cost, parent = _search(kind, edge, start, heading, bounds, p, done, h, goal=goal)
    if state is None:
        return None
    return Plan(_unwind(kind, parent, state), cost)


def frontier_goal(kind: KindFn, edge: EdgeFn, start: Tile, heading: int, known=(),
                  p: Optional[PlanParams] = None, skip=()) -> Optional[Tuple[Tile, Plan]]:
    """
    Pick the next tile to explore and plan into it.

    The cheapest unseen tile (kind 'unknown') reachable through edges that aren't walls.
    Its last step walks into the unseen tile: the executor stops
    before it and looks (the tile is classified once in view). None: nothing left to explore.
    `skip`: tiles already given up on (seen from next door but never classified).
    """
    p = p or PlanParams()
    bounds = _bounds(known, [start], p.margin)

    def done(s) -> bool:
        return s[0] != start and s[0] not in skip and kind(s[0]) == 'unknown'
    state, cost, parent = _search(kind, edge, start, heading, bounds, p, done, lambda t: 0.0)
    if state is None:
        return None
    return state[0], Plan(_unwind(kind, parent, state), cost)
