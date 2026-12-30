"""
Rooms: tiles with walls on three sides and one way in (not the start tile).

The scene tasks (survivors, objects, QR codes) are in rooms, so the tile map marks them. 16 Nov
bags (89 replayed): most tiles that read three walls were not rooms, and the rule below keeps
out each kind of false one:

- an edge the robot walked through is never a wall (course 2's ladder read its edge back to
  the start tile as a wall once the robot was on it: the ladder's frame);
- a stairs edge (along the climb) is a way through, not a wall (the dead end next to course 2's
  stairs read three walls until the stairs were found);
- a terrain tile the robot stood on is on the route (course 2's blocks read three walls once
  their far edge read as a wall);
- only tiles inside the course: the one opening must join a tile reachable from the start
  through open edges (tiles outside the course walls are walled in too, and nothing open leads
  to them), the tile itself must have been seen, and the course so far plus the tile must fit
  the arena (3 x 5 tiles, either way round).

A room is believed after it reads that way for hold_s, and then kept: in BT1 the room behind
course 2's blocks read three walls and one opening for ~35 s, then its contents made the map
call the tile blocked and its opening a wall. Competition rooms are full of props. A room is
dropped only if a second way in turns up (stairs found next to it, or the robot walked through
another of its edges).

21 Nov V50 / V51 (course 3): the stairs and the tile before them are never rooms. A floor tile
whose third wall may be the stairs' first riser (_riser_wall) is not made one, one whose wall
reads open later towards a module / blocked tile is dropped, and so is a tile the identifier
calls stairs with flat floor on both sides (_stairs_like).

21 Nov V58 (course 2): the floor tile (0, 1) became a 'room' from the start room's virtual wall
to (0, 0), the exit curtain (read as a wall, no curtain detector) to (-1, 1) and a wall read
for a moment to (0, 2); the robot had stood on it. Walls set by hand are not room walls on
that alone (EdgeInfo.virtual): a start-room wall counts only if the lidar reads a wall there
too (course 3's room (0, 1) is behind the start room's left wall), a tile with the exit
curtain on one side is the way out, never a room; and a tile the robot has stood on is never
made a room (rooms are never walked into on purpose).
"""
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .tiles import DIRS, edge_key, TileMap

Tile = Tuple[int, int]
NEIGHBOURS = ((1, 0), (-1, 0), (0, 1), (0, -1))


@dataclass
class RoomParams:
    hold_s: float = 3.0                     # s reading as a room before it is one
    arena: Tuple[int, int] = (3, 5)         # tiles (either way round); (0, 0): no limit
    start: Tile = (0, 0)
    # No tile of the arena is walled in (the competition's layouts: every tile reachable from
    # the start): with the arena known, three walls read round a tile and its fourth edge
    # never read, onto a tile the robot can reach, make a room (its way in). False: only the
    # fourth edge read open (or faced from the tile stood on, V46).
    walled_in: bool = True


def _stairs_way(tm: TileMap, a: Tile, b: Tile) -> bool:
    """a-b is the way into or out of stairs (along the climb, not past their sides)."""
    for s, o in ((a, b), (b, a)):
        if s in tm.stairs:
            di, dj, _ = DIRS[tm.stairs[s] % 4]
            if (o[0] - s[0], o[1] - s[1]) in ((di, dj), (-di, -dj)):
                return True
    return False


def _ways(tm: TileMap, tile: Tile):
    """(neighbour, 'wall' / 'open' / 'unknown') for the tile's four edges."""
    out = []
    for di, dj in NEIGHBOURS:
        n = (tile[0] + di, tile[1] + dj)
        k = edge_key(tile, n)
        e = tm.edges.get(k)
        if k in tm.passed or _stairs_way(tm, tile, n):
            out.append((n, 'open'))
        elif e is None or e.state == 'unknown':
            out.append((n, 'unknown'))
        elif e.state == 'wall' and getattr(e, 'virtual', '') not in ('', 'arena') \
                and getattr(e, 'read', '') != 'wall':
            out.append((n, 'unknown'))          # set by hand, not seen as a wall (V58)
        elif e.state == 'wall':
            out.append((n, 'wall'))
        else:                                   # open, curtain
            out.append((n, 'open'))
    return out


def _pending(tm: TileMap, tile: Tile, n: Tile) -> bool:
    """
    Say if the edge tile-n is a curtain the camera found, kept as a wall for now.

    (Mission._curtain_found's 'curtain_pending': maybe inside, maybe the way out.) 23 Nov
    curtain review (R7): a second way in, as a curtain: the tile beside it is no room.
    """
    e = tm.edges.get(edge_key(tile, n))
    return e is not None and getattr(e, 'virtual', '') == 'curtain_pending'


def _exit_curtain(tm: TileMap, tile: Tile) -> Optional[Tile]:
    """Return the neighbour across the exit curtain named by hand (curtain_last), or None."""
    for di, dj in NEIGHBOURS:
        n = (tile[0] + di, tile[1] + dj)
        e = tm.edges.get(edge_key(tile, n))
        if e is not None and getattr(e, 'virtual', '') == 'curtain':
            return n
    return None


def _on_route(tm: TileMap, tile: Tile) -> bool:
    """
    Say if the tile is terrain the robot stood on: on the route, not a room.

    Course 2's blocks read three walls once their far edge read as a wall (L5f-L5j); so did
    T9c's ladder before the robot got on it.
    """
    info = tm.tiles.get(tile)
    mod = tm.module(tile)
    if not (info and info.visited):
        return False
    if mod:                                 # the identifier over the map (a low flat tile
        return mod[0] != 'flat'             # reads 'uneven' on the map)
    return info.kind in ('uneven', 'blocked')


def _module_door(tm: TileMap, t: Tile) -> bool:
    """Say if t is a module that may be a room's way in: not a ladder nor the stairs."""
    mod = tm.module(t)
    if t in tm.__dict__.get('ladder_seen', ()):
        return False
    if mod:
        return mod[0] in ('roller', 'blocks', 'ramps')
    return t in tm.__dict__.get('roller_seen', ()) or tm.tile(t).kind == 'uneven'


def _flat_floor(tm: TileMap, t: Tile) -> bool:
    """Say if t reads as flat floor: the map's 'flat', or the identifier's (a low tile)."""
    mod = tm.module(t)
    if mod:
        return mod[0] == 'flat'
    return tm.tile(t).kind == 'flat'


def _floor_tile(tm: TileMap, tile: Tile) -> bool:
    """Say if the tile may be floor (the tile before stairs): flat / uneven, not a module."""
    mod = tm.module(tile)
    return not (mod and mod[0] != 'flat') and tm.tile(tile).kind in ('flat', 'uneven')


def _stairs_like(tm: TileMap, tile: Tile) -> bool:
    """
    Say if the tile may be the stairs: the identifier calls it so, flat floor on both sides.

    21 Nov V51: the map read the stairs (0, 2) of course 3 as a room with its way in (1, 2), the
    tile before them; the stairs always have flat floor before and after them, a room never
    has a way through.
    """
    mod = tm.module(tile)
    if not mod or mod[0] != 'stairs':
        return False
    for di, dj in ((1, 0), (0, 1)):
        if _flat_floor(tm, (tile[0] + di, tile[1] + dj)) \
                and _flat_floor(tm, (tile[0] - di, tile[1] - dj)):
            return True
    return False


def _riser_wall(tm: TileMap, tile: Tile, n: Tile) -> bool:
    """
    Say if the wall from `tile` to `n` may be the first riser of stairs on n (not a room wall).

    21 Nov V50: course 3's low tile (1, 2) before the stairs (0, 2) became a 'room' (the riser
    read as its third wall, the stairs not found yet): 21.5 s of photos, and it was kept after
    that edge read open. Possible stairs: no stairs found yet; n not walked on, read uneven /
    blocked or called stairs, not a ladder, not seen head-on along this way; the wall not a
    fixed one; past n (the landing) not a wall nor a module. Only for a tile that is floor
    itself (not one the identifier calls a module): course 3's room (0, 1), its props read
    as ramps / stairs, is beside the stairs' rail and stays a room. And only when that wall was
    read during FAST-LIO trouble (TileMap.doubt_edges; V50's was) or n is called stairs: on
    every wall, the course-2 sims with the room (0, 1) lost its photos 5 times in 16 (the
    dead end's photos from (1, 1) had been what read the room's back wall).
    """
    if tm.stairs or not _floor_tile(tm, tile):
        return False
    e = tm.edges.get(edge_key(tile, n))
    if e is None or e.state != 'wall' or e.fixed:
        return False
    info = tm.tiles.get(n)
    mod = tm.module(n)
    if info is None or info.visited or (mod and mod[0] == 'ladder'):
        return False
    if edge_key(tile, n) not in getattr(tm, 'doubt_edges', ()) \
            and not (mod and mod[0] == 'stairs'):
        return False
    if info.kind not in ('uneven', 'blocked') and not (mod and mod[0] == 'stairs'):
        return False
    d = next(k for k, (du, dv, _) in enumerate(DIRS) if (tile[0] + du, tile[1] + dv) == n)
    if tm.faced_along(n, d):
        return False
    beyond = (2 * n[0] - tile[0], 2 * n[1] - tile[1])
    far = tm.edges.get(edge_key(n, beyond))
    if far is not None and far.state == 'wall':
        return False
    return tm.tile(beyond).kind != 'uneven'


def reachable(tm: TileMap, start: Tile = (0, 0), avoid: Optional[Tile] = None,
              path=()) -> set:
    """
    Tiles reachable from the start through open / curtain / walked / stairs edges.

    path: the tiles stood on in order (Mission.tile_path); two in a row in a straight line
    (up to 3 tiles apart) are joined through the tiles between too: edges walked over that
    never read open (the ladder at the start's exit, crossed whole by the terrain node from
    (0, 0) to (2, 0): xsim ladder_first, V41 / V44 / V46).
    """
    walked = {}
    for a, b in zip(path, path[1:]):
        di, dj = b[0] - a[0], b[1] - a[1]
        n = abs(di) + abs(dj)
        if (di == 0) == (dj == 0) or n > 3:
            continue
        line = [(a[0] + k * (di // n), a[1] + k * (dj // n)) for k in range(n + 1)]
        for u, v in zip(line, line[1:]):
            walked.setdefault(u, set()).add(v)
            walked.setdefault(v, set()).add(u)
    seen = {start}
    todo = deque([start])
    while todo:
        t = todo.popleft()
        ways = _ways(tm, t) + [(n, 'open') for n in walked.get(t, ())]
        for n, way in ways:
            if way == 'open' and n not in seen and n != avoid:
                seen.add(n)
                todo.append(n)
    return seen


def fits_arena(tiles, arena: Tuple[int, int]) -> bool:
    if not arena or min(arena) <= 0:
        return True
    i = [t[0] for t in tiles]
    j = [t[1] for t in tiles]
    span = sorted((max(i) - min(i) + 1, max(j) - min(j) + 1))
    return span[0] <= min(arena) and span[1] <= max(arena)


@dataclass
class RoomFinder:
    p: RoomParams = field(default_factory=RoomParams)
    rooms: Dict[Tile, Tile] = field(default_factory=dict)      # room -> the tile it opens to
    since: Dict[Tile, float] = field(default_factory=dict)     # reading as a room since
    cand_door: Dict[Tile, Tile] = field(default_factory=dict)   # its way in

    def candidate(self, tm: TileMap, tile: Tile, reach: set) -> Optional[Tile]:
        """Return the tile's one opening if it reads as a room now, else None."""
        if tile == self.p.start:
            return None
        info = tm.tiles.get(tile)
        if info is None or info.kind == 'unknown':
            return None
        if _on_route(tm, tile):
            return None
        # (V58: the floor tile (0, 1), stood on, next to the exit curtain)
        if info.visited or _exit_curtain(tm, tile) is not None:
            return None
        ways = _ways(tm, tile)
        visited = {t for t, i in tm.tiles.items() if i.visited} | {self.p.start}
        if self.p.arena and min(self.p.arena) > 0:
            # 21 Nov (the 3 x 5 curtain course): an edge not read yet onto a tile that cannot be
            # in the arena with the tiles stood on is the course's outer wall (or the exit,
            # which reads open once seen): room B (0, 3)'s back wall, seen only through its
            # doorway, was never read before the one-way stairs, and the room was missed.
            ways = [(n, 'wall' if w == 'unknown' and not fits_arena(visited | {tile, n},
                                                                    self.p.arena) else w)
                    for n, w in ways]
        ways = [(n, 'open' if _pending(tm, tile, n) else w) for n, w in ways]
        walls = [n for n, w in ways if w == 'wall']
        opens = [n for n, w in ways if w == 'open']
        if len(walls) == 3 and not opens:
            # 21 Nov V46: the room (0, 1) with props right behind its doorway: the robot stood
            # on (1, 1) and looked at it head-on (the look-back), but the edge never read open
            # (no floor seen across it). Three walls, the fourth edge unread, from a tile the
            # robot stood on and faced it from: that edge is its way in.
            n = next(n for n, w in ways if w == 'unknown')
            info_n = tm.tiles.get(n)
            d = next((k for k, (du, dv, _) in enumerate(DIRS)
                      if (n[0] + du, n[1] + dv) == tile), None)
            # (Not through a ladder: the landing beside the stairs, its riser read as a wall,
            # became a 'room' with the ladder for its way in, and the photos turned the robot
            # on the slats: all-modules copy, 21 Nov.)
            if info_n is not None and info_n.visited and d is not None \
                    and d % 2 in tm.faced.get(tile, ()) \
                    and (tm.module(n) or ('',))[0] != 'ladder' \
                    and not getattr(tm.edges.get(edge_key(tile, n)), 'virtual', ''):
                opens = [n]
            elif self.p.arena and min(self.p.arena) > 0 and self.p.walled_in and n in reach \
                    and n not in tm.stairs and not (info_n is not None and info_n.visited) \
                    and _module_door(tm, n) \
                    and not getattr(tm.edges.get(edge_key(tile, n)), 'virtual', ''):
                # 23 Nov layouts 22, 1558: a room whose way in is a module the robot never
                # stood on (the roller, the blocks): three walls read, the fourth edge never
                # (the module's props hide the floor across it). In the competition arena every
                # tile is reachable (none walled in), so inside it that fourth edge is the way
                # in, from the module the robot can reach (RoomParams.walled_in). Not a ladder
                # (the landing beside the stairs, its riser a 'wall'), nor the stairs.
                opens = [n]
        if len(walls) == 4 and not opens and self.p.arena and min(self.p.arena) > 0 \
                and self.p.walled_in:
            # 23 Nov F36: the room (0, 1) read four walls: its doorway to the slope (1, 1) the
            # robot stood on read as a wall (the slope's rise in view). In the competition arena
            # every tile is reachable (walled_in): one wall is misread, the one to the one tile
            # stood on (not the start, the stairs, a ladder) is the way in.
            stood = [n for n in walls if n != self.p.start and n not in tm.stairs
                     and (tm.tiles.get(n) is not None and tm.tiles[n].visited)
                     and (tm.module(n) or ('',))[0] != 'ladder'
                     and not getattr(tm.edges.get(edge_key(tile, n)), 'virtual', '')
                     and not getattr(tm.edges.get(edge_key(tile, n)), 'fixed', False)]
            if len(stood) == 1:
                walls = [n for n in walls if n != stood[0]]
                opens = stood
        if len(walls) != 3 or len(opens) != 1:
            return None
        if _stairs_like(tm, tile) or any(_riser_wall(tm, tile, n) for n in walls):
            return None                     # the stairs, or the tile before them (V50, V51)
        door = opens[0]
        de = tm.edges.get(edge_key(tile, door))
        if (de is not None and de.state == 'curtain') or _pending(tm, tile, door):
            # 23 Nov F36: the curtain (3, 0)-(3, 1), found from the landing, was taken for the
            # doorway of a 'room' (3, 1) (three walls): photographed from (3, 0), never gone
            # through, and the run ended with the way on behind it. A curtain is a way through,
            # never a room's door: the tile behind it is explored.
            return None
        if door == self.p.start:
            # 22 Nov sim_random35 seed 10: the tile ahead of the start read three walls, one the
            # course's curtain; a room with the start for its way in would leave the course two
            # tiles long (the start is a 3-walled room, its exit the way on): never a room.
            return None
        if door not in reach:
            return None
        if not fits_arena(visited | {tile}, self.p.arena):
            return None
        return door

    def update(self, tm: TileMap, t: float, path=()) -> List[str]:
        """Check the seen tiles, keep TileMap.rooms up to date; returns notes on changes."""
        notes = []
        reach = reachable(tm, self.p.start, path=path)
        for tile, door in list(self.rooms.items()):
            # Kept through walls read later (props), not through a second way in: stairs found
            # next to it (a dead end beside the stairs reads three walls until the step detector
            # sees them), or the robot walked through another of its edges.
            # 17 Nov C1: a curtain the camera check found later (the lidar reads it as a wall,
            # so a tile behind a curtain reads as a room until then) is a second way too.
            extra = [n for n, w in _ways(tm, tile) if n != door and (
                (w == 'open' and (edge_key(tile, n) in tm.passed or _stairs_way(tm, tile, n)
                                  or getattr(tm.edges.get(edge_key(tile, n)), 'state', '')
                                  == 'curtain'))
                or _pending(tm, tile, n))]
            # 21 Nov V50: the low tile (1, 2) before the stairs, a 'room' by the riser read as
            # a wall, was kept (21.5 s of photos) after that edge read open towards the stairs
            # (0, 2), read blocked. A wall that reads open later towards a module / blocked tile
            # not walked on (stairs?) is a way on, and the stairs are never a room.
            # (Only for a tile that is floor itself, as _riser_wall: not course 3's room (0, 1),
            # props the identifier reads as a module.)
            riser = [n for n, w in _ways(tm, tile) if w == 'open' and n != door
                     and _floor_tile(tm, tile) and not tm.stairs
                     and tm.tile(n).kind in ('uneven', 'blocked') and not tm.tile(n).visited
                     and (tm.module(n) or ('',))[0] != 'ladder']
            curtain = _exit_curtain(tm, tile)
            # (an edge out of the arena taken for its outer wall, candidate(), that reads open
            # now: the way out, never a room; 21 Nov)
            visited = {t for t, i in tm.tiles.items() if i.visited} | {self.p.start}
            if self.p.arena and min(self.p.arena) > 0 and not extra:
                extra = [n for n, w in _ways(tm, tile) if w == 'open' and n != door
                         and not fits_arena(visited | {tile, n}, self.p.arena)]
            if extra:
                del self.rooms[tile]
                notes.append(f'tile {tile}: not a room after all (a way through to {extra[0]})')
            elif getattr(tm.edges.get(edge_key(tile, door)), 'state', '') == 'curtain' \
                    or _pending(tm, tile, door):
                del self.rooms[tile]
                notes.append(f'tile {tile}: not a room after all (its way in from {door} is a '
                             'curtain: a way through)')
            elif curtain is not None:
                del self.rooms[tile]
                notes.append(f'tile {tile}: not a room after all (the exit curtain to {curtain})')
            elif riser:
                del self.rooms[tile]
                notes.append(f'tile {tile}: not a room after all (its wall to {riser[0]}, '
                             f'{tm.tile(riser[0]).kind}, reads open: stairs?)')
            elif _stairs_like(tm, tile):
                del self.rooms[tile]
                notes.append(f'tile {tile}: not a room after all (called stairs, flat floor '
                             'both sides)')
            elif _on_route(tm, tile):
                del self.rooms[tile]
                notes.append(f'tile {tile}: not a room after all (terrain the robot stood on)')
        for tile in list(tm.tiles):
            if tile in self.rooms:
                continue
            door = self.candidate(tm, tile, reach)
            if door is None:
                self.since.pop(tile, None)
                continue
            t0 = self.since.setdefault(tile, t)
            self.cand_door[tile] = door
            if t - t0 >= self.p.hold_s:
                self.rooms[tile] = door
                self.since.pop(tile, None)
                notes.append(f'tile {tile}: room (walls on three sides), way in from {door}')
        if tm.rooms != self.rooms:
            tm.rooms.clear()
            tm.rooms.update(self.rooms)
        # Candidates (reading as a room, not yet for hold_s): the mission stops a crossing on
        # their way in and waits there for the confirmation (18 Nov timing review: at
        # terrain_speed 1.6 the crossing passed the blocks before the room behind them was
        # confirmed, and came back for the photos).
        tm.room_candidates = {tile: (self.cand_door[tile], t0) for tile, t0 in self.since.items()
                              if tile in self.cand_door}
        tm.room_hold_s = self.p.hold_s
        tm.room_off_limits = self.off_limits(tm)
        return notes

    def off_limits(self, tm: TileMap) -> set:
        """
        Return the rooms (and candidates) no plan may step into (21 Nov, the user).

        V58 / V61 walked into the photographed room (0, 2) for a stairs look; V58 went back
        onto the ladder for a false one. A room is photographed from its way in and has walls on
        three sides, so nothing needs the robot inside: the planner treats it as a wall
        (planner._search). Not the stairs, and not a room with a wall that may be the first
        riser of stairs (course 3: the stairs (0, 2) are only found from the tile before them,
        which reads as a room by their riser): the tile past that wall seen, not walked on,
        uneven / blocked / called stairs and not a ladder, its far edge not a wall, inside the
        arena.
        """
        visited = {t for t, i in tm.tiles.items() if i.visited} | {self.p.start}
        out = set()
        for tile in set(self.rooms) | set(getattr(tm, 'room_candidates', {})):
            if tile in tm.stairs or (tm.module(tile) or ('',))[0] == 'stairs':
                continue                    # (V30: the stairs read as a room from below)
            riser = False
            for n, w in _ways(tm, tile):
                if w != 'wall':
                    continue
                info = tm.tiles.get(n)
                mod = tm.module(n)
                if info is None or info.visited or (mod and mod[0] == 'ladder'):
                    continue
                if info.kind not in ('uneven', 'blocked') and not (mod and mod[0] == 'stairs'):
                    continue
                beyond = (2 * n[0] - tile[0], 2 * n[1] - tile[1])
                far = tm.edges.get(edge_key(n, beyond))
                if far is not None and far.state == 'wall':
                    continue
                if not fits_arena(visited | {tile, n}, self.p.arena):
                    continue
                riser = True
                break
            if not riser:
                out.add(tile)
        return out
