"""21 Nov V58 / V59 (course 2, 2 x 3 arena): the ladder, the step off it, rooms, the curtain."""

import math

from lite3_tiles.arc import ArcCross
from lite3_tiles.executor import ExecObs, ExecParams, SideOff, SideParams
from lite3_tiles.mission import Mission
from lite3_tiles.tiles import edge_key, EdgeInfo, TileGrid, TileInfo, TileMap
import pytest

SLOPES, LADDER, FLOOR, ROOM = (1, 0), (1, 1), (0, 1), (0, 2)
CURTAIN = ((0, 1), (-1, 1))


def course2(floor_seen=False, room_seen=False):
    """
    Course 2 as the map had it in V58 on the slopes (1, 0), facing the ladder (1, 1).

    (0, 0) the start room (virtual walls), (1, 0) the slopes (stood on), (1, 1) the ladder
    (identified, slots along u), (0, 1) flat floor not seen yet, (0, 2) a room, (1, 2) unknown;
    the exit curtain (0, 1)-(-1, 1), closed by hand (curtain_last) until the end.
    """
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    tm.close_start(True)
    tm.tiles[(0, 0)] = TileInfo(kind='flat', visited=True)
    tm.tiles[SLOPES] = TileInfo(kind='uneven', visited=True)
    tm.tiles[LADDER] = TileInfo(kind='uneven')
    tm.modules[SLOPES] = ('ramps', None)
    tm.modules[LADDER] = ('ladder', 'u')
    tm.edges[edge_key((0, 0), SLOPES)] = EdgeInfo('open')
    tm.edges[edge_key(SLOPES, LADDER)] = EdgeInfo('open')
    for a, b in ((SLOPES, (2, 0)), (SLOPES, (1, -1)), (LADDER, (2, 1)), (LADDER, (1, 2))):
        tm.close_edge(a, b)
    if floor_seen:
        tm.tiles[FLOOR] = TileInfo(kind='flat')
        tm.edges[edge_key(LADDER, FLOOR)] = EdgeInfo('open')
    if room_seen:
        tm.tiles[ROOM] = TileInfo(kind='uneven')
    return tm


def params(**kw):
    kw.setdefault('arena', (2, 3))
    return ExecParams(side_cross=True, ladder_arc=True, curtain_checks=False, stairs_looks=True,
                      curtain_last=(CURTAIN,), side=SideParams(cases='CD', kind_wait_s=0.0),
                      **kw)


def on_slopes(t=0.0, state='RUGGED_HOLD'):
    return ExecObs(t, 1.0, 0.0, math.pi / 2, (0.1, 0.1, 0.1), node_state=state)


# ------------------------------------------------------------------ 1: the arc from the slopes

@pytest.mark.parametrize('arc_from_module', [True, False])
def test_v58_explore_never_ends_on_the_ladder_from_the_slopes(arc_from_module):
    """
    Look past the ladder from the slopes (V58), with the arc from the module if on.

    V58: from (1, 0), after the turn on the slopes, the explore goal was the ladder itself
    (unseen when chosen, identified during the turn): 'CROSS 1 tile(s) to (1, 1)' and a stop
    on the slats, no arc. The goal is looked past now; with arc_from_module the arc takes the
    ladder and the turn onto (0, 1) in one curve.
    """
    tm = course2()
    m = Mission(tm, SLOPES, 1, p=params(arc_from_module=arc_from_module),
                use_terrain_node=True)
    m.ex.goal = LADDER                         # as frontier_goal picked it (unseen then)
    m.step(on_slopes(0.0))
    m.step(on_slopes(0.05))
    assert any('(1, 1) is a module, look past it instead' in s for s in m.log), m.log
    assert m.ex.goal != LADDER, m.log
    if arc_from_module:
        assert isinstance(m.ex.routine, ArcCross), m.log
    else:
        # The crossing onto the ladder, the turn after it on the slats taken by SideOff.
        assert any('CROSS 1 tile(s) to (1, 1)' in s and '1 step(s) left' not in s
                   for s in m.log), m.log


# ------------------------------------------------------------------ 2: SideOff onto a tile unseen

def on_ladder(goal, tm, arena=(2, 3), **kw):
    """Put the robot on the ladder (1, 1) facing left (+j, after the crossing from (1, 0))."""
    from lite3_tiles.executor import Executor
    tm.tiles[LADDER].visited = True
    ex = Executor(tm, LADDER, 1, goal, params(arena=arena, **kw), use_terrain_node=True)
    ex.step(ExecObs(0.0, 1.0, 1.0, math.pi / 2, (0.1, 0.1, 0.1), node_state='RUGGED_HOLD'))
    return ex


def test_v58_sideoff_onto_a_floor_tile_not_seen_yet():
    """V58: 'no sidestep onto (0, 1) ((0, 1) is not flat floor (unknown))': a turn on the slats."""
    ex = on_ladder(FLOOR, course2())
    assert isinstance(ex.routine, SideOff), ex.log
    assert ex.after.tile == FLOOR and ex.heading == 1, ex.log
    assert not any('turning on the slats' in s for s in ex.log), ex.log
    assert any('not seen yet' in s for s in ex.log), ex.log


@pytest.mark.parametrize('what', ['module', 'blocks', 'outside'])
def test_no_sideoff_onto_a_known_module_or_outside_the_arena(what):
    tm = course2()
    goal = FLOOR
    if what == 'module':
        tm.tiles[FLOOR] = TileInfo(kind='uneven')            # the map: a module
    elif what == 'blocks':
        tm.modules[FLOOR] = ('blocks', None)                 # the identifier: blocks
    else:
        # the turn right onto (2, 1): with the tiles stood on, a 2 x 2 arena has no room
        tm.edges[edge_key(LADDER, (2, 1))] = EdgeInfo('unknown')
        goal = (2, 1)
    ex = on_ladder(goal, tm, arena=(2, 2) if what == 'outside' else (2, 3))
    assert not isinstance(ex.routine, SideOff), ex.log


# ------------------------------------------------------------------ 3: the false room (0, 1)

def floor_room_map(visited=False, curtain=True, start_read=None):
    """
    Make the map at ~58 s of V58: the floor tile (0, 1), the ladder (1, 1) behind it.

    Its edges: the start room's virtual wall to (0, 0), the exit curtain (closed by hand) to
    (-1, 1), a wall read for a moment to (0, 2), open to the ladder (walked through).
    """
    from lite3_tiles.rooms import RoomFinder
    tm = course2(floor_seen=True)
    tm.tiles[LADDER].visited = True
    tm.passed.add(edge_key(SLOPES, LADDER))
    tm.passed.add(edge_key(LADDER, FLOOR))
    tm.tiles[FLOOR].visited = visited
    if curtain:
        tm.close_edge(*CURTAIN, virtual='curtain')
    else:
        tm.edges[edge_key(*CURTAIN)] = EdgeInfo('wall')
    tm.edges[edge_key(FLOOR, ROOM)] = EdgeInfo('wall')
    if start_read is not None:
        tm.edges[edge_key((0, 0), FLOOR)].read = start_read
    rf = RoomFinder()
    rf.update(tm, 0.0)
    rf.update(tm, 5.0)
    return rf.rooms


def test_v58_the_exit_curtain_and_the_start_rooms_wall_make_no_room():
    """V58 ~58 s: '[ROOM] tile (0, 1): room (walls on three sides), way in from (1, 1)'."""
    assert FLOOR not in floor_room_map()
    # the curtain alone is enough: the tile beside the exit is the way out, never a room
    assert FLOOR not in floor_room_map(start_read='wall')
    # the start room's virtual wall, not read by the lidar, is no room wall either
    assert FLOOR not in floor_room_map(curtain=False)


def test_a_start_room_wall_the_lidar_reads_is_a_room_wall():
    """Course 3: the room (0, 1) is behind the start room's left wall, read as a wall too."""
    assert floor_room_map(curtain=False, start_read='wall') == {FLOOR: LADDER}


def test_a_tile_the_robot_stood_on_is_never_a_room():
    """V58: the robot stood on (0, 1) (the (0, 2) photos from it) before it became a 'room'."""
    assert FLOOR not in floor_room_map(visited=True, curtain=False, start_read='wall')


def test_a_room_is_dropped_once_its_wall_is_the_exit_curtain():
    from lite3_tiles.rooms import RoomFinder
    tm = course2(floor_seen=True)
    tm.tiles[LADDER].visited = True
    tm.passed.add(edge_key(SLOPES, LADDER))
    tm.passed.add(edge_key(LADDER, FLOOR))
    tm.edges[edge_key(FLOOR, ROOM)] = EdgeInfo('wall')
    tm.edges[edge_key(*CURTAIN)] = EdgeInfo('wall')
    tm.edges[edge_key((0, 0), FLOOR)].read = 'wall'
    rf = RoomFinder()
    rf.rooms[FLOOR] = LADDER
    tm.close_edge(*CURTAIN, virtual='curtain')      # as Mission does for curtain_last
    notes = rf.update(tm, 0.0)
    assert FLOOR not in rf.rooms and any('exit curtain' in n for n in notes), notes


def room_on_ladder_mission(at, yaw):
    """Make a room (0, 1) whose way in is the ladder (1, 1); the robot on `at` facing yaw."""
    from lite3_tiles.fake_robot import FakeRobot
    tm = course2(floor_seen=True)
    tm.tiles[LADDER].visited = True
    tm.tiles[FLOOR].visited = at == FLOOR
    tm.passed.add(edge_key(SLOPES, LADDER))
    tm.rooms[FLOOR] = LADDER
    c = tm.grid.centre(at)
    r = FakeRobot(x=float(c[0]), y=float(c[1]), yaw=yaw)
    heading = int(round(yaw / (math.pi / 2))) % 4
    m = Mission(tm, at, heading, p=params(room_photos_on_ladder=True), use_terrain_node=False)
    return m, r


def test_v58_never_back_onto_the_ladder_for_photos():
    """V58: from (0, 1) back onto the ladder (1, 1), then 151, 33 and 27 deg turns on it."""
    m, r = room_on_ladder_mission(FLOOR, 0.0)
    assert m.room_look is None, m.log
    assert any('not onto the slats just for them' in s for s in m.log), m.log
    assert FLOOR not in m.room_done                  # taken if it stands there later


@pytest.mark.parametrize('yaw, photos', [(math.pi, 1), (math.pi / 2, 0)])
def test_on_the_ladder_only_the_view_ahead_and_never_a_turn(yaw, photos):
    """On the ladder: facing the room (-i), one photo; facing along the ladder, none."""
    from test_executor import obs
    m, r = room_on_ladder_mission(LADDER, yaw)
    assert m.room_look is not None, m.log
    yaw0 = r.yaw
    while r.t < 30.0 and (m.room_look is not None):
        cmd, _ = m.step(obs(r))
        assert cmd.wz == 0.0, m.log
        r.step(cmd)
    assert len(m.triggers) == photos, m.log
    assert abs(r.yaw - yaw0) < math.radians(3.0)


# ------------------------------------------------------------------ 4: no looks from inside a room

def after_room_photos(far_wall=True, arena=(2, 3)):
    """V58 at ~98 s: on (0, 1), the room (0, 2) photographed, (1, 2) beyond its wall unseen."""
    tm = course2(floor_seen=True)
    for t in ((0, 0), SLOPES, LADDER, FLOOR):
        tm.tiles[t].visited = True
    tm.passed |= {edge_key(SLOPES, LADDER), edge_key(LADDER, FLOOR)}
    tm.tiles[ROOM] = TileInfo(kind='flat')
    tm.modules[ROOM] = ('flat', None)
    tm.tiles[(1, 2)] = TileInfo(kind='uneven')
    tm.edges[edge_key(FLOOR, ROOM)] = EdgeInfo('open')
    for a, b in ((ROOM, (-1, 2)), (ROOM, (0, 3)), (ROOM, (1, 2)), ((1, 2), (1, 3))):
        tm.edges[edge_key(a, b)] = EdgeInfo('wall')
    tm.edges[edge_key((1, 2), (2, 2))] = EdgeInfo('wall' if far_wall else 'unknown')
    tm.edges[edge_key(FLOOR, (-1, 1))] = EdgeInfo('wall')
    tm.rooms[ROOM] = FLOOR
    m = Mission(tm, FLOOR, 1, p=params(arena=arena), use_terrain_node=False)
    m.room_done.add(ROOM)
    m.ex.goal = None
    m.log.clear()
    m._new(None)
    return m


def test_v58_never_into_a_photographed_room_for_a_stairs_look():
    """V58: 'stairs look: (1, 2) ... from (0, 2), facing ahead', then WALK into the room."""
    m = after_room_photos()
    assert m.stairs_looking is None and m.ex.goal != ROOM, m.log
    assert any('stairs look at (1, 2) from (0, 2): skipped (inside a room' in s
               for s in m.log), m.log
    # with nothing else left: out through the exit curtain
    assert any('through the exit curtain' in s for s in m.log), m.log


def test_a_rooms_wall_that_may_be_a_riser_is_still_looked_at_from_inside():
    """Course 3 copy: the tile before the stairs read as a room (the riser its wall)."""
    m = after_room_photos(far_wall=False, arena=(0, 0))
    assert m.stairs_looking == (1, 2) and m.ex.goal == ROOM, m.log


# ------------------------------------------------------------------ 5b: V59, the low floor tile

def test_v59_the_floor_tile_by_the_exit_curtain_is_flat_for_a_look():
    """
    Take the look from the floor tile by the exit curtain, read 'uneven' (V59).

    V59: on (0, 1) after the arc, the map reading it 'uneven' (a low floor, never identified):
    'stairs look at (0, 2) from (0, 1): skipped (not a flat tile)'; that look found the room.
    """
    tm = course2(floor_seen=True)
    for t in ((0, 0), SLOPES, LADDER, FLOOR):
        tm.tiles[t].visited = True
    tm.tiles[FLOOR].kind = 'uneven'
    tm.passed |= {edge_key(SLOPES, LADDER), edge_key(LADDER, FLOOR)}
    tm.tiles[ROOM] = TileInfo(kind='uneven')
    tm.edges[edge_key(FLOOR, ROOM)] = EdgeInfo('open')
    m = Mission(tm, FLOOR, 2, p=params(), use_terrain_node=False)
    assert m._flat_tile(FLOOR)
    look = m._stairs_look()
    assert look is not None and look[1:3] == (ROOM, FLOOR), (look, m.log)
    assert not any('from (0, 1): skipped (not a flat tile)' in s for s in m.log), m.log
    tm.modules[FLOOR] = ('blocks', None)      # the identifier's word still counts
    assert not m._flat_tile(FLOOR)
