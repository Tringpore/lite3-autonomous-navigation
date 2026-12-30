"""Rooms: tiles with three walls and one way in, on hand-set tile maps (course 2 as in BT1)."""

from lite3_tiles.rooms import fits_arena, reachable, RoomFinder, RoomParams
from lite3_tiles.tiles import edge_key, EdgeInfo, TileGrid, TileInfo, TileMap

NB = ((1, 0), (-1, 0), (0, 1), (0, -1))


def wall(tm, a, b, solid=True):
    tm.edges[edge_key(a, b)] = EdgeInfo(state='wall', solid=solid)


def opening(tm, a, b):
    tm.edges[edge_key(a, b)] = EdgeInfo(state='open')


def course2():
    """
    Build course 2 as in BT1.

    Start (0, 0), ladder (1, 0) ahead, blocks (1, 1) left of it, dead end (1, 2), stairs (0, 2)
    climbed facing behind from (1, 2), and the room (0, 1) behind the blocks.
    """
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    for t, k in {(0, 0): 'flat', (1, 0): 'uneven', (1, 1): 'uneven', (1, 2): 'flat',
                 (0, 2): 'uneven', (0, 1): 'uneven'}.items():
        tm.tiles[t] = TileInfo(kind=k)
    tm.tiles[(0, 0)].visited = True
    for n in ((-1, 0), (0, 1), (0, -1)):
        tm.close_edge((0, 0), n)                  # the start room
    opening(tm, (0, 0), (1, 0))
    wall(tm, (1, 0), (2, 0))
    wall(tm, (1, 0), (1, -1))
    opening(tm, (1, 0), (1, 1))
    wall(tm, (1, 1), (2, 1))
    opening(tm, (1, 1), (1, 2))
    opening(tm, (1, 1), (0, 1))                  # the room's way in
    wall(tm, (0, 1), (-1, 1))
    wall(tm, (0, 1), (0, 2))
    wall(tm, (1, 2), (2, 2))
    wall(tm, (1, 2), (1, 3))
    wall(tm, (1, 2), (0, 2))                     # the stairs' riser, before they are found
    wall(tm, (0, 2), (0, 3))
    wall(tm, (0, 2), (-1, 2), solid=False)
    return tm


def run(rf, tm, t0, t1, step=0.5):
    notes = []
    t = t0
    while t <= t1:
        notes += rf.update(tm, t)
        t += step
    return notes


def test_the_room_behind_the_blocks_after_hold_s():
    tm = course2()
    rf = RoomFinder()
    run(rf, tm, 0.0, 2.0)
    assert (0, 1) not in rf.rooms                 # not yet: 3 s
    notes = run(rf, tm, 2.5, 4.0)
    assert rf.rooms[(0, 1)] == (1, 1)
    assert any('tile (0, 1): room' in n for n in notes)


def test_a_room_stays_when_its_props_close_the_way_in():
    tm = course2()
    rf = RoomFinder()
    run(rf, tm, 0.0, 4.0)
    tm.tiles[(0, 1)].kind = 'blocked'             # BT1 +71 s: props
    wall(tm, (1, 1), (0, 1), solid=False)
    run(rf, tm, 4.5, 10.0)
    assert (0, 1) in rf.rooms


def test_the_start_tile_is_never_a_room():
    tm = course2()
    rf = RoomFinder()
    run(rf, tm, 0.0, 5.0)
    assert (0, 0) not in rf.rooms


def test_dead_end_beside_the_stairs_is_dropped_once_the_stairs_are_found():
    tm = course2()
    rf = RoomFinder()
    run(rf, tm, 0.0, 4.0)
    assert (1, 2) in rf.rooms                     # three walls while the riser reads as one
    tm.stairs[(0, 2)] = 2                         # climbed facing behind (-i)
    notes = run(rf, tm, 4.5, 5.0)
    assert (1, 2) not in rf.rooms
    assert any('not a room after all' in n for n in notes)
    assert (0, 1) in rf.rooms                     # the stairs' side wall is still a wall


def test_an_edge_walked_through_is_not_a_wall():
    tm = course2()
    wall(tm, (0, 0), (1, 0))                      # the ladder's frame, read once on the ladder
    tm.passed.add(edge_key((0, 0), (1, 0)))
    tm.tiles[(1, 0)].visited = True
    rf = RoomFinder()
    run(rf, tm, 0.0, 5.0)
    assert (1, 0) not in rf.rooms


def test_terrain_the_robot_stood_on_is_not_a_room():
    tm = course2()
    wall(tm, (1, 1), (1, 2), solid=False)         # the blocks' far edge read as a wall (L5j,
    wall(tm, (1, 1), (0, 1))                      # before the room behind them was opened)
    rf = RoomFinder()
    run(rf, tm, 0.0, 4.0)
    assert (1, 1) in rf.rooms                     # seen from the ladder: three walls
    tm.tiles[(1, 1)].visited = True
    run(rf, tm, 4.5, 5.0)
    assert (1, 1) not in rf.rooms


def test_a_tile_stood_on_is_no_room_even_one_the_identifier_calls_flat():
    # Was: a flat tile by the identifier stayed a room when stood on. 21 Nov V58: the floor
    # tile (0, 1) of course 2, stood on, became a 'room' (the robot turned on the ladder for
    # its photos); rooms are never walked into on purpose, so a tile stood on is none.
    tm = course2()
    tm.tiles[(0, 1)].visited = True               # the map reads it 'uneven'
    tm.modules[(0, 1)] = ('flat', None)
    rf = RoomFinder()
    run(rf, tm, 0.0, 4.0)
    assert (0, 1) not in rf.rooms
    tm.tiles[(0, 1)].visited = False              # not stood on: the identifier's flat counts
    run(rf, tm, 5.0, 9.0)
    assert (0, 1) in rf.rooms


def test_tiles_outside_the_course_are_not_rooms():
    tm = course2()
    tm.tiles[(-1, 1)] = TileInfo(kind='flat')     # behind the room's back wall
    wall(tm, (-1, 1), (-2, 1))
    wall(tm, (-1, 1), (-1, 2))
    wall(tm, (-1, 1), (-1, 0))
    rf = RoomFinder()
    run(rf, tm, 0.0, 5.0)
    assert (-1, 1) not in rf.rooms                # its one opening joins nothing reachable
    assert (-1, 1) not in reachable(tm)


def test_tiles_beyond_the_arena_are_not_rooms():
    assert fits_arena({(0, 0), (4, 2)}, (3, 5))
    assert fits_arena({(0, 0), (2, 4)}, (3, 5))
    assert not fits_arena({(0, 0), (3, 3)}, (3, 5))
    assert not fits_arena({(0, 0), (5, 0)}, (3, 5))
    tm = course2()
    for t in [(1, 0), (1, 1), (1, 2)]:
        tm.tiles[t].visited = True
    rf = RoomFinder(RoomParams(arena=(3, 2)))     # (0, 1) would still fit; nothing else does
    run(rf, tm, 0.0, 5.0)
    assert (0, 1) in rf.rooms
    rf = RoomFinder(RoomParams(arena=(1, 2)))
    run(rf, tm, 0.0, 5.0)
    assert not rf.rooms


def test_unknown_edges_are_not_walls():
    tm = course2()
    del tm.edges[edge_key((0, 1), (-1, 1))]
    rf = RoomFinder()
    run(rf, tm, 0.0, 5.0)
    assert (0, 1) not in rf.rooms


def test_a_curtain_found_later_cancels_the_room():
    # 17 Nov C1: the floor tile behind the curtain read as a room (the lidar sees the curtain
    # as a wall); the camera check marks the curtain later: then it is a way through.
    tm = course2()
    rf = RoomFinder(RoomParams(hold_s=0.0))
    rf.update(tm, 0.0)
    rf.update(tm, 1.0)
    assert (0, 1) in rf.rooms
    tm.set_curtain(edge_key((0, 1), (-1, 1)))
    notes = rf.update(tm, 2.0)
    assert (0, 1) not in rf.rooms and (0, 1) not in tm.rooms, notes
    assert any('not a room after all' in n for n in notes), notes


def test_candidates_are_published_until_confirmed():
    # 18 Nov: the mission stops a crossing on a candidate's way in (reading as a room, not yet
    # for hold_s) and waits there for the confirmation.
    tm = course2()
    rf = RoomFinder(RoomParams(hold_s=3.0))
    rf.update(tm, 10.0)
    assert tm.room_candidates.get((0, 1)) == ((1, 1), 10.0), tm.room_candidates
    assert tm.room_hold_s == 3.0 and (0, 1) not in tm.rooms
    rf.update(tm, 13.5)
    assert (0, 1) in tm.rooms and (0, 1) not in tm.room_candidates


def test_a_room_with_props_at_its_doorway_faced_from_a_tile_stood_on_v46():
    # 21 Nov V46: the room (0, 1) beside (1, 1), props right behind its doorway: the edge never
    # read open. Three walls, the fourth unread, faced head-on from (1, 1) stood on: a room.
    from lite3_tiles.rooms import RoomFinder
    from lite3_tiles.tiles import EdgeInfo, TileGrid, TileInfo, TileMap
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    for t, k in (((0, 0), 'flat'), ((1, 0), 'uneven'), ((1, 1), 'uneven'), ((0, 1), 'uneven')):
        tm.tiles[t] = TileInfo(kind=k, visited=t in ((0, 0), (1, 0), (1, 1)))
    tm.edges[edge_key((0, 0), (1, 0))] = EdgeInfo('open')
    tm.edges[edge_key((1, 0), (1, 1))] = EdgeInfo('open')
    for n in ((0, 0), (0, 2), (-1, 1)):
        tm.edges[edge_key((0, 1), n)] = EdgeInfo('wall')
    rf = RoomFinder()
    rf.update(tm, 0.0)
    rf.update(tm, 10.0)
    assert (0, 1) not in tm.rooms                          # not faced yet: not a room
    tm.faced[(0, 1)] = {0}                                 # faced from (1, 1), along i
    rf.update(tm, 20.0)
    rf.update(tm, 30.0)
    assert tm.rooms.get((0, 1)) == (1, 1), tm.rooms


def test_no_room_through_an_unread_edge_from_a_ladder():
    # 21 Nov, all-modules copy: the landing beside the stairs (riser read as a wall) with its
    # unread edge to the ladder became a room; the photos turned the robot on the slats.
    from lite3_tiles.tiles import TileInfo
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    for t, k in (((0, 0), 'flat'), ((1, 0), 'uneven'), ((1, 1), 'uneven'), ((0, 1), 'flat')):
        tm.tiles[t] = TileInfo(kind=k, visited=t in ((0, 0), (1, 0), (1, 1)))
    tm.modules[(1, 1)] = ('ladder', 'v')
    tm.edges[edge_key((0, 0), (1, 0))] = EdgeInfo('open')
    tm.edges[edge_key((1, 0), (1, 1))] = EdgeInfo('open')
    for n in ((0, 0), (0, 2), (-1, 1)):
        tm.edges[edge_key((0, 1), n)] = EdgeInfo('wall')
    tm.faced[(0, 1)] = {0}
    rf = RoomFinder()
    for t in (0.0, 10.0, 20.0):
        rf.update(tm, t)
    assert (0, 1) not in tm.rooms, tm.rooms


def test_the_low_tile_before_the_stairs_is_no_room_while_its_wall_may_be_the_riser_v50():
    # 21 Nov V50: course 3's low tile (1, 2) read 'uneven', the stairs' riser towards (0, 2)
    # (blocked, never faced along i) as its third wall; it became a room, 21.5 s of photos.
    tm = course2()
    tm.tiles[(1, 2)].kind = 'uneven'
    tm.tiles[(0, 2)].kind = 'blocked'
    del tm.edges[edge_key((0, 2), (-1, 2))]       # the landing's edge not read
    rf = RoomFinder()
    run(rf, tm, 0.0, 4.0)
    assert (1, 2) in rf.rooms, 'a wall read in quiet times: a room (photos, then the look)'
    tm, rf = course2(), RoomFinder()
    tm.tiles[(1, 2)].kind = 'uneven'
    tm.tiles[(0, 2)].kind = 'blocked'
    del tm.edges[edge_key((0, 2), (-1, 2))]
    tm.doubt_edges.add(edge_key((1, 2), (0, 2)))  # read right after the clear (V50)
    run(rf, tm, 0.0, 5.0)
    assert (1, 2) not in rf.rooms, 'the riser may be a wall: not a room'
    assert (0, 1) in rf.rooms, "course 3's room beside the stairs' rail stays one"
    tm.faced[(0, 2)] = {0}                        # a stairs look along i: no stairs
    run(rf, tm, 5.5, 9.0)
    assert (1, 2) in rf.rooms, 'faced along that way: the wall is a wall'


def test_a_room_whose_wall_reads_open_towards_a_module_is_dropped_v50():
    # 21 Nov V50: the 'room' (1, 2) was kept after its wall to the stairs (0, 2) read open.
    tm = course2()
    rf = RoomFinder()
    run(rf, tm, 0.0, 4.0)
    assert (1, 2) in rf.rooms
    opening(tm, (1, 2), (0, 2))
    notes = run(rf, tm, 4.5, 5.0)
    assert (1, 2) not in rf.rooms
    assert any('(1, 2): not a room after all (its wall to (0, 2), uneven, reads open' in n
               for n in notes), notes
    # A room the identifier reads as a module (props) is kept: course 3's (0, 1).
    tm.modules[(0, 1)] = ('ramps', None)
    opening(tm, (0, 1), (0, 2))
    run(rf, tm, 5.5, 6.0)
    assert (0, 1) in rf.rooms


def test_the_stairs_called_so_with_flat_floor_both_sides_are_no_room_v51():
    # 21 Nov V51: course 3's stairs (0, 2) read as a room with its way in (1, 2).
    tm = course2()
    opening(tm, (0, 2), (1, 2))                   # the way in, from the tile before them
    tm.tiles[(-1, 2)] = TileInfo(kind='flat')     # the landing
    wall(tm, (0, 2), (-1, 2))                     # (the last riser read as a wall)
    tm.modules[(0, 2)] = ('ramps', None)
    rf = RoomFinder()
    run(rf, tm, 0.0, 4.0)
    assert rf.rooms.get((0, 2)) == (1, 2), 'a room as the map reads it'
    tm.modules[(0, 2)] = ('stairs', None)         # the identifier: stairs, flat both sides
    notes = run(rf, tm, 4.5, 5.0)
    assert (0, 2) not in rf.rooms
    assert any('called stairs' in n for n in notes), notes
    run(rf, tm, 5.5, 9.0)
    assert (0, 2) not in rf.rooms, 'not made a room again'


def test_a_room_is_never_planned_into_v58():
    # 21 Nov, the user: V58 / V61 walked into the photographed room (0, 2) for a stairs look.
    # The planner now treats a room (and a room being confirmed) as a wall.
    from lite3_tiles.planner import from_tile_map, plan
    tm = course2()
    rf = RoomFinder()
    run(rf, tm, 0.0, 0.5)
    assert (0, 1) in tm.room_candidates and (0, 1) in tm.room_off_limits   # a candidate
    run(rf, tm, 1.0, 4.0)
    assert (0, 1) in tm.rooms and (0, 1) in tm.room_off_limits
    kind, edge = from_tile_map(tm)
    # Only as the plan's own goal (goal mode's dead end); never on the way anywhere else.
    assert plan(kind, edge, (1, 1), 1, (0, 1), known=list(tm.tiles)) is not None
    door = plan(kind, edge, (0, 0), 0, (1, 1), known=list(tm.tiles))
    assert door is not None and all(st.tile != (0, 1) for st in door.steps)
    # Standing in it (by mistake): the way out is still planned.
    assert plan(kind, edge, (0, 1), 0, (1, 1), known=list(tm.tiles)) is not None


def test_a_room_whose_wall_may_be_a_stairs_riser_stays_passable():
    # Course 3: the stairs are only found from the tile before them, which reads as a room
    # by their riser; the robot must still go in there to face them.
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    for t, k in {(0, 0): 'flat', (1, 0): 'flat', (1, 1): 'flat', (0, 1): 'blocked'}.items():
        tm.tiles[t] = TileInfo(kind=k)
    tm.tiles[(0, 0)].visited = True
    tm.tiles[(1, 0)].visited = True
    opening(tm, (0, 0), (1, 0))
    opening(tm, (1, 0), (1, 1))
    wall(tm, (1, 1), (2, 1))
    wall(tm, (1, 1), (1, 2))
    wall(tm, (1, 1), (0, 1))                     # the riser of the stairs (0, 1)?
    for n in ((-1, 0), (0, -1)):
        wall(tm, (0, 0), n)
    wall(tm, (0, 0), (0, 1))
    wall(tm, (1, 0), (2, 0))
    wall(tm, (1, 0), (1, -1))
    rf = RoomFinder()
    run(rf, tm, 0.0, 4.0)
    assert (1, 1) in tm.rooms, tm.rooms
    assert (1, 1) not in tm.room_off_limits      # (0, 1)'s far edge not read: maybe stairs
    wall(tm, (0, 1), (-1, 1))                    # its far side a wall: no stairs there
    run(rf, tm, 4.5, 5.0)
    assert (1, 1) in tm.room_off_limits


def test_the_rooms_beside_the_start_get_the_arena_wall_behind_them_f27():
    """22 Nov F27: (0, 1) / (0, -1) beside the start, their back edge never seen: missed."""
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    for t in ((0, 0), (1, 0), (1, 1), (1, -1)):
        tm.tiles[t] = TileInfo(kind='flat', visited=True)
    for t in ((0, 1), (0, -1)):
        tm.tiles[t] = TileInfo(kind='blocked')
    wall(tm, (0, 0), (0, 1))
    wall(tm, (0, 0), (0, -1))
    wall(tm, (0, 1), (0, 2))
    wall(tm, (0, -1), (0, -2))
    opening(tm, (0, 1), (1, 1))
    opening(tm, (0, -1), (1, -1))
    for a, b in (((0, 0), (1, 0)), ((1, 0), (1, 1)), ((1, 0), (1, -1))):
        opening(tm, a, b)
    rf = RoomFinder()
    run(rf, tm, 0.0, 5.0)
    assert (0, 1) not in rf.rooms, 'the back edge unknown: not a room (as F27)'
    closed = tm.close_start(start_room=False, close_behind=True, edge_row=4)
    assert ((0, 1), (-1, 1)) in closed and ((0, -4), (-1, -4)) in closed
    run(rf, tm, 5.5, 10.0)
    assert rf.rooms.get((0, 1)) == (1, 1) and rf.rooms.get((0, -1)) == (1, -1), rf.rooms


def test_a_room_whose_way_in_is_a_module_never_stood_on_layout_22():
    # 23 Nov layouts 22, 1558: the room (0, 1) beside the start, its way in the roller (1, 1)
    # the robot never stood on (its props hide the floor across the edge): three walls read,
    # the fourth never. In the arena (no tile walled in): a room, its way in the roller.
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    for t, k in (((0, 0), 'flat'), ((1, 0), 'flat'), ((1, 1), 'uneven'), ((0, 1), 'flat')):
        tm.tiles[t] = TileInfo(kind=k, visited=t in ((0, 0), (1, 0)))
    tm.modules[(1, 1)] = ('roller', 'u')
    tm.edges[edge_key((0, 0), (1, 0))] = EdgeInfo('open')
    tm.edges[edge_key((1, 0), (1, 1))] = EdgeInfo('open')
    for n in ((0, 0), (0, 2), (-1, 1)):
        tm.edges[edge_key((0, 1), n)] = EdgeInfo('wall')
    rf = RoomFinder(RoomParams(arena=(5, 3)))
    for t in (0.0, 10.0):
        rf.update(tm, t)
    assert tm.rooms.get((0, 1)) == (1, 1), tm.rooms
    # ... not without the arena (a tile walled in may be outside the course), nor walled_in off
    for p in (RoomParams(arena=(0, 0)), RoomParams(arena=(5, 3), walled_in=False)):
        tm.rooms.clear()
        rf = RoomFinder(p)
        for t in (0.0, 10.0):
            rf.update(tm, t)
        assert (0, 1) not in tm.rooms, (p, tm.rooms)
    # ... nor through a ladder (test_no_room_through_an_unread_edge_from_a_ladder) or the stairs
    for mod in (('ladder', 'v'), ('stairs', None)):
        tm.modules[(1, 1)] = mod
        tm.rooms.clear()
        rf = RoomFinder(RoomParams(arena=(5, 3)))
        for t in (0.0, 10.0):
            rf.update(tm, t)
        assert (0, 1) not in tm.rooms, (mod, tm.rooms)


def test_a_curtain_kept_pending_is_a_second_way_in_too_r7():
    """23 Nov curtain review (R7): Mission's 'curtain_pending' (a wall for now) is no wall."""
    tm = course2()
    rf = RoomFinder(RoomParams(hold_s=0.0))
    rf.update(tm, 0.0)
    rf.update(tm, 1.0)
    assert (0, 1) in rf.rooms
    tm.close_edge((0, 1), (-1, 1), virtual='curtain_pending')
    notes = rf.update(tm, 2.0)
    assert (0, 1) not in rf.rooms, notes
    assert any('not a room after all' in n for n in notes), notes
    rf.update(tm, 3.0)
    assert (0, 1) not in rf.rooms, 'not a candidate again either'


def test_a_curtain_is_never_a_rooms_door_f36():
    # 23 Nov F36: the curtain (3, 0)-(3, 1) found from the landing became the doorway of a
    # 'room' (3, 1): photographed from (3, 0), never gone through; the way on was behind it.
    tm = course2()
    rf = RoomFinder(RoomParams(hold_s=0.0))
    rf.update(tm, 0.0)
    rf.update(tm, 1.0)
    assert (0, 1) in rf.rooms
    door = rf.rooms[(0, 1)]
    tm.set_curtain(edge_key((0, 1), door))
    notes = rf.update(tm, 2.0)
    assert (0, 1) not in rf.rooms and (0, 1) not in tm.rooms, notes
    assert any('a curtain: a way through' in n for n in notes), notes
    rf2 = RoomFinder(RoomParams(hold_s=0.0))
    rf2.update(tm, 3.0)
    rf2.update(tm, 4.0)
    assert (0, 1) not in rf2.rooms, 'never a room from the start either'


def test_four_walls_read_one_to_a_tile_stood_on_is_the_way_in_f36():
    # 23 Nov F36: the room (0, 1) read four walls, its doorway to the slope (1, 1), stood on,
    # read as a wall; never a room, never photographed. In the arena every tile is reachable.
    tm = course2()
    wall(tm, (1, 1), (0, 1))
    tm.tiles[(1, 1)].visited = True
    tm.tiles[(1, 0)].visited = True
    rf = RoomFinder(RoomParams(hold_s=0.0, arena=(3, 3)))
    rf.update(tm, 0.0)
    rf.update(tm, 1.0)
    assert rf.rooms.get((0, 1)) == (1, 1), rf.rooms
    rf2 = RoomFinder(RoomParams(hold_s=0.0, arena=None))      # no arena known: as before
    rf2.update(tm, 0.0)
    rf2.update(tm, 1.0)
    assert (0, 1) not in rf2.rooms
