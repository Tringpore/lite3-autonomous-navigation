"""Tile grid and tile map on hand-made class maps."""

import math
import os

from lite3_tiles.tiles import (ClassGrid, classify_edge, classify_tile, DIRS, FLAT, OBSTACLE,
                               TileGrid, TileMap, TileParams, UNEVEN, UNKNOWN)
import numpy as np
import pytest

RES = 0.04
P = TileParams()


def world(fn, x=(-2.0, 4.0), y=(-3.0, 3.0)):
    """Build a ClassGrid from fn(x, y) -> class value, sampled at the cell centres."""
    xs = np.arange(x[0], x[1], RES) + RES / 2
    ys = np.arange(y[0], y[1], RES) + RES / 2
    xx, yy = np.meshgrid(xs, ys)          # rows along y, columns along x
    return ClassGrid(np.asarray(fn(xx, yy), dtype=int), (x[0], y[0]), RES)


def flat(x, y):
    return np.full_like(x, FLAT, dtype=int)


GRID = TileGrid(0.0, 0.0, 0.0)


@pytest.mark.parametrize('yaw', [0.0, 0.5, -2.0])
def test_grid_round_trip(yaw):
    g = TileGrid(0.3, -0.7, yaw)
    for tile in [(0, 0), (2, -1), (-3, 4)]:
        assert g.tile_of(g.centre(tile)) == tile
        assert g.tile_of(g.centre(tile) + 0.45 * g.axes()[0]) == tile
    assert np.allclose(g.to_local(g.centre((2, 3))), [2, 3])


def test_edge_lines_are_the_tile_sides():
    ahead = GRID.edge_line((0, 0), 0)
    assert np.allclose(sorted(ahead[:, 1]), [-0.5, 0.5]) and np.allclose(ahead[:, 0], 0.5)
    left = GRID.edge_line((0, 0), 1)
    assert np.allclose(sorted(left[:, 0]), [-0.5, 0.5]) and np.allclose(left[:, 1], 0.5)


def test_tile_kinds():
    def fn(x, y):
        c = np.full_like(x, FLAT, dtype=int)
        c[(x > 0.5) & (x < 1.5) & (np.abs(y) < 0.45) & ((np.floor(x / 0.12) % 2) == 0)] = UNEVEN
        c[(x > 1.5) & (x < 2.5) & (np.abs(y) < 0.5)] = OBSTACLE
        c[(x > 2.5)] = UNKNOWN
        return c
    cls = world(fn)
    assert classify_tile(GRID, cls, (0, 0), P).kind == 'flat'
    assert classify_tile(GRID, cls, (1, 0), P).kind == 'uneven'
    assert classify_tile(GRID, cls, (2, 0), P).kind == 'blocked'
    assert classify_tile(GRID, cls, (3, 0), P).kind == 'unknown'


def test_walls_inside_a_tile_dont_block_it():
    """ladder_6: the approach is a 0.6 m passage with 45 cm walls inside the tile."""
    def fn(x, y):
        c = np.full_like(x, FLAT, dtype=int)
        c[(np.abs(x) < 0.5) & (np.abs(y) > 0.3)] = OBSTACLE
        return c
    assert classify_tile(GRID, world(fn), (0, 0), P).kind == 'flat'
    assert classify_tile(GRID, world(lambda x, y: np.where(
        (np.abs(x) < 0.3) & (np.abs(y) < 0.3), OBSTACLE, FLAT)), (0, 0), P).kind == 'blocked'


def test_a_few_uneven_cells_are_noise():
    def fn(x, y):
        c = np.full_like(x, FLAT, dtype=int)
        c[(np.abs(x - 1.0) < 0.05) & (np.abs(y) < 0.05)] = UNEVEN      # ~9 cells
        return c
    assert classify_tile(GRID, world(fn), (1, 0), P).kind == 'flat'


def _wall_ahead_of_0_0(gap=None):
    """Make a wall on the edge between tiles (0, 0) and (1, 0), x = 0.5, with an optional gap."""
    def fn(x, y):
        c = np.full_like(x, FLAT, dtype=int)
        wall = (np.abs(x - 0.5) < 0.03) & (np.abs(y) < 0.6)
        if gap is not None:
            wall &= ~(np.abs(y) < gap / 2)
        c[wall] = OBSTACLE
        return c
    return world(fn)


def test_edges():
    assert classify_edge(GRID, _wall_ahead_of_0_0(), (0, 0), 0, P).state == 'wall'
    door = classify_edge(GRID, _wall_ahead_of_0_0(gap=0.56), (0, 0), 0, P)
    assert door.state == 'open' and door.gap == pytest.approx(0.56, abs=0.06)
    assert classify_edge(GRID, _wall_ahead_of_0_0(gap=0.20), (0, 0), 0, P).state == 'wall'
    assert classify_edge(GRID, _wall_ahead_of_0_0(gap=0.38), (0, 0), 0, P).state == 'open'
    assert classify_edge(GRID, world(flat), (0, 0), 0, P).state == 'open'
    unknown = world(lambda x, y: np.full_like(x, UNKNOWN, dtype=int))
    assert classify_edge(GRID, unknown, (0, 0), 0, P).state == 'unknown'


def test_edge_seen_from_either_tile_is_the_same():
    cls = _wall_ahead_of_0_0(gap=0.56)
    a = classify_edge(GRID, cls, (0, 0), 0, P)
    b = classify_edge(GRID, cls, (1, 0), 2, P)          # 'behind' of the next tile
    assert a.state == b.state == 'open'


def test_map_keeps_the_robots_own_tile_and_walls_of():
    """The tile under the robot is never re-classified (stale cells under the body)."""
    def fn(x, y):
        c = np.full_like(x, FLAT, dtype=int)
        c[(np.abs(x) < 0.5) & (np.abs(y) < 0.5)] = UNEVEN               # under the robot
        c[(np.abs(y - 0.5) < 0.03) & (x > -0.5) & (x < 1.5)] = OBSTACLE  # wall on the left
        return c
    m = TileMap(GRID)
    notes = m.update(world(fn), 1.0, (0.0, 0.0))
    # 16 Nov K4: the start tile is flat ground (it was 'unknown' until seen from elsewhere)
    assert m.tile((0, 0)).kind == 'flat' and m.tile((0, 0)).visited
    assert m.tile((1, 0)).kind == 'flat'
    assert m.walls_of((1, 0))['left'] == 'wall'
    assert m.walls_of((1, 0))['behind'] == 'open'
    assert any('tile (1, 0)' in n for n in notes)
    m.update(world(fn), 2.0, (1.0, 0.0))                # walked on: (0, 0) is in view now
    assert m.tile((0, 0)).kind == 'flat', 'the start tile stays flat (K4: read uneven later)'
    m.update(world(fn), 3.0, (2.0, 0.0))
    assert m.tile((1, 0)).kind == 'flat' and m.tile((1, 0)).visited


def test_rotated_grid_finds_the_same_wall():
    yaw = math.radians(30)
    g = TileGrid(0.2, 0.1, yaw)
    u, v = g.axes()

    def fn(x, y):
        rel = np.stack([x - 0.2, y - 0.1], axis=-1)
        a, b = rel @ u, rel @ v
        c = np.full_like(x, FLAT, dtype=int)
        c[(np.abs(a - 0.5) < 0.03) & (np.abs(b) < 0.6)] = OBSTACLE
        return c
    assert classify_edge(g, world(fn), (0, 0), 0, P).state == 'wall'
    assert classify_edge(g, world(fn), (0, 0), 1, P).state == 'open'


def test_dirs_are_ahead_left_behind_right():
    assert [d[2] for d in DIRS] == ['ahead', 'left', 'behind', 'right']


def test_closed_edge_survives_updates():
    m = TileMap(GRID)
    m.close_edge((0, 0), (-1, 0))
    m.update(world(flat), 1.0, (0.0, 0.0))          # all flat and open around
    assert m.walls_of((0, 0))['behind'] == 'wall' and m.walls_of((0, 0))['ahead'] == 'open'


def test_start_room_closes_left_right_and_behind():
    # Organisers, 16 Nov: the start tile is always a room, the only way out ahead.
    m = TileMap(GRID)
    closed = m.close_start()                         # start_room on (the default)
    assert sorted(b for _, b in closed) == [(-1, 0), (0, -1), (0, 1)]
    m.update(world(flat), 1.0, (0.0, 0.0))          # all flat and open around
    w = m.walls_of((0, 0))
    assert w == {'ahead': 'open', 'left': 'wall', 'behind': 'wall', 'right': 'wall'}, w
    for b in ((0, 1), (0, -1), (-1, 0)):
        assert m.edge((0, 0), b).fixed
    assert not m.edge((0, 0), (1, 0)).fixed


def test_start_room_off_closes_only_behind():
    m = TileMap(GRID)
    assert m.close_start(start_room=False) == [((0, 0), (-1, 0))]
    m.update(world(flat), 1.0, (0.0, 0.0))
    w = m.walls_of((0, 0))
    assert w == {'ahead': 'open', 'left': 'open', 'behind': 'wall', 'right': 'open'}, w
    assert TileMap(GRID).close_start(start_room=False, close_behind=False) == []


def test_edge_records_where_the_gap_is():
    """A 0.56 m doorway 10 cm left of the edge middle: gap_xy is there."""
    def fn(x, y):
        c = np.full_like(x, FLAT, dtype=int)
        wall = (np.abs(x - 0.5) < 0.03) & (np.abs(y) < 0.6) & ~(np.abs(y - 0.10) < 0.28)
        c[wall] = OBSTACLE
        return c
    e = classify_edge(GRID, world(fn), (0, 0), 0, P)
    assert e.state == 'open' and e.gap_xy is not None
    assert e.gap_xy[0] == pytest.approx(0.5, abs=0.02)
    assert e.gap_xy[1] == pytest.approx(0.10, abs=0.04)


def test_doorway_with_its_floor_unseen_is_unknown_not_wall():
    """Door posts seen, the floor between them not (too close to the robot): not a wall."""
    def fn(x, y):
        c = np.full_like(x, UNKNOWN, dtype=int)
        posts = (np.abs(x - 0.5) < 0.03) & (np.abs(y) < 0.6) & ~(np.abs(y) < 0.28)
        c[posts] = OBSTACLE
        c[(x < 0.3)] = FLAT
        return c
    e = classify_edge(GRID, world(fn), (0, 0), 0, P)
    assert e.state == 'unknown' and e.blocked >= 0.3


def test_course_2_wall_foot_is_not_uneven():
    """
    Course 2, 12 Nov (bag tiles_T10b): the flat tile ahead flickered flat / uneven.

    The map draws the far wall's foot as an uneven fringe (12-17 cells); with the robot
    14 deg off square that fringe lay in the tile's middle. Uneven cells within 12 cm of an
    obstacle no longer count; the module beside it still reads uneven.
    """
    z = np.load(os.path.join(os.path.dirname(__file__), 'data', 'course2_T10b_class_map.npz'))
    cls = ClassGrid(z['data'].astype(int), tuple(z['origin']), float(z['res']))
    grid = TileGrid(0.23, -0.024, math.radians(-14.1))     # the executor's grid that run
    robot = (-0.055, -0.031)
    old = TileMap(grid, p=TileParams(wall_fringe=0.0))
    old.update(cls, 0.0, robot)
    assert old.tile((1, 0)).kind == 'uneven'
    tm = TileMap(grid)
    tm.update(cls, 0.0, robot)
    assert tm.tile((1, 0)).kind == 'flat'
    assert tm.tile((1, 1)).kind == 'uneven'


def test_stairs_tile_from_the_step_detector_view():
    """3-4 Nov climbs: the first riser 1.4-1.9 m ahead of a robot at a tile centre."""
    from lite3_tiles.tiles import stairs_tile
    g = TileGrid(0.0, 0.0, 0.0)
    assert stairs_tile(g, (0.0, 0.0, 0.0), 1.54) == ((2, 0), 0)
    assert stairs_tile(g, (0.0, 0.0, math.pi / 2), 0.95) == ((0, 1), 1)
    assert stairs_tile(g, (0.0, 0.0, 0.0), 1.5, turn_deg=30.0) is None, 'well off square'
    assert stairs_tile(g, (0.0, 0.0, 0.0), 0.2) is None, 'in its own tile'
    tm = TileMap(g)
    tm.set_stairs((2, 0), 0)
    assert tm.stairs_next_to((1, 0), 0) and tm.stairs_next_to((3, 0), 0)
    assert not tm.stairs_next_to((1, 0), 1), 'other direction: other stairs'


def test_stairs_need_three_risers_in_a_row():
    from lite3_tiles.tiles import leading_risers

    def up(h, d):
        return {'kind': 'up', 'height': h, 'distance': d}
    stairs = [up(0.14, 0.94), up(0.11, 1.14), up(0.12, 1.34), {'kind': 'wall'}]
    assert leading_risers(stairs) == 3              # course_teleop_2, 30 s
    ladder = [up(0.045, 0.64), {'kind': 'down', 'height': -0.109, 'distance': 0.81},
              up(0.107, 0.87)]                      # 13 Nov L1, course 2's ladder
    assert leading_risers(ladder) == 0
    module = [up(0.10, 0.70), {'kind': 'unknown', 'height': None, 'distance': 1.8}]
    assert leading_risers(module) == 1
    far_apart = [up(0.12, 0.6), up(0.12, 1.3), up(0.12, 1.5)]
    assert leading_risers(far_apart) == 1, 'risers 0.7 m apart are not one stairs'
    assert leading_risers([]) == 0 and leading_risers(None) == 0


def test_a_hidden_first_riser_counts_when_two_clear_ones_follow():
    # 14 Nov L4i: from the centre of the tile before the stairs (first riser ~0.56 m), the
    # first riser is in the camera's blind spot.
    from lite3_tiles.tiles import stairs_view
    view = [{'kind': 'up', 'distance': 0.25, 'height': 0.177, 'via_gap': True},
            {'kind': 'up', 'distance': 0.76, 'height': 0.111, 'via_gap': False},
            {'kind': 'up', 'distance': 0.96, 'height': 0.116, 'via_gap': False},
            {'kind': 'unknown', 'distance': 1.21, 'height': None, 'via_gap': True}]
    n, d, h, hidden = stairs_view(view)
    assert (n, hidden) == (3, True) and abs(d - 0.56) < 1e-6 and h == 0.111
    assert stairs_view(view[:2])[0] == 2, 'one clear riser after it: 2, not stairs yet'
    tall = [dict(view[0], height=0.35)] + view[1:]
    assert stairs_view(tall)[0] == 0, 'a hidden step of 35 cm is no riser'
    ledge = [{'kind': 'up', 'distance': 0.25, 'height': 0.077, 'via_gap': True},
             {'kind': 'up', 'distance': 0.57, 'height': 0.104, 'via_gap': False},
             {'kind': 'up', 'distance': 0.80, 'height': 0.118, 'via_gap': False},
             {'kind': 'up', 'distance': 0.96, 'height': 0.107, 'via_gap': False}]
    assert stairs_view(ledge) == (3, 0.57, 0.104, False), '14 Nov L4j: a low tile before them'
    clear = view[1:]
    assert stairs_view(clear)[:2] == (2, 0.76) and not stairs_view(clear)[3]


def test_a_tile_counts_as_faced_after_the_robot_faces_it_for_a_while():
    from lite3_tiles.tiles import EdgeInfo, TileGrid, TileInfo, TileMap, edge_key
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    tm.tiles[(0, 1)] = TileInfo(kind='uneven')
    assert tm.needs_face((0, 1), 1) and tm.needs_face((0, 1), 0)
    yaw = math.radians(90 + 15)              # facing left, 15 deg off square
    assert tm.note_view((0.1, 0.0), yaw, 0.0) is None
    assert tm.note_view((0.1, 0.0), yaw, 1.0) is None, 'not long enough'
    assert tm.note_view((0.1, 0.0), yaw, 2.1) == (0, 1)
    assert not tm.needs_face((0, 1), 3) and tm.needs_face((0, 1), 0), 'that axis only'
    tm.tiles[(1, 0)] = TileInfo(kind='flat')
    tm.edges[edge_key((0, 0), (1, 0))] = EdgeInfo('wall')
    for t in (0.0, 5.0):
        assert tm.note_view((0.0, 0.0), 0.0, t) is None, 'not through a wall'
    tm.tiles[(1, 0)] = TileInfo(kind='blocked')     # risers can read as a wall (random courses)
    tm.note_view((0.0, 0.0), 0.0, 10.0)
    assert tm.note_view((0.0, 0.0), 0.0, 14.0) == (1, 0), 'a module / blocked tile behind one'
    tm.close_edge((0, -1), (0, 0))                  # a fixed wall (the start's virtual one)
    tm.tiles[(0, -1)] = TileInfo(kind='blocked')
    for t in (20.0, 25.0):
        assert tm.note_view((0.0, 0.0), -math.pi / 2, t) is None, 'never through a fixed wall'
    for t in (0.0, 5.0):
        assert tm.note_view((0.0, 0.0), math.radians(40), t) is None, 'too far off square'


def _module_then_wall(module=True):
    """(1, 0) a module (or flat), a wall on its far seam (1, 0)-(2, 0) at x = 1.5."""
    def fn(x, y):
        c = np.full_like(x, FLAT, dtype=int)
        if module:
            c[(np.abs(x - 1.0) < 0.45) & (np.abs(y) < 0.45)] = UNEVEN
        c[(np.abs(x - 1.5) < 0.03) & (np.abs(y) < 0.6)] = OBSTACLE
        return c
    return world(fn)


def test_a_wall_beside_a_module_counts_only_from_close_up():
    # 13 Nov L4b / L4c: from the start, 1.8 m away across the ladder, module (1, 1)'s far seam
    # read as a wall (open from close up); the run ended at the start.
    from lite3_tiles.tiles import TileMap
    tm = TileMap(GRID)
    tm.update(_module_then_wall(), 0.0, (-0.35, 0.0))          # 1.85 m away
    assert tm.tile((1, 0)).kind == 'uneven'
    assert tm.edge((1, 0), (2, 0)).state == 'unknown'
    tm.update(_module_then_wall(), 1.0, (0.6, 0.0))            # 0.9 m away
    assert tm.edge((1, 0), (2, 0)).state == 'wall'
    tm.update(_module_then_wall(), 2.0, (0.0, 0.0))            # far again: the wall is kept
    assert tm.edge((1, 0), (2, 0)).state == 'wall'


def test_a_wall_beside_flat_tiles_counts_from_as_far_as_before():
    from lite3_tiles.tiles import TileMap
    tm = TileMap(GRID)
    tm.update(_module_then_wall(module=False), 0.0, (0.0, 0.0))
    assert tm.edge((1, 0), (2, 0)).state == 'wall'


def test_a_module_next_to_the_robot_turns_blocked_only_after_a_while():
    # 14 Nov L4v: one glitchy map turned the ladder being stepped onto 'blocked'.
    import numpy as np
    from lite3_tiles.tiles import ClassGrid, FLAT, OBSTACLE, TileGrid, TileInfo, TileMap
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    tm.tiles[(1, 0)] = TileInfo(kind='uneven')
    vals = np.full((60, 60), FLAT, dtype=int)
    vals[20:40, 40:60] = OBSTACLE                   # the tile ahead full of 'obstacle'
    cls = ClassGrid(vals, (-1.5, -1.5), 0.05)
    tm.update(cls, 0.0, (0.0, 0.0))
    assert tm.tile((1, 0)).kind == 'uneven', 'held'
    tm.update(cls, 3.5, (0.0, 0.0))
    assert tm.tile((1, 0)).kind == 'blocked', 'still blocked 3 s later: blocked'


def test_an_opening_beside_a_module_far_away_stays_unknown():
    # 14 Nov L4w: the far end of course 2's ladder read 'open' from the start tile (1.5 m).
    import numpy as np
    from lite3_tiles.tiles import ClassGrid, FLAT, TileGrid, TileInfo, TileMap, UNEVEN
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    tm.tiles[(1, 0)] = TileInfo(kind='uneven')
    vals = np.full((80, 100), FLAT, dtype=int)       # x -1.5..3.5, y -2..2
    vals[30:50, 40:60] = UNEVEN                      # tile (1, 0)
    cls = ClassGrid(vals, (-1.5, -2.0), 0.05)
    tm.update(cls, 0.0, (0.0, 0.0))
    assert tm.edge((1, 0), (2, 0)).state == 'unknown', tm.edge((1, 0), (2, 0))
    tm.update(cls, 1.0, (1.0, 0.0))                  # from the module itself: seen
    assert tm.edge((1, 0), (2, 0)).state == 'open'


def test_the_end_wall_of_the_module_ahead_counts_from_the_tile_before_it():
    # 14 Nov L5e: course 2's ladder end wall, 1.5 m from the start tile's centre, stayed unseen
    # (module_wall_radius 1.3): the plan went straight over the ladder and turned on it.
    from lite3_tiles.tiles import TileMap
    tm = TileMap(GRID)
    tm.update(_module_then_wall(), 0.0, (0.0, 0.0))            # 1.5 m away
    assert tm.edge((1, 0), (2, 0)).state == 'wall'


def test_a_partial_wall_beside_a_module_far_away_stays_unknown():
    # Bag replay, 14 Nov: the blocks' raised far side (course 2's (1, 1)-(1, 2)) read 31-77 %
    # blocked from 1.4-1.6 m; the robot then walked through it (L1b, L4i, L4n, L4p, L5b).
    from lite3_tiles.tiles import TileMap

    def fn(x, y):
        c = np.full_like(x, FLAT, dtype=int)
        c[(np.abs(x - 1.0) < 0.45) & (np.abs(y) < 0.45)] = UNEVEN
        c[(np.abs(x - 1.5) < 0.03) & (y > -0.05) & (y < 0.5)] = OBSTACLE   # half the seam
        return c
    tm = TileMap(GRID)
    tm.update(world(fn), 0.0, (0.0, 0.0))                       # 1.5 m away
    e = tm.edge((1, 0), (2, 0))
    assert e.state == 'unknown', e


def test_an_edge_changes_open_wall_only_when_read_twice_in_a_row():
    # 17 Nov replay of 84 bags: 57 open / wall flips that went back within 10 s, most after
    # one or two map updates (module seams); each one on the route changed the plan.
    door, wall = _wall_ahead_of_0_0(gap=0.56), _wall_ahead_of_0_0(gap=0.20)   # not solid
    unseen = world(lambda x, y: np.full_like(x, UNKNOWN, dtype=int))
    tm = TileMap(GRID)
    key = ((0, 0), (1, 0))
    robot = (-0.2, 0.0)
    tm.update(door, 0.0, robot)
    assert tm.edges[key].state == 'open'                      # first reading: at once
    tm.update(wall, 0.5, robot)
    assert tm.edges[key].state == 'open', 'one wall reading: a blip'
    tm.update(door, 1.0, robot)
    tm.update(wall, 1.5, robot)
    assert tm.edges[key].state == 'open', 'the run was broken by an open reading'
    tm.update(unseen, 2.0, robot)                             # unseen: no break
    notes = tm.update(wall, 2.5, robot)
    assert tm.edges[key].state == 'wall' and not tm.edges[key].solid, notes
    assert any('open -> wall' in n for n in notes)
    tm.update(door, 3.0, robot)
    assert tm.edges[key].state == 'wall', 'one open reading: a blip'
    tm.update(door, 3.5, robot)
    assert tm.edges[key].state == 'open'
    one = TileMap(GRID, TileParams(confirm_n=1))               # off: as before
    one.update(door, 0.0, robot)
    one.update(wall, 0.5, robot)
    assert one.edges[key].state == 'wall'


# ------------------------------------------------- the low floor (21 Nov, 13 cm below the start)
def _low_tile_all_uneven():
    """(1, 0) all 'uneven' in the class map (the floor taken at the start tile, 13 cm up)."""
    def fn(x, y):
        c = np.full_like(x, FLAT, dtype=int)
        c[(np.abs(x - 1.0) < 0.5) & (np.abs(y) < 0.5)] = UNEVEN
        c[(np.abs(x - 1.5) < 0.03) & (np.abs(y) < 0.5)] = OBSTACLE     # its far wall, solid
        return c
    return world(fn)


@pytest.mark.parametrize('module, relabel, expect', [
    (('flat', None), True, 'flat'),      # identified flat, the map flat again: flat
    (('ladder', 'v'), True, 'uneven'),   # a ladder stays a module
    (None, True, 'uneven'),              # not identified: as before
    (('flat', None), False, 'uneven')])  # relabel_flat_here off: as before
def test_a_low_flat_tile_stood_on_reads_flat_once_the_map_does(module, relabel, expect):
    from dataclasses import replace
    tm = TileMap(GRID, replace(P, relabel_flat_here=relabel))
    tm.update(world(flat), 0.0, (0.0, 0.0))                       # the start tile
    tm.update(_low_tile_all_uneven(), 0.5, (0.0, 0.0))
    assert tm.tile((1, 0)).kind == 'uneven'
    if module is not None:
        tm.modules[(1, 0)] = module
    tm.update(_low_tile_all_uneven(), 1.0, (1.0, 0.0))            # on it: the map still uneven
    assert tm.tile((1, 0)).kind == 'uneven'
    tm.update(world(flat), 1.5, (1.0, 0.0))                       # the node relevelled
    assert tm.tile((1, 0)).kind == expect


@pytest.mark.parametrize('module, walls, expect', [
    (('flat', None), True, 'wall'),      # a low flat tile's far wall from 1.5 m
    (('blocks', None), True, 'unknown'),  # a module's side: from close up only
    (('flat', None), False, 'unknown')])  # low_flat_walls off: as before
def test_the_walls_of_a_low_flat_tile_count_from_afar(module, walls, expect):
    from dataclasses import replace
    tm = TileMap(GRID, replace(P, low_flat_walls=walls,
                               module_wall_radius_wall=1.3))       # (not the solid-wall rule)
    tm.modules[(1, 0)] = module
    tm.update(_low_tile_all_uneven(), 0.0, (0.0, 0.0))            # 1.5 m away
    assert tm.edge((1, 0), (2, 0)).state == expect
