"""A solid wall read open for a moment stays a wall (9 Nov: the explore shuttle)."""

from lite3_tiles.tiles import ClassGrid, FLAT, OBSTACLE, TileGrid, TileMap
import numpy as np


def grid_with_wall(hole=False):
    data = np.full((150, 150), FLAT)                  # (row: y, col: x), 4 cm, origin (-3, -3)
    col = int((0.5 + 3.0) / 0.04)                     # the edge between tiles (0, 0) and (1, 0)
    data[:, col - 1:col + 2] = OBSTACLE
    if hole:
        r0 = int((-0.45 + 3.0) / 0.04)
        data[r0:r0 + 10, col - 1:col + 2] = FLAT      # a 0.4 m hole
    return ClassGrid(data, (-3.0, -3.0), 0.04)


def test_a_solid_wall_needs_the_opening_seen_for_seconds():
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    robot = (-0.6, 0.0)
    tm.update(grid_with_wall(), 0.0, robot)
    e = tm.edge((0, 0), (1, 0))
    assert e.state == 'wall' and e.solid
    for t in (0.5, 1.0, 1.5, 2.0):                    # a hole for 2 s: still a wall
        tm.update(grid_with_wall(hole=True), t, robot)
        assert tm.edge((0, 0), (1, 0)).state == 'wall', t
    tm.update(grid_with_wall(), 2.5, robot)
    for t in (3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5):   # break restarted the wait
        tm.update(grid_with_wall(hole=True), t, robot)
        assert tm.edge((0, 0), (1, 0)).state == 'wall', t
    tm.update(grid_with_wall(hole=True), 8.0, robot)
    assert tm.edge((0, 0), (1, 0)).state == 'open', 'seen open for 5 s: believed'


def test_a_doorway_opens_at_once():
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    robot = (-0.6, 0.0)
    g = grid_with_wall()
    col = int((0.5 + 3.0) / 0.04)
    g.data[int((-0.3 + 3.0) / 0.04):int((0.3 + 3.0) / 0.04), col - 1:col + 2] = FLAT
    tm.update(g, 0.0, robot)
    assert tm.edge((0, 0), (1, 0)).state == 'open'
