"""Grid snap onto the walls (grid_fit): synthetic class maps, start poses off the centre."""

import math
import os

from lite3_tiles.grid_fit import fit_grid, GridSnap
from lite3_tiles.tiles import ClassGrid, edge_key, FLAT, OBSTACLE, TileGrid, TileMap, TileParams
import numpy as np
import pytest

RES, N, ORG = 0.04, 200, -4.0


def class_map(walls):
    """Walls (x0, y0, x1, y1) on the true grid (tile centres on integers), 3 cells thick."""
    data = np.full((N, N), FLAT)
    for x0, y0, x1, y1 in walls:
        n = int(math.hypot(x1 - x0, y1 - y0) / 0.01)
        for s in np.linspace(0.0, 1.0, n):
            x, y = x0 + (x1 - x0) * s, y0 + (y1 - y0) * s
            for d in (-0.03, 0.0, 0.03):
                xx, yy = (x + d, y) if x0 == x1 else (x, y + d)
                data[int((yy - ORG) / RES), int((xx - ORG) / RES)] = OBSTACLE
    return ClassGrid(data, (ORG, ORG), RES)


ROOM = [(-0.5, -0.5, -0.5, 0.5), (-0.5, 0.5, 2.5, 0.5), (-0.5, -0.5, 1.5, -0.5),
        (1.5, -0.5, 1.5, -1.5), (0.5, 0.5, 0.5, 1.5)]


@pytest.mark.parametrize('dx,dy,dyaw', [(0.2, -0.15, 4.0), (-0.3, 0.1, -7.0), (0.0, 0.0, 0.0),
                                        (0.12, 0.25, 9.0)])
def test_fit_finds_the_true_grid_from_an_off_centre_start(dx, dy, dyaw):
    f = fit_grid(class_map(ROOM), TileGrid(dx, dy, math.radians(dyaw)), (dx, dy))
    assert f is not None and f.axes == 'uv'
    assert abs(f.grid.x0) < 0.02 and abs(f.grid.y0) < 0.02
    assert abs(math.degrees(f.grid.yaw)) < 0.3


def test_corridor_fits_heading_and_sideways_only():
    cls = class_map([(-0.5, 0.5, 2.5, 0.5), (-0.5, -0.5, 2.5, -0.5)])
    f = fit_grid(cls, TileGrid(0.2, 0.15, math.radians(3.0)), (0.2, 0.15))
    assert f.axes == 'v' and abs(math.degrees(f.grid.yaw)) < 0.3
    assert f.grid.x0 == pytest.approx(0.2, abs=0.02) and abs(f.grid.y0) < 0.02


def test_too_few_walls_no_fit():
    assert fit_grid(class_map([(-0.5, 0.5, -0.3, 0.5)]), TileGrid(0.0, 0.0, 0.0),
                    (0.0, 0.0)) is None


def test_start_snap_rebuilds_the_tile_map_but_keeps_the_virtual_wall():
    tm = TileMap(TileGrid(0.12, -0.1, math.radians(4.0)))
    tm.close_edge((0, 0), (-1, 0))
    cls = class_map(ROOM)
    tm.update(cls, 0.0, (0.12, -0.1))
    snap = GridSnap(0.0)
    f = snap.check(tm, cls, (0.12, -0.1), 0.5, idle=True)
    assert f is not None and tm.grid is f.grid
    assert list(tm.edges.values()) == [tm.edge((0, 0), (-1, 0))]
    assert tm.edge((0, 0), (-1, 0)).fixed and not tm.tiles
    assert 'start: grid moved' in snap.log[-1]


def test_start_snap_after_the_first_update_marks_the_start_tile_flat_again():
    # 17 Nov C3: '(0, 0): start tile, flat' at the first update, the start snap 0.5 s later
    # cleared the tiles, and the start tile stayed 'unknown' while the robot stood on it.
    tm = TileMap(TileGrid(0.12, -0.1, math.radians(4.0)))
    cls = class_map(ROOM)
    notes = tm.update(cls, 0.0, (0.12, -0.1))
    assert tm.tile((0, 0)).kind == 'flat' and any('start tile' in n for n in notes)
    assert GridSnap(0.0).check(tm, cls, (0.12, -0.1), 0.5, idle=True) is not None
    tm.update(cls, 1.0, (0.12, -0.1))
    assert tm.tile((0, 0)).kind == 'flat' and tm.tile((0, 0)).visited


def test_drift_snap_before_the_first_step_rebuilds_the_map():
    # 17 Nov C2: a 28 cm drift snap before the first step kept what was read on the old grid.
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    tm.close_edge((0, 0), (-1, 0))
    cls = class_map(ROOM)
    snap = GridSnap(0.0)
    assert snap.check(tm, cls, (0.0, 0.0), 0.5, idle=True) is None   # start: already right
    tm.update(cls, 1.0, (0.0, 0.0))
    tm.edges[((5, 5), (5, 6))] = tm.edge((0, 0), (1, 0))                # read on the old grid
    tm.grid = TileGrid(0.2, 0.0, 0.0)                                   # 20 cm off
    assert snap.check(tm, cls, (0.0, 0.0), 10.0, idle=True) is not None
    assert ((5, 5), (5, 6)) not in tm.edges and tm.edge((0, 0), (-1, 0)).fixed
    assert 'nothing walked yet: map rebuilt' in snap.log[-1]
    # Once a step is walked: drift snaps keep the map (the same tiles, a few cm off).
    tm.update(cls, 11.0, (0.0, 0.0))
    tm.tiles[(1, 0)].visited = True
    tm.passed.add(edge_key((0, 0), (1, 0)))          # (F30: only an edge walked is a step)
    tm.grid = TileGrid(0.08, 0.0, 0.0)
    assert snap.check(tm, cls, (0.0, 0.0), 20.0, idle=True) is not None
    assert tm.tiles and 'rebuilt' not in snap.log[-1]


def test_drift_snap_only_between_steps_and_for_real_corrections():
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    cls = class_map(ROOM)
    snap = GridSnap(0.0)
    assert snap.check(tm, cls, (0.0, 0.0), 0.5, idle=True) is None   # start: already right
    tm.grid = TileGrid(0.08, 0.0, 0.0)                                # odometry drifted 8 cm
    assert snap.check(tm, cls, (0.0, 0.0), 10.0, idle=False) is None, 'a routine is running'
    f = snap.check(tm, cls, (0.0, 0.0), 10.1, idle=True)
    assert f is not None and abs(tm.grid.x0) < 0.02
    tm.grid = TileGrid(0.02, 0.0, 0.0)
    assert snap.check(tm, cls, (0.0, 0.0), 20.0, idle=True) is None, '2 cm: not worth it'


def test_never_moves_the_grid_too_far():
    tm = TileMap(TileGrid(0.45, 0.0, 0.0))        # nearest wall-fitted centre: 0.45 m away
    snap = GridSnap(0.0)
    assert snap.check(tm, class_map(ROOM), (0.45, 0.0), 0.5, idle=True) is None
    assert tm.grid.x0 == 0.45


def test_start_snap_waits_for_the_first_map():
    """11 Nov: the first class map came 5.5 s after the grid was set; the snap gave up unseen."""
    tm = TileMap(TileGrid(0.12, -0.1, math.radians(4.0)))
    snap = GridSnap(0.0)
    f = snap.check(tm, class_map(ROOM), (0.12, -0.1), 5.5, idle=True)
    assert f is not None and 'start: grid moved' in snap.log[-1]


def test_start_snap_gives_up_3_s_after_the_first_map():
    tm = TileMap(TileGrid(0.2, -0.15, 0.0))
    snap = GridSnap(0.0)
    empty = ClassGrid(np.full((N, N), FLAT), (ORG, ORG), RES)
    assert snap.check(tm, empty, (0.2, -0.15), 5.5, idle=True) is None
    assert snap.check(tm, empty, (0.2, -0.15), 9.0, idle=True) is None
    assert 'no wall fit' in snap.log[-1]


def test_course_2_robot_10_cm_off_centre_flat_tile_ahead_stays_flat():
    """
    Course 2, 11 Nov (bag tiles_T3a): a start 10 cm off the centre.

    The robot stood ~10 cm right of its tile centre, towards a ladder. Without the snap the
    ladder's edge fell inside the flat tile ahead (11 % uneven: read as a module). The walls
    are drawn thick, so a +-2 cm peak window found no fit.
    """
    z = np.load(os.path.join(os.path.dirname(__file__), 'data', 'course2_T3a_class_map.npz'))
    cls = ClassGrid(z['data'].astype(int), tuple(z['origin']), float(z['res']))
    robot = (0.006, 0.008)
    old = TileMap(TileGrid(robot[0], robot[1], math.radians(-0.1)),
                  p=TileParams(uneven_margin=0.12))
    old.update(cls, 0.0, robot)
    assert old.tile((1, 0)).kind == 'uneven'         # the 11 Nov fault: no snap, old margin
    tm = TileMap(TileGrid(robot[0], robot[1], math.radians(-0.1)))
    tm.update(cls, 0.0, robot)
    assert tm.tile((1, 0)).kind == 'flat'            # the uneven margin alone fixes it ...
    f = GridSnap(0.0).check(tm, cls, robot, 5.5, idle=True)
    assert f is not None and 0.08 < f.shift < 0.18 and f.axes == 'uv'
    tm.update(cls, 6.0, robot)
    assert tm.tile((1, 0)).kind == 'flat'            # ... and so does the snap
    assert tm.tile((1, -1)).kind == 'uneven'         # the ladder
    assert tm.walls_of((1, 0)) == {'ahead': 'wall', 'left': 'wall', 'behind': 'open',
                                   'right': 'open'}


def test_course_2_target_is_the_real_tile_centre():
    """
    Course 2, 12 Nov (bag tiles_T10c): the robot stopped ~10 cm past the tile centre.

    The tiles are 93.5 cm inside and the map draws the far wall thick, away from the robot,
    so the old fit put the far wall's face 0.36 m from the target centre. The faces now
    place the centres: 0.4675 m from each face.
    """
    z = np.load(os.path.join(os.path.dirname(__file__), 'data', 'course2_T10c_class_map.npz'))
    cls = ClassGrid(z['data'].astype(int), tuple(z['origin']), float(z['res']))
    robot = np.array([-0.118, -0.045])
    grid = TileGrid(-0.023, -0.019, 0.0)
    for _ in range(3):
        f = fit_grid(cls, grid, robot)
        if f is None or f.shift < 0.005:
            break
        grid = f.grid
    u = np.array([math.cos(grid.yaw), math.sin(grid.yaw)])
    c = grid.centre((1, 0))
    face = next(s for s in np.arange(0.0, 1.0, 0.02)
                if sum(cls.lookup(c + u * s + o * np.array([-u[1], u[0]])) == OBSTACLE
                       for o in (-0.2, -0.1, 0.0, 0.1, 0.2)) >= 3)
    assert 0.42 <= face <= 0.50, f'far wall face {face:.2f} m from the target centre'


def test_start_snap_does_not_turn_on_walls_seen_one_way_only():
    """12 Nov, T9b: one wall direction on the first sparse map turned the grid +8.5 deg."""
    walls_one_way = [(-0.5, -1.5, -0.5, 1.5), (0.5, -1.5, 0.5, 1.5)]   # walls along y only
    tm = TileMap(TileGrid(0.0, 0.0, math.radians(6.0)))
    snap = GridSnap(0.0)
    f = snap.check(tm, class_map(walls_one_way), (0.0, 0.0), 0.5, idle=True)
    assert f is None and not snap.started, 'keeps trying until walls show both ways'


def test_drift_turns_the_grid_back_from_a_clearly_wrong_heading():
    tm = TileMap(TileGrid(0.0, 0.0, math.radians(8.5)))
    snap = GridSnap(0.0)
    snap.started = True
    f = snap.check(tm, class_map(ROOM), (0.0, 0.0), 10.0, idle=True)
    assert f is not None and abs(math.degrees(tm.grid.yaw)) < 1.0


def test_a_drift_turn_needs_enough_wall_cells():
    """22 Nov RB3: a drift fit on 117 wall cells turned the grid -9.5 deg off the modules."""
    few = [(-0.5, 0.5, 0.3, 0.5), (0.5, -0.5, 0.5, 0.3)]       # two short walls, ~150 cells
    for walls, turned in ((few, False), (ROOM, True)):
        tm = TileMap(TileGrid(0.0, 0.0, 0.0))
        snap = GridSnap(0.0)
        snap.started = True                                     # (the start snap is over)
        tm.grid = TileGrid(0.0, 0.0, math.radians(6.0))         # the grid's heading 6 deg off
        snap.check(tm, class_map(walls), (0.0, 0.0), 10.0, idle=True)
        yaw = abs(math.degrees(tm.grid.yaw))
        if turned:
            assert yaw < 1.0, (yaw, snap.log)
        else:
            assert yaw == pytest.approx(6.0, abs=0.01), (yaw, snap.log)
            assert any('heading kept' in ln for ln in snap.log) or not snap.log, snap.log


def test_a_start_turn_needs_enough_wall_cells():
    """22 Nov R6: a start fit on 52 wall cells turned the grid +9.5 deg off the roller."""
    few = [(-0.5, 0.5, 0.3, 0.5), (0.5, -0.5, 0.5, 0.3)]       # two short walls, ~130 cells
    for walls, turned in ((few, False), (ROOM, True)):
        tm = TileMap(TileGrid(0.0, 0.0, math.radians(6.0)))     # put down 6 deg off the walls
        snap = GridSnap(0.0)
        snap.check(tm, class_map(walls), (0.0, 0.0), 0.5, idle=True)
        if not turned:
            # (22 Nov review: too few cells waits for more wall first, then position only)
            assert not snap.log and not snap.started, snap.log
            snap.check(tm, class_map(walls), (0.0, 0.0), 0.5 + 0.8 * snap.p.start_s, idle=True)
        yaw = abs(math.degrees(tm.grid.yaw))
        if turned:
            assert yaw < 1.0, (yaw, snap.log)
        else:
            assert yaw == pytest.approx(6.0, abs=0.01), (yaw, snap.log)
            assert any('start turn' in ln and 'heading kept' in ln for ln in snap.log), snap.log


def test_before_the_first_step_the_grid_stays_within_20_cm_of_the_start_pose():
    """22 Nov F6 (drift 30 cm after a 6 cm start snap) / F7 (start snap 32 cm): ignored."""
    cls = class_map(ROOM)
    # F7: the start pose 30 cm off the walls' grid: the start snap would move it 30 cm
    tm = TileMap(TileGrid(0.3, 0.0, 0.0))
    snap = GridSnap(0.0)
    assert snap.check(tm, cls, (0.3, 0.0), 0.5, idle=True) is None
    assert tm.grid.x0 == 0.3 and 'more than 20 cm' in snap.log[-1], snap.log
    # F6: a start snap at the start pose, then a drift fit 30 cm away: ignored
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    snap = GridSnap(0.0)
    snap.check(tm, cls, (0.0, 0.0), 0.5, idle=True)
    tm.grid = TileGrid(0.3, 0.0, 0.0)            # (what a wrong fit would make of it)
    snap.grid0 = (0.3, 0.0)                      # ... as if the start pose were there
    assert snap.check(tm, cls, (0.0, 0.0), 10.0, idle=True) is None
    # F30: odometry wander 'visited' a neighbour, nothing walked: still the start pose's limit
    tm.update(cls, 11.0, (0.0, 0.0))
    tm.tiles[(1, 0)].visited = True
    assert snap.check(tm, cls, (0.0, 0.0), 15.0, idle=True) is None
    # once a step is walked: drift fits as before
    tm.passed.add(edge_key((0, 0), (1, 0)))          # (F30: only an edge walked is a step)
    assert snap.check(tm, cls, (0.0, 0.0), 20.0, idle=True) is not None
