"""Plan -> routines -> fake robot: whole tile routes on the laptop."""

import math

from lite3_tiles.fake_robot import FakeRobot
from lite3_tiles.planner import plan
from lite3_tiles.routines import DONE, run
from lite3_tiles.steps import grid_heading, routine_for
from lite3_tiles.tiles import TileGrid
import numpy as np
import pytest

from test_planner import course, ladder_corner


def drive(grid, kind, steps, robot):
    """Run each step's routine in turn; returns the routine names and all log lines."""
    names, log = [], []
    here = (0, 0)
    for st in steps:
        r = routine_for(st, kind(here), grid)
        tr = run(r, robot)
        assert tr.status == DONE, '\n'.join(log + tr.log)
        names.append(f'{r.name}:{st.action}')
        log += tr.log
        here = st.tile
    return names, log


def test_grid_heading_matches_the_grid_axes():
    g = TileGrid(0.0, 0.0, math.radians(30))
    for h in range(4):
        v = g.centre({0: (1, 0), 1: (0, 1), 2: (-1, 0), 3: (0, -1)}[h]) - g.centre((0, 0))
        assert math.isclose(grid_heading(g, h), math.atan2(v[1], v[0]), abs_tol=1e-9)


@pytest.mark.parametrize('seed', range(3))
def test_ladder_corner_route_on_the_fake_robot(seed):
    """ladder_6 as tiles: forward onto the ladder, left on the corner (2 phases), on twice."""
    grid = TileGrid(0.4, -0.2, math.radians(25))          # any start pose
    kind, edge, known = ladder_corner()
    pl = plan(kind, edge, (0, 0), 0, (1, 2), known=known)
    robot = FakeRobot(x=grid.x0, y=grid.y0, yaw=grid.yaw, seed=seed)
    names, log = drive(grid, kind, pl.steps, robot)
    assert names == ['WALK:forward', 'TURN:left', 'WALK:forward', 'WALK:forward']
    assert sum('heading fixed' in line for line in log) == 2, 'turned in 2 phases on the ladder'
    end = np.array([robot.x, robot.y])
    assert np.linalg.norm(end - grid.centre((1, 2))) <= 0.12, (end, grid.centre((1, 2)), log)
    assert abs(math.degrees(robot.yaw - grid_heading(grid, 1))) <= 5.0


def test_flat_route_turns_in_one_phase():
    kinds = {(i, j): 'flat' for i in range(3) for j in range(2)}
    kind, edge, known = course(kinds, walls=[((1, 0), (2, 0))])
    grid = TileGrid(0.0, 0.0, 0.0)
    pl = plan(kind, edge, (0, 0), 0, (2, 1), known=known)
    robot = FakeRobot(seed=9)
    names, log = drive(grid, kind, pl.steps, robot)
    assert sum(n.startswith('TURN') for n in names) == pl.turns()
    assert sum('heading fixed' in line for line in log) == pl.turns(), 'one phase per flat turn'
    assert np.linalg.norm(np.array([robot.x, robot.y]) - grid.centre((2, 1))) <= 0.12, log
