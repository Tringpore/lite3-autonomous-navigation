"""
21 Nov review: every edge a step went over is recorded, not only a 1-tile step's.

A ladder at the start room's exit: the terrain node carried the robot over it from (0, 0) to
(2, 0) in one CROSS; the start's edge never read open (the ladder's frame), so rooms.reachable
found nothing past the start and no room was ever confirmed (xsim ladder_first: rooms 0/2;
the robot's V41 / V44 / V46 overshoots).
"""

from lite3_tiles.executor import ExecObs, ExecParams, Executor
from lite3_tiles.planner import Step
from lite3_tiles.rooms import reachable, RoomFinder, RoomParams
from lite3_tiles.routines import Cmd, DONE, Routine
from lite3_tiles.tiles import edge_key, EdgeInfo, TileGrid, TileInfo, TileMap


class Over(Routine):
    """A routine that is done at once (as a CROSS the terrain node carried on)."""

    name = 'CROSS'

    def _run(self, o):
        return Cmd(), DONE


def start_room():
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    tm.tiles[(0, 0)] = TileInfo(kind='flat', visited=True)
    tm.tiles[(1, 0)] = TileInfo(kind='uneven')
    tm.tiles[(2, 0)] = TileInfo(kind='flat')
    tm.tiles[(2, 1)] = TileInfo(kind='flat')
    # the start's edge onto the ladder never read open (its frame); (1, 0)-(2, 0) read a wall
    # for a moment (not fixed)
    tm.edges[edge_key((0, 0), (1, 0))] = EdgeInfo('unknown')
    tm.edges[edge_key((1, 0), (2, 0))] = EdgeInfo('wall')
    for a, b in (((0, 0), (0, 1)), ((0, 0), (0, -1)), ((0, 0), (-1, 0))):
        tm.close_edge(a, b)
    return tm


def test_a_step_ending_two_tiles_on_records_both_edges():
    tm = start_room()
    ex = Executor(tm, (0, 0), 0, (3, 0), ExecParams(), use_terrain_node=False)
    ex.routine, ex.after = Over(), Step('forward', (1, 0), 0, 'uneven')
    ex.step(ExecObs(1.0, 2.0, 0.0, 0.0, (0.1, 0.1, 0.1)))
    assert ex.tile == (2, 0), ex.log
    assert edge_key((0, 0), (1, 0)) in tm.passed, tm.passed
    assert edge_key((1, 0), (2, 0)) in tm.passed, tm.passed
    assert tm.edge((1, 0), (2, 0)).state == 'open'              # walked through: no wall
    assert reachable(tm) == {(0, 0), (1, 0), (2, 0)}


def test_a_fixed_wall_stays_and_a_sideways_end_is_not_a_line():
    tm = start_room()
    tm.close_edge((1, 0), (2, 0))                               # fixed by hand: kept
    ex = Executor(tm, (0, 0), 0, (3, 0), ExecParams(), use_terrain_node=False)
    ex.routine, ex.after = Over(), Step('forward', (1, 0), 0, 'uneven')
    ex.step(ExecObs(1.0, 2.0, 0.0, 0.0, (0.1, 0.1, 0.1)))
    assert tm.edge((1, 0), (2, 0)).state == 'wall'
    tm = start_room()
    ex = Executor(tm, (0, 0), 0, (3, 0), ExecParams(), use_terrain_node=False)
    ex.routine, ex.after = Over(), Step('forward', (1, 0), 0, 'uneven')
    ex.step(ExecObs(1.0, 2.0, 1.0, 0.0, (0.1, 0.1, 0.1)))      # (2, 1): not in a line
    assert ex.tile == (2, 1) and not tm.passed, (ex.tile, tm.passed)


def test_reachable_joins_tiles_stood_on_in_a_row():
    tm = start_room()
    assert reachable(tm) == {(0, 0)}
    assert reachable(tm, path=[(0, 0), (2, 0)]) >= {(1, 0), (2, 0)}
    assert reachable(tm, path=[(0, 0), (2, 1)]) == {(0, 0)}      # not a straight line


def test_a_room_past_the_ladder_at_the_start_is_found():
    # xsim ladder_first: the room (2, 1) beside (2, 0), the robot carried over the ladder
    tm = start_room()
    tm.tiles[(2, 0)].visited = True
    tm.edges[edge_key((2, 0), (2, 1))] = EdgeInfo('open')
    for a, b in (((2, 1), (3, 1)), ((2, 1), (1, 1)), ((2, 1), (2, 2))):
        tm.edges[edge_key(a, b)] = EdgeInfo('wall')
    rf = RoomFinder(RoomParams(arena=(0, 0)))
    for t in (0.0, 4.0):
        rf.update(tm, t)
    assert (2, 1) not in rf.rooms                                # unreachable without the walk
    rf = RoomFinder(RoomParams(arena=(0, 0)))
    for t in (0.0, 4.0):
        rf.update(tm, t, [(0, 0), (2, 0)])
    assert rf.rooms.get((2, 1)) == (2, 0), rf.rooms
