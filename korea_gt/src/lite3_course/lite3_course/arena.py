"""Map frame -> the organisers' arena frame (booklet v5): origin = centre of the start cell, X forward,
Y left, cells 1.02 m square. A report's `pos` is the CENTRE of the cell that holds the target; the
scoring accepts +-0.5 m on X and Y. No ROS, so it is testable anywhere.
"""
import math

CELL = 1.02            # m, one arena cell


def to_arena(x, y, origin=(0.0, 0.0, 0.0)):
    """A map-frame point -> arena (x forward, y left of the start). `origin` = (x, y, yaw) of the start
    cell's centre and its forward direction in the map frame (the tile runs have map = odom, with the
    origin at the pose where FAST-LIO started, so the default (0, 0, 0) is right when the robot starts
    on the cell's centre and square to it)."""
    ox, oy, yaw = origin
    dx, dy = x - ox, y - oy
    c, s = math.cos(-yaw), math.sin(-yaw)
    return dx * c - dy * s, dx * s + dy * c


def cell_of(ax, ay):
    """The (column, row) index of the arena cell that holds (ax, ay); (0, 0) is the start cell."""
    return int(math.floor(ax / CELL + 0.5)), int(math.floor(ay / CELL + 0.5))


def cell_centre(ax, ay):
    """The centre of the arena cell that holds (ax, ay), rounded to 2 decimals (the booklet's example
    [3.06, 2.04] is cell (3, 2))."""
    i, j = cell_of(ax, ay)
    return round(i * CELL, 2), round(j * CELL, 2)


def pos_for(x, y, origin=(0.0, 0.0, 0.0)):
    """The `pos` of a report for a target at map point (x, y)."""
    return list(cell_centre(*to_arena(x, y, origin)))
