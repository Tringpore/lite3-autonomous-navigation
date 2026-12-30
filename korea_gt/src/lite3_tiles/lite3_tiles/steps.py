"""
Plan step -> routine (the executor's choice, kept here so it can be tested without ROS).

  forward into a flat or unknown tile  -> WALK to its centre along the grid axis
  forward into an uneven tile          -> CROSS (the terrain node: approach, gait, cross);
                                          `cross` decides what stands in for it (the executor
                                          drives the terrain node; tests use WALK)
  forward into stairs                  -> CLIMB (lite3_climb), not here yet
  left / right on a flat tile          -> TURN in 1 phase
  left / right on an uneven tile       -> TURN in 3 phases (the ladder corner, ladder_6)
  every TURN re-centres on the tile before turning and after each phase
"""

from dataclasses import dataclass
import math
from typing import Callable, Optional

from .planner import Step
from .routines import Routine, Turn, TurnParams, Walk, WalkParams
from .tiles import DIRS, TileGrid


@dataclass
class StepParams:
    walk: WalkParams = None
    turn_flat: TurnParams = None
    turn_uneven: TurnParams = None

    def __post_init__(self):
        self.walk = self.walk or WalkParams()
        # Flat: 0.8 rad/s (~46 deg/s), slowing over the last 25 deg (13 Nov: at 0.3 rad/s a
        # 90 deg turn took ~10 s with centring; the turning itself ~5 s). Modules: unchanged
        # (the terrain node caps them at 0.15 rad/s anyway).
        # ... turning and centring at once (14 Nov).
        # (22 Nov overnight audit: flat turns ended a median 5.7 cm off; the re-centre to
        # 4.5 cm, the moment just before the next action)
        self.turn_flat = self.turn_flat or TurnParams(phases=1, rate=0.8, slow_deg=25.0,
                                                      combine=True, centre_tol=0.045)
        # Modules: 2 phases (was 3; 14 Nov: ~24 s per turn on the ladder) at 0.15 rad/s
        # (the terrain node's cap; it passes our sideways moves
        # once it holds the robot at a wall, 'planner steers'), centring at most 3 s each (was
        # 6: pressed against the wall behind it, 24 s per turn on the ladder, L4s).
        # 21 Nov timing review: settle 0.8 s (the rugged gait never reads calm; heading at
        # settle -1.5..+0.7 deg in all 27 robot turns), re-centre only when over 0.12 m off and
        # for at most 1.5 s (the rugged walk-on is 8-16 cm; 40.5 s over 27 turns).
        # 22 Nov overnight audit: module turns ended a median 11.2 cm off (the 0.12 re-centre
        # tolerance), and the CROSS after them started there: re-centre over 0.07 m, 3 s.
        self.turn_uneven = self.turn_uneven or TurnParams(phases=2, rate=0.15, centre_time=3.0,
                                                          settle_max=0.8, recentre_tol=0.07,
                                                          recentre_time=3.0, phase_max_deg=90.0)


def grid_heading(grid: TileGrid, heading: int) -> float:
    """Map yaw (rad) of grid heading 0..3 (DIRS: ahead, left, behind, right of the start)."""
    du, dv, _ = DIRS[heading]
    return math.atan2(math.sin(grid.yaw) * du + math.cos(grid.yaw) * dv,
                      math.cos(grid.yaw) * du - math.sin(grid.yaw) * dv)


def routine_for(step: Step, here_kind: str, grid: TileGrid, p: Optional[StepParams] = None,
                cross: Optional[Callable[[Step], Routine]] = None, door_xy=None) -> Routine:
    """Return the routine for `step`; here_kind: kind of the tile the robot stands on."""
    p = p or StepParams()
    yaw = grid_heading(grid, step.heading)
    if step.action == 'forward':
        if step.kind in ('uneven', 'stairs') and cross is not None:
            return cross(step)
        return Walk(tuple(grid.centre(step.tile)), yaw, p.walk, door_xy=door_xy)
    tp = p.turn_uneven if here_kind in ('uneven', 'stairs') else p.turn_flat
    return Turn(yaw, tp, centre=tuple(grid.centre(step.tile)))
