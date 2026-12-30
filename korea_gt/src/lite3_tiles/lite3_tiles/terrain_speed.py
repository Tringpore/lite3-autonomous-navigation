"""
terrain_speed: one factor for the speeds on uneven terrain, to try faster crossings (18 Nov).

  ros2 launch lite3_tiles tiles.launch.py terrain_speed:=1.3

Scales together, from their defaults:
  the terrain node's crossing   straight_speed 0.15 m/s, max_vx 0.20 m/s, max_wz 0.35 rad/s,
                                planner_max_wz 0.15 rad/s (turns while 'blocked ahead')
  the executor's sidestep       SideParams.speed 0.10 m/s (onto the ladder, rugged gait)
  turns on a module             StepParams.turn_uneven: asks 0.15 rad/s, runs at the robot's
                                0.2 rad/s floor (Turn's min_ang); scaled from 0.2 (and the
                                room-photo turns, which use it)
  flat walking                  StepParams.walk.speed 0.15 m/s (20 Nov, the user: as fast as
                                the crossing; at 1.6 both 0.24 m/s; the stop before the target
                                scales with it, WalkParams.carry is m per m/s)
Left as they are: centring and lining up, flat turns (0.8 rad/s already), the curtain walk,
the climb and the AI stairs, sideways speeds on the terrain, and the global safety clamps
(safety.max_vx 0.8).
The factor is clamped to [MIN, MAX]: the manual runs of 1 Nov (course_teleop_1 / _2) drove at
0.25 m/s at most (1.6 x 0.15 = 0.24); the robot's own floor is 0.10 m/s / 0.2 rad/s.
1.0 changes nothing.
"""

from dataclasses import replace
from typing import List

MIN, MAX = 0.7, 1.6


def clamp(factor: float) -> float:
    """Return the factor kept within [MIN, MAX] (1.0 for nonsense)."""
    try:
        f = float(factor)
    except (TypeError, ValueError):
        return 1.0
    if f != f:                                   # NaN
        return 1.0
    return max(MIN, min(MAX, f))


def apply_terrain(p, factor: float) -> List[str]:
    """Scale the terrain node's crossing speeds (Params, in place); returns what it set."""
    f = clamp(factor)
    if f == 1.0:
        return []
    c = p.crossing
    c.straight_speed = round(c.straight_speed * f, 3)
    c.max_vx = round(min(c.max_vx * f, p.safety.max_vx), 3)
    c.max_wz = round(min(c.max_wz * f, p.safety.max_wz), 3)
    c.planner_max_wz = round(min(c.planner_max_wz * f, c.max_wz), 3)
    return [f'crossing {c.straight_speed:.2f} m/s (cap {c.max_vx:.2f}), turns '
            f'{c.max_wz:.2f} rad/s, while blocked {c.planner_max_wz:.2f} rad/s']


def apply_exec(ep, factor: float):
    """Return ExecParams with the sidestep, module turns and flat walking scaled (a copy)."""
    f = clamp(factor)
    if f == 1.0:
        return ep
    # Turn never asks less than min_ang (the robot's 0.2 rad/s floor): scale what it really
    # asks, max(rate, min_ang), or x1.3 of 0.15 (0.195) would still run at 0.2 (18 Nov review).
    tu = ep.steps.turn_uneven
    walk = replace(ep.steps.walk, speed=round(ep.steps.walk.speed * f, 3))
    steps = replace(ep.steps, walk=walk,
                    turn_uneven=replace(tu, rate=round(max(tu.rate, tu.min_ang) * f, 3)))
    side = replace(ep.side, speed=round(ep.side.speed * f, 3))
    return replace(ep, steps=steps, side=side)


def describe_exec(ep) -> str:
    tu = ep.steps.turn_uneven
    return (f'sidestep {ep.side.speed:.2f} m/s, module turns '
            f'{max(tu.rate, tu.min_ang):.2f} rad/s, flat walk {ep.steps.walk.speed:.2f} m/s')
