"""Shared types used by every module. No ROS imports."""

from dataclasses import dataclass
from enum import Enum
import math


class TerrainClass:
    """Integer labels stored in the classified grid."""

    UNKNOWN = -1
    FLAT = 0
    UNEVEN = 1
    OBSTACLE = 2

    NAMES = {-1: 'unknown', 0: 'flat', 1: 'uneven', 2: 'obstacle'}


class State(str, Enum):
    """States of the uneven terrain supervisor."""

    FLAT = 'FLAT'
    APPROACH = 'APPROACH'
    SWITCH_TO_RUGGED = 'SWITCH_TO_RUGGED'
    CROSSING = 'CROSSING'
    EXIT_CONFIRM = 'EXIT_CONFIRM'
    SWITCH_TO_FLAT = 'SWITCH_TO_FLAT'
    RUGGED_HOLD = 'RUGGED_HOLD'          # rugged gait kept between modules (keep_rugged)
    ABORTED = 'ABORTED'


GAIT_FLAT = 'flat'
GAIT_RUGGED = 'rugged'

# Order used everywhere for the four feet.
FOOT_NAMES = ('FL', 'FR', 'HL', 'HR')

FOOT_FLAT = 'flat'
FOOT_UNEVEN = 'uneven'
FOOT_OBSTACLE = 'obstacle'
FOOT_UNKNOWN = 'unknown'
FOOT_ROUGH = 'rough'          # on uneven ground judged too high (not stairs)


@dataclass(frozen=True)
class Cmd:
    """Body velocity command in the base_link frame (same as geometry_msgs/Twist)."""

    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0

    @staticmethod
    def zero() -> 'Cmd':
        return Cmd(0.0, 0.0, 0.0)

    def is_zero(self, eps: float = 1e-6) -> bool:
        return abs(self.vx) < eps and abs(self.vy) < eps and abs(self.wz) < eps

    def linear_speed(self) -> float:
        return math.hypot(self.vx, self.vy)

    def clamped(self, max_vx: float, max_vy: float, max_wz: float) -> 'Cmd':
        """Clamp each axis independently. Non-finite values become zero."""
        def clip(v, lim):
            if not math.isfinite(v):
                return 0.0
            return max(-lim, min(lim, v))
        return Cmd(clip(self.vx, max_vx), clip(self.vy, max_vy), clip(self.wz, max_wz))

    def as_tuple(self):
        return (self.vx, self.vy, self.wz)

    def __str__(self) -> str:
        return f'(vx={self.vx:+.3f}, vy={self.vy:+.3f}, wz={self.wz:+.3f})'
