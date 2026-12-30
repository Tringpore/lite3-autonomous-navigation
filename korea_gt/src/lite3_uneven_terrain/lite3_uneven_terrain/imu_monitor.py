"""Sliding-window statistics on body roll, pitch and angular rate."""

from collections import deque
from dataclasses import dataclass
import math
from typing import Optional

import numpy as np


@dataclass
class ImuStats:
    n: int
    mean_roll_deg: float
    mean_pitch_deg: float
    std_roll_deg: float
    std_pitch_deg: float
    max_rate_dps: float
    last_t: float
    # RMS of the roll and pitch rates (yaw left out: turning on the spot is not
    # the body rocking). None when built by hand without it.
    rp_rate_rms_dps: Optional[float] = None

    def level(self, mean_tol_deg: float, std_tol_deg: float) -> bool:
        return (abs(self.mean_roll_deg) <= mean_tol_deg
                and abs(self.mean_pitch_deg) <= mean_tol_deg
                and self.std_roll_deg <= std_tol_deg
                and self.std_pitch_deg <= std_tol_deg)

    def settle_rate(self) -> float:
        """Body rate used for the gait settle check (dps)."""
        return self.rp_rate_rms_dps if self.rp_rate_rms_dps is not None else self.max_rate_dps

    def describe(self) -> str:
        return (f'n={self.n} roll={self.mean_roll_deg:+.2f}+-{self.std_roll_deg:.2f}deg '
                f'pitch={self.mean_pitch_deg:+.2f}+-{self.std_pitch_deg:.2f}deg '
                f'max_rate={self.max_rate_dps:.1f}dps')


class ImuMonitor:

    def __init__(self, max_window: float = 3.0, rate_units: str = 'rad'):
        if rate_units not in ('rad', 'deg'):
            raise ValueError(f"rate_units must be 'rad' or 'deg', got {rate_units!r}")
        self.max_window = max_window
        # manual_1 bag (6 Nov): /imu/data angular_velocity is rad/s (a 1.0 rad/s
        # reading while the yaw turned 57 deg/s).
        self.rate_units = rate_units
        self._buf = deque()      # (t, roll, pitch, rate_dps, roll/pitch rate_dps)

    def add(self, t: float, roll: float, pitch: float, wx: float = 0.0,
            wy: float = 0.0, wz: float = 0.0):
        k = 1.0 if self.rate_units == 'deg' else math.degrees(1.0)
        rate = math.sqrt(wx * wx + wy * wy + wz * wz) * k
        rp = math.hypot(wx, wy) * k
        self._buf.append((t, roll, pitch, rate, rp))
        while self._buf and self._buf[0][0] < t - self.max_window:
            self._buf.popleft()

    def last_time(self) -> Optional[float]:
        return self._buf[-1][0] if self._buf else None

    def stats(self, now: float, window: float) -> Optional[ImuStats]:
        rows = [r for r in self._buf if r[0] >= now - window]
        if not rows:
            return None
        a = np.array(rows)
        roll = np.degrees(a[:, 1])
        pitch = np.degrees(a[:, 2])
        return ImuStats(n=len(rows),
                        mean_roll_deg=float(roll.mean()),
                        mean_pitch_deg=float(pitch.mean()),
                        std_roll_deg=float(roll.std()),
                        std_pitch_deg=float(pitch.std()),
                        max_rate_dps=float(a[:, 3].max()),
                        last_t=float(a[-1, 0]),
                        rp_rate_rms_dps=float(np.sqrt(np.mean(a[:, 4] ** 2))))

    def clear(self):
        self._buf.clear()
