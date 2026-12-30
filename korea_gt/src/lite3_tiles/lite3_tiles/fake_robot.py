"""
A fake Lite3 for testing the routines on the laptop (no ROS).

Numbers from the 6 Nov bags:

- it follows velocity commands with a lag (time constant `lag`, ~0.3 s), and ignores commands
  under the gait's deadband (0.05 m/s, 0.2 rad/s: Robot 3 obeyed those on 29 Oct);
- after a stop it walks on (odometry after a stop at 0.15 m/s: ~2 cm in the flat gait on flat
  floor, ladder_1; 8-16 cm in the rugged gait on the modules, ladder_4/5/6): the lag plus
  `stop_carry` (extra metres per m/s at the stop; 0.15 = flat gait, ~0.8 = rugged);
- it drifts sideways a little while walking (`drift`, m/s, random walk), and its heading
  wanders (`yaw_noise`);
- slips: schedule(t, yaw_deg, roll_dps) swings the body by yaw_deg over 0.15 s with large
  body rates, then rocks briefly (ladder_6: 27 deg the wrong way, 200 / 143 dps);
- body rates are reported like the IMU (deg/s, absolute values), heading like the IMU
  orientation (map frame here; the executor maps IMU yaw to map yaw with a fixed offset).
"""

from dataclasses import dataclass, field
import math
import random
from typing import List, Tuple

from .routines import Cmd, Obs


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


@dataclass
class FakeRobot:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    lag: float = 0.3
    min_lin: float = 0.05
    min_ang: float = 0.2
    stop_carry: float = 0.15         # m per m/s carried on after the command drops to zero
    drift: float = 0.01              # m/s sideways random walk while walking
    yaw_noise: float = 0.3           # deg/s random heading wander while walking
    seed: int = 0
    t: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    carry: float = 0.0               # metres still to walk on after a stop
    slips: List[Tuple[float, float, float]] = field(default_factory=list)
    _rates: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    _drift_v: float = 0.0

    def __post_init__(self):
        self.rng = random.Random(self.seed)

    def schedule_slip(self, t: float, yaw_deg: float, roll_dps: float = 150.0):
        self.slips.append((t, yaw_deg, roll_dps))

    def obs(self) -> Obs:
        return Obs(t=self.t, x=self.x, y=self.y, yaw=self.yaw, rates_dps=self._rates)

    def step(self, cmd: Cmd, dt: float = 0.05):
        tx = cmd.vx if abs(cmd.vx) >= self.min_lin else 0.0
        ty = cmd.vy if abs(cmd.vy) >= self.min_lin else 0.0
        tw = cmd.wz if abs(cmd.wz) >= self.min_ang else 0.0
        was_walking = abs(self.vx) > 0.05
        k = min(1.0, dt / self.lag)
        self.vx += k * (tx - self.vx)
        self.vy += k * (ty - self.vy)
        self.wz += k * (tw - self.wz)
        if was_walking and tx == 0.0 and self.carry == 0.0:
            self.carry = self.stop_carry * abs(self.vx) * math.copysign(1.0, self.vx)
        extra = 0.0
        if self.carry != 0.0:
            step = math.copysign(min(abs(self.carry), 0.15 * dt), self.carry)
            extra, self.carry = step, self.carry - step
            if abs(self.carry) < 1e-4:
                self.carry = 0.0
        if tx != 0.0:
            self.carry = 0.0
        walking = abs(self.vx) + abs(self.vy) > 0.02 or abs(self.wz) > 0.05
        if walking:
            self._drift_v += self.rng.gauss(0.0, self.drift) * math.sqrt(dt)
            self._drift_v = max(-0.03, min(0.03, self._drift_v))
        dyaw = self.wz * dt
        if walking:
            dyaw += math.radians(self.rng.gauss(0.0, self.yaw_noise)) * math.sqrt(dt)
        roll_rate = 30.0 if walking else 0.5
        for (ts, deg, rdps) in self.slips:
            if ts <= self.t < ts + 0.15:
                dyaw += math.radians(deg) * dt / 0.15
                roll_rate = rdps
            elif ts + 0.15 <= self.t < ts + 1.2:
                roll_rate = 40.0
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        fx = (self.vx * dt + extra)
        fy = (self.vy + (self._drift_v if walking else 0.0)) * dt
        self.x += c * fx - s * fy
        self.y += s * fx + c * fy
        self.yaw = wrap(self.yaw + dyaw)
        self._rates = (roll_rate, roll_rate * 0.6, abs(math.degrees(dyaw / dt)))
        self.t += dt
