"""
The simulators' odometry (odom <- world), with a FAST-LIO fault and a restart (17 Nov).

  LITE3_ODOM_FAULT=diverge@40      from t = 40 s FAST-LIO runs away (as F4: the reported pose
                                   jumps 0.15 m and 2 deg further every update, so the terrain
                                   node's filter latches); the height map is drawn with that
                                   pose too.
  LITE3_ODOM_FAULT=shift@40        at t = 40 s the reported pose jumps 0.5 m and 6 deg once and
                                   stays there (21 Nov V51: a 53 cm jump during the arc that the
                                   terrain node's filter took as a lasting shift; no latch, no
                                   restart, the map drawn off from then on).
  LITE3_FASTLIO_RESTART=0          no watchdog (the run stays held, as before the restart).

A restart (odom_watchdog's restart callable) stops the odometry for init_s (FAST-LIO starting,
its IMU init), then the new frame starts where the robot stands, facing 0, and the fault is over.
Without LITE3_ODOM_FAULT nothing changes: the odometry is the world frame, as before.
"""

import math
import os
from typing import Optional, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
Pose = Tuple[float, float, float]


def _compose(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1],
            math.atan2(math.sin(a[2] + b[2]), math.cos(a[2] + b[2])))


def _inverse(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (-(c * a[0] + s * a[1]), s * a[0] - c * a[1], -a[2])


class SimOdom:
    def __init__(self, spec: Optional[str] = None, init_s: float = 3.0,
                 step_m: float = 0.15, step_deg: float = 2.0):
        spec = os.environ.get('LITE3_ODOM_FAULT', '') if spec is None else spec
        # several faults, comma-separated (21 Nov V57: lost twice, two restarts): the i-th
        # (in time) is on from its time until the i-th restart
        self.faults = []
        for one in [x.strip() for x in spec.split(',') if x.strip()]:
            kind, _, at = one.partition('@')
            if kind not in ('diverge', 'shift'):
                raise ValueError(f'LITE3_ODOM_FAULT: unknown fault {one!r} (diverge@T, '
                                 'shift@T, comma-separated)')
            self.faults.append((float(at or 0.0), kind))
        self.faults.sort()
        self.kind, self.t_fault = ((self.faults[0][1], self.faults[0][0]) if self.faults
                                   else ('', math.inf))
        self.shifted = False
        self.shifts_done = set()
        self.F: Pose = (0.0, 0.0, 0.0)          # odom <- world
        self.init_s, self.step_m, self.step_deg = init_s, step_m, step_deg
        self.down_until: Optional[float] = None
        self.restarts = 0
        self.t = 0.0
        self.log = []

    def _active(self):
        """Return (index, kind) of the fault on now, or None."""
        on = None
        for i, (t0, kind) in enumerate(self.faults):
            if self.t >= t0 and self.restarts <= i:
                on = (i, kind)
        return on

    @property
    def faulty(self) -> bool:
        on = self._active()
        return on is not None and on[1] == 'diverge'

    def restart(self) -> str:
        """Restart FAST-LIO (the watchdog's call): down for init_s, then a new frame here."""
        self.restarts += 1
        self.down_until = self.t + self.init_s
        return f'simulated FAST-LIO restart, back in {self.init_s:.0f} s'

    def tick(self, t: float, true_pose: Pose) -> Optional[Pose]:
        """Return the pose FAST-LIO reports now (odom frame), or None while it is down."""
        self.t = t
        if self.down_until is not None:
            if t < self.down_until:
                return None
            self.down_until = None
            self.F = _inverse(true_pose)        # the new frame: the robot at the origin
            self.log.append(f'{t:7.2f} [SIM] FAST-LIO back: new frame at the robot')
        elif self._active() is not None and self._active()[1] == 'shift':
            i = self._active()[0]
            if i not in self.shifts_done:
                self.shifts_done.add(i)
                self.shifted = True
                self.F = _compose((0.5, 0.1, math.radians(6.0)), self.F)
                self.log.append(f'{t:7.2f} [SIM] FAST-LIO jumped 0.51 m, 6 deg, and stays')
        elif self.faulty:
            k = math.radians(self.step_deg)
            self.F = _compose((self.step_m, -0.4 * self.step_m, k), self.F)
        return _compose(self.F, true_pose)

    def t4(self) -> np.ndarray:
        """Return odom <- world as a 4x4 transform (z unchanged)."""
        c, s = math.cos(self.F[2]), math.sin(self.F[2])
        m = np.eye(4)
        m[:2, :2] = [[c, -s], [s, c]]
        m[0, 3], m[1, 3] = self.F[0], self.F[1]
        return m

    def points(self, pts_world: np.ndarray) -> np.ndarray:
        """Sensor points as the mapper places them (with the reported pose)."""
        if len(pts_world) == 0 or self.F == (0.0, 0.0, 0.0):
            return pts_world
        c, s = math.cos(self.F[2]), math.sin(self.F[2])
        out = pts_world.copy()
        out[:, 0] = c * pts_world[:, 0] - s * pts_world[:, 1] + self.F[0]
        out[:, 1] = s * pts_world[:, 0] + c * pts_world[:, 1] + self.F[1]
        return out

    def to_world(self, x: float, y: float) -> Tuple[float, float]:
        q = _compose(_inverse(self.F), (x, y, 0.0))
        return q[0], q[1]
