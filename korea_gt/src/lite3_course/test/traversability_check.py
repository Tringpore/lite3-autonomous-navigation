"""Synthetic checks of lite3_course.traversability (no robot, no ROS).

Usage: python3 traversability_check.py   (from this folder, or with ~/korea_gt sourced)
FAILs loudly if a result is off.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lite3_course.traversability import (BLOCKED, FREE, STEP, UNKNOWN, classify,  # noqa: E402
                                         corridor, cost_grid, obstacle_points, summary)

RES, N, ORIGIN = 0.04, 150, (-75, -75)      # 6 x 6 m around (0, 0), like the mapper
failures = []


def grid(fn, noise=0.008, holes=0.03, seed=0):
    rng = np.random.default_rng(seed)
    ix, iy = np.meshgrid(np.arange(N), np.arange(N), indexing='ij')
    x, y = (ix + ORIGIN[0] + 0.5) * RES, (iy + ORIGIN[1] + 0.5) * RES
    h = fn(x, y) + rng.normal(0, noise, x.shape)
    h[rng.random(x.shape) < holes] = np.nan
    return h, x, y


def cls_at(cls, x, y):
    return int(cls[int(math.floor(x / RES)) - ORIGIN[0], int(math.floor(y / RES)) - ORIGIN[1]])


def expect(name, ok, detail=''):
    print(f'{"ok  " if ok else "FAIL"} {name}' + (f'   ({detail})' if detail else ''))
    if not ok:
        failures.append(name)


# 1. Flat floor (with noise and holes): free, apart from the holes.
h, x, y = grid(lambda x, y: np.zeros_like(x))
cls, _ = classify(h, RES)
s = summary(cls)
expect('flat floor is free', s['free'] > 0.9 and s['step'] + s['blocked'] < 0.01, s)

# 2. The lab stairs: 14 / 12 / 12 cm risers 20 cm apart starting 1 m ahead.
def stairs(x, y):
    return 0.14 * (x >= 1.0) + 0.12 * (x >= 1.2) + 0.12 * (x >= 1.4)
h, x, y = grid(stairs)
cls, size = classify(h, RES)
expect('riser 1 is STEP', cls_at(cls, 1.0, 0.0) == STEP or cls_at(cls, 0.98, 0.0) == STEP)
expect('treads are free', cls_at(cls, 1.1, 0.1) == FREE and cls_at(cls, 1.3, -0.1) == FREE,
       f'{cls_at(cls, 1.1, 0.1)}, {cls_at(cls, 1.3, -0.1)}')
expect('floor before the stairs is free', cls_at(cls, 0.5, 0.0) == FREE)
expect('no BLOCKED on the stairs', not (cls[(x > 0.8) & (x < 1.6)] == BLOCKED).any())

# 3. The wedge box rim: one 18 cm step = more than H-Step's 15 cm.
h, x, y = grid(lambda x, y: 0.18 * (x >= 1.0))
cls, size = classify(h, RES)
expect('18 cm rim is BLOCKED', cls_at(cls, 1.0, 0.0) == BLOCKED or cls_at(cls, 0.98, 0.0) == BLOCKED,
       f'size {np.nanmax(size):.3f}')

# 4. Ramps: 20 deg is walkable, 35 deg is not.
for deg, want in ((20, FREE), (35, BLOCKED)):
    k = math.tan(math.radians(deg))
    h, x, y = grid(lambda x, y: np.clip(x - 0.5, 0, 1.0) * k)
    cls, _ = classify(h, RES)
    got = cls_at(cls, 1.0, 0.0)
    expect(f'{deg} deg ramp is {"free" if want == FREE else "blocked"}', got == want, f'got {got}')

# 5. A wall: 0.5 m tall, 2 m ahead.
h, x, y = grid(lambda x, y: 0.5 * (x >= 2.0))
cls, _ = classify(h, RES)
expect('wall is BLOCKED', cls_at(cls, 2.0, 0.0) == BLOCKED or cls_at(cls, 1.98, 0.0) == BLOCKED)

# 6. Uncertain cells are UNKNOWN.
h, x, y = grid(lambda x, y: np.zeros_like(x), holes=0.0)
std = np.full(h.shape, 0.005)
std[x > 2.0] = 0.05
cls, _ = classify(h, RES, std=std)
expect('stale cells are unknown', cls_at(cls, 2.5, 0.0) == UNKNOWN and cls_at(cls, 1.0, 0.0) == FREE)

# 7. Corridor between two walls, 0.5 m left and 0.7 m right of the robot.
h, x, y = grid(lambda x, y: 0.6 * ((y >= 0.5) | (y <= -0.7)), holes=0.0)
cls, _ = classify(h, RES)
left, right = corridor(cls, ORIGIN, RES, (0.0, 0.0, 0.0))
expect('corridor walls found', left is not None and right is not None and
       0.38 <= left <= 0.56 and -0.76 <= right <= -0.58, f'left {left}, right {right}')
left, right = corridor(cls, ORIGIN, RES, (0.0, 0.0, math.pi))   # facing -x: the walls swap sides
expect('corridor facing the other way swaps the walls', left is not None and right is not None and
       0.58 <= left <= 0.76 and -0.56 <= right <= -0.38, f'left {left}, right {right}')
h, x, y = grid(lambda x, y: np.zeros_like(x), holes=0.0)
cls, _ = classify(h, RES)
left, right = corridor(cls, ORIGIN, RES, (0.0, 0.0, 0.0))
expect('open floor: no corridor walls', left is None and right is None, f'{left}, {right}')

# 8. Costs and obstacle points.
cost = cost_grid(np.array([[FREE, STEP], [BLOCKED, UNKNOWN]], np.uint8))
expect('cost grid values', cost.tolist() == [[0, 100], [100, -1]], cost.tolist())
pts = obstacle_points(np.array([[FREE, BLOCKED]], np.uint8), (10, 20), 0.04, z=0.3)
expect('obstacle point at cell centre', pts.shape == (1, 3) and np.allclose(pts[0], (0.42, 0.86, 0.3)),
       pts.tolist())

print()
if failures:
    print(f'FAILED: {len(failures)}: {failures}')
    sys.exit(1)
print('ALL PASSED')
