"""Synthetic checks of lite3_course.geometry (no robot, no ROS; numpy only).

Usage: python3 geometry_check.py
Projects pixels onto the floor with a known camera pose and merges noisy sightings into zones.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lite3_course.geometry import ZoneMemory, ground_point, pixel_ray, quat_to_R  # noqa: E402

failures = []


def expect(name, ok, detail=''):
    print(f'{"ok  " if ok else "FAIL"} {name}' + (f'   ({detail})' if detail else ''))
    if not ok:
        failures.append(name)


# 1. Floor projection: camera 0.43 m up, pitched 20 deg down, looking along +x (like the Gemini 335
# on the robot: base_link 0.345 m up + 0.074 m mount), K like a 640x480 colour stream.
K = [[600.0, 0, 320.0], [0, 600.0, 240.0], [0, 0, 1]]
pitch = math.radians(20)
# optical frame (z fwd, x right, y down) -> world (x fwd, y left, z up), then pitch nose-down
R_opt = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
R_pitch = np.array([[math.cos(pitch), 0, math.sin(pitch)], [0, 1, 0], [-math.sin(pitch), 0, math.cos(pitch)]])
R_wc = R_pitch @ R_opt
t_wc = np.array([0.0, 0.0, 0.43])
p = ground_point(pixel_ray(320, 240, K), R_wc, t_wc, 0.0)
want = 0.43 / math.tan(pitch)
expect('image centre hits the floor 1.18 m ahead', p is not None and abs(p[0] - want) < 0.01 and abs(p[1]) < 1e-6,
       None if p is None else p.round(3).tolist())
p = ground_point(pixel_ray(320, 10, K), R_wc, t_wc, 0.0)
expect('pixel above the horizon: no floor point', p is None)
p_left = ground_point(pixel_ray(100, 400, K), R_wc, t_wc, 0.0)
expect('left of the image = +y (left) on the floor', p_left is not None and p_left[1] > 0.1)
q = (0.0, math.sin(pitch / 2), 0.0, math.cos(pitch / 2))          # quaternion for +20 deg about y
expect('quat_to_R matches', np.allclose(quat_to_R(*q), R_pitch, atol=1e-9))

# 2. Zone memory: noisy sightings of 2 things + 2 one-off false sightings
rng = np.random.default_rng(3)
mem = ZoneMemory(merge_radius=0.6, min_hits=5)
for i in range(20):
    mem.add(2.0 + rng.normal(0, 0.08), 0.3 + rng.normal(0, 0.08), i * 0.1)
    if i % 2 == 0:
        mem.add(4.0 + rng.normal(0, 0.08), -0.5 + rng.normal(0, 0.08), i * 0.1)
mem.add(3.0, 1.5, 0.5)
mem.add(6.0, 0.0, 0.7)
conf = mem.confirmed()
expect('two zones confirmed, one-offs not', len(conf) == 2 and len(mem.zones) == 4,
       [(round(z.x, 2), round(z.y, 2), z.hits) for z in mem.zones])
if conf:
    z = min(conf, key=lambda z: z.x)
    expect('zone centre within 5 cm', math.hypot(z.x - 2.0, z.y - 0.3) < 0.05, (round(z.x, 3), round(z.y, 3)))
    expect('zone radius sensible', 0.3 <= z.radius <= 0.45, round(z.radius, 3))

print()
if failures:
    print(f'FAILED: {len(failures)}: {failures}')
    sys.exit(1)
print('ALL PASSED')
