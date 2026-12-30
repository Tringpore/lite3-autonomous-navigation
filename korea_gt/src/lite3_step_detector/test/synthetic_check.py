"""Synthetic checks of the step detector (no robot, no bags).

Usage (after `source ~/korea_gt/install/setup.bash`):  python3 synthetic_check.py
Prints each case and FAILs loudly if a result is off. The last case round-trips a map through the
mapper's GridMap message and the detector node's decoder.
"""
import math
import sys

import numpy as np

from lite3_step_detector.detector import DOWN, DROP, UNKNOWN, UP, WALL, describe, detect

RES = 0.04
N = 150
failures = []


def world_grid(fn, origin=(-75, -75), noise=0.01, holes=0.05, seed=0):
    """Height map from fn(x, y) over a 6 x 6 m window, with noise and random unknown cells."""
    rng = np.random.default_rng(seed)
    ix, iy = np.meshgrid(np.arange(N), np.arange(N), indexing='ij')
    x, y = (ix + origin[0] + 0.5) * RES, (iy + origin[1] + 0.5) * RES
    h = fn(x, y) + rng.normal(0, noise, x.shape)
    h[rng.random(x.shape) < holes] = np.nan
    return h, origin


def check(name, det, expect):
    """expect: list of (kind, distance, height) with tolerances 4 cm / 2 cm."""
    print(f'{name:38s} {describe(det)}')
    got = [(e.kind, e.distance, e.height) for e in det.edges]
    for i, (kind, dist, hgt) in enumerate(expect):
        if i >= len(got):
            failures.append(f'{name}: missing edge {i} ({kind})')
            continue
        k, d, h = got[i]
        if k != kind or abs(d - dist) > 0.04 or (hgt is not None and abs(h - hgt) > 0.02):
            failures.append(f'{name}: edge {i} is {k} {d:.2f} m {h:+.3f}, expected {kind} {dist} m {hgt}')


def stairs(edges, rises, base=0.0, yaw_deg=0.0):
    """Steps up at x = edges (on the line y = 0), turned by yaw_deg about the point (edges[0], 0)."""
    t = math.radians(yaw_deg)

    def fn(x, y):
        # distance along the stairs' own forward axis, measured from the first edge
        u = (x - edges[0]) * math.cos(t) + y * math.sin(t) + edges[0]
        h = np.full(x.shape, base)
        for e, r in zip(edges, rises):
            h = h + np.where(u >= e, r, 0.0)
        return h
    return fn


# 1. Stairs like the lab's (from still_01): 14 / 12 / 12 cm risers, 20 cm treads, square-on.
h, o = world_grid(stairs([0.6, 0.8, 1.0], [0.14, 0.12, 0.12]))
det = detect(h, o, RES, (0, 0, 0))
check('stairs, square-on', det, [(UP, 0.60, 0.14), (UP, 0.80, 0.12), (UP, 1.00, 0.12)])
if not (abs(det.yaw_to_square_deg) < 3):
    failures.append(f'square stairs: yaw_to_square {det.yaw_to_square_deg:.1f}, expected about 0')

# 2. Same stairs turned 10 deg (edges nearer on the robot's left): to face them squarely the
#    robot must turn about +10 deg (left).
h, o = world_grid(stairs([0.6, 0.8, 1.0], [0.14, 0.12, 0.12], yaw_deg=10))
det = detect(h, o, RES, (0, 0, 0))
check('stairs, turned 10 deg', det, [(UP, 0.60, 0.14)])
if not (abs(det.yaw_to_square_deg - 10) < 3):
    failures.append(f'turned stairs: yaw_to_square {det.yaw_to_square_deg:.1f}, expected about +10')

# 3. Robot pose not at the origin, facing +y, with the stairs ahead of it.
h, o = world_grid(lambda x, y: stairs([1.6], [0.15])(y, x))     # edge at y = 1.6
check('robot at (0.5, 1.0) facing +y', detect(h, o, RES, (0.5, 1.0, math.pi / 2)), [(UP, 0.60, 0.15)])

# 4. At the top, looking down: level ground to 0.5 m, a hidden strip, then the next tread 12 cm
#    lower (0.66-0.80 m), then nothing visible.
def top(x, y):
    h = np.where(x < 0.5, 0.36, 0.24)
    h[(x >= 0.5) & (x < 0.66)] = np.nan   # hidden behind the edge
    h[x >= 0.80] = np.nan                  # the further steps are out of sight
    return h
h, o = world_grid(top)
check('top of stairs, looking down', detect(h, o, RES, (0, 0, 0)), [(DOWN, 0.50, -0.12), (UNKNOWN, 0.80, None)])

# 5. A 40 cm box: a wall, not a step.
h, o = world_grid(lambda x, y: np.where(x >= 0.9, 0.40, 0.0))
check('40 cm box', detect(h, o, RES, (0, 0, 0)), [(WALL, 0.90, 0.40)])

# 5b. Stairs turned -15 deg with a tall side frame at y = -0.3 m (like the lab stairs' rails):
#     the frame must not spoil the angle.
def framed(x, y):
    h = stairs([0.6, 0.8, 1.0], [0.14, 0.12, 0.12], yaw_deg=-15)(x, y)
    h[(y < -0.28) & (y > -0.36) & (x > 0.5)] = 0.6
    return h
h, o = world_grid(framed)
det = detect(h, o, RES, (0, 0, 0))
check('turned -15 deg, side frame', det, [(UP, 0.60, 0.14)])
if not (abs(det.yaw_to_square_deg + 15) < 4):
    failures.append(f'framed stairs: yaw_to_square {det.yaw_to_square_deg:.1f}, expected about -15')

# 5c. Real-sized stairs (95 cm wide, side frames), robot 0.6 m from the first riser but TURNED.
#     Distances must be measured square to the stairs (0.6 / 0.8 / 1.0 m), heights must stay
#     14 / 12 / 12 cm, and the robot must be told to turn back (minus its own turn).
def lab_stairs(x, y):
    h = np.where(x >= 0.6, 0.14, 0.0) + np.where(x >= 0.8, 0.12, 0.0) + np.where(x >= 1.0, 0.12, 0.0)
    h = np.where(np.abs(y) <= 0.475, h, 0.0)                     # floor beside the stairs
    h[(np.abs(y) > 0.475) & (np.abs(y) < 0.52) & (x > 0.55) & (x < 1.25)] = 0.6   # side frames
    return h
h, o = world_grid(lab_stairs)
for turn in (15, -15, 25):
    det = detect(h, o, RES, (0, 0, math.radians(turn)))
    check(f'lab stairs, robot turned {turn:+d} deg', det, [(UP, 0.60, 0.14), (UP, 0.80, 0.12), (UP, 1.00, 0.12)])
    if not (abs(det.yaw_to_square_deg + turn) < 4):
        failures.append(f'turned {turn}: yaw_to_square {det.yaw_to_square_deg:.1f}, expected about {-turn}')

# 5d. Hidden steps (robot height known: base 0.345 m above the ground it stands on).
#   On the floor, the first step is inside the blind zone; only tread 1+ is visible from 0.62 m.
h, o = world_grid(lambda x, y: np.where(x < 0.62, np.nan, stairs([0.5, 0.7], [0.14, 0.12])(x, y)))
check('first step hidden in the blind zone', detect(h, o, RES, (0, 0, 0, 0.345)), [(UP, 0.25, 0.14), (UP, 0.70, 0.12)])
#   On top of the stairs (ground 0.38), the edge and the step below are hidden; the floor is seen from 0.8 m.
h, o = world_grid(lambda x, y: np.where(x < 0.8, np.nan, 0.0))
check('on top, edge hidden, floor seen from 0.8 m', detect(h, o, RES, (0, 0, 0, 0.38 + 0.345)), [(DROP, 0.25, -0.38)])
#   Nothing seen closer than 0.9 m and no body height given: 'unknown' right in front, not 'flat'.
check('no body height, nothing seen before 0.9 m', detect(h, o, RES, (0, 0, 0)), [(UNKNOWN, 0.25, None)])
#   Normal stairs with the body height given: no extra edge.
h, o = world_grid(stairs([0.6, 0.8, 1.0], [0.14, 0.12, 0.12]))
check('stairs + correct body height', detect(h, o, RES, (0, 0, 0, 0.345)), [(UP, 0.60, 0.14), (UP, 0.80, 0.12), (UP, 1.00, 0.12)])

# 6. Flat floor that stops being visible at 1.2 m: must report 'unknown', never 'flat'.
h, o = world_grid(lambda x, y: np.where(x < 1.2, 0.0, np.nan))
check('floor, blind beyond 1.2 m', detect(h, o, RES, (0, 0, 0)), [(UNKNOWN, 1.20, None)])

# 7. A gentle 10 deg ramp: no step edges at all.
h, o = world_grid(lambda x, y: np.where(x > 0.5, (x - 0.5) * math.tan(math.radians(10)), 0.0), noise=0.005)
det = detect(h, o, RES, (0, 0, 0))
print(f"{'10 deg ramp':38s} {describe(det)}")
if any(e.kind != UNKNOWN for e in det.edges):
    failures.append('ramp: reported a step on a smooth 10 deg ramp')

# 8. Round trip through the mapper's GridMap message and the node's decoder.
try:
    sys.path.insert(0, '')
    from lite3_elevation_mapper.grid import ElevationGrid
    from lite3_elevation_mapper.node import grid_to_msg
    from lite3_step_detector.node import msg_to_grid
    from builtin_interfaces.msg import Time as TimeMsg
    g = ElevationGrid(6.0, RES)
    g.recenter(0.37, -0.21)
    rng = np.random.default_rng(1)
    pts = np.c_[rng.uniform(-2.5, 2.9, 40000), rng.uniform(-3, 2.6, 40000), np.zeros(40000)]
    pts[:, 2] = stairs([0.6, 0.8, 1.0], [0.14, 0.12, 0.12])(pts[:, 0], pts[:, 1])
    g.integrate(pts, np.full(len(pts), 1e-4))
    h2, o2, r2 = msg_to_grid(grid_to_msg(g, 'odom', TimeMsg()))
    same = np.array_equal(np.isnan(h2), np.isnan(g.height)) and np.allclose(
        np.nan_to_num(h2), np.nan_to_num(g.height))
    print(f"{'GridMap round trip':38s} origin {tuple(g.origin)} -> {o2}, arrays equal: {same}")
    if tuple(o2) != tuple(int(v) for v in g.origin) or not same or r2 != g.res:
        failures.append('GridMap round trip changed the map')
    check('  ... detector on the decoded map', detect(h2, o2, r2, (0, 0, 0)),
          [(UP, 0.60, 0.14), (UP, 0.80, 0.12), (UP, 1.00, 0.12)])
except ImportError as e:
    print('GridMap round trip skipped (source ~/korea_gt/install/setup.bash first):', e)

print('\nALL PASSED' if not failures else '\nFAILED:\n  ' + '\n  '.join(failures))
sys.exit(1 if failures else 0)
