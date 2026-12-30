"""Pretend-robot checks of the course runner's decisions (lite3_course.executive; no ROS).

Usage: python3 executive_fake_check.py [-v]
A kinematic robot walks made-up courses. A fake step detector reports edges in a 30 cm strip
ahead (like lite3_step_detector, seen 0.45-2.0 m ahead), and a
handed-over routine is pretended to succeed (the robot is moved past the obstacle). -v prints the
event log of every case.
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lite3_course.executive import (AVOID, BOX, FAILED, FINISHED, HOLD, STAIRS,  # noqa: E402
                                    STEP_DOWN, Config, Executive, Obs)

VERBOSE = '-v' in sys.argv
failures = []
DT, DET_DT = 0.05, 0.1


def expect(case, name, ok, detail=''):
    print(f'{"ok  " if ok else "FAIL"} {case}: {name}' + (f'   ({detail})' if detail else ''))
    if not ok:
        failures.append(f'{case}: {name}')


class World:
    """features: dicts with kind 'stairs' | 'step' | 'box' | 'wall' | 'unknown' | 'down', at x
    (start of the feature along +x), y_min..y_max (its extent sideways), and for 'stairs'/'step'/
    'box'/'down' a 'past' distance the routine moves the robot to (x + past)."""

    def __init__(self, features, corridor=None, blip_at=None):
        self.features = features
        self.corridor = corridor        # fixed (left, right) or None
        self.blip_at = blip_at          # time of a one-frame false 'wall'

    def detect(self, x, y, t):
        if self.blip_at is not None and abs(t - self.blip_at) < DET_DT / 2:
            return {'edges': [{'kind': 'wall', 'distance': 0.9, 'height': 0.6}]}
        edges = []
        for f in sorted(self.features, key=lambda f: f['x']):
            d = f['x'] - x
            if not 0.45 <= d <= 2.0 or not (f['y_min'] - 0.15 <= y <= f['y_max'] + 0.15):
                continue
            k = f['kind']
            if k == 'stairs':
                edges += [{'kind': 'up', 'distance': d + i * 0.2, 'height': h}
                          for i, h in enumerate((0.14, 0.12, 0.12)) if d + i * 0.2 <= 2.0]
            elif k == 'step':
                edges.append({'kind': 'up', 'distance': d, 'height': 0.10})
            elif k == 'down':
                edges.append({'kind': 'down', 'distance': d, 'height': -0.12})
            elif k == 'box':
                edges.append({'kind': 'up', 'distance': d, 'height': 0.18})
            elif k == 'wall':
                edges.append({'kind': 'wall', 'distance': d, 'height': 0.5})
            elif k == 'unknown':
                edges.append({'kind': 'unknown', 'distance': d, 'height': None})
            if k in ('wall', 'unknown'):
                break
        return {'edges': edges}


def run(case, world, cfg, yaw0=0.0, y0=0.0, t_max=80.0):
    ex = Executive(cfg)
    x, y, yaw, t = 0.0, y0, yaw0, 0.0
    det, det_t, next_det = None, -1.0, 0.0
    track, handoffs = [], []
    while t < t_max:
        if t >= next_det:
            det, det_t, next_det = world.detect(x, y, t), t, t + DET_DT
        cmd = ex.step(Obs(t, x, y, yaw, det, det_t, world.corridor))
        if cmd.handoff:
            handoffs.append((cmd.handoff, round(min(e['distance'] for e in det['edges']), 2)))
            f = min((f for f in world.features if f['x'] > x), key=lambda f: f['x'])
            x = f['x'] + f['past']                       # the routine took it across
            t += 8.0
            ex.resume(t, True, x, y, f'pretend {cmd.handoff}')
            det, next_det = None, t
            continue
        if ex.stage in (FINISHED, FAILED):
            break
        x += (cmd.vx * math.cos(yaw) - cmd.vy * math.sin(yaw)) * DT
        y += (cmd.vx * math.sin(yaw) + cmd.vy * math.cos(yaw)) * DT
        yaw += cmd.wz * DT
        track.append((t, x, y, ex.stage))
        t += DT
    if VERBOSE:
        for te, text in ex.events:
            print(f'      {te:6.2f} s  {text}')
    return ex, track, handoffs, t


# A: stairs, finish at 9 m; starts turned 4 deg.
cfg = Config(course_length=9.0)
w = World([{'kind': 'stairs', 'x': 3.0, 'y_min': -0.45, 'y_max': 0.45, 'past': 1.6}])
ex, track, hand, t = run('A', w, cfg, yaw0=math.radians(4))
expect('A', 'finished', ex.stage == FINISHED, ex.reason)
expect('A', 'stairs handed over at 0.75-1.25 m', len(hand) == 1 and hand[0][0] == STAIRS and 0.75 <= hand[0][1] <= 1.25, hand)
lat_end = ex.line_coords(track[-1][1], track[-1][2])[1]   # the line follows the 4 deg start heading
expect('A', 'back near the course line at the end', abs(lat_end) < 0.2, f'lat {lat_end:+.2f}')
print(f'      A took {t:.1f} s (incl. 8 s pretend stairs)')

# B: unknown right ahead that never clears -> HOLD, then FAILED.
w = World([{'kind': 'unknown', 'x': 1.0, 'y_min': -2, 'y_max': 2}])
ex, track, hand, t = run('B', w, Config())
expect('B', 'held, then failed', ex.stage == FAILED and any(s == HOLD for *_, s in track), ex.reason)
expect('B', 'never walked into the unknown', max(px for _, px, _, _ in track) < 0.6)

# C: the wedge box (18 cm rim) -> handed over as 'box'.
w = World([{'kind': 'box', 'x': 2.5, 'y_min': -0.6, 'y_max': 0.6, 'past': 1.5}])
ex, track, hand, t = run('C', w, Config(course_length=5.0))
expect('C', 'box handed over', hand and hand[0][0] == BOX, hand)
expect('C', 'finished', ex.stage == FINISHED, ex.reason)

# D: a pillar (wall 0.5 m wide) with open floor beside it -> AVOID, pass, finish.
w = World([{'kind': 'wall', 'x': 2.5, 'y_min': -0.25, 'y_max': 0.25}])
ex, track, hand, t = run('D', w, Config(course_length=5.0))
expect('D', 'avoided and finished', ex.stage == FINISHED and any(s == AVOID for *_, s in track), ex.reason)
past = [abs(py) for _, px, py, _ in track if 2.4 < px < 2.8]
expect('D', 'passed beside the pillar (>= 0.25 + 0.20 m)', past and min(past) >= 0.45, f'min |y| {min(past):.2f}' if past else '')

# E: a wall right across, corridor walls 0.3 m either side -> FAILED, not stuck.
w = World([{'kind': 'wall', 'x': 2.0, 'y_min': -3, 'y_max': 3}], corridor=(0.3, -0.3))
ex, track, hand, t = run('E', w, Config(course_length=5.0))
expect('E', 'failed: no way round', ex.stage == FAILED and 'no room' in ex.reason, ex.reason)

# F: one false 'wall' frame on open floor doesn't start AVOID (consensus of 3).
w = World([], blip_at=2.0)
ex, track, hand, t = run('F', w, Config(course_length=3.0))
expect('F', 'no AVOID from a one-frame blip', ex.stage == FINISHED and not any(s == AVOID for *_, s in track))

# G: a step down -> handed over as step_down.
w = World([{'kind': 'down', 'x': 2.0, 'y_min': -1, 'y_max': 1, 'past': 0.6}])
ex, track, hand, t = run('G', w, Config(course_length=4.0))
expect('G', 'step down handed over', hand and hand[0][0] == STEP_DOWN, hand)

# I: the obstacle first seen too close (robot placed 0.6 m from stairs) -> HOLD, not a blind handoff.
w = World([{'kind': 'stairs', 'x': 0.6, 'y_min': -0.5, 'y_max': 0.5, 'past': 1.6}])
ex, track, hand, t = run('I', w, Config(course_length=3.0), t_max=10)
expect('I', 'no handoff when first seen at 0.6 m', not hand and ex.stage in (HOLD, FAILED), f'{ex.stage}: {ex.reason}')

print()
if failures:
    print(f'FAILED: {len(failures)}: {failures}')
    sys.exit(1)
print('ALL PASSED')
