"""The odometry latch ('keeps jumping') lets go once the odometry is steady again (17 Nov)."""

from lite3_uneven_terrain.geometry import make_transform
from lite3_uneven_terrain.params import Params
from lite3_uneven_terrain.pipeline import UnevenTerrainPipeline
import numpy as np


def feed(pipe, t, x, y):
    pipe.update_base_pose(t, make_transform(np.eye(3), [x, y, 0.0]))


def run(release_s=3.0, settle=True, steps=60):
    p = Params()
    p.safety.odom_release_s = release_s
    pipe = UnevenTerrainPipeline(p)
    t = 0.0
    for _ in range(10):                       # steady at the start
        feed(pipe, t, 0.0, 0.0)
        t += 0.1
    rng = np.random.default_rng(1)
    for _ in range(20):                       # FAST-LIO runs away: 20-60 cm jumps every update
        feed(pipe, t, float(rng.uniform(-0.6, 0.6)), float(rng.uniform(-0.6, 0.6)))
        t += 0.1
    assert pipe.odom_filter.bad, 'test setup: latched'
    for k in range(steps):                    # then steady 30 cm away (or still jumping)
        if settle:
            feed(pipe, t, 0.30 + 0.005 * (k % 3), 0.0)
        else:
            feed(pipe, t, float(rng.uniform(-0.6, 0.6)), 0.0)
        t += 0.1
    return pipe, pipe.tick(t)


def test_steady_again_carries_on_from_the_new_pose():
    pipe, res = run()
    assert not pipe.odom_filter.bad
    assert not any('keeps jumping' in i for i in res.data_issues), res.data_issues
    ev = [e for e in res.events if 'steady again' in e]
    assert ev and any(f'pose shifted by {n} cm' in ev[0] for n in (30, 31)), res.events
    assert abs(pipe.t_odom_base[0, 3] - 0.30) < 0.02


def test_still_jumping_stays_held():
    pipe, res = run(settle=False)
    assert pipe.odom_filter.bad
    assert any('keeps jumping' in i for i in res.data_issues)


def test_not_steady_long_enough_stays_held():
    pipe, res = run(steps=25)                 # 2.5 s steady, release after 3 s
    assert pipe.odom_filter.bad


def test_zero_keeps_the_old_latch():
    pipe, res = run(release_s=0.0)
    assert pipe.odom_filter.bad


def test_steady_but_far_off_stays_held():
    # C1 (17 Nov): FAST-LIO settled 7.1 m off, outside the course: still held.
    p = Params()
    pipe = UnevenTerrainPipeline(p)
    t = 0.0
    for _ in range(10):
        feed(pipe, t, 0.0, 0.0)
        t += 0.1
    rng = np.random.default_rng(2)
    for _ in range(20):
        feed(pipe, t, float(rng.uniform(-3, 3)), float(rng.uniform(-3, 3)))
        t += 0.1
    for _ in range(60):
        feed(pipe, t, 0.5, 7.0)
        t += 0.1
    res = pipe.tick(t)
    assert pipe.odom_filter.bad
    assert any('still holding' in e for e in res.events), res.events


def test_the_pipe_is_confirmed_from_1_m_ahead_before_a_floor_change():
    """22 Nov F3: the floor re-levelled 1 s into the dash, the pipe (1.0 m ahead) unconfirmed."""
    from types import SimpleNamespace
    p = Params()
    p.crossing.dash = True
    pipe = UnevenTerrainPipeline(p)

    def track(gap, wall=None, n=3):
        pipe.dash_pipe, pipe.dash_seen = None, 0
        for k in range(n):
            pipe.map_t = 100.0 + k
            pipe._dash_track(SimpleNamespace(pipe_ahead=gap, wall_ahead=wall), 0.0, 0.0, 0.0,
                             [])
        return pipe.dash_pipe
    assert track(0.95) is not None, 'within dash_confirm_reach: confirmed'
    assert track(1.10) is None, 'further: not yet'
    assert track(0.95, wall=0.38) is None, 'a wall in front: never'
    assert track(0.95, n=2) is None, 'three maps'
    p.crossing.dash_confirm_reach = 0.0
    assert track(0.95) is None and track(0.50) is not None, 'off: the wall search as before'
