"""stairs_line's straight drive (LineDrive) on a simple simulated robot. No ROS.

Run: python3 test/test_stairs_line.py   (or pytest)
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lite3_climb.stairs_line import LineDrive, parse  # noqa: E402


def drive(d, x=0.0, y=0.0, yaw=0.0, lag=0.3, drift_vy=0.0, dt=0.1, until=200.0, event=None):
    """A robot that follows the command with a first-order lag (body frame), plus a sideways drift."""
    t, vx, vy, wz = 0.0, 0.0, 0.0, 0.0
    d.start(t, x, y, yaw)
    trace = []
    while t < until:
        if event:
            x, y, yaw = event(t, x, y, yaw)
        cmd, status, why = d.step(t, x, y, yaw)
        trace.append((t, x, y, yaw, cmd))
        if status != 'run':
            return status, why, trace
        k = dt / (lag + dt)
        vx += k * (cmd[0] - vx)
        vy += k * (cmd[1] - vy)
        wz += k * (cmd[2] - wz)
        yaw += wz * dt
        x += (vx * math.cos(yaw) - (vy + drift_vy) * math.sin(yaw)) * dt
        y += (vx * math.sin(yaw) + (vy + drift_vy) * math.cos(yaw)) * dt
        t += dt
    return 'timeout', '', trace


def test_straight_to_the_tile_after():
    status, why, tr = drive(LineDrive(distance=2.04, speed=0.15))
    t, x, y, _, _ = tr[-1]
    assert status == 'done', why
    assert 2.0 <= x <= 2.1 and abs(y) < 0.01, (x, y)
    assert 13 < t < 20, t                      # 2.04 m at 0.15 m/s, the ramp and the slow end
    assert max(c[0] for *_, c in tr) <= 0.15 + 1e-9


def test_follows_the_start_heading_not_the_axes():
    yaw0 = math.radians(37)
    status, why, tr = drive(LineDrive(distance=2.04), x=1.0, y=-2.0, yaw=yaw0)
    _, x, y, _, _ = tr[-1]
    assert status == 'done', why
    assert abs(math.hypot(x - 1.0, y + 2.0) - 2.04) < 0.06
    assert abs(math.atan2(y + 2.0, x - 1.0) - yaw0) < math.radians(2)


def test_pulls_back_onto_the_line_against_a_drift():
    status, why, tr = drive(LineDrive(distance=2.04), drift_vy=0.03)
    assert status == 'done', why
    assert max(abs(y) for _, _, y, _, _ in tr) < 0.10


def test_heading_error_is_corrected():
    d = LineDrive(distance=2.04)
    d.start(0.0, 0.0, 0.0, 0.0)
    cmd, status, _ = d.step(0.5, 0.0, 0.0, math.radians(-10))
    assert status == 'run' and cmd[2] > 0


def test_stops_off_the_line():
    status, why, _ = drive(LineDrive(distance=2.04, max_off=0.35), drift_vy=0.2)
    assert status == 'stop' and 'off the line' in why, why


def test_stops_on_an_odometry_jump():
    done = []

    def jump(t, x, y, yaw):                       # once, 5 s in: FAST-LIO lost (V5: 0.85 m in 0.5 s)
        if t >= 5.0 and not done:
            done.append(t)
            return x + 0.85, y, yaw
        return x, y, yaw
    status, why, _ = drive(LineDrive(distance=2.04), event=jump)
    assert status == 'stop' and 'jumped' in why, why


def test_stops_when_stuck():
    def stuck(t, x, y, yaw):                      # a riser it cannot climb
        return min(x, 0.6), y, yaw
    status, why, tr = drive(LineDrive(distance=2.04, stall_s=12.0), event=stuck)
    assert status == 'stop' and 'progress' in why, why
    assert 15 < tr[-1][0] < 25


def test_time_limit():
    d = LineDrive(distance=2.04, speed=0.15)
    assert 50 < d.timeout < 60
    d.start(0.0, 0.0, 0.0, 0.0)
    _, status, why = d.step(d.timeout + 1, 0.0, 0.0, 0.0)
    assert status == 'stop', why


def test_fast_runs_stop_on_the_mark():
    for v in (0.4, 0.6, 1.0, 1.5):
        status, why, tr = drive(LineDrive(distance=2.0, speed=v, slow_m=max(0.25, 0.5 * v)))
        assert status == 'done', (v, why)
        assert max(c[0] for *_, c in tr) <= v + 1e-9


def test_arguments():
    a = parse([])
    assert a.gait == 'ai' and a.distance == 2.04 and a.speed == 0.15 and a.auto_first
    for bad in (['--speed', '1.6'], ['--distance', '5'], ['--gait', 'jump']):
        try:
            parse(bad)
        except SystemExit:
            continue
        raise AssertionError(bad)


if __name__ == '__main__':
    n = 0
    for k, v in list(globals().items()):
        if k.startswith('test_') and callable(v):
            v()
            n += 1
    print(f'{n} tests passed')
