import math

from lite3_uneven_terrain.imu_monitor import ImuMonitor
import pytest


def test_empty_returns_none():
    assert ImuMonitor().stats(1.0, 1.0) is None


def test_window_statistics():
    m = ImuMonitor(max_window=5.0)
    for i in range(20):
        m.add(i * 0.05, math.radians(1.0), math.radians(-2.0), 0.0, 0.0, math.radians(10))
    s = m.stats(0.95, 1.0)
    assert s.n == 20
    assert s.mean_roll_deg == pytest.approx(1.0)
    assert s.mean_pitch_deg == pytest.approx(-2.0)
    assert s.std_roll_deg == pytest.approx(0.0, abs=1e-9)
    assert s.max_rate_dps == pytest.approx(10.0)
    assert s.level(3.0, 1.0)
    assert not s.level(1.5, 1.0)


def test_old_samples_pruned_and_window_respected():
    m = ImuMonitor(max_window=1.0)
    m.add(0.0, math.radians(20), 0.0)
    for i in range(10):
        m.add(2.0 + i * 0.1, 0.0, 0.0)
    s = m.stats(2.9, 1.0)
    assert s.n == 10 and s.mean_roll_deg == pytest.approx(0.0)


def test_oscillation_fails_std_tolerance():
    m = ImuMonitor()
    for i in range(30):
        m.add(i * 0.04, math.radians(4.0 * (-1) ** i), 0.0)
    s = m.stats(1.2, 1.2)
    assert abs(s.mean_roll_deg) < 0.5        # mean looks level...
    assert not s.level(3.0, 1.5)             # ...but the body is rocking
