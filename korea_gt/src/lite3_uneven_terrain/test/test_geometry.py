import math

from lite3_uneven_terrain.geometry import (body_to_world_2d, foot_positions_body,
                                           make_transform, quat_to_rot, rot2, rot_to_rpy,
                                           rpy_to_rot, support_extent, wrap_angle)
import numpy as np
import pytest


@pytest.mark.parametrize('a,expected', [(0.0, 0.0), (math.pi * 3, -math.pi),
                                        (-math.pi / 2, -math.pi / 2), (2 * math.pi, 0.0)])
def test_wrap_angle(a, expected):
    assert wrap_angle(a) == pytest.approx(expected)


@pytest.mark.parametrize('rpy', [(0.1, -0.2, 0.3), (0.0, 0.0, 3.0), (-0.4, 0.3, -2.0)])
def test_rpy_quaternion_round_trip(rpy):
    r = rpy_to_rot(*rpy)
    # matrix -> quaternion (w > 0 branch is enough for these angles)
    w = math.sqrt(max(1e-12, 1 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
    q = ((r[2, 1] - r[1, 2]) / (4 * w), (r[0, 2] - r[2, 0]) / (4 * w),
         (r[1, 0] - r[0, 1]) / (4 * w), w)
    assert np.allclose(quat_to_rot(*q), r, atol=1e-9)
    assert np.allclose(rot_to_rpy(quat_to_rot(*q)), rpy, atol=1e-9)


def test_zero_quaternion_raises():
    with pytest.raises(ValueError):
        quat_to_rot(0, 0, 0, 0)


def test_make_transform():
    t = make_transform(rpy_to_rot(0.1, 0.2, 0.3), [1.0, -2.0, 0.5])
    assert np.allclose(t[:3, 3], [1.0, -2.0, 0.5]) and t[3].tolist() == [0, 0, 0, 1]
    assert np.allclose(rot_to_rpy(t[:3, :3]), (0.1, 0.2, 0.3))


def test_body_world_round_trip():
    pts = np.array([[0.2, 0.1], [-0.3, 0.4]])
    w = body_to_world_2d(1.0, 2.0, 0.7, pts)
    assert np.allclose((w - [1.0, 2.0]) @ rot2(0.7), pts)


def test_foot_positions_match_guide():
    feet = foot_positions_body(0.1745, 0.164)
    assert feet.shape == (4, 2)
    assert feet[0].tolist() == [0.1745, 0.164]      # FL
    assert feet[3].tolist() == [-0.1745, -0.164]    # HR


def test_support_extent_forward_and_lateral():
    feet = foot_positions_body(0.1745, 0.164)
    lead, half = support_extent(feet, [1.0, 0.0])
    assert lead == pytest.approx(0.1745) and half == pytest.approx(0.164)
    lead, half = support_extent(feet, [0.0, 1.0])
    assert lead == pytest.approx(0.164) and half == pytest.approx(0.1745)
