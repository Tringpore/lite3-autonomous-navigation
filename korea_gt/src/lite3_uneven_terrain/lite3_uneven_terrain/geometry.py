"""Small geometry helpers (numpy only, no ROS)."""

import math
from typing import Tuple

import numpy as np


def wrap_angle(a: float) -> float:
    """Wrap an angle to [-pi, pi)."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def quat_to_rot(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert a unit quaternion (ROS order x, y, z, w) to a 3x3 rotation matrix."""
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-9:
        raise ValueError('zero-length quaternion')
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ])


def rpy_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Roll, pitch, yaw (ZYX convention, as tf2 setRPY) to a rotation matrix."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def rot_to_rpy(r: np.ndarray) -> Tuple[float, float, float]:
    """Rotation matrix to roll, pitch, yaw (ZYX)."""
    pitch = math.asin(max(-1.0, min(1.0, -float(r[2, 0]))))
    roll = math.atan2(float(r[2, 1]), float(r[2, 2]))
    yaw = math.atan2(float(r[1, 0]), float(r[0, 0]))
    return roll, pitch, yaw


def make_transform(rot: np.ndarray, trans) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = rot
    t[:3, 3] = np.asarray(trans, dtype=float).reshape(3)
    return t


def rot2(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def body_to_world_2d(x: float, y: float, yaw: float, pts_body: np.ndarray) -> np.ndarray:
    """(N, 2) points from the robot frame to the odom frame."""
    return np.asarray(pts_body, dtype=float) @ rot2(yaw).T + np.array([x, y])


def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        raise ValueError('cannot normalise a zero vector')
    return v / n


def perp(v) -> np.ndarray:
    """Rotate a 2D vector by +90 degrees (points to the left of v)."""
    return np.array([-v[1], v[0]], dtype=float)


def foot_positions_body(foot_x: float, foot_y: float) -> np.ndarray:
    """Nominal foot positions in base_link, order FL, FR, HL, HR."""
    return np.array([
        [foot_x, foot_y],
        [foot_x, -foot_y],
        [-foot_x, foot_y],
        [-foot_x, -foot_y],
    ])


def support_extent(feet_body: np.ndarray, dir_body) -> Tuple[float, float]:
    """
    For a travel direction (robot frame) return (lead, half_width).

    lead: how far the leading feet are ahead of base_link along dir.
    half_width: half the span of the feet across dir.
    """
    d = unit(dir_body)
    p = perp(d)
    along = feet_body @ d
    across = feet_body @ p
    return float(along.max()), float(np.abs(across).max())
