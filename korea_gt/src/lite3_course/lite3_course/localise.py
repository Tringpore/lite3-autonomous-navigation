"""Where is it on the map? Pixel (or x_frac) + depth + the camera's pose -> a map point. No ROS (numpy only).

Inputs the ROS node supplies:
  depth   the depth image as a numpy array, 16UC1, millimetres (0 = no reading). On the robot use
          /camera/depth_relay/image_raw (half size), NOT the raw depth topic.
  K       3x3 intrinsics of the depth image (/camera/depth_relay/camera_info .k, reshaped)
  R, t    camera pose in the map frame: camera_color_optical_frame -> map, from a TF lookup at the
          photo's stamp (use geometry.quat_to_R on the transform's rotation)
Frames: camera optical = z forward, x right, y down. Map: x, y on the floor, z up.

ASSUMPTION TO CHECK ON THE ROBOT: the depth image is aligned with the colour image (so the same pixel
fractions mean the same thing). If it is not, localisation is off sideways by the camera baseline.
Returns None when depth is missing: the caller then publishes position_known = False.
"""
import math
from dataclasses import dataclass

import numpy as np

DEPTH_SCALE = 0.001           # mm -> m
MIN_RANGE, MAX_RANGE = 0.25, 6.0


@dataclass
class Located:
    x: float                  # map frame
    y: float
    z: float
    rng: float                # metres from the camera (depth along the optical axis)
    sigma: float              # rough uncertainty, m


def _valid(vals):
    v = vals[(vals > 0)] * DEPTH_SCALE
    return v[(v >= MIN_RANGE) & (v <= MAX_RANGE)]


def patch_depth(depth, u, v, half=3, min_frac=0.3):
    """(median range in m, spread in m) of the valid readings around pixel (u, v), or None."""
    h, w = depth.shape[:2]
    u, v = int(round(u)), int(round(v))
    if not (0 <= u < w and 0 <= v < h):
        return None
    patch = depth[max(0, v - half):v + half + 1, max(0, u - half):u + half + 1]
    ok = _valid(patch.ravel().astype(np.float64))
    if ok.size < min_frac * patch.size:
        return None
    return float(np.median(ok)), float(np.percentile(ok, 75) - np.percentile(ok, 25))


def band_depth(depth, x_frac, y_lo=0.35, y_hi=0.75, half=4, min_count=20):
    """For something known only by x_frac (the VLM's answer): the depth along that image column, over
    the rows y_lo..y_hi of the image. Returns (row v, median range, spread) or None."""
    h, w = depth.shape[:2]
    u = int(round(min(max(x_frac, 0.0), 1.0) * (w - 1)))
    strip = depth[int(y_lo * h):int(y_hi * h) + 1, max(0, u - half):u + half + 1]
    ok = _valid(strip.ravel().astype(np.float64))
    if ok.size < min_count:
        return None
    return (int((y_lo + y_hi) / 2 * h), float(np.median(ok)),
            float(np.percentile(ok, 75) - np.percentile(ok, 25)))


def backproject(u, v, z, K):
    """Camera-frame point for pixel (u, v) at depth z along the optical axis."""
    return np.array([(u - K[0][2]) * z / K[0][0], (v - K[1][2]) * z / K[1][1], z])


def to_map(p_cam, R, t):
    return np.asarray(R) @ p_cam + np.asarray(t)


def _sigma(z, spread, K, px_sigma):
    """Depth error grows with range; sideways error is the pixel error projected out to range z."""
    depth_err = 0.03 + 0.02 * z
    side_err = z * px_sigma / K[0][0]
    return float(math.sqrt(depth_err ** 2 + side_err ** 2 + spread ** 2))


def locate_pixel(depth, u, v, K, R, t, px_sigma=6.0):
    """A detector's pixel (u, v), already in the DEPTH image's pixel units -> Located, or None."""
    d = patch_depth(depth, u, v)
    if d is None:
        return None
    z, spread = d
    p = to_map(backproject(u, v, z, K), R, t)
    return Located(float(p[0]), float(p[1]), float(p[2]), z, _sigma(z, spread, K, px_sigma))


def locate_xfrac(depth, x_frac, K, R, t, px_sigma=None):
    """Only x_frac is known (0 = left edge .. 1 = right edge). px_sigma defaults to 5 % of the width,
    because a VLM's horizontal position is rough."""
    b = band_depth(depth, x_frac)
    if b is None:
        return None
    v, z, spread = b
    w = depth.shape[1]
    u = x_frac * (w - 1)
    px = 0.05 * w if px_sigma is None else px_sigma
    p = to_map(backproject(u, v, z, K), R, t)
    return Located(float(p[0]), float(p[1]), float(p[2]), z, _sigma(z, spread, K, px))


def colour_to_depth_frac(x_frac, K_colour, w_colour, K_depth, w_depth):
    """An x_frac in the COLOUR image -> the same bearing's x_frac in the DEPTH image.

    18 Nov (tiles_F3 camera_info): the colour image is 640 px over 69.7 deg, the depth relay 320 px
    over 80.8 deg; the same x_frac in both is up to 5.5 deg apart at the edges (0.2 m at 2 m).
    Through both cameras' intrinsics instead (the 1.4 cm between them left out)."""
    ratio = (x_frac * (w_colour - 1) - K_colour[0][2]) / K_colour[0][0]     # tan(bearing)
    u = K_depth[0][2] + K_depth[0][0] * ratio
    return min(1.0, max(0.0, u / (w_depth - 1)))


def scale_uv(u, v, from_wh, to_wh):
    """Pixel in the colour image -> the same place in the depth image (e.g. 640x480 -> 320x240)."""
    return u * to_wh[0] / from_wh[0], v * to_wh[1] / from_wh[1]


class DepthRing:
    """The last `seconds` of depth frames, so a VLM answer that arrives late can still be placed with
    the depth (and the TF stamp) from the moment the photo was taken."""

    def __init__(self, seconds=30.0, hz=10.0):
        from collections import deque
        self.frames = deque(maxlen=max(2, int(seconds * hz)))

    def add(self, wall_t, stamp, frame_id, depth):
        self.frames.append((wall_t, stamp, frame_id, depth))

    def nearest(self, wall_t, max_dt=0.7):
        """(wall_t, stamp, frame_id, depth) of the frame closest to wall_t, or None if none is within max_dt s."""
        best = min(self.frames, key=lambda f: abs(f[0] - wall_t), default=None)
        return best if best is not None and abs(best[0] - wall_t) <= max_dt else None


class Window:
    """A subscription wanted only around photos (21 Nov: cv_findings' depth image, as scene_node's
    colour camera): touch() at each /scene/trigger, wanted until window_s after the last one."""

    def __init__(self, window_s):
        self.window_s = float(window_s)
        self.until = None

    def touch(self, now):
        self.until = max(self.until or now, now + self.window_s)

    def wanted(self, now):
        return self.until is not None and now <= self.until
