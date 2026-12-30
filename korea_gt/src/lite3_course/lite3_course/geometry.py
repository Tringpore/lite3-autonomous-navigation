"""Camera geometry and sighting memory, without ROS (numpy only), so it can be tested anywhere.

For placing what the camera sees on the map (survivors, hazard signs, QR codes):
  pixel_ray()     the ray from the camera through a pixel (from camera_info's K)
  ground_point()  where that ray meets a floor plane (things on the floor)
  quat_to_R()     rotation matrix from a TF quaternion
  ZoneMemory      sightings within merge_radius are the same thing; confirmed after min_hits, so
                  a one-off wrong sighting never becomes a report

Survivors and signs hang on walls, so the localiser will mostly intersect the ray with a wall
(depth image or a ray cast in the map) rather than the floor; ground_point() covers floor items.
Kept from the old fire-zone detector (removed 3 Nov: there are no fire zones in the challenge).
"""
import math
from dataclasses import dataclass, field

import numpy as np


def pixel_ray(u, v, K):
    """Unit ray in the camera's optical frame (z forward, x right, y down) through pixel (u, v).
    K = 3x3 intrinsics (camera_info.k). Lens distortion is ignored (small for the Gemini 335)."""
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    d = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
    return d / np.linalg.norm(d)


def ground_point(ray_cam, R_wc, t_wc, ground_z, max_range=6.0):
    """Where the ray hits the floor plane z = ground_z (world frame), or None if it points at or
    above the horizon, or hits further than max_range. R_wc, t_wc: camera pose in the world."""
    d = R_wc @ ray_cam
    if d[2] > -1e-3:
        return None
    s = (ground_z - t_wc[2]) / d[2]
    if s <= 0 or s > max_range:
        return None
    return t_wc + s * d


def quat_to_R(x, y, z, w):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


@dataclass
class Zone:
    x: float
    y: float
    hits: int = 1
    first_t: float = 0.0
    last_t: float = 0.0
    radius: float = 0.3          # m, grows with the spread of the sightings
    points: list = field(default_factory=list)

    def to_dict(self, min_hits):
        return {'x': round(self.x, 3), 'y': round(self.y, 3), 'radius': round(self.radius, 3),
                'hits': self.hits, 'confirmed': self.hits >= min_hits,
                'first_t': round(self.first_t, 2), 'last_t': round(self.last_t, 2)}


class ZoneMemory:
    """Merges sightings (map points) into zones. A zone is confirmed after `min_hits` sightings."""

    def __init__(self, merge_radius=0.6, min_hits=5, min_radius=0.3, max_points=200):
        self.merge_radius = merge_radius
        self.min_hits = min_hits
        self.min_radius = min_radius
        self.max_points = max_points
        self.zones = []

    def add(self, x, y, t):
        best, best_d = None, self.merge_radius
        for z in self.zones:
            d = math.hypot(z.x - x, z.y - y)
            if d <= best_d:
                best, best_d = z, d
        if best is None:
            best = Zone(x, y, hits=0, first_t=t, radius=self.min_radius)
            self.zones.append(best)
        best.points = (best.points + [(x, y)])[-self.max_points:]
        pts = np.array(best.points)
        best.x, best.y = (float(v) for v in np.median(pts, axis=0))
        spread = np.hypot(pts[:, 0] - best.x, pts[:, 1] - best.y)
        best.radius = max(self.min_radius, float(np.percentile(spread, 90)) if len(pts) > 2 else 0.0)
        best.hits += 1
        best.last_t = t
        return best

    def confirmed(self):
        return [z for z in self.zones if z.hits >= self.min_hits]

    def to_list(self):
        return [z.to_dict(self.min_hits) for z in self.zones]
