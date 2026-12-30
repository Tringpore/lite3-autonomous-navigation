"""
The height map, as lite3_elevation_mapper publishes it. No ROS imports.

This package no longer builds its own map. lite3_elevation_mapper (korea_gt)
already fuses the Mid-360 cloud and the Gemini 335 depth IMAGE (the depth
point cloud overloads the course bridge) into a robot-centred 6 x 6 m grid
of 4 cm cells in the odom frame, with:
    elevation  top surface of each cell (0.9 quantile of the points in it)
    variance   Kalman variance; cells nobody sees grow less certain over time
    step       largest height jump from a cell to its 8 neighbours
The node turns each GridMap message into a MapSnapshot (with
lite3_step_detector.node.msg_to_grid, the decoder the step detector uses).
All three layers are used: elevation for heights, variance for which cells
are known, step as the local step feature of the classifier. If a message has
no step layer, it is computed with the mapper's own code
(ElevationGrid.step_height), so the feature is the same either way.

What counts as what here:
    known      elevation present, std <= max_std, not below ground - band_below
    obstacle   known and at least obstacle_min_height above the ground
    deep       elevation present, std <= max_std, below ground - band_below: a
               hole or a drop, an obstacle too (height_map.deep_is_obstacle)
The mapper drops points more than 0.30 m above base_link, so nothing above
about 0.65 m over the floor ever appears (walls read 0.5 to 0.6 m).

Memory: the camera sees the floor from about 0.45 m ahead and the mapper's
self filter hides the robot's own footprint, so the cells under the feet are
always remembered, not live. A cell's variance grows by the mapper's
process_noise (1e-5 m^2 per 0.1 s), so max_std = 0.05 m keeps about 20 s
of memory; the step detector's 0.02 m keeps 3 to 4 s.
"""

from dataclasses import dataclass
from types import SimpleNamespace

from lite3_elevation_mapper.grid import ElevationGrid
import numpy as np


def mapper_step(height: np.ndarray) -> np.ndarray:
    """Compute the mapper's 'step' layer for a height grid, with its own code."""
    h = np.asarray(height, dtype=np.float64)
    return ElevationGrid.step_height(SimpleNamespace(height=h, n=h.shape[0]))


@dataclass
class GridGeometry:
    origin_x: float          # world x of the corner of cell (0, 0)
    origin_y: float
    resolution: float
    n: int                   # grid is n x n, indexed [ix, iy]

    def world_to_index(self, xy):
        """(..., 2) world points -> (ix, iy, valid) integer arrays."""
        xy = np.asarray(xy, dtype=float)
        ix = np.floor((xy[..., 0] - self.origin_x) / self.resolution).astype(np.int64)
        iy = np.floor((xy[..., 1] - self.origin_y) / self.resolution).astype(np.int64)
        valid = (ix >= 0) & (ix < self.n) & (iy >= 0) & (iy < self.n)
        return ix, iy, valid

    def index_to_world(self, ix, iy) -> np.ndarray:
        """Cell centres for integer indices, shape (..., 2)."""
        x = self.origin_x + (np.asarray(ix, dtype=float) + 0.5) * self.resolution
        y = self.origin_y + (np.asarray(iy, dtype=float) + 0.5) * self.resolution
        return np.stack([x, y], axis=-1)


class MapSnapshot:
    """
    One elevation map: height[ix, iy] (NaN = unknown), variance, step, and where it is.

    origin is the world cell index of element [0, 0], as in
    lite3_elevation_mapper.grid.ElevationGrid: cell i covers [i * res, (i + 1) * res).
    """

    def __init__(self, height, variance, origin, resolution: float, frame: str = 'odom',
                 step=None):
        h = np.asarray(height, dtype=np.float64)
        if h.ndim != 2 or h.shape[0] != h.shape[1]:
            raise ValueError(f'expected a square height grid, got shape {h.shape}')
        self.height = h
        if variance is None:
            self.variance = np.where(np.isfinite(h), 0.0, np.nan)
        else:
            self.variance = np.asarray(variance, dtype=np.float64)
            if self.variance.shape != h.shape:
                raise ValueError('variance and height grids differ in shape')
        if step is None:
            self.step = mapper_step(h)
        else:
            self.step = np.asarray(step, dtype=np.float64)
            if self.step.shape != h.shape:
                raise ValueError('step and height grids differ in shape')
        self.origin = (int(origin[0]), int(origin[1]))
        self.res = float(resolution)
        self.n = h.shape[0]
        self.frame = frame

    @property
    def geometry(self) -> GridGeometry:
        return GridGeometry(self.origin[0] * self.res, self.origin[1] * self.res,
                            self.res, self.n)

    def known_mask(self, max_std: float, ground_ref: float, band_below: float) -> np.ndarray:
        with np.errstate(invalid='ignore'):
            ok = np.isfinite(self.height) & (self.height >= ground_ref - band_below)
            if max_std > 0:
                ok &= np.isfinite(self.variance) & (self.variance <= max_std ** 2)
        return ok

    def deep_mask(self, max_std: float, ground_ref: float, band_below: float) -> np.ndarray:
        """Measured (and certain) cells more than band_below under the floor: holes, drops."""
        with np.errstate(invalid='ignore'):
            deep = np.isfinite(self.height) & (self.height < ground_ref - band_below)
            if max_std > 0:
                deep &= np.isfinite(self.variance) & (self.variance <= max_std ** 2)
        return deep

    def obstacle_mask(self, known: np.ndarray, ground_ref: float,
                      obstacle_min_height: float) -> np.ndarray:
        with np.errstate(invalid='ignore'):
            return known & (self.height >= ground_ref + obstacle_min_height)

    def known_fraction_near(self, xy, radius: float, max_std: float) -> float:
        """Share of the cells within radius of xy that are known (for preflight)."""
        g = self.geometry
        ii, jj = np.meshgrid(np.arange(self.n), np.arange(self.n), indexing='ij')
        c = g.index_to_world(ii, jj)
        near = (c[..., 0] - xy[0]) ** 2 + (c[..., 1] - xy[1]) ** 2 <= radius ** 2
        if not near.any():
            return 0.0
        with np.errstate(invalid='ignore'):
            known = np.isfinite(self.height)
            if max_std > 0:
                known &= np.isfinite(self.variance) & (self.variance <= max_std ** 2)
        return float(known[near].mean())


def snapshot_from_gridmap(msg, decode) -> MapSnapshot:
    """
    grid_map_msgs/GridMap from lite3_elevation_mapper -> MapSnapshot.

    decode is lite3_step_detector.node.msg_to_grid (passed in, so this module
    needs no ROS imports). Reads elevation, variance and step when present.
    """
    layers = list(msg.layers)
    height, origin, res = decode(msg, 'elevation')
    var = decode(msg, 'variance')[0] if 'variance' in layers else None
    step = decode(msg, 'step')[0] if 'step' in layers else None
    return MapSnapshot(height, var, origin, res, msg.header.frame_id, step=step)
