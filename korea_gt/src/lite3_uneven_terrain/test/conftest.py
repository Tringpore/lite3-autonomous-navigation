"""
Shared pytest fixtures. Makes the package importable without colcon.

The package builds on korea_gt packages (lite3_climb, lite3_elevation_mapper,
lite3_step_detector). After `colcon build` and sourcing install/setup.bash
they are importable anyway; without that, their source folders next to this
package in korea_gt/src are put on the path.
"""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for path in (ROOT, HERE):
    if path not in sys.path:
        sys.path.insert(0, path)


def _add_korea_gt_sources():
    """korea_gt/src/<pkg> folders, found by walking up from this package."""
    d = ROOT
    for _ in range(4):
        d = os.path.dirname(d)
        found = False
        for pkg in ('lite3_climb', 'lite3_elevation_mapper', 'lite3_step_detector'):
            src = os.path.join(d, pkg)
            if os.path.isdir(os.path.join(src, pkg)):
                found = True
                try:
                    __import__(pkg)
                except ImportError:
                    sys.path.append(src)
        if found:
            return


_add_korea_gt_sources()

from lite3_uneven_terrain.map_input import MapSnapshot  # noqa: E402, I100
from lite3_uneven_terrain.params import Params  # noqa: E402, I100
from lite3_uneven_terrain.terrain_classifier import classify, compute_features  # noqa: E402, I100

RES = 0.04      # lite3_elevation_mapper's cells
N = 150         # its 6 x 6 m window
WALL = 0.55     # what the mapper reads on a 0.6 m wall (0.9 quantile of its points)


@pytest.fixture
def params():
    return Params()


def make_map(height_fn, p: Params = None, center=(0.0, 0.0), obstacle_fn=None,
             std=0.01) -> MapSnapshot:
    """
    Build a fully observed elevation map (like the mapper's) from a function h(x, y).

    obstacle_fn(x, y) -> bool marks wall cells (height WALL).
    """
    origin = (int(np.floor(center[0] / RES)) - N // 2, int(np.floor(center[1] / RES)) - N // 2)
    ii, jj = np.meshgrid(np.arange(N), np.arange(N), indexing='ij')
    x = (ii + origin[0] + 0.5) * RES
    y = (jj + origin[1] + 0.5) * RES
    h = np.asarray(height_fn(x, y), dtype=float).copy()
    if obstacle_fn is not None:
        h[obstacle_fn(x, y)] = WALL
    return MapSnapshot(h, np.full(h.shape, std ** 2), origin, RES)


def features_of(m: MapSnapshot, ground=0.0, p: Params = None):
    p = p or Params()
    hp = p.height_map
    known = m.known_mask(hp.max_std, ground, hp.band_below)
    obstacle = m.obstacle_mask(known, ground, hp.obstacle_min_height)
    return compute_features(m.height, known, obstacle, m.res, p.classifier,
                            mapper_step=m.step if hp.use_mapper_step else None)


def analyze(m: MapSnapshot, ground=0.0, p: Params = None):
    p = p or Params()
    return classify(features_of(m, ground, p), ground, p.classifier)


def box_patch(x0, x1, y0, y1, h):
    """Height function: a flat-topped block of height h."""
    def fn(x, y):
        return np.where((x >= x0) & (x < x1) & (y >= y0) & (y < y1), h, 0.0)
    return fn
