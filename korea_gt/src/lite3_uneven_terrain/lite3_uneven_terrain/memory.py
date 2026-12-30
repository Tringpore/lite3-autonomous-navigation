"""
Terrain memory: the last class of every cell, kept in the odom frame. No ROS imports.

lite3_elevation_mapper forgets a cell once its variance has grown past
height_map.max_std (about 20 s unseen at 0.05 m). The cells under the robot are
never seen (self filter, camera blind zone), so a robot standing on a module
for 20 s (waiting in step mode, turning on the spot: the manual_1 bag, 6 Nov)
ends up on 'unknown' ground. That made the feet read unknown and let the exit
check pass while the robot was still on the terrain.

TerrainMemory remembers, per world cell, what the classifier last said about
it and when. fill() hands back a copy of a TerrainAnalysis in which the cells
the live map does not know take their remembered class, if it is younger than
max_age. Live data always wins: a cell seen again is overwritten.

Remembered UNEVEN cells get three pseudo-region labels: MEM_ELIGIBLE (counted
as an eligible region), MEM_ROUGH (too high, not stairs) and MEM_STAIRS.
"""

from dataclasses import replace
import math
from typing import Optional, Tuple

import numpy as np

from .common import TerrainClass
from .terrain_classifier import TerrainAnalysis

# Pseudo region labels for remembered uneven cells (live labels are small ints).
MEM_ELIGIBLE = 1_000_001
MEM_ROUGH = 1_000_002
MEM_STAIRS = 1_000_003

_KIND_NONE, _KIND_ELIGIBLE, _KIND_ROUGH, _KIND_STAIRS = 0, 1, 2, 3


def _shift(a: np.ndarray, dx: int, dy: int, fill) -> np.ndarray:
    """Move content so that old element [i, j] ends up at [i - dx, j - dy]."""
    out = np.full_like(a, fill)
    n = a.shape[0]
    if abs(dx) >= n or abs(dy) >= n:
        return out
    out[max(-dx, 0):n + min(-dx, 0), max(-dy, 0):n + min(-dy, 0)] = \
        a[max(dx, 0):n + min(dx, 0), max(dy, 0):n + min(dy, 0)]
    return out


class TerrainMemory:

    def __init__(self, resolution: float, max_age: float, size_cells: int = 400):
        self.res = float(resolution)
        self.max_age = float(max_age)
        self.n = int(size_cells)                 # 400 cells of 4 cm: 16 x 16 m
        self.origin: Optional[Tuple[int, int]] = None    # world cell index of [0, 0]
        self.cls = np.full((self.n, self.n), TerrainClass.UNKNOWN, dtype=np.int8)
        self.kind = np.zeros((self.n, self.n), dtype=np.int8)
        self.t = np.full((self.n, self.n), -math.inf)

    @property
    def enabled(self) -> bool:
        return self.max_age > 0.0

    def clear(self):
        self.cls[:] = TerrainClass.UNKNOWN
        self.kind[:] = _KIND_NONE
        self.t[:] = -math.inf

    # ------------------------------------------------------------------ window
    def _recentre(self, map_origin, map_n: int):
        """Keep the live map's window inside the memory, shifting by whole cells."""
        centre = (map_origin[0] + map_n // 2 - self.n // 2,
                  map_origin[1] + map_n // 2 - self.n // 2)
        if self.origin is None:
            self.origin = centre
            return
        dx, dy = centre[0] - self.origin[0], centre[1] - self.origin[1]
        # Shift only when the live window comes near the memory's edge.
        if abs(dx) <= self.n // 2 - map_n // 2 - 2 and abs(dy) <= self.n // 2 - map_n // 2 - 2:
            return
        self.cls = _shift(self.cls, dx, dy, TerrainClass.UNKNOWN)
        self.kind = _shift(self.kind, dx, dy, _KIND_NONE)
        self.t = _shift(self.t, dx, dy, -math.inf)
        self.origin = centre

    def _overlap(self, map_origin, map_n: int):
        """(live slices, memory slices) of the cells both grids cover."""
        ox = map_origin[0] - self.origin[0]
        oy = map_origin[1] - self.origin[1]
        a0, a1 = max(ox, 0), min(ox + map_n, self.n)
        b0, b1 = max(oy, 0), min(oy + map_n, self.n)
        if a0 >= a1 or b0 >= b1:
            return None
        live = (slice(a0 - ox, a1 - ox), slice(b0 - oy, b1 - oy))
        mem = (slice(a0, a1), slice(b0, b1))
        return live, mem

    # ------------------------------------------------------------------ update
    def update(self, analysis: TerrainAnalysis, map_origin, t: float):
        """Remember every cell the live analysis knows."""
        if not self.enabled:
            return
        n = analysis.classes.shape[0]
        self._recentre(map_origin, n)
        ov = self._overlap(map_origin, n)
        if ov is None:
            return
        live, mem = ov
        cls = analysis.classes[live]
        lab = analysis.labels[live]
        known = cls != TerrainClass.UNKNOWN
        kind = np.zeros(cls.shape, dtype=np.int8)
        uneven = cls == TerrainClass.UNEVEN
        if analysis.eligible:
            kind[uneven & np.isin(lab, list(analysis.eligible))] = _KIND_ELIGIBLE
        if analysis.stairs:
            kind[uneven & np.isin(lab, list(analysis.stairs))] = _KIND_STAIRS
        rough = [lbl for lbl in analysis.too_high if lbl not in analysis.stairs]
        if rough:
            kind[uneven & np.isin(lab, rough)] = _KIND_ROUGH
        self.cls[mem][known] = cls[known]
        self.kind[mem][known] = kind[known]
        self.t[mem][known] = t

    def fill(self, analysis: TerrainAnalysis, map_origin, t: float,
             center=None, radius: float = math.inf) -> TerrainAnalysis:
        """
        Copy of analysis with unknown cells filled from memory (live data wins).

        Only cells within radius of center (world xy) are filled.
        """
        if not self.enabled or self.origin is None:
            return analysis
        n = analysis.classes.shape[0]
        ov = self._overlap(map_origin, n)
        if ov is None:
            return analysis
        live, mem = ov
        fresh = (t - self.t[mem] <= self.max_age) & (self.cls[mem] != TerrainClass.UNKNOWN)
        if center is not None and math.isfinite(radius):
            ii = np.arange(mem[0].start, mem[0].stop) + self.origin[0]
            jj = np.arange(mem[1].start, mem[1].stop) + self.origin[1]
            dx = (ii + 0.5) * self.res - center[0]
            dy = (jj + 0.5) * self.res - center[1]
            fresh &= (dx[:, None] ** 2 + dy[None, :] ** 2) <= radius ** 2
        hole = (analysis.classes[live] == TerrainClass.UNKNOWN) & fresh
        if not hole.any():
            return analysis
        classes = analysis.classes.copy()
        labels = analysis.labels.copy()
        sub_c = classes[live]
        sub_l = labels[live]
        sub_c[hole] = self.cls[mem][hole]
        kind = self.kind[mem]
        uneven_hole = hole & (self.cls[mem] == TerrainClass.UNEVEN)
        sub_l[uneven_hole & (kind == _KIND_ELIGIBLE)] = MEM_ELIGIBLE
        sub_l[uneven_hole & (kind == _KIND_ROUGH)] = MEM_ROUGH
        sub_l[uneven_hole & (kind == _KIND_STAIRS)] = MEM_STAIRS
        # Remembered uneven cells of unknown kind (should not happen): treat as rough.
        sub_l[uneven_hole & (kind == _KIND_NONE)] = MEM_ROUGH
        classes[live] = sub_c
        labels[live] = sub_l
        sizes = dict(analysis.region_sizes)
        eligible, too_high, stairs = set(analysis.eligible), set(analysis.too_high), \
            set(analysis.stairs)
        max_h, rob_h = dict(analysis.region_max_height), dict(analysis.region_height)
        for lbl, group in ((MEM_ELIGIBLE, eligible), (MEM_ROUGH, too_high),
                           (MEM_STAIRS, too_high)):
            count = int((labels == lbl).sum())
            if count:
                sizes[lbl] = count
                group.add(lbl)
                max_h.setdefault(lbl, 0.0)
                rob_h.setdefault(lbl, 0.0)
        if MEM_STAIRS in sizes:
            stairs.add(MEM_STAIRS)
        return replace(analysis, classes=classes, labels=labels, region_sizes=sizes,
                       eligible=eligible, too_high=too_high, stairs=stairs,
                       region_max_height=max_h, region_height=rob_h)

    def remembered_cells(self, t: float) -> int:
        """How many cells are remembered and still fresh (for the debug output)."""
        if not self.enabled:
            return 0
        return int(((t - self.t) <= self.max_age).sum())
