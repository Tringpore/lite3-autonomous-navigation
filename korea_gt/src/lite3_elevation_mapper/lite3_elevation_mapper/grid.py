"""Pure-numpy rolling 2.5D elevation grid (no ROS imports, so it can be unit-tested anywhere).

Conventions
-----------
* The grid lives in a fixed world frame (e.g. FAST-LIO's `camera_init`), with z pointing up.
* Internal arrays are indexed [ix, iy], where ix grows with world +x and iy grows with world +y.
* `origin` is the world cell index (ix, iy) of array element [0, 0]. Cells are aligned to
  multiples of `resolution`, so when the window moves we only shift arrays by whole cells
  (no resampling or blurring).
"""

import numpy as np


def _shift(a, dx, dy, fill):
    """Move array content so that old element [i, j] ends up at [i - dx, j - dy]."""
    out = np.full_like(a, fill)
    n = a.shape[0]
    if abs(dx) >= n or abs(dy) >= n:
        return out
    old_x = slice(max(dx, 0), n + min(dx, 0))
    new_x = slice(max(-dx, 0), n + min(-dx, 0))
    old_y = slice(max(dy, 0), n + min(dy, 0))
    new_y = slice(max(-dy, 0), n + min(-dy, 0))
    out[new_x, new_y] = a[old_x, old_y]
    return out


class ElevationGrid:
    def __init__(self, size_m=6.0, resolution=0.04, process_noise=1e-5, gate_sigma=3.0,
                 height_quantile=-1.0, max_effective_points=1):
        """
        height_quantile      : how one scan's points in a cell become one height. < 0 = their
                               mean; 0..1 = that quantile of their heights (0.9 = 90% of the
                               points are at or below it). A high quantile keeps the top surface,
                               so points on a step's vertical riser don't drag the tread down.
        max_effective_points : a cell's measurement variance is the mean point variance divided
                               by min(points in the cell, this). 1 = ignore the count. Capped
                               because the points of one scan share errors (calibration, pose).
        """
        self.res = float(resolution)
        self.n = int(round(size_m / resolution))
        self.height = np.full((self.n, self.n), np.nan, np.float32)  # metres, NaN = unknown
        self.var = np.full((self.n, self.n), np.inf, np.float32)     # metres^2
        self.origin = None
        self.process_noise = process_noise
        self.gate_sigma = gate_sigma
        self.height_quantile = height_quantile
        self.max_effective_points = max(1, int(max_effective_points))

    # ------------------------------------------------------------------ window
    def recenter(self, x, y):
        """Keep the window centred on the robot at world position (x, y)."""
        cx = int(np.floor(x / self.res))
        cy = int(np.floor(y / self.res))
        new_origin = np.array([cx - self.n // 2, cy - self.n // 2])
        if self.origin is None:
            self.origin = new_origin
            return
        dx, dy = (new_origin - self.origin).tolist()
        if dx or dy:
            self.height = _shift(self.height, dx, dy, np.nan)
            self.var = _shift(self.var, dx, dy, np.inf)
            self.origin = new_origin

    def center_xy(self):
        return (self.origin + self.n / 2.0) * self.res

    def clear_disc(self, x, y, radius):
        """
        Forget the cells within `radius` of world (x, y): unknown again.

        For junk the map can't correct by itself: fabric of a curtain the robot pushed through,
        seen right beside the body, stays as tall cells (later floor readings differ too much
        and are gated out, and the floor close to the robot is out of view). lite3_tiles asks
        for this when the robot comes out from under a curtain (8 Nov).
        """
        if self.origin is None:
            return 0
        idx = np.arange(self.n)
        cx = (self.origin[0] + idx + 0.5) * self.res
        cy = (self.origin[1] + idx + 0.5) * self.res
        near = (cx[:, None] - x) ** 2 + (cy[None, :] - y) ** 2 <= radius ** 2
        self.height[near] = np.nan
        self.var[near] = np.inf
        return int(near.sum())

    # ------------------------------------------------------------------ update
    def add_process_noise(self):
        """Let old cells slowly become less certain, so the map can correct itself."""
        known = np.isfinite(self.var)
        self.var[known] += self.process_noise

    def integrate(self, points, point_var):
        """Fuse one scan.

        points    : (N, 3) array of xyz in the world frame
        point_var : (N,) measurement variance of each point's height (m^2)
        """
        if self.origin is None or len(points) == 0:
            return
        n = self.n
        ix = np.floor(points[:, 0] / self.res).astype(np.int64) - self.origin[0]
        iy = np.floor(points[:, 1] / self.res).astype(np.int64) - self.origin[1]
        inside = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
        if not inside.any():
            return
        flat = ix[inside] * n + iy[inside]
        z = points[inside, 2]
        r = point_var[inside]

        # Summarise all points that fell into the same cell in this scan as one height.
        cnt = np.bincount(flat, minlength=n * n)
        cells = np.nonzero(cnt)[0]
        counts = cnt[cells]
        if self.height_quantile < 0:
            z_meas = np.bincount(flat, weights=z, minlength=n * n)[cells] / counts
        else:
            # Sort by cell, then height; each cell's points are then one contiguous run, and
            # the quantile is the element a fraction q of the way along that run.
            order = np.lexsort((z, flat))
            start = np.cumsum(counts) - counts
            pick = start + np.floor(self.height_quantile * (counts - 1)).astype(np.int64)
            z_meas = z[order][pick]
        r_meas = np.bincount(flat, weights=r, minlength=n * n)[cells] / counts
        r_meas /= np.minimum(counts, self.max_effective_points)

        h = self.height.reshape(-1)  # views into the 2D arrays
        v = self.var.reshape(-1)

        # Cells seen for the first time: take the measurement as-is.
        first = np.isnan(h[cells])
        h[cells[first]] = z_meas[first]
        v[cells[first]] = r_meas[first]

        # Cells we already know: 1D Kalman update, with an outlier gate.
        c, zm, rm = cells[~first], z_meas[~first], r_meas[~first]
        diff = zm - h[c]
        outlier = np.abs(diff) > self.gate_sigma * np.sqrt(v[c] + rm)
        # An outlier does not move the height, but makes the cell less certain.
        # If the same "outlier" keeps coming back (the terrain really changed, or the old
        # value was wrong), the cell soon becomes uncertain enough to accept it.
        v[c[outlier]] += diff[outlier] ** 2
        c, zm, rm = c[~outlier], zm[~outlier], rm[~outlier]
        k = v[c] / (v[c] + rm)
        h[c] += k * (zm - h[c])
        v[c] *= (1.0 - k)

    # ------------------------------------------------------------------ derived layers
    def step_height(self):
        """Largest height jump between each cell and its 8 neighbours (NaN if unknown)."""
        h = self.height
        padded = np.pad(h, 1, constant_values=np.nan)
        n = self.n
        step = np.full_like(h, np.nan)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nb = padded[1 + dx:1 + dx + n, 1 + dy:1 + dy + n]
                step = np.fmax(step, np.abs(h - nb))  # fmax ignores NaN
        return step

    def layers(self):
        var = np.where(np.isfinite(self.var), self.var, np.nan)
        return {
            'elevation': self.height,
            'variance': var,
            'step': self.step_height(),
        }
