"""
Tiny kinematic simulation of the Lite3 on the sample terrain (no ROS).

The terrain copies the photographed test patch: 50 x 50 cm, a low base board,
a 15 cm block on one half, a ramp on the other half, and tall side walls.
The robot follows velocity commands perfectly; its body height, roll and
pitch follow the ground under the four feet. 'Sensors' return noisy terrain
points from 0.65 m to 4.5 m ahead (camera + lidar) and from 3.5 m to 5.5 m
all around (lidar), mimicking the Lite3 blind zone around the body.

The map is built by korea_gt's own code, lite3_elevation_mapper.grid
.ElevationGrid, the way its node does it (config/params.yaml: 6 m, 4 cm,
quantile 0.9, process noise 1e-5 per 0.1 s publish, self filter box, points
more than 0.30 m above base_link dropped, 0.15 to 4 m range, at most 30000
points per scan), and handed over at 10 Hz, as the GridMap would be.
"""

import math

from lite3_elevation_mapper.grid import ElevationGrid
from lite3_uneven_terrain.common import Cmd, State
from lite3_uneven_terrain.geometry import foot_positions_body, make_transform, rpy_to_rot
from lite3_uneven_terrain.map_input import MapSnapshot
from lite3_uneven_terrain.params import Params
from lite3_uneven_terrain.pipeline import UnevenTerrainPipeline
import numpy as np

# lite3_elevation_mapper/config/params.yaml
MAPPER = {'size': 6.0, 'res': 0.04, 'process_noise': 1e-5, 'quantile': 0.9,
          'self_min': (-0.40, -0.22, -0.50), 'self_max': (0.40, 0.22, 0.35),
          'max_above_base': 0.30, 'min_range': 0.15, 'max_range': 4.0, 'max_points': 30000,
          'noise_base': 0.01, 'noise_per_m': 0.01}


class SimMapper:
    """lite3_elevation_mapper's fusion step (node.fuse) on simulated points."""

    def __init__(self, seed=3):
        self.grid = ElevationGrid(MAPPER['size'], MAPPER['res'], MAPPER['process_noise'],
                                  height_quantile=MAPPER['quantile'])
        self.rng = np.random.default_rng(seed)

    def fuse(self, pts_world: np.ndarray, t_world_base: np.ndarray):
        pts = pts_world
        if len(pts) > MAPPER['max_points']:
            pts = pts[self.rng.choice(len(pts), MAPPER['max_points'], replace=False)]
        r = t_world_base[:3, :3]
        base = (pts - t_world_base[:3, 3]) @ r            # into base_link
        rng = np.linalg.norm(base - [0.2, 0.0, 0.1], axis=1)   # ~ from the sensors
        on_robot = np.all((base > MAPPER['self_min']) & (base < MAPPER['self_max']), axis=1)
        keep = (~on_robot & (base[:, 2] <= MAPPER['max_above_base'])
                & (rng > MAPPER['min_range']) & (rng < MAPPER['max_range']))
        var = (MAPPER['noise_base'] + MAPPER['noise_per_m'] * rng[keep]) ** 2
        self.grid.recenter(t_world_base[0, 3], t_world_base[1, 3])
        self.grid.integrate(pts[keep], var)

    def publish(self):
        """
        Return what the GridMap carries every 0.1 s (process noise added at publish).

        None before the first scan: the mapper publishes nothing until then.
        """
        g = self.grid
        if g.origin is None:
            return None
        g.add_process_noise()
        layers = g.layers()                  # elevation, variance, step: as the GridMap
        return MapSnapshot(layers['elevation'].copy(), layers['variance'].copy(),
                           tuple(g.origin), g.res, step=layers['step'].copy())


PATCH_HALF = 0.25
BASE_BOARD = 0.03
BLOCK = 0.15
WALL_V = 0.27
WALL_H = 0.60


class World:

    def __init__(self, center=(2.25, 0.0), yaw=0.0, walls=True, block_side=-1.0,
                 extent=((-1.5, 6.5), (-3.0, 3.0)), spacing=0.02, seed=0):
        self.cx, self.cy = center
        self.yaw = yaw
        self.walls = walls
        self.block_side = block_side   # -1: block on the right half (v < 0)
        xs = np.arange(extent[0][0], extent[0][1], spacing)
        ys = np.arange(extent[1][0], extent[1][1], spacing)
        gx, gy = np.meshgrid(xs, ys, indexing='ij')
        jitter = np.random.default_rng(seed + 100).uniform(-spacing / 2, spacing / 2,
                                                           (2, gx.size))
        gx, gy = gx.ravel() + jitter[0], gy.ravel() + jitter[1]
        self.ground_pts = np.stack([gx, gy, self.height(gx, gy)], axis=1)
        self.wall_pts = self._make_walls() if walls else np.zeros((0, 3))
        self.rng = np.random.default_rng(seed)

    def to_patch(self, x, y):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        dx, dy = np.asarray(x) - self.cx, np.asarray(y) - self.cy
        return c * dx + s * dy, -s * dx + c * dy

    def from_patch(self, u, v):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return self.cx + c * u - s * v, self.cy + s * u + c * v

    def height(self, x, y):
        u, v = self.to_patch(x, y)
        u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
        h = np.zeros(np.broadcast(u, v).shape)
        inside = (np.abs(u) <= PATCH_HALF) & (np.abs(v) <= PATCH_HALF)
        h = np.where(inside, BASE_BOARD, h)
        block = inside & (v * self.block_side > 0) & (u >= -0.20)
        h = np.where(block, BLOCK, h)
        ramp = inside & (v * self.block_side <= 0)
        ramp_h = BASE_BOARD + (u + PATCH_HALF) / (2 * PATCH_HALF) * (BLOCK - BASE_BOARD)
        h = np.where(ramp, ramp_h, h)
        return h

    def on_patch(self, x, y):
        u, v = self.to_patch(x, y)
        return (np.abs(u) <= PATCH_HALF) & (np.abs(v) <= PATCH_HALF)

    def _make_walls(self):
        pts = []
        for side in (-1.0, 1.0):
            # Offset by 1 mm so no wall point sits exactly on a cell boundary.
            for u in np.arange(-PATCH_HALF + 0.001, PATCH_HALF, 0.02):
                for zz in np.arange(0.0, WALL_H + 1e-9, 0.03):
                    for dv in (0.0, 0.015):
                        x, y = self.from_patch(u, side * (WALL_V + dv))
                        pts.append((x, y, zz))
        return np.array(pts)

    def scan(self, x, y, yaw, noise=0.006):
        pts = np.vstack([self.ground_pts, self.wall_pts])
        dx, dy = pts[:, 0] - x, pts[:, 1] - y
        r = np.hypot(dx, dy)
        ang = np.abs(np.arctan2(dy, dx) - yaw)
        ang = np.minimum(ang, 2 * math.pi - ang)
        front = (r >= 0.65) & (r <= 4.5) & (ang <= math.radians(70))
        ring = (r >= 3.5) & (r <= 5.5)
        sel = pts[front | ring].copy()
        sel[:, 2] += self.rng.normal(0.0, noise, len(sel))
        return sel


class FnWorld(World):
    """
    Any terrain h(x, y), plus thin vertical walls [(x0, y0, x1, y1, height), ...].

    footprint(x, y) -> bool is the area that counts as 'on the terrain' (rugged gait
    required). Walls are two point layers 1.5 cm apart, like World's side walls.
    """

    def __init__(self, fn, footprint, walls=(), seed=0,
                 extent=((-1.5, 6.5), (-3.0, 3.0))):
        self.fn, self.footprint, self.wall_segs = fn, footprint, list(walls)
        super().__init__(walls=bool(self.wall_segs), extent=extent, seed=seed)

    def height(self, x, y):
        return self.fn(np.asarray(x, dtype=float), np.asarray(y, dtype=float))

    def on_patch(self, x, y):
        return self.footprint(np.asarray(x, dtype=float), np.asarray(y, dtype=float))

    def _make_walls(self):
        pts = []
        for x0, y0, x1, y1, h in self.wall_segs:
            length = math.hypot(x1 - x0, y1 - y0)
            ux, uy = (x1 - x0) / length, (y1 - y0) / length
            for s in np.arange(0.001, length, 0.02):
                for zz in np.arange(0.0, h + 1e-9, 0.03):
                    for d in (0.0, 0.015):
                        pts.append((x0 + ux * s - uy * d, y0 + uy * s + ux * d, zz))
        return np.array(pts)


def lab_stairs(x0=1.6, width=0.95):
    """
    Build korea_gt's lab stairs. Returns (world, first riser x).

    Up 14 / 12 / 12 cm, 20 cm treads, a 0.35 m top, down 12 / 12 / 14 cm,
    0.95 m wide, with 0.55 m side frames.
    """
    far = x0 + 0.4 + 0.35

    def fn(x, y):
        up = sum(r * (x >= x0 + i * 0.2) for i, r in enumerate((0.14, 0.12, 0.12)))
        down = sum(r * (x >= far + i * 0.2) for i, r in enumerate((0.12, 0.12, 0.14)))
        return np.where(np.abs(y) < width / 2, up - down, 0.0)

    def footprint(x, y):
        return (x >= x0) & (x < far + 0.4) & (np.abs(y) < width / 2)
    frames = [(x0 - 0.02, s * (width / 2 + 0.02), far + 0.42, s * (width / 2 + 0.02), 0.55)
              for s in (-1.0, 1.0)]
    return FnWorld(fn, footprint, frames), x0


def block_module(x0=1.6, seed=3):
    """
    Build the block-field module. Returns (world, x0, x1).

    7 x 6 cubes of 17 cm, tops 0 to 15 cm (photo, 4 Nov), between 0.6 m OSB walls.
    """
    rng = np.random.default_rng(seed)
    tops = rng.choice([0.03, 0.06, 0.09, 0.12, 0.15], size=(7, 6))
    tops[2, 3] = tops[4, 1] = tops[3, 3] = 0.0
    tops[1:3, 1:3] = 0.03
    x1 = x0 + 7 * 0.17

    def fn(x, y):
        i = np.floor((x - x0) / 0.17).astype(int)
        j = np.floor((y + 0.51) / 0.17).astype(int)
        ok = (i >= 0) & (i < 7) & (j >= 0) & (j < 6)
        return np.where(ok, tops[np.clip(i, 0, 6), np.clip(j, 0, 5)], 0.0)

    def footprint(x, y):
        return (x >= x0) & (x < x1) & (np.abs(y) < 0.51)
    walls = [(x0 - 0.05, s * 0.56, x1 + 0.05, s * 0.56, 0.6) for s in (-1.0, 1.0)]
    return FnWorld(fn, footprint, walls), x0, x1


def ramp_module(x0=1.6, size=1.1, low=0.03, high=0.15):
    """
    Build the crossed-ramps box (photo 1, 4 Nov). Returns (world, x0, x1).

    Four square OSB slabs in a pinwheel, each tilted a different way between
    low and high, on a base board, between 0.6 m walls.
    """
    half = size / 2.0
    x1 = x0 + size

    def fn(x, y):
        u = (x - x0) / half          # 0..2 along travel
        v = (y + half) / half        # 0..2 across
        fu, fv = u - np.floor(u), v - np.floor(v)
        q = np.floor(u) * 2 + np.floor(v)
        rise = np.select([q == 0, q == 1, q == 2, q == 3], [fu, fv, 1 - fv, 1 - fu], 0.0)
        inside = (x >= x0) & (x < x1) & (np.abs(y) < half)
        return np.where(inside, low + rise * (high - low), 0.0)

    def footprint(x, y):
        return (x >= x0) & (x < x1) & (np.abs(y) < half)
    walls = [(x0 - 0.05, s * (half + 0.05), x1 + 0.05, s * (half + 0.05), 0.6)
             for s in (-1.0, 1.0)]
    return FnWorld(fn, footprint, walls), x0, x1


def ladder_module(x0=1.6, length=1.2, width=1.0, frame=0.10, pit=0.03, beam=0.06,
                  pits=4):
    """
    Build the slotted ladder frame (photo 3, 4 Nov). Returns (world, x0, x1).

    A frame `frame` high with `pits` slots `pit` high at the bottom, slots
    running across the direction of travel, between 0.6 m walls.
    """
    x1 = x0 + length
    slot = (length - (pits + 1) * beam) / pits

    def fn(x, y):
        inside = (x >= x0) & (x < x1) & (np.abs(y) < width / 2)
        u = x - x0 - beam
        k = np.floor(u / (slot + beam))
        in_slot = ((u >= 0) & (k < pits) & (u - k * (slot + beam) < slot)
                   & (np.abs(y) < width / 2 - beam))
        return np.where(inside, np.where(in_slot, pit, frame), 0.0)

    def footprint(x, y):
        return (x >= x0) & (x < x1) & (np.abs(y) < width / 2)
    walls = [(x0 - 0.05, s * (width / 2 + 0.05), x1 + 0.05, s * (width / 2 + 0.05), 0.6)
             for s in (-1.0, 1.0)]
    return FnWorld(fn, footprint, walls), x0, x1


def course(x0=1.6):
    """
    Blocks, then crossed ramps, then the ladder frame, back to back (photo 2).

    Returns (world, x0, x_end).
    """
    blocks, b0, b1 = block_module(x0)
    ramps, r0, r1 = ramp_module(b1)
    ladder, l0, l1 = ladder_module(r1)
    parts = (blocks, ramps, ladder)

    def fn(x, y):
        return sum(w.height(x, y) for w in parts)

    def footprint(x, y):
        return blocks.on_patch(x, y) | ramps.on_patch(x, y) | ladder.on_patch(x, y)
    walls = [(x0 - 0.05, s * 0.6, l1 + 0.05, s * 0.6, 0.6) for s in (-1.0, 1.0)]
    return FnWorld(fn, footprint, walls, extent=((-1.5, 7.5), (-3.0, 3.0))), x0, l1


# ----------------------------------------------- the modules as measured (6 Nov)
def _walls_along_x(x0, x1, half, h=0.6):
    return [(x0 - 0.05, s * half, x1 + 0.05, s * half, h) for s in (-1.0, 1.0)]


def slot_ladder(x0=1.6, slots=4, slot=0.17, rung=0.05, depth=0.10, length=1.0,
                along=False, walls=True):
    """
    Build the slotted ladder as measured on 6 Nov. Returns (world, x0, x1).

    Rungs 5 cm wide and flush with the floor, slots 17 cm wide and 10 cm deep
    (a negative obstacle: the manual_1 bag shows the rungs at floor level).
    along=False: the slots run across the direction of travel (+x), the robot
    crosses the rungs. along=True: the slots run along it, `length` long.
    """
    width = slots * slot + (slots + 1) * rung                 # 0.93 m
    if along:
        x1, half = x0 + length, width / 2.0
    else:
        x1, half = x0 + width, 0.475

    def fn(x, y):
        if along:
            u, v, vlen = y + width / 2.0, x - x0, length
        else:
            u, v, vlen = x - x0, y + half, 2 * half
        k = np.floor((u - rung) / (slot + rung))
        in_slot = ((u >= rung) & (k >= 0) & (k < slots)
                   & ((u - rung) - k * (slot + rung) < slot)
                   & (v >= rung) & (v <= vlen - rung))
        inside = (x >= x0) & (x < x1) & (np.abs(y) < half)
        return np.where(inside & in_slot, -depth, 0.0)

    def footprint(x, y):
        return (x >= x0) & (x < x1) & (np.abs(y) < half)
    w = _walls_along_x(x0, x1, half + 0.03) if walls else ()
    return FnWorld(fn, footprint, w), x0, x1


def cube_field(x0=1.6, seed=0, nx=8, ny=7, cube=0.12, low=0.01, high=0.10, walls=True):
    """Build the block field as measured (12 x 12 cm, 1 to 10 cm). Returns (world, x0, x1)."""
    rng = np.random.default_rng(seed)
    tops = rng.uniform(low, high, size=(nx, ny))
    x1, half = x0 + nx * cube, ny * cube / 2.0

    def fn(x, y):
        i = np.floor((x - x0) / cube).astype(int)
        j = np.floor((y + half) / cube).astype(int)
        ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
        return np.where(ok, tops[np.clip(i, 0, nx - 1), np.clip(j, 0, ny - 1)], 0.0)

    def footprint(x, y):
        return (x >= x0) & (x < x1) & (np.abs(y) < half)
    w = _walls_along_x(x0, x1, half + 0.03) if walls else ()
    return FnWorld(fn, footprint, w), x0, x1


def roller_field(x0=1.6, top=0.20, radius=0.075, pos=0.33, board=0.02, length=0.96,
                 half=0.42, walls=True, seed=0):
    """
    Build the roller (22 Nov, lite3_tiles docs/PLAN_roller.md). Returns (world, x0, x1).

    A tile board `board` high, `length` along travel (+x) and 2 * `half` across, with a pipe
    of `radius` lying across it (along y) at `pos` of the way in, its top `top` above the floor
    (the height map sees its upper half; the end brackets are left out). It does not roll here:
    the simulator has no feet. `seed` is unused (the other module builders' signature).
    """
    x1 = x0 + length
    xc, zc = x0 + pos * length, top - radius

    def fn(x, y):
        inside = (x >= x0) & (x < x1) & (np.abs(y) < half)
        dx = x - xc
        pipe = np.where(np.abs(dx) < radius,
                        zc + np.sqrt(np.clip(radius * radius - dx * dx, 0.0, None)), 0.0)
        return np.where(inside, np.maximum(board, pipe), 0.0)

    def footprint(x, y):
        return (x >= x0) & (x < x1) & (np.abs(y) < half)
    w = _walls_along_x(x0, x1, half + 0.03) if walls else ()
    return FnWorld(fn, footprint, w), x0, x1


def wedge_field(x0=1.6, size=0.46, slope_deg=15.0, walls=True):
    """
    Build the crossed wedges as measured: four 46 x 46 cm wedges at 15 deg (12 to 13 cm).

    A pinwheel, each wedge rising another way and ending in a vertical drop.
    Returns (world, x0, x1).
    """
    rise = size * math.tan(math.radians(slope_deg))
    x1, half = x0 + 2 * size, size

    def fn(x, y):
        u = (x - x0) / size              # 0..2 along travel
        v = (y + half) / size            # 0..2 across
        fu, fv = u - np.floor(u), v - np.floor(v)
        q = np.floor(u) * 2 + np.floor(v)
        r = np.select([q == 0, q == 1, q == 2, q == 3], [fu, fv, 1 - fv, 1 - fu], 0.0)
        inside = (x >= x0) & (x < x1) & (np.abs(y) < half)
        return np.where(inside, r * rise, 0.0)

    def footprint(x, y):
        return (x >= x0) & (x < x1) & (np.abs(y) < half)
    w = _walls_along_x(x0, x1, half + 0.03) if walls else ()
    return FnWorld(fn, footprint, w), x0, x1


def random_module(seed, x0=1.6, length=1.0, half=0.45, walls=True):
    """
    Build unknown terrain of the course's difficulty. Returns (world, x0, x1).

    Two or three random primitives, overlaid: block grids (6 to 20 cm cells, up
    to 12 cm), wedges (up to 15 deg and 13 cm), trenches (8 to 18 cm wide, up to
    10 cm deep, any direction), bumps (up to +-10 cm), stepping stones. Heights
    stay within -10 .. +13 cm, like the three measured modules.
    """
    rng = np.random.default_rng(1000 + seed)
    x1 = x0 + length
    kinds = rng.choice(['blocks', 'wedges', 'trenches', 'bumps', 'stones'],
                       size=int(rng.integers(2, 4)), replace=False)
    parts = []
    for kind in kinds:
        if kind == 'blocks':
            c = rng.uniform(0.06, 0.20)
            top = rng.uniform(0.0, 0.12, size=(40, 40))
            off = rng.uniform(0, c, size=2)
            parts.append(('max', lambda x, y, c=c, top=top, off=off: top[
                np.clip(np.floor((x - x0 + off[0]) / c).astype(int), 0, 39),
                np.clip(np.floor((y + half + off[1]) / c).astype(int), 0, 39)]))
        elif kind == 'wedges':
            s = rng.uniform(0.25, 0.5)
            ang = math.radians(rng.uniform(5.0, 15.0))
            th = rng.uniform(0, 2 * math.pi)

            def wedge(x, y, s=s, ang=ang, th=th):
                u = (x - x0) * math.cos(th) + y * math.sin(th)
                return np.minimum(np.mod(u, s) * math.tan(ang), 0.13)
            parts.append(('max', wedge))
        elif kind == 'trenches':
            w = rng.uniform(0.08, 0.18)
            pitch = w + rng.uniform(0.05, 0.20)
            depth = rng.uniform(0.04, 0.10)
            th = rng.choice([0.0, math.pi / 2, math.pi / 4, rng.uniform(0, math.pi)])

            def trench(x, y, w=w, pitch=pitch, depth=depth, th=th):
                u = (x - x0) * math.cos(th) + y * math.sin(th)
                return np.where(np.mod(u, pitch) < w, -depth, 0.0)
            parts.append(('min', trench))
        elif kind == 'bumps':
            n = int(rng.integers(3, 7))
            cx = rng.uniform(x0, x1, n)
            cy = rng.uniform(-half, half, n)
            amp = rng.uniform(-0.10, 0.10, n)
            sig = rng.uniform(0.06, 0.15, n)

            def bumps(x, y, cx=cx, cy=cy, amp=amp, sig=sig):
                h = np.zeros(np.broadcast(x, y).shape)
                for k in range(len(cx)):
                    h = h + amp[k] * np.exp(-((x - cx[k]) ** 2 + (y - cy[k]) ** 2)
                                            / (2 * sig[k] ** 2))
                return np.clip(h, -0.10, 0.12)
            parts.append(('add', bumps))
        else:   # stepping stones
            c = rng.uniform(0.15, 0.25)
            gap = rng.uniform(0.04, 0.10)
            hs = rng.uniform(0.05, 0.12, size=(20, 20))

            def stones(x, y, c=c, gap=gap, hs=hs):
                i = np.floor((x - x0) / (c + gap)).astype(int)
                j = np.floor((y + half) / (c + gap)).astype(int)
                on = (np.mod(x - x0, c + gap) < c) & (np.mod(y + half, c + gap) < c)
                return np.where(on, hs[np.clip(i, 0, 19), np.clip(j, 0, 19)], 0.0)
            parts.append(('max', stones))

    def fn(x, y):
        h = np.zeros(np.broadcast(x, y).shape)
        for op, f in parts:
            v = f(x, y)
            h = np.maximum(h, v) if op == 'max' else np.minimum(h, v) if op == 'min' else h + v
        inside = (x >= x0) & (x < x1) & (np.abs(y) < half)
        return np.where(inside, np.clip(h, -0.10, 0.13), 0.0)

    def footprint(x, y):
        return (x >= x0) & (x < x1) & (np.abs(y) < half)
    w = _walls_along_x(x0, x1, half + 0.05) if walls else ()
    world = FnWorld(fn, footprint, w)
    world.kinds = list(kinds)
    return world, x0, x1


def l_course():
    """
    Build the course as the manual_1 bag shows it (6 Nov). Returns (world, waypoints, modules).

    An approach corridor along +x ends on the ladder (slots across), with the back
    wall straight ahead; the course turns left on the ladder and runs along +y
    over the crossed wedges and the block field, between walls 1.02 m apart.
    """
    lad, _, _ = slot_ladder(0.5, walls=False)
    xa, xb = 0.5, 0.5 + 0.93                                 # the corridor along +y
    wedge_y0, cube_y0 = 0.475, 0.475 + 0.92
    cubes_end = cube_y0 + 0.84

    wedge_w, _, _ = wedge_field(0.0, walls=False)
    cube_w, _, _ = cube_field(0.0, seed=7, walls=False)

    def wedges(x, y):
        # wedge_field() turned to run along +y, centred on the corridor.
        return wedge_w.fn(y - wedge_y0, -(x - (xa + xb) / 2.0))

    def cubes(x, y):
        return cube_w.fn(y - cube_y0, -(x - (xa + xb) / 2.0))

    def fn(x, y):
        return lad.fn(x, y) + wedges(x, y) + cubes(x, y)

    def footprint(x, y):
        on_lad = lad.footprint(x, y)
        on_wedge = (np.abs(x - (xa + xb) / 2.0) < 0.46) & (y >= wedge_y0) & (y < cube_y0)
        on_cube = (np.abs(x - (xa + xb) / 2.0) < 0.42) & (y >= cube_y0) & (y < cubes_end)
        return on_lad | on_wedge | on_cube
    walls = [(-1.0, -0.52, xb + 0.06, -0.52, 0.6),           # right side, approach + ladder
             (-1.0, 0.52, xa - 0.04, 0.52, 0.6),             # left side of the approach
             (xb + 0.04, -0.52, xb + 0.04, 3.6, 0.6),        # back wall, straight ahead
             (xa - 0.04, 0.52, xa - 0.04, 3.6, 0.6)]         # inner wall of the run along +y
    world = FnWorld(fn, footprint, walls, extent=((-1.5, 3.0), (-1.5, 4.5)))
    waypoints = [((xa + xb) / 2.0, 0.0), ((xa + xb) / 2.0, 3.4)]
    modules = {'ladder': (xa, xb, -0.475, 0.475), 'wedges': (xa, xb, wedge_y0, cube_y0),
               'cubes': (xa, xb, cube_y0, cubes_end)}
    return world, waypoints, modules


def body_hits_wall(world: 'FnWorld', robot: 'SimRobot', margin: float = 0.0) -> bool:
    """Check whether the robot's body rectangle overlaps any wall segment."""
    if not getattr(world, 'wall_segs', None):
        return False
    hl, hw = robot.p.robot.body_length / 2.0 + margin, robot.p.robot.body_width / 2.0 + margin
    c, s = math.cos(robot.yaw), math.sin(robot.yaw)
    for x0, y0, x1, y1, _ in world.wall_segs:
        n = max(2, int(math.hypot(x1 - x0, y1 - y0) / 0.01))
        px = np.linspace(x0, x1, n) - robot.x
        py = np.linspace(y0, y1, n) - robot.y
        u, v = c * px + s * py, -s * px + c * py
        if np.any((np.abs(u) <= hl) & (np.abs(v) <= hw)):
            return True
    return False


class SimRobot:

    def __init__(self, x, y, yaw, params: Params, seed=1, imu_offset_deg=(0.0, 0.0)):
        self.x, self.y, self.yaw = x, y, yaw
        self.imu_offset = tuple(math.radians(v) for v in imu_offset_deg)  # roll, pitch
        self.p = params
        self.feet_body = foot_positions_body(params.robot.foot_x, params.robot.foot_y)
        self.rng = np.random.default_rng(seed)

    def feet_world(self):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        r = np.array([[c, -s], [s, c]])
        return self.feet_body @ r.T + np.array([self.x, self.y])

    def feet_heights(self, world: World):
        f = self.feet_world()
        return world.height(f[:, 0], f[:, 1])

    def attitude(self, world: World):
        h = self.feet_heights(world)
        fx, fy = self.p.robot.foot_x, self.p.robot.foot_y
        pitch = math.atan2((h[2] + h[3]) / 2 - (h[0] + h[1]) / 2, 2 * fx)
        roll = math.atan2((h[0] + h[2]) / 2 - (h[1] + h[3]) / 2, 2 * fy)
        z = float(h.mean()) + self.p.robot.nominal_base_height
        return roll, pitch, z

    def imu(self, world: World, noise_deg=0.4, rate_noise=0.05, walking=True):
        """Roll, pitch (rad) and body rates (rad/s). walking=False: standing still."""
        roll, pitch, _ = self.attitude(world)
        on = bool(np.any(self.feet_heights(world) > 0.01))
        k = (3.0 if on else 1.0) if walking else 0.25
        n = math.radians(noise_deg) * k
        roll, pitch = roll + self.imu_offset[0], pitch + self.imu_offset[1]
        return (roll + self.rng.normal(0, n), pitch + self.rng.normal(0, n),
                self.rng.normal(0, rate_noise * k), self.rng.normal(0, rate_noise * k),
                self.rng.normal(0, rate_noise * k))

    def t_odom_base(self, world: World):
        roll, pitch, z = self.attitude(world)
        return make_transform(rpy_to_rot(roll, pitch, self.yaw), [self.x, self.y, z])

    def step(self, cmd: Cmd, dt: float):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        self.x += (c * cmd.vx - s * cmd.vy) * dt
        self.y += (s * cmd.vx + c * cmd.vy) * dt
        self.yaw += cmd.wz * dt


def goal_planner(robot: SimRobot, goal, mode='forward', speed=0.35):
    dx, dy = goal[0] - robot.x, goal[1] - robot.y
    dist = math.hypot(dx, dy)
    if dist < 0.10:
        return Cmd.zero()
    c, s = math.cos(robot.yaw), math.sin(robot.yaw)
    ex, ey = c * dx + s * dy, -s * dx + c * dy
    if mode == 'lateral':
        k = min(speed, 0.8 * dist) / dist
        return Cmd(ex * k, ey * k, 0.0)
    err = math.atan2(ey, ex)
    wz = max(-0.6, min(0.6, 1.5 * err))
    vx = min(speed, 0.8 * dist) if abs(err) < 0.5 else 0.05
    return Cmd(vx, 0.0, wz)


class Episode:

    def __init__(self, world, robot, goal, params, mode='forward', planner_on=True,
                 sensors_on=True):
        self.world, self.robot, self.p = world, robot, params
        # goal: one (x, y), or a list of waypoints (the next one once within 0.15 m)
        self.waypoints = list(goal) if goal and isinstance(goal[0], (tuple, list)) else [goal]
        self.goal = self.waypoints[0]
        self.wall_contact = 0             # ticks the body overlapped a wall
        self.mode = mode
        self.planner_on = planner_on
        self.sensors_on = sensors_on      # False: the map never sees anything (blind)
        self.pipe = UnevenTerrainPipeline(params)
        self.mapper = SimMapper()
        self.log = []
        self.events = []
        self.switch_poses = {}
        self.published = []               # TickResult.publish_cmd per tick

    def pose(self):
        return self.robot.t_odom_base(self.world)

    def _map_tick(self, t):
        w, r = self.world, self.robot
        pts = w.scan(r.x, r.y, r.yaw) if self.sensors_on else np.zeros((0, 3))
        self.mapper.fuse(pts, self.pose())
        snap = self.mapper.publish()
        if snap is not None:
            self.pipe.set_map(t, snap)

    def prime(self, duration=1.2, dt=0.05):
        """Stand still before t = 0 (as the real robot does): IMU baseline, first maps."""
        w, r, pipe = self.world, self.robot, self.pipe
        for k in range(int(round(duration / dt))):
            t = -duration + k * dt
            pipe.add_imu(t, *r.imu(w, walking=False))
            pipe.update_base_pose(t, self.pose())
            if k % 2 == 0:
                self._map_tick(t)
        return self

    def run(self, duration=60.0, dt=0.05, until_flat_after_crossing=True, confirm=False):
        if self.pipe.level_rp is None:
            self.prime(dt=dt)
        t = 0.0
        crossed = False
        while t < duration:
            w, r, pipe = self.world, self.robot, self.pipe
            pipe.update_base_pose(t, self.pose())
            roll, pitch, wx, wy, wz = r.imu(w)
            pipe.add_imu(t, roll, pitch, wx, wy, wz)
            if int(round(t / dt)) % 2 == 0:
                self._map_tick(t)
            if (len(self.waypoints) > 1
                    and math.hypot(self.goal[0] - r.x, self.goal[1] - r.y) < 0.15):
                self.waypoints.pop(0)
                self.goal = self.waypoints[0]
            if self.planner_on:
                pipe.set_planner_cmd(t, goal_planner(r, self.goal, self.mode))
            if body_hits_wall(w, r):
                self.wall_contact += 1
            res = pipe.tick(t)
            self.published.append(res.publish_cmd)
            if confirm and res.awaiting_confirm:
                pipe.sm.confirm()
            for e in res.events:
                self.events.append((round(t, 2), e))
                if e.startswith('[') and '->' in e.split(']')[0]:
                    new = e.split('-> ')[1].split(']')[0]
                    self.switch_poses.setdefault(new, (r.x, r.y, r.yaw, t))
            on = bool(np.any(w.on_patch(*r.feet_world().T)))
            self.log.append({'t': t, 'state': res.state, 'x': r.x, 'y': r.y, 'yaw': r.yaw,
                             'on_patch': on, 'gait': pipe.sm.believed_gait,
                             'cmd': res.cmd})
            if res.state in (State.CROSSING, State.EXIT_CONFIRM):
                crossed = True
            if until_flat_after_crossing and crossed and res.state == State.FLAT:
                break
            if res.state == State.ABORTED:
                break
            r.step(res.cmd, dt)
            t += dt
        return self

    def states_visited(self):
        out = []
        for row in self.log:
            if not out or out[-1] != row['state']:
                out.append(row['state'])
        return out

    def dump(self):
        return '\n'.join(f'{t:6.2f} {e}' for t, e in self.events)
