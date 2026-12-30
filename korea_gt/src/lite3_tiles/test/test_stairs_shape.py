"""lite3_tiles.module_kind: the stairs' shape and the stairs mask (21 Nov), synthetic and real."""
import json
import math
import os

from lite3_tiles.module_kind import (classify, KindParams, mask_patch, ModuleMap, stairs_mask,
                                     stairs_shape)
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
N = 18
FROM_MINUS_U = (-1.0, 0.0)          # the viewer on the tile's -u side


def coords():
    s = (np.arange(N) + 0.5) * 0.04 - 0.36
    return np.meshgrid(s, s, indexing='ij')     # U[iu, iv], V[iu, iv]


def noisy(h, seed=0, sd=0.004):
    return h + np.random.default_rng(seed).normal(0, sd, h.shape)


def lab_stairs(first=-0.44, along='u', sign=1, top=True, yaw_deg=0.0, floor=0.0):
    """
    Make the lab's / course's stairs (4 Nov).

    Risers 14 / 12 / 12 cm, 20 cm treads, an 18 cm top, then down 12 / 12 / 14 cm (top=False:
    no way down in the patch). `first`: the first riser on the climb axis (tile coordinates);
    yaw_deg: the tile grid that far off the stairs.
    """
    U, V = coords()
    a = math.radians(yaw_deg)
    x = U * math.cos(a) + V * math.sin(a) if along == 'u' else V * math.cos(a) - U * math.sin(a)
    x = sign * x - first                # past the first riser
    h = np.full(U.shape, floor)
    for d, r in ((0.0, 0.14), (0.20, 0.12), (0.40, 0.12)):
        h += np.where(x >= d, r, 0.0)
    if top:
        for d, r in ((0.58, 0.12), (0.78, 0.12), (0.98, 0.14)):
            h -= np.where(x >= d, r, 0.0)
    return h


def blur(h, axis=0):
    """Smear the edges over about a cell, as the mapper does."""
    e = np.pad(h, [(1, 1) if a == axis else (0, 0) for a in range(2)], mode='edge')
    lo, hi = (e[:-2], e[2:]) if axis == 0 else (e[:, :-2], e[:, 2:])
    return 0.5 * h + 0.25 * (lo + hi)


def kind(raw, feet=0.0, toward=FROM_MINUS_U, p=KindParams()):
    return classify(mask_patch(raw, feet, p), p, stairs=stairs_mask(raw, feet, p),
                    toward=toward)


# --- real stairs ------------------------------------------------------------------------------

@pytest.mark.parametrize('seed', range(3))
@pytest.mark.parametrize('feet', [0.0, -0.13])          # from the floor, from the low tile
@pytest.mark.parametrize('first', [-0.44, -0.30, -0.20, -0.55])
def test_the_stairs_read_stairs_from_the_floor_and_from_the_low_tile(seed, feet, first):
    r = kind(noisy(blur(lab_stairs(first)), seed), feet)
    assert r.kind == 'stairs' and r.rises in ('+u', '+-u'), r
    assert r.cover >= 0.9


def test_the_module_mask_alone_threw_the_stairs_away():
    # From the low tile (13 cm down) the module mask (wall_above, from the feet) keeps none of
    # the treads; the stairs mask (from the patch's own lowest level) keeps them all.
    raw = noisy(lab_stairs(-0.44))
    assert np.isfinite(mask_patch(raw, -0.13)).mean() < 0.05
    assert np.isfinite(stairs_mask(raw, -0.13)).mean() == 1.0
    assert kind(raw, -0.13).kind == 'stairs'


@pytest.mark.parametrize('yaw', [-6.0, -3.0, 3.0, 6.0])
def test_the_grid_a_few_degrees_off_the_stairs(yaw):
    r = kind(noisy(blur(lab_stairs(-0.30, top=False, yaw_deg=yaw))), -0.13)
    assert r.kind == 'stairs' and r.rises == '+u', (yaw, r)


def test_partial_views():
    st = noisy(lab_stairs(-0.44))
    U, V = coords()
    for name, hide in (('left half', V > 0), ('right 40 %', V < -0.07),
                       ('the far third', U > 0.12)):
        r = kind(np.where(hide, np.nan, st), -0.13)
        assert r.kind == 'stairs', (name, r)
    # one riser only (the near half from the low tile): not enough for the stairs' shape
    assert kind(np.where(U > 0.0, np.nan, st), -0.13).kind != 'stairs'


def test_seen_from_the_side_and_both_ways_up():
    r = kind(noisy(lab_stairs(along='v')), toward=(1.0, 0.0))
    assert r.kind == 'stairs' and r.rises == '+-v', r
    r = kind(noisy(lab_stairs(along='v', top=False, sign=-1, first=-0.30)),
             toward=(1.0, 0.0))
    assert r.kind == 'stairs' and r.rises == '-v', r


def test_stairs_going_down_from_the_viewer_are_not_climbable_stairs():
    down = noisy(lab_stairs(-0.30, top=False))         # climbs +u: the viewer at +u is on top
    r = kind(down, toward=(1.0, 0.0))
    assert r.kind == 'unsure' and 'going down' in r.why, r
    assert kind(down, toward=(-1.0, 0.0)).kind == 'stairs'
    assert kind(down, toward=None).rises == '+u'           # no viewer: only the shape
    p = KindParams(stairs_down=True)
    assert kind(down, toward=(1.0, 0.0), p=p).kind == 'stairs'
    # both ways up (a top in the patch): climbable from either side
    assert kind(noisy(lab_stairs(-0.44)), toward=(1.0, 0.0)).kind == 'stairs'


def test_the_shape_reports_the_risers():
    st = stairs_shape(stairs_mask(noisy(lab_stairs(-0.20, top=False)), 0.0))
    assert st['rises'] == '+u' and st['risers'] == 3
    assert [round(x, 2) for x in st['heights']] == pytest.approx([0.14, 0.12, 0.12], abs=0.02)


# --- not the stairs ---------------------------------------------------------------------------

def _box(u0, u1, v0, v1, h):
    U, V = coords()
    return np.where((U >= u0) & (U < u1) & (V >= v0) & (V < v1), h, 0.0)


def _props(seed):
    """Make a room's props: boxes, a QR stand, a board, at random places and heights."""
    rng = np.random.default_rng(seed)
    h = np.zeros((N, N))
    for _ in range(rng.integers(1, 4)):
        u0, v0 = rng.uniform(-0.36, 0.2, 2)
        du, dv = rng.uniform(0.08, 0.35, 2)
        h = np.maximum(h, _box(u0, u0 + du, v0, v0 + dv, rng.uniform(0.08, 0.45)))
    return h


def _ramp(deg, axis=0):
    U, V = coords()
    return math.tan(math.radians(deg)) * ((U if axis == 0 else V) + 0.36)


def _blocks(seed, hmax=0.10):
    rng = np.random.default_rng(seed)
    tops = rng.uniform(0.01, hmax, size=(8, 8))
    U, V = coords()
    i = np.clip(((U + 0.36) / 0.12).astype(int), 0, 7)
    j = np.clip(((V + 0.36) / 0.12).astype(int), 0, 7)
    return tops[i, j]


NOT_STAIRS = {
    'box 15 cm': _box(-0.15, 0.15, -0.15, 0.15, 0.15),
    'box 30 cm': _box(-0.10, 0.10, -0.10, 0.10, 0.30),
    'box at the edge 25 cm': _box(0.1, 0.4, -0.4, 0.4, 0.25),
    'QR stand 40 cm': _box(-0.04, 0.04, -0.04, 0.04, 0.40),
    'two boxes side by side': np.maximum(_box(-0.3, 0.0, -0.3, 0.0, 0.15),
                                         _box(0.0, 0.3, 0.0, 0.3, 0.30)),
    'half tile step 10 cm': np.where(coords()[0] > 0, 0.10, 0.0),
    'one riser 13 cm (a box edge)': np.where(coords()[0] > 0, 0.13, 0.0),
    'wall at the edge': np.where(coords()[0] > 0.25, 0.6, 0.0),
    'ramp 15 deg one way': _ramp(15),
    'ramp 17 deg one way': _ramp(17),
    'ramp 20 deg one way': _ramp(20),
    'ramp 25 deg one way': _ramp(25, axis=1),
    'blocks 10 cm': _blocks(0),
    'blocks 10 cm from the low tile': _blocks(1) + 0.13,
    'low flat tile (13 cm down)': np.full((N, N), -0.13),
    'curtain strips 12 cm': np.where(((coords()[1] + 5) % 0.2) < 0.04, 0.12, 0.0),
    'hurdles 10 cm': np.where((np.abs(coords()[0] - 0.18) < 0.03)
                              | (np.abs(coords()[0] + 0.18) < 0.03), 0.10, 0.0),
}


@pytest.mark.parametrize('name', sorted(NOT_STAIRS))
@pytest.mark.parametrize('feet', [0.0, -0.13])
def test_props_ramps_blocks_are_not_stairs(name, feet):
    r = kind(noisy(blur(NOT_STAIRS[name])), feet)
    assert r.kind != 'stairs', (name, r)


@pytest.mark.parametrize('seed', range(40))
def test_random_room_props_are_not_stairs(seed):
    r = kind(noisy(blur(_props(seed)), seed), 0.0)
    assert r.kind != 'stairs', (seed, r)


def test_a_steep_one_way_ramp_and_high_props_are_unsure_not_stairs():
    # They rise more than any module (the old 'stairs' rule): now 'unsure'.
    for h in (_ramp(17), _ramp(20)):
        r = kind(noisy(h))
        assert r.kind == 'unsure' and 'not the stairs' in r.why, r


def test_reviewer_synthetic_cases():
    # The reviewer's synth.py (21 Nov): 16 cm risers every 25 cm read stairs up and side-on,
    # going down (viewer at the top) not; the rest never stairs.
    U, V = coords()

    def st(up=True, axis=U):
        k = np.floor((axis + 0.36 + 0.05) / 0.25)
        return 0.16 * k if up else -0.16 * k
    assert kind(noisy(st()), toward=(-1.0, 0.0)).kind == 'stairs'
    assert kind(noisy(st(axis=V)), toward=(-1.0, 0.0)).kind == 'stairs'
    assert kind(noisy(st(up=False)), toward=(-1.0, 0.0)).kind == 'unsure'   # down from here
    ph = (U + 5) % 0.22
    others = [np.where(ph < 0.05, 0.10, 0.0), np.tan(np.radians(15)) * np.abs(U),
              np.where((np.abs(U) < 0.15) & (np.abs(V) < 0.15), 0.15, 0.0),
              np.where((np.abs(U) < 0.1) & (np.abs(V) < 0.1), 0.30, 0.0),
              np.where(((V + 5) % 0.2) < 0.04, 0.12, 0.0),
              np.maximum(0, np.sqrt(np.clip(0.05 ** 2 - (((U + 5) % 0.18) - 0.09) ** 2, 0,
                                            None)) * 2),
              np.random.default_rng(0).normal(0, 0.02, U.shape)]
    for h in others:
        assert kind(noisy(h)).kind != 'stairs'


# --- the masks --------------------------------------------------------------------------------

def test_the_stairs_mask_is_relative_to_the_patch_lowest_level():
    U, V = coords()
    h = np.where(U > 0.0, 0.38, 0.0)                    # the stairs' top beside their floor
    h[:, -2:] = 0.65                                   # an arena wall 65 cm above the floor
    h[0, 0] = -0.5                                     # a hole
    for feet in (0.0, -0.13, 0.10):
        m = stairs_mask(h, feet)
        assert np.all(np.isfinite(m[:, :-2][1:])), feet
        assert np.all(np.isnan(m[:, -2:])) and np.isnan(m[0, 0])
    # the module mask is as before: walls from the feet
    assert np.isnan(mask_patch(h, 0.0)[N - 1, 0]) and np.isfinite(mask_patch(h, 0.2)[N - 1, 0])
    assert np.all(np.isnan(stairs_mask(np.full((N, N), np.nan), 0.0)))


# --- real patches -----------------------------------------------------------------------------

def test_real_patches_from_the_bags():
    # Unmasked patches relative to the feet (stairs_eval.py's cache, 21 Nov): the stairs of
    # course 2 (lab) and course 3 (V runs) seen from the tiles before them and beside them,
    # and views the old rule called 'stairs' that were not: the room's props, the ramps, the
    # blocks, the low tile.
    d = np.load(os.path.join(HERE, 'data', 'stairs_patches.npz'))
    meta = json.loads(str(d['meta']))
    n = {'stairs': 0, 'not': 0}
    for name, m in meta.items():
        r = kind(d[name].astype(np.float64), 0.0, m['toward'])
        if name.startswith('stairs'):
            assert r.kind == 'stairs', (name, r)
            n['stairs'] += 1
        else:
            assert r.kind != 'stairs', (name, r)
            n['not'] += 1
    assert n['stairs'] >= 6 and n['not'] >= 10, n


def test_module_map_finds_the_stairs_from_the_low_tile():
    # A map grid with the stairs on tile (0, 1) climbing +v and the robot on a low tile
    # (0, 0) 13 cm down: the risers are 27-51 cm above the feet.
    from lite3_tiles.tiles import TileGrid
    g = TileGrid(0.0, 0.0, 0.0)
    res, n, origin = 0.04, 100, (-50, -50)
    xs = (np.arange(n) + origin[0] + 0.5) * res
    X, Y = np.meshgrid(xs, xs, indexing='ij')
    H = np.zeros((n, n))
    H[(np.abs(X) < 0.5) & (np.abs(Y) < 0.5)] = -0.13
    on = (np.abs(X) < 0.5) & (np.abs(Y - 1) < 0.5)
    y = Y - 0.56                                       # the first riser 6 cm into the tile
    stairs = sum(np.where(y >= d, r, 0.0) for d, r in ((0.0, 0.14), (0.2, 0.12), (0.4, 0.12)))
    H[on] = stairs[on]
    H = noisy(H, 3)
    mm = ModuleMap()
    for _ in range(6):
        mm.update(H, None, origin, res, g, (0.0, 0.0), -0.13)
    assert mm.get((0, 1)) == ('stairs', None), mm.last.get((0, 1))
    assert mm.last[(0, 1)].rises == '+v'
    assert all(k[0] != 'stairs' for t, k in mm.kinds.items() if t != (0, 1)), mm.kinds
