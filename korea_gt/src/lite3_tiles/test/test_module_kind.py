"""lite3_tiles.module_kind: ladder / blocks / ramps / flat from height patches, votes, the map."""
import math
import os

from lite3_tiles.module_kind import (classify, describe, KindParams, KindResult, KindVotes,
                                     ladder_case, mask_patch, ModuleMap, stairs_mask,
                                     tile_patch, VoteParams)
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
STEP = 0.04
N = 18                                      # 0.72 m inner patch, 4 cm cells


def coords():
    s = (np.arange(N) + 0.5) * STEP - 0.36
    return np.meshgrid(s, s, indexing='ij')     # U[iu, iv], V[iu, iv]


def ladder(slots='v', noise=0.004, seed=0, depth=0.10, smooth=True):
    """Slots 17 cm, rungs 5 cm, pitch 22 cm; heights change along the axis across the slots."""
    U, V = coords()
    x = (U if slots == 'v' else V) + 0.465
    k = np.floor((x - 0.05) / 0.22)
    in_slot = ((x - 0.05) - k * 0.22 < 0.17) & (k >= 0) & (k < 4)
    h = np.where(in_slot, -depth, 0.0)
    if smooth:      # the mapper's 0.9 quantile and Kalman blur the slot edges by about a cell
        h = 0.5 * h + 0.25 * (np.roll(h, 1, axis=0 if slots == 'v' else 1)
                              + np.roll(h, -1, axis=0 if slots == 'v' else 1))
    return h + np.random.default_rng(seed).normal(0, noise, h.shape)


def blocks(seed=0, noise=0.003):
    rng = np.random.default_rng(seed)
    tops = rng.uniform(0.01, 0.10, size=(8, 8))
    U, V = coords()
    i = np.clip(((U + 0.36) / 0.12).astype(int), 0, 7)
    j = np.clip(((V + 0.36) / 0.12).astype(int), 0, 7)
    h = tops[i, j]
    h = 0.6 * h + 0.1 * (np.roll(h, 1, 0) + np.roll(h, -1, 0) + np.roll(h, 1, 1)
                         + np.roll(h, -1, 1))
    return h + rng.normal(0, noise, h.shape)


def ramps(noise=0.002, seed=0):
    """Four wedges at 15 deg, a pinwheel (one per quarter, each rising another way)."""
    U, V = coords()
    t = math.tan(math.radians(15))
    q = (U >= 0).astype(int) * 2 + (V >= 0).astype(int)
    fu, fv = (U + 0.36) % 0.36, (V + 0.36) % 0.36
    h = np.select([q == 0, q == 1, q == 2, q == 3], [fu * t, fv * t, (0.36 - fv) * t,
                                                     (0.36 - fu) * t])
    return h + np.random.default_rng(seed).normal(0, noise, h.shape)


def flat(noise=0.004, seed=0):
    return np.random.default_rng(seed).normal(0, noise, (N, N))


def stairs(seed=0):
    """Risers every 20 cm, 15 cm each, unmasked (seen from the floor at height 0)."""
    U, V = coords()
    h = np.floor((U + 0.36) / 0.20) * 0.15
    return h + np.random.default_rng(seed).normal(0, 0.003, h.shape)


def kind(raw, feet=0.0, toward=None, p=KindParams()):
    """Classify an unmasked patch as ModuleMap does (both masks)."""
    return classify(mask_patch(raw, feet, p), p, stairs=stairs_mask(raw, feet, p),
                    toward=toward)


@pytest.mark.parametrize('slots', ['u', 'v'])
@pytest.mark.parametrize('seed', range(5))
def test_a_ladder_and_which_way_its_slots_run(slots, seed):
    r = classify(ladder(slots, seed=seed))
    assert r.kind == 'ladder' and r.slots == slots, r


@pytest.mark.parametrize('seed', range(5))
def test_blocks_ramps_flat_are_not_a_ladder(seed):
    # blocks: 'unsure' on a single map is fine (64 % blocks / 36 % unsure on the bags), never
    # another kind
    assert classify(blocks(seed)).kind in ('blocks', 'unsure')
    assert classify(ramps(seed=seed)).kind == 'ramps'
    assert classify(flat(seed=seed)).kind == 'flat'
    assert kind(stairs(seed)).kind != 'ladder'


@pytest.mark.parametrize('seed', range(5))
def test_the_stairs_read_stairs_and_the_others_do_not(seed):
    # 16 Nov K2: the stairs read 'blocks'. 21 Nov: the stairs' shape on the stairs mask (all
    # three risers stay); the module mask alone keeps one riser: not the stairs' shape.
    r = kind(stairs(seed), toward=(-1.0, 0.0))
    assert r.kind == 'stairs' and r.rises == '+u', r
    assert classify(mask_patch(stairs(seed), 0.0)).kind != 'stairs'
    for h in (blocks(seed), ramps(seed=seed), flat(seed=seed), ladder('u', seed=seed)):
        assert classify(h).kind != 'stairs' and kind(h).kind != 'stairs'


def test_most_blocks_read_blocks():
    assert sum(classify(blocks(s)).kind == 'blocks' for s in range(10)) >= 6


def test_half_seen_or_walled_patches():
    h = ladder('v')
    h[:, N // 2 + 3:] = np.nan                     # 30 % seen: unsure, never a wrong kind
    h[:N // 3, :] = np.nan
    assert classify(h).kind in ('unsure', 'ladder')
    w = ladder('v')
    w[:, -2:] = 0.55                               # a wall's foot along the patch edge
    r = classify(mask_patch(w, 0.0))
    assert r.kind == 'ladder' and r.slots == 'v', r
    assert classify(np.full((N, N), np.nan)).kind == 'unsure'


def test_real_patches_from_the_bags():
    # Patches cut from the robot's height maps (15 Nov survey of 87 bags): course 2's ladder
    # (slots along v), the 11-12 Nov course's (slots along u), blocks, ramps, flat, the dead end.
    d = np.load(os.path.join(HERE, 'data', 'module_patches.npz'))
    for name in d.files:
        r = classify(d[name])
        want = name.split('_')[0]
        if want == 'ladder':
            # a single map may be unsure (the vote then waits); never another kind, never the
            # wrong slots
            assert r.kind in ('ladder', 'unsure'), (name, r)
            if r.kind == 'ladder':
                assert r.slots == name.split('_')[1], (name, r)
        elif want == 'deadend':
            assert r.kind != 'ladder', (name, r)
        else:
            assert r.kind == want, (name, r)
    n = sum(classify(d[k]).kind == 'ladder' for k in d.files if k.startswith('ladder'))
    assert n >= 4, n


def test_ladder_case_from_the_slots_and_the_heading():
    # heading 0 +u, 1 +v, 2 -u, 3 -v; slots along v entered along u: across them (C)
    assert ladder_case('v', 0) == 'C' and ladder_case('v', 2) == 'C'
    assert ladder_case('u', 1) == 'C' and ladder_case('u', 3) == 'C'
    assert ladder_case('u', 0) == 'D' and ladder_case('v', 1) == 'D'
    assert ladder_case(None, 0) is None


def r_(kind, slots=None, cover=0.9):
    return KindResult(kind, slots, cover)


def test_votes_need_a_clear_majority_and_freeze():
    v = KindVotes(VoteParams(window=10, need=5, share=0.7))
    t = (1, 0)
    for _ in range(4):
        assert v.add(t, r_('ladder', 'v'), 1.0) is None
    assert v.add(t, r_('ladder', 'v'), 1.0) == ('ladder', 'v')
    for _ in range(3):
        v.add(t, r_('ladder', 'u'), 1.0)               # 5 v, 3 u: no new winner, v held
    assert v.get(t) == ('ladder', 'v')
    for _ in range(3):
        v.add(t, r_('ladder', 'v'), 1.0)               # 7 v of the last 10
    assert v.get(t) == ('ladder', 'v')
    for _ in range(20):
        v.add(t, r_('unsure'), 1.0)                    # unsure, far or half seen: not counted
        v.add(t, r_('blocks', cover=0.3), 1.0)
        v.add(t, r_('blocks'), 3.0)
    assert v.get(t) == ('ladder', 'v')
    v.freeze(t)
    for _ in range(20):
        v.add(t, r_('blocks'), 1.0)
    assert v.get(t) == ('ladder', 'v')


def test_a_held_kind_survives_stray_verdicts_but_not_a_new_winner():
    # 17 Nov C6 (replayed): (1, 1) at 7 ladder of 10 dropped to 'unknown' at one stray
    # 'blocks' and came back a second later, 11 times in the run.
    v = KindVotes(VoteParams(window=10, need=5, share=0.7, keep=4))
    t = (1, 1)
    for _ in range(7):
        v.add(t, r_('ladder', 'u'), 1.0)
    for _ in range(3):
        v.add(t, r_('blocks'), 1.0)
    assert v.get(t) == ('ladder', 'u')                 # 7 / 10
    v.add(t, r_('stairs'), 1.0)
    v.add(t, r_('blocks'), 1.0)
    assert v.get(t) == ('ladder', 'u')                 # 5 / 10: no other kind won, held
    for _ in range(3):
        v.add(t, r_('blocks'), 1.0)
    assert v.get(t) == ('blocks', None)                # 7 blocks of the last 10: a new winner
    for _ in range(4):
        v.add(t, r_('stairs'), 1.0)                    # blocks 6, stairs 4 ... still held
    assert v.get(t) == ('blocks', None)
    for _ in range(3):
        v.add(t, r_('stairs'), 1.0)                    # blocks 3 < keep, stairs 7: stairs
    assert v.get(t) == ('stairs', None)


def test_a_far_wrong_view_is_overturned_by_closer_ones():
    # 13 Nov L4l: course 2's ladder 2 tiles away behind the blocks read 'blocks' at first.
    v = KindVotes()
    t = (0, 2)
    for _ in range(6):
        v.add(t, r_('blocks'), 2.0)
    assert v.get(t) == ('blocks', None)
    for _ in range(8):
        v.add(t, r_('ladder', 'v'), 1.2)
    assert v.get(t) == ('ladder', 'v')


def test_module_map_on_a_height_grid():
    # A map grid (4 cm, odom frame) with the ladder on tile (1, 0) and blocks on (1, 1); the
    # tile grid turned 30 deg: patches are cut on the grid's own axes.
    from lite3_tiles.tiles import TileGrid
    yaw = math.radians(30)
    g = TileGrid(0.0, 0.0, yaw)
    res, n = 0.04, 150
    origin = (-75, -75)
    xs = (np.arange(n) + origin[0] + 0.5) * res
    X, Y = np.meshgrid(xs, xs, indexing='ij')
    uv = g.to_local(np.stack([X, Y], axis=-1))
    U, V = uv[..., 0], uv[..., 1]
    H = np.zeros((n, n))
    on = (np.abs(U - 1) < 0.47) & (np.abs(V) < 0.47)
    x = U - 1 + 0.465
    k = np.floor((x - 0.05) / 0.22)
    H[on & ((x - 0.05) - k * 0.22 < 0.17) & (k >= 0) & (k < 4)] = -0.10
    rng = np.random.default_rng(1)
    tops = rng.uniform(0.01, 0.10, size=(9, 9))
    on_b = (np.abs(U - 1) < 0.47) & (np.abs(V - 1) < 0.47)
    bi = np.clip(((U - 0.5) / 0.12).astype(int), 0, 8)
    bj = np.clip(((V - 0.5) / 0.12).astype(int), 0, 8)
    H[on_b] = tops[bi[on_b], bj[on_b]]
    H += rng.normal(0, 0.003, H.shape)
    mm = ModuleMap()
    notes = []
    for _ in range(6):
        notes += mm.update(H, None, origin, res, g, (0.0, 0.0), 0.0)
    assert mm.get((1, 0)) == ('ladder', 'v'), notes
    assert mm.get((1, 1)) == ('blocks', None), notes
    assert any('tile (1, 0): ladder, slots along v' in s for s in notes), notes
    assert describe(None) == 'module kind unknown'
    # the tile map then marks (1, 1) blocked (or stairs): its kind is dropped, no new verdicts
    notes = mm.update(H, None, origin, res, g, (0.0, 0.0), 0.0, skip={(1, 1)})
    assert mm.get((1, 1)) is None and (1, 1) not in mm.kinds
    assert any('tile (1, 1): not a module' in s for s in notes), notes
    assert mm.get((1, 0)) == ('ladder', 'v')
    # standing on it freezes it
    mm.update(H, None, origin, res, g, tuple(g.centre((1, 0))), 0.0)
    assert (1, 0) in mm.votes.frozen and mm.get((1, 0)) == ('ladder', 'v')
    # A tile stepped on before it had a kind (here the blocks, after the skip dropped it) is
    # frozen with none only while the robot stands on it: once off, voted on again.
    mm.update(H, None, origin, res, g, tuple(g.centre((1, 1))), 0.0)
    assert (1, 1) in mm.votes.frozen and mm.get((1, 1)) is None
    for _ in range(6):
        mm.update(H, None, origin, res, g, (0.0, 0.0), 0.0)
    assert (1, 1) not in mm.votes.frozen and mm.get((1, 1)) == ('blocks', None)
    assert (1, 0) in mm.votes.frozen and mm.get((1, 0)) == ('ladder', 'v')
    # ... but never the start tile (the first one stood on): flat floor by rule.
    assert (0, 0) in mm.votes.frozen and mm.get((0, 0)) is None


def test_tile_patch_follows_the_grid_axes():
    res = 0.04
    h = np.zeros((100, 100))
    h[50:, :] = 1.0                                  # x >= 0 high (origin (-50, -50))
    p0 = tile_patch(h, (-50, -50), res, (0.0, 0.0), 0.0)
    assert np.all(p0[N // 2:, :] == 1.0) and np.all(p0[:N // 2, :] == 0.0)
    p90 = tile_patch(h, (-50, -50), res, (0.0, 0.0), math.pi / 2)  # u along +y: v along -x
    assert np.all(p90[:, N // 2:] == 0.0) and np.all(p90[:, :N // 2] == 1.0)


def test_params_defaults_hold_the_measured_margins():
    p = KindParams()
    assert p.ladder_ratio < 2.9 and p.iso_ratio > 1.6      # bag percentiles (15 Nov)
    assert p.wall_above < 0.5 and p.hole_below > 0.10


def test_module_map_skips_and_drops_tiles_the_map_knows_are_not_modules():
    # 16 Nov K2: the stairs (and tiles beside them) were labelled 'blocks'
    from lite3_tiles.module_kind import KindResult, KindVotes
    v = KindVotes()
    for _ in range(6):
        v.add((0, 2), KindResult('blocks', cover=0.9), 1.0)
    assert v.get((0, 2)) == ('blocks', None)
    assert v.drop((0, 2)) == ('blocks', None) and v.get((0, 2)) is None
    assert v.drop((0, 2)) is None
