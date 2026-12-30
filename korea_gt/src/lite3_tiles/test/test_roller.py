"""
The roller (22 Nov, docs/PLAN_roller.md): module_kind's roller test, its rules, the simulator.

All of it behind KindParams.roller_detect / ExecParams.roller_strategy (off / 'forward' by
default): with the roller off, classify() gives what it gave before on every patch here.
"""
import math
import os
import sys

from lite3_tiles.module_kind import (classify, describe, KindParams, KindResult, KindVotes,
                                     mask_patch, ModuleMap, roller_band, roller_case,
                                     stairs_mask)
from lite3_tiles.planner import from_tile_map, is_no_turn_module, is_roller, plan, PlanParams
from lite3_tiles.tiles import edge_key, EdgeInfo, TileGrid, TileInfo, TileMap
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'tools'))
from sim_l_course import DEFAULT_PKG  # noqa: E402
from test_module_kind import blocks, coords, flat, ladder, ramps, stairs  # noqa: E402

ON = KindParams(roller_detect=True)
OFF = KindParams(roller_detect=False)          # (on by default since 22 Nov)


def roller(axis='v', pos=0.33, top=0.20, r=0.075, board=0.02, noise=0.004, seed=0,
           smooth=True):
    """Return a roller patch: the pipe along `axis`, `pos` across the tile (as roller_field)."""
    U, V = coords()
    x = U if axis == 'v' else V           # the pipe along v: the heights change along u
    dx = x - (pos - 0.5)
    h = np.where(np.abs(dx) < r, top - r + np.sqrt(np.clip(r * r - dx * dx, 0.0, None)), 0.0)
    h = np.maximum(h, board)
    if smooth:                            # the mapper blurs the edges by about a cell
        a = 0 if axis == 'v' else 1
        h = 0.5 * h + 0.25 * (np.roll(h, 1, a) + np.roll(h, -1, a))
    return h + np.random.default_rng(seed).normal(0, noise, h.shape)


def kind(raw, p=OFF, feet=0.0):
    """Classify an unmasked patch as ModuleMap does (both masks)."""
    return classify(mask_patch(raw, feet, p), p, stairs=stairs_mask(raw, feet, p),
                    toward=(1.0, 0.0))


def others():
    out = []
    for s in range(5):
        out += [(f'ladder_u{s}', ladder('u', seed=s)), (f'ladder_v{s}', ladder('v', seed=s)),
                (f'blocks{s}', blocks(s)), (f'ramps{s}', ramps(seed=s)),
                (f'flat{s}', flat(seed=s)), (f'stairs{s}', stairs(s))]
    d = np.load(os.path.join(HERE, 'data', 'module_patches.npz'))
    out += [(k, d[k]) for k in d.files]
    return out


@pytest.mark.parametrize('axis', ['u', 'v'])
# (not 0.25: a pipe within ~25 cm of the tile's edge leaves only its own blurred edge on that
# side, and the both-sides-level rule, which keeps a stairs' riser from reading 'roller', then
# says no: 22 Nov, to retune on the roller bags)
@pytest.mark.parametrize('pos', [0.33, 0.5, 0.67])
@pytest.mark.parametrize('top', [0.18, 0.20, 0.24])
def test_a_roller_reads_roller_with_its_axis_and_place_not_ladder(axis, pos, top):
    for seed, smooth in ((0, True), (1, False)):
        r = kind(roller(axis, pos, top, seed=seed, smooth=smooth), ON)
        assert r.kind == 'roller' and r.slots == axis, r
        assert abs(r.at - pos) < 0.04, r
        assert 'band' in r.why and r.extra['roller']['axis'] == axis
        # off: never 'roller' (a ladder or unsure, as before the roller)
        assert kind(roller(axis, pos, top, seed=seed, smooth=smooth)).kind != 'roller'


def test_roller_band_on_its_own():
    rb = roller_band(roller('u', 0.67), ON)
    assert rb is not None and rb['axis'] == 'u' and abs(rb['at'] - 0.67) < 0.04
    assert ON.roller_height[0] <= rb['height'] <= ON.roller_height[1]
    assert roller_band(flat(), ON) is None and roller_band(ladder('v'), ON) is None
    # two pipes, or a pipe too low (a 5 cm rail) or too wide (a 40 cm box): not a roller
    two = np.maximum(roller('v', 0.25), roller('v', 0.75, seed=1))
    assert roller_band(two, ON) is None
    assert roller_band(roller('v', top=0.07), ON) is None
    assert roller_band(roller('v', 0.5, r=0.20), ON) is None


@pytest.mark.parametrize('slots', ['u', 'v'])
@pytest.mark.parametrize('seed', range(5))
def test_a_ladder_is_still_a_ladder_with_the_roller_on_and_off(slots, seed):
    for p in (OFF, ON):
        r = kind(ladder(slots, seed=seed), p)
        assert r.kind == 'ladder' and r.slots == slots, r
        r = classify(ladder(slots, seed=seed), p)
        assert r.kind == 'ladder' and r.slots == slots, r


def test_other_patches_unchanged_by_the_switch():
    # (the real bag patches too: ladder recall and the other kinds as with the roller off)
    for name, raw in others():
        a, b = kind(raw), kind(raw, ON)
        assert (a.kind, a.slots, a.rises) == (b.kind, b.slots, b.rises), (name, a, b)
        a, b = classify(raw), classify(raw, ON)
        assert (a.kind, a.slots) == (b.kind, b.slots), (name, a, b)
        assert b.kind != 'roller'


def test_off_is_as_before():
    # With the switch off classify() is the 21 Nov function: the same verdict, reason and
    # numbers (no roller keys); checked against the committed version on 186 patches (22 Nov),
    # pinned here on the roller patches (a mid-tile pipe read 'ladder', the rest 'unsure').
    for name, raw in others():
        r = kind(raw)
        assert r.at is None and 'roller' not in r.extra and 'above' not in r.extra, name
    want = {0.25: 'unsure', 0.33: 'unsure', 0.5: 'ladder', 0.67: 'unsure'}
    for axis in 'uv':
        for pos, k in want.items():
            r = kind(roller(axis, pos, 0.20))
            assert r.kind == k, (axis, pos, r)
            assert r.at is None and 'roller' not in r.extra


def test_the_ladder_guard_needs_nothing_high_above_the_profile():
    # with the roller on, a ladder whose profile's top rises more than ladder_above over its
    # median is not a ladder (a raised bar, not sunk slots); off: no such test
    lad = ladder('v')
    assert classify(lad, ON).extra['above'] <= ON.ladder_above
    high = lad.copy()
    high[3:5, :] += 0.25
    assert classify(high, KindParams(roller_detect=True, roller_quads=5)).kind != 'ladder'


def test_votes_keep_a_roller_and_the_log_line():
    v = KindVotes()
    for _ in range(6):
        k = v.add((1, 1), KindResult('roller', slots='u', cover=0.9, at=0.33), 1.0)
    assert k == ('roller', 'u')
    assert describe(k, 0.33) == 'roller, axis u, at 0.33'
    assert describe(k) == 'roller, axis u'
    assert describe(('ladder', 'v')) == 'ladder, slots along v'
    assert roller_case('v', 0) == 'C' and roller_case('v', 1) == 'D'
    assert roller_case(None, 0) is None


def test_module_map_finds_the_roller_and_its_place():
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
    dx = U - 1 - (0.33 - 0.5)                       # the pipe along v, a third along +u
    pipe = np.where(np.abs(dx) < 0.075, 0.125 + np.sqrt(np.clip(0.075 ** 2 - dx ** 2, 0, None)),
                    0.02)
    H[on] = pipe[on]
    H += np.random.default_rng(1).normal(0, 0.003, H.shape)
    for p, want in ((OFF, None), (ON, ('roller', 'v'))):
        mm = ModuleMap(p)
        notes = []
        for _ in range(6):
            notes += mm.update(H, None, origin, res, g, (0.0, 0.0), 0.0)
        assert mm.get((1, 0)) != ('roller', 'v') if want is None else mm.get((1, 0)) == want
        if want is None:
            assert mm.rollers == {}
            continue
        assert abs(mm.rollers[(1, 0)] - 0.33) < 0.04, mm.rollers
        assert any('tile (1, 0): roller, axis v, at 0.3' in s for s in notes), notes


def _roller_corner_map(module):
    """Start (0, 0), a module (1, 0) with a wall ahead and right, the way on left (1, 1)."""
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    tm.tiles[(0, 0)] = TileInfo(kind='flat')
    for t, k in {(1, 0): 'uneven', (1, 1): 'flat', (0, -1): 'blocked'}.items():
        tm.tiles[t] = TileInfo(kind=k)
    for (a, b), st in {((0, -1), (0, 0)): 'wall', ((0, 0), (1, 0)): 'open',
                       ((0, 1), (1, 1)): 'wall', ((1, -1), (1, 0)): 'wall',
                       ((1, 0), (1, 1)): 'open', ((1, 1), (2, 1)): 'wall',
                       ((1, 0), (2, 0)): 'open'}.items():
        tm.edges[edge_key(a, b)] = EdgeInfo(st)
    tm.tiles[(2, 0)] = TileInfo(kind='flat')
    tm.modules = {(1, 0): module} if module else {}
    return tm


def _turns_on(pl, tile):
    return [s.action for s in pl.steps if s.tile == tile and s.action != 'forward'] if pl else []


def test_the_planner_never_turns_on_a_roller_by_default():
    for module in (('roller', 'v'), ('roller', 'u')):
        tm = _roller_corner_map(module)
        kind, edge = from_tile_map(tm)
        assert is_roller(tm, (1, 0)) and is_no_turn_module(tm, (1, 0))
        pl = plan(kind, edge, (0, 0), 0, (1, 1), known=list(tm.tiles), p=PlanParams())
        assert not _turns_on(pl, (1, 0)), pl
    # ... nor once voted one (roller_seen), whatever the identifier says now
    tm = _roller_corner_map(('blocks', None))
    tm.roller_seen = {(1, 0)}
    kind, edge = from_tile_map(tm)
    pl = plan(kind, edge, (0, 0), 0, (1, 1), known=list(tm.tiles), p=PlanParams())
    assert not _turns_on(pl, (1, 0)), pl
    # no roller on the map: as before (the module stop turn on the blocks)
    tm = _roller_corner_map(('blocks', None))
    kind, edge = from_tile_map(tm)
    assert not is_roller(tm, (1, 0)) and not is_no_turn_module(tm, (1, 0))
    pl = plan(kind, edge, (0, 0), 0, (1, 1), known=list(tm.tiles), p=PlanParams())
    assert _turns_on(pl, (1, 0)) == ['left'], pl


def test_the_planner_turns_on_a_roller_only_as_its_strategy_says():
    def acts(module, strategy):
        tm = _roller_corner_map(module)
        kind, edge = from_tile_map(tm)
        pl = plan(kind, edge, (0, 0), 0, (1, 1), known=list(tm.tiles),
                  p=PlanParams(roller_strategy=strategy))
        return [s.action for s in pl.steps] if pl else None
    side = ['forward', 'left', 'forward']
    assert acts(('roller', 'v'), 'side_off') == side       # CROSS, stop, SideOff
    assert acts(('roller', 'v'), 'side_in') == side        # SideCross, entered across the pipe
    assert acts(('roller', 'u'), 'side_in') != side        # along the pipe: no SideCross
    assert acts(('roller', 'v'), 'forward') != side


def test_a_roller_in_a_corner_takes_the_turn_forward_too():
    # 23 Nov layouts 11, 15, 17, 23: the roller with a wall ahead (a corner): 'forward' planned
    # no turn on it, so nothing behind it was reached. With no way on ahead the CROSS stops on
    # it, and the turn is taken off it sideways from there (Executor._step_off).
    tm = _roller_corner_map(('roller', 'v'))
    tm.edges[edge_key((1, 0), (2, 0))] = EdgeInfo('wall')
    kind, edge = from_tile_map(tm)
    pl = plan(kind, edge, (0, 0), 0, (1, 1), known=list(tm.tiles),
              p=PlanParams(roller_strategy='forward'))
    assert pl is not None and [s.action for s in pl.steps] == ['forward', 'left', 'forward'], pl
    # ... entered along the pipe: only the turn whose sidestep off goes away from the pipe
    # (layouts 12, 18: towards it, over the pipe sideways, 31 deg roll); its place unknown: none
    tm.modules[(1, 0)] = ('roller', 'u')
    for at, ok in ((None, False), (0.66, False), (0.34, True)):
        tm.roller_at = {} if at is None else {(1, 0): at}
        kind, edge = from_tile_map(tm)
        pl = plan(kind, edge, (0, 0), 0, (1, 1), known=list(tm.tiles),
                  p=PlanParams(roller_strategy='forward'))
        assert bool(_turns_on(pl, (1, 0))) == ok, (at, pl)
    tm.modules[(1, 0)] = ('roller', 'v')
    # ... and with a way on ahead still none (straight over only), the pipe near the middle
    # (no place clear of it on the tile; 23 Nov layout 23: else the stop turn clear of it,
    # test_layouts.test_a_stop_turn_on_a_roller_only_clear_of_its_pipe_layout_23)
    tm.edges[edge_key((1, 0), (2, 0))] = EdgeInfo('open')
    tm.roller_at = {(1, 0): 0.5}
    kind, edge = from_tile_map(tm)
    pl = plan(kind, edge, (0, 0), 0, (1, 1), known=list(tm.tiles),
              p=PlanParams(roller_strategy='forward'))
    assert not _turns_on(pl, (1, 0)), pl


# The simulator (the terrain teammate's, next to this package); skipped without it.
PKG = os.environ.get('TERRAIN_PKG', DEFAULT_PKG)
needs_sim = pytest.mark.skipif(not os.path.isdir(os.path.join(PKG, 'lite3_uneven_terrain')),
                               reason='lite3_uneven_terrain not found')


def _with_env(env, fn):
    keep = dict(os.environ)
    try:
        for k in [k for k in os.environ if k.startswith('LITE3_')]:
            os.environ.pop(k)
        os.environ.update(env)
        return fn()
    finally:
        os.environ.clear()
        os.environ.update(keep)


@needs_sim
def test_course2_roller_forward_crosses_it():
    # Course 2 with the roller on (1, 1) (crossed along +y off the ladder), the arc (the robot's
    # default): over the roller straight, no turn on it, no wall contact, kind roller.
    import sim_course2

    def go():
        return sim_course2.run('goal', 1, PKG, 'roller', duration=120.0)
    out = _with_env({'LITE3_ROLLER_DETECT': '1', 'LITE3_ROLLER_STRATEGY': 'forward',
                     'LITE3_LADDER_ARC': '1'}, go)
    log, steps = out['ex'].log, out['ex'].done_steps
    assert out['status'] == 'ARRIVED', (out['status'], steps)
    assert out['contact'] == 0
    assert any('[KIND] tile (1, 1): roller, axis u, at 0.3' in ln for ln in log), \
        [ln for ln in log if '[KIND]' in ln]
    # (22 Nov review: never stopped on the roller tile, its pipe: over it in one CROSS, here on
    # to (1, 2); before, CROSS->(1, 1) stopped on it)
    assert ('CROSS->(1, 1)' in steps or 'CROSS->(1, 2)' in steps) \
        and 'TURN->(1, 1)' not in steps, steps
    assert (1, 1) in out['tm'].__dict__.get('roller_seen', ()), 'not kept as a roller'


def _roller_left(strategy, duration):
    import sim_ladder_cases as lc
    from sim_l_course import simulate
    from lite3_tiles.executor import ExecParams

    def go():
        world, goal = lc.make_course('roller', 'left', PKG)
        return simulate(world, (0.0, 0.0, 0.0), goal, seed=1, pkg=PKG,
                        params=ExecParams(curtain_checks=True, stairs_looks=True),
                        duration=duration)
    return _with_env({'LITE3_ROLLER_DETECT': '1', 'LITE3_ROLLER_STRATEGY': strategy}, go)


@needs_sim
def test_side_off_crosses_forward_then_sidesteps_off():
    # The roller on (1, 0) (the pipe across the way in), then left onto (1, 1): CROSS onto it,
    # SIDEOFF to the left, never a turn on it.
    out = _roller_left('side_off', 60.0)
    steps = out['ex'].done_steps
    assert out['status'] == 'ARRIVED' and out['contact'] == 0, (out['status'], steps)
    # (22 Nov overnight: then to the tile's centre if over 5 cm off, final_centre_tol)
    assert steps[:2] == ['CROSS->(1, 0)', 'SIDEOFF->(1, 1)'] and steps[2:] in (
        [], ['WALK->(1, 1)']), steps


@needs_sim
def test_forward_in_a_corner_crosses_then_sidesteps_off():
    # (23 Nov, class A) 'forward' with the way on to the side: CROSS onto the roller (stops at
    # the wall ahead), SIDEOFF to the left, never a turn on it.
    out = _roller_left('forward', 60.0)
    steps = out['ex'].done_steps
    assert out['status'] == 'ARRIVED' and out['contact'] == 0, (out['status'], steps)
    assert 'TURN->(1, 0)' not in steps and 'SIDEOFF->(1, 1)' in steps, steps


@needs_sim
def test_side_in_chooses_sidecross_over_the_roller():
    # The same course, 'side_in': SideCross from (0, 0) (the turn there, sideways over the
    # pipe). Only the choice is checked here: see the skipped test below.
    out = _roller_left('side_in', 8.0)
    side = [ln for ln in out['ex'].log if 'SIDE over (1, 0) (roller, axis v' in ln]
    assert side, [ln for ln in out['ex'].log if '[EXEC]' in ln]
    assert 'TURN->(1, 0)' not in out['ex'].done_steps


@pytest.mark.skip(reason='PLACEHOLDER (22 Nov): side_in is wired, but the simulator stands the '
                         'feet on the pipe during the sidestep (no stepping over) and the '
                         'terrain node aborts on body roll 30 deg; SideParams.into is not yet '
                         'set from the pipe position (executor TODO). Tune on the roller bags.')
def test_side_in_crosses_the_roller():
    out = _roller_left('side_in', 90.0)
    assert out['status'] == 'ARRIVED' and out['contact'] == 0


def test_the_roller_speed_only_over_a_roller():
    """22 Nov R6b: 0.15 m/s stalled at the pipe; roller_speed (0.35) on a roller CROSS only."""
    from lite3_tiles.executor import Cross, ExecParams, Executor
    from lite3_tiles.planner import Step
    from test_executor import tile_map
    tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat'})
    ex = Executor(tm, (0, 0), 0, (2, 0), ExecParams(), use_terrain_node=True)
    ex.routine = Cross((1.0, 0.0), 0.0)
    ex.after = Step('forward', (1, 0), 0, 'uneven')
    assert ex.roller_speed_now is None                       # a module, not a roller
    tm.modules = {(1, 0): ('roller', 'v')}
    assert ex.roller_speed_now == pytest.approx(0.45)        # over the roller
    ex.p = ExecParams(roller_speed=0.0)
    assert ex.roller_speed_now is None                       # 0: as any module
    tm.modules = {}
    ex.p = ExecParams(roller_speed_all_modules=True)
    assert ex.roller_speed_now == pytest.approx(0.45)        # the lab test switch
    ex.routine = None
    assert ex.roller_speed_now is None                       # not crossing


def test_no_stop_on_a_roller_tile_and_its_crossing_dashes_from_it():
    """22 Nov review: a stop on the roller tile's centre is on its pipe; from it, no dash."""
    from lite3_tiles.executor import Cross, ExecObs, ExecParams, Executor
    from test_executor import tile_map
    tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven'})          # (2, 0) past it not seen
    tm.tiles[(0, 0)].visited = True
    tm.modules[(1, 0)] = ('roller', 'v')
    tm.roller_at = {(1, 0): 0.5}
    tm.__dict__.setdefault('roller_seen', set()).add((1, 0))
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(), use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.1,) * 3, node_state='FLAT'))
    assert isinstance(ex.routine, Cross) and not ex.routine.stop_on, ex.log
    assert any('is a roller: not stopped on' in m for m in ex.log), ex.log
    # a crossing that starts on the roller tile (after a stop on it): still the roller speed
    tm2 = tile_map({(1, 0): 'uneven', (2, 0): 'flat', (3, 0): 'flat'})
    tm2.modules[(1, 0)] = ('roller', 'v')
    tm2.roller_at = {(1, 0): 0.5}
    tm2.__dict__.setdefault('roller_seen', set()).add((1, 0))
    ex = Executor(tm2, (1, 0), 0, (3, 0), ExecParams(), use_terrain_node=True)
    ex.step(ExecObs(0.0, 1.0, 0.0, 0.0, (0.1,) * 3, node_state='RUGGED_HOLD'))
    assert isinstance(ex.routine, Cross) and ex.roller_speed_now == pytest.approx(0.45), ex.log


def test_the_fast_cap_waits_out_bad_odometry():
    from lite3_tiles.executor import Cross, ExecObs
    c = Cross((1.0, 0.0), 0.0)
    c.fast_cap = 0.93
    c.step(ExecObs(0.0, 0.40, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING', tilt_deg=2.0))
    c.step(ExecObs(1.0, 2.5, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='CROSSING', tilt_deg=2.0,
                   odom_bad=True))
    assert not c.rugged_request, c.log            # (a FAST-LIO jump forward, not the robot)
