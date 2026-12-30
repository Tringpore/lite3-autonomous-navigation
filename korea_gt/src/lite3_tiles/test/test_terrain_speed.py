"""terrain_speed: one factor for the speeds on uneven terrain (18 Nov)."""

from dataclasses import replace

from lite3_tiles import terrain_speed
from lite3_tiles.executor import ExecParams
import pytest


def test_clamp():
    assert terrain_speed.clamp(1.3) == 1.3
    assert terrain_speed.clamp(5.0) == terrain_speed.MAX
    assert terrain_speed.clamp(0.1) == terrain_speed.MIN
    assert terrain_speed.clamp('x') == 1.0 and terrain_speed.clamp(float('nan')) == 1.0


def test_one_changes_nothing():
    ep = ExecParams()
    assert terrain_speed.apply_exec(ep, 1.0) is ep
    lte = pytest.importorskip('lite3_uneven_terrain.params')
    p = lte.Params()
    before = (p.crossing.straight_speed, p.crossing.max_vx, p.crossing.planner_max_wz)
    assert terrain_speed.apply_terrain(p, 1.0) == []
    assert (p.crossing.straight_speed, p.crossing.max_vx, p.crossing.planner_max_wz) == before


def test_exec_scaled_copy():
    ep = ExecParams()
    out = terrain_speed.apply_exec(ep, 1.3)
    assert out is not ep and ep.side.speed == 0.10            # the original untouched
    assert out.side.speed == pytest.approx(0.13)
    # from the rate a turn really runs at: max(0.15, min_ang 0.2) = 0.2 (a review found x1.3
    # of 0.15 = 0.195 still ran at 0.2)
    tu = ep.steps.turn_uneven
    assert out.steps.turn_uneven.rate == pytest.approx(max(tu.rate, tu.min_ang) * 1.3, abs=1e-3)
    assert out.steps.turn_uneven.rate > max(tu.rate, tu.min_ang)
    assert out.steps.turn_flat == ep.steps.turn_flat          # flat turns unchanged
    # flat walking scaled too (20 Nov, the user), the rest of the walk unchanged
    assert out.steps.walk.speed == pytest.approx(0.195) and ep.steps.walk.speed == 0.15
    assert replace(out.steps.walk, speed=0.15) == ep.steps.walk
    assert 'sidestep 0.13 m/s' in terrain_speed.describe_exec(out)
    assert 'flat walk 0.20 m/s' in terrain_speed.describe_exec(out)


def test_flat_walk_as_fast_as_the_crossing():
    # 20 Nov, the user: flat 0.15 m/s was slower than crossing modules at terrain_speed 1.6
    # (0.24). Now the same: 0.15 x 1.6 = 0.24 m/s, equal to the crossing's straight_speed.
    out = terrain_speed.apply_exec(ExecParams(), 1.6)
    assert out.steps.walk.speed == pytest.approx(0.24)
    assert 'flat walk 0.24 m/s' in terrain_speed.describe_exec(out)


def test_terrain_scaled_within_the_safety_caps():
    lte = pytest.importorskip('lite3_uneven_terrain.params')
    p = lte.Params()
    notes = terrain_speed.apply_terrain(p, 1.6)
    c = p.crossing
    assert c.straight_speed == pytest.approx(0.24)
    assert c.max_vx == pytest.approx(0.32) and c.max_vx <= p.safety.max_vx
    assert c.planner_max_wz == pytest.approx(0.24) and c.planner_max_wz <= c.max_wz
    assert c.max_vy == lte.Params().crossing.max_vy           # sideways unchanged
    assert notes and 'crossing 0.24 m/s' in notes[0]
    errors, warnings = lte.validate_params(p)
    assert not errors, errors
    assert not any('planner_max_wz' in w for w in warnings), warnings   # 0.24 < 0.25
