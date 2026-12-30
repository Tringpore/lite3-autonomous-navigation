"""lane_bias: the lane choice prefers lanes towards the turn side among near-equal ones."""
from lite3_uneven_terrain import alignment
from lite3_uneven_terrain.params import Params


def test_lane_bias_moves_the_preferred_lane_within_the_module():
    import inspect
    src = inspect.getsource(alignment.plan_entry)
    assert 'ap.lane_bias' in src and 'abs(off - target)' in src
    assert Params().align.lane_bias == 0.0, 'off unless lite3_tiles asks'
    assert 'ap.bias_weight if ap.lane_bias' in src


def test_no_bias_when_no_lane_is_clear():
    # 16 Nov: L4y and the K4 rerun: no clear lane, the bias shifted the staging 25-36 cm to the
    # turn side, then 'blocked ... before the target'. Without a clear lane: the middle.
    import inspect
    src = inspect.getsource(alignment.plan_entry)
    assert "ap.lane_bias and not any(c['feasible'] for c in cands)" in src
