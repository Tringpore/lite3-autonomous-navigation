"""PhotoStop: the executor's still moment for a photo, flat tiles and step boundaries only."""

from lite3_tiles.photo import photo_kind, PhotoStop
from lite3_tiles.tiles import TileGrid, TileInfo, TileMap


def test_holds_on_a_flat_tile_between_steps_then_done():
    p = PhotoStop()
    assert p.request(1, 1.0, 0.0)
    assert not p.gate(0.1, False, 'flat', 'FLAT', False, (0, 0))      # mid-step: wait
    assert p.state == 'waiting'
    assert p.gate(0.5, True, 'flat', 'FLAT', False, (1, 0))
    assert p.state == 'holding' and p.tile == (1, 0)
    assert p.gate(1.4, True, 'flat', 'FLAT', False, (1, 0))
    assert not p.gate(1.6, True, 'flat', 'FLAT', False, (1, 0))
    assert p.fields() == {'photo_id': 1, 'photo_state': 'done', 'photo_tile': [1, 0]}


def test_never_on_a_module_stairs_or_with_the_rugged_gait():
    for kind in ('uneven', 'blocked', 'unknown'):
        p = PhotoStop()
        p.request(2, 1.0, 0.0)
        assert not p.gate(0.5, True, kind, 'FLAT', False, (2, 1))
        assert p.state == 'skipped' and p.tile == (2, 1)
    for state in ('CROSSING', 'RUGGED_HOLD', 'SWITCH_TO_RUGGED'):
        # 16 Nov B1: a flat tile still in the rugged gait: no hold, but wait (not skipped)
        p = PhotoStop()
        p.request(2, 1.0, 0.0)
        assert not p.gate(0.5, True, 'flat', state, False, (2, 1))
        assert p.state == 'waiting'
        assert p.gate(1.0, True, 'flat', 'FLAT', False, (2, 1)), 'held once FLAT'
    p = PhotoStop()
    p.request(3, 1.0, 0.0)
    assert not p.gate(0.5, True, 'flat', 'FLAT', True, (0, 0))       # climbing: wait
    assert p.state == 'waiting'


def test_expires_without_a_step_boundary_and_clamps_the_time():
    p = PhotoStop(wait_s=20.0)
    p.request(4, 9.0, 0.0)
    assert p.s == 3.0
    assert not p.gate(25.0, True, 'flat', 'FLAT', False, (0, 0))
    assert p.state == 'expired'


def test_a_hold_is_not_replaced_and_stop_cancels():
    p = PhotoStop()
    p.request(5, 1.0, 0.0)
    p.gate(0.1, True, 'flat', 'FLAT', False, (0, 0))
    assert not p.request(6, 1.0, 0.2) and p.id == 5
    p.cancel()
    assert p.state == 'cancelled'
    assert not p.gate(0.3, True, 'flat', 'FLAT', False, (0, 0))


def test_photo_kind_takes_an_identified_flat_tile_and_the_start_tile():
    # 16 Nov B1: every photo skipped: the start tile 'unknown', course 2's low tile 'uneven'
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    tm.tiles[(1, 2)] = TileInfo(kind='uneven')
    assert photo_kind(tm, (1, 2)) == 'uneven'
    tm.modules[(1, 2)] = ('flat', None)
    assert photo_kind(tm, (1, 2)) == 'flat'
    tm.tiles[(1, 0)] = TileInfo(kind='uneven')
    tm.modules[(1, 0)] = ('ladder', 'v')
    assert photo_kind(tm, (1, 0)) == 'uneven'
