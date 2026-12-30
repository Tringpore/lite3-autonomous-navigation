"""The lab knobs from the 18 Nov timing review (tile_executor parameters) on ExecParams."""

from types import SimpleNamespace

import pytest

rclpy = pytest.importorskip('rclpy')

from lite3_tiles.executor import ExecParams  # noqa: E402,I100
from lite3_tiles.tile_executor_node import TileExecutorNode  # noqa: E402


def fake(phases=1, photo=1.0, gait=2.0, settle=1.2):
    said = []
    log = SimpleNamespace(warn=said.append, info=said.append)
    return SimpleNamespace(module_turn_phases=phases, room_photo_s=photo, side_gait_s=gait,
                           side_settle_max=settle, room_door_look_s=3.0,
                           get_logger=lambda: log), said


def test_defaults_change_nothing():
    node, said = fake()
    ep = ExecParams()
    out = TileExecutorNode._lab_knobs(node, ep)
    assert out.steps.turn_uneven.phases == 1    # 21 Nov: one phase by default (was 2)
    assert out.room_photo_s == 1.0 and out.side.gait_s == 2.0 and out.side.settle_max == 1.2
    assert out.steps.turn_flat == ep.steps.turn_flat and out.side.speed == ep.side.speed
    assert not said


def test_knobs_set_and_logged():
    node, said = fake(phases=1, photo=1.5, gait=2.5, settle=1.5)
    out = TileExecutorNode._lab_knobs(node, ExecParams())
    assert out.steps.turn_uneven.phases == 1
    assert out.steps.turn_uneven.rate == ExecParams().steps.turn_uneven.rate
    assert out.room_photo_s == 1.5 and out.side.gait_s == 2.5 and out.side.settle_max == 1.5
    assert said and 'module turns in 1 phase' in said[0]
