"""The height-map clear after a freeze (tile_executor_node._clear_round): radius and kind votes."""

from types import SimpleNamespace

from lite3_tiles.curtains import MapFreeze
from lite3_tiles.module_kind import KindResult, ModuleMap
from lite3_tiles.tiles import TileGrid, TileMap
import pytest

pytest.importorskip('rclpy')

from lite3_tiles.tile_executor_node import (clear_radius, forget_kinds_near,  # noqa: E402,I100
                                            TileExecutorNode)


def fake_node(why, modules=None):
    sent = []
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    freeze = MapFreeze()
    freeze.clear_why, freeze.curtain_done = why, True
    node = SimpleNamespace(freeze=freeze, jump_clear_r=3.0, pose=(0.0, 0.0, 0.0),
                           clear_pub=SimpleNamespace(publish=sent.append), tn=None,
                           tm=tm, modules=modules, logged=[], ex=None, _now=lambda: 0.0)
    node.get_logger = lambda: SimpleNamespace(info=node.logged.append)
    return node, sent


def votes_on(tiles):
    mm = ModuleMap()
    for t in tiles:
        for _ in range(6):
            mm.votes.add(t, KindResult(kind='stairs', cover=1.0), 1.0)
    return mm


def test_after_a_height_jump_the_whole_map_is_cleared_and_far_kinds_forgotten():
    # 17 Nov C6: the curtain's 0.9 m clear left the floor tile (0, 1) > 1 m away with false
    # height layers from the jumps; the identifier read it 'stairs' / 'blocks' ~250 times.
    mm = votes_on([(0, 1), (1, 1), (3, 3)])
    mm.votes.freeze((1, 1))                              # stood on: kept
    node, sent = fake_node('an odometry height jump', mm)
    TileExecutorNode._clear_round(node)
    assert sent and sent[0].point.z == pytest.approx(3.0)
    assert mm.get((0, 1)) is None, 'within 3 m: forgotten'
    assert mm.get((1, 1)) is not None, 'stood on: kept'
    assert mm.get((3, 3)) is not None, '4.2 m away: kept'
    assert node.tm.modules == mm.kinds
    assert any('within 3.0 m' in x and 'forgotten for 1 tile' in x for x in node.logged)
    assert node.freeze.clear_why == '' and not node.freeze.curtain_done


def test_a_tile_stood_on_level_keeps_its_kind_through_the_clear_v50():
    # 21 Nov V50: the low tile before the stairs is flat floor once the robot stood on it level
    # (Mission.level_tiles); a height-map clear is about the map's cells, not the floor.
    mm = ModuleMap()
    for t in ((0, 1), (1, 1)):
        for _ in range(6):
            mm.votes.add(t, KindResult(kind='flat', cover=1.0), 1.0)
    node, _ = fake_node('an odometry height jump', mm)
    node.ex = SimpleNamespace(level_tiles={(0, 1)})
    TileExecutorNode._clear_round(node)
    assert mm.get((0, 1)) == ('flat', None), 'stood on level: kept'
    assert mm.get((1, 1)) is None, 'only seen: forgotten'


def test_after_a_curtain_the_clear_stays_beside_the_body():
    mm = votes_on([(0, 1)])
    node, sent = fake_node('a curtain', mm)
    TileExecutorNode._clear_round(node)
    assert sent[0].point.z == pytest.approx(node.freeze.p.clear_r)
    assert mm.get((0, 1)) is not None, 'a curtain does not touch the kinds'


def test_helpers():
    assert clear_radius('an odometry height jump', 0.9, 3.0) == 3.0
    assert clear_radius('a curtain', 0.9, 3.0) == 0.9
    assert clear_radius('', 0.9, 3.0) == 0.9
    assert forget_kinds_near(None, None, (0.0, 0.0), 3.0) == []
