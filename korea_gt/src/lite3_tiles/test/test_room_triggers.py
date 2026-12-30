"""Room photo triggers carry the room tile's centre (18 Nov, for lite3_course's cv_findings)."""

import json
import math
from types import SimpleNamespace

from lite3_tiles.tile_executor_node import TileExecutorNode
from lite3_tiles.tiles import TileGrid, TileMap


class _Pub:
    def __init__(self):
        self.sent = []

    def publish(self, m):
        self.sent.append(json.loads(m.data))


class _Log:
    def info(self, *a, **k):
        pass


def _node(map_T=(0.0, 0.0, 0.0), grid=TileGrid(0.0, 0.0, 0.0, 1.02)):
    tm = TileMap(grid)
    mission = SimpleNamespace(triggers=[{'reason': 'room_entered', 'view': 'centre',
                                         'room': [0, 1], 'tile': [1, 1]}])
    return SimpleNamespace(ex=mission, pose=(0.95, 0.93, -3.11), map_T=map_T, cell_m=1.02, tm=tm,
                           trigger_pub=_Pub(), get_logger=lambda: _Log())


def test_a_room_trigger_names_the_room_tiles_centre():
    n = _node(grid=TileGrid(0.05, -0.02, math.radians(2.0), 0.935))
    TileExecutorNode._send_triggers(n)
    tr = n.trigger_pub.sent[0]
    c = n.tm.grid.centre((0, 1))
    assert tr['room_xy'] == [round(float(c[0]), 3), round(float(c[1]), 3)], tr
    assert tr['room_pos'] == [0.0, 1.02] and tr['frame'] == 'odom' and 'room_xy_map' not in tr
    assert n.ex.triggers == []


def test_after_a_fastlio_restart_also_in_map():
    n = _node(map_T=(1.0, 0.0, math.pi / 2))
    TileExecutorNode._send_triggers(n)
    tr = n.trigger_pub.sent[0]
    assert tr['room_xy'] == [0.0, 1.02], tr
    assert tr['room_xy_map'] == [-0.02, 0.0], tr          # (0, 1.02) turned 90 deg left, +1 m in x
    assert 'pose_map' in tr
