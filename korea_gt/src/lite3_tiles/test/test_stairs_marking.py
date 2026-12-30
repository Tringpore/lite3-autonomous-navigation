"""The tile executor node's stairs marking (_on_detection, _on_stairs) on a 19 Nov V2 view."""

from collections import deque
import json
import math
from types import SimpleNamespace

from lite3_tiles.tiles import TileGrid, TileMap
import pytest

# The node module needs rclpy (skipped without it).
TileExecutorNode = pytest.importorskip('lite3_tiles.tile_executor_node').TileExecutorNode


def _node(pose):
    log = []
    n = SimpleNamespace(t=0.0, risers=(None, 0, None, None, False), clear_riser=None,
                        stairs_min_step=0.08, stairs_min_risers=3, stairs_seen=None,
                        stairs_votes={}, stairs_tiles=1, ex=None, pose=pose,
                        tm=TileMap(TileGrid(-0.026, -0.038, math.radians(-0.2))),
                        freeze=SimpleNamespace(note_step=lambda *a: None), centres=deque(),
                        step_down=None, log=log,
                        get_logger=lambda: SimpleNamespace(info=log.append))
    n._now = lambda: n.t
    return n


# V2 (1795052628.06), on (1, 2) facing the stairs (0, 2), 0.26 m behind the tile's centre:
# the first riser hidden (+17 cm at the placeholder 0.25 m), two clear ones, the third unseen.
EDGES = [{'kind': 'up', 'height': 0.174, 'distance': 0.25, 'via_gap': True},
         {'kind': 'up', 'height': 0.12, 'distance': 0.68},
         {'kind': 'up', 'height': 0.127, 'distance': 0.88},
         {'kind': 'unknown', 'distance': 1.15, 'via_gap': True}]


def _views(n, k=3):
    for _ in range(k):
        n.t += 0.1
        TileExecutorNode._on_detection(n, SimpleNamespace(data=json.dumps({'edges': EDGES})))
        TileExecutorNode._on_stairs(n, SimpleNamespace(distance=0.25, step_height=0.174,
                                                       turn_deg=float('nan')))


def test_stairs_marked_from_behind_the_centre_with_the_first_riser_hidden():
    # 19 Nov V2: the hidden riser's estimate (0.48 m) put the point past it in the robot's own
    # tile, so no vote in the whole centre view; the first clear riser marks them.
    n = _node((1.24, 1.83, 3.119))
    _views(n)
    assert n.tm.stairs == {(0, 2): 2}, (n.stairs_votes, n.log)
    assert any('stairs: tile(s) [(0, 2)]' in x for x in n.log), n.log


def test_stairs_from_the_centre_still_use_the_hidden_riser_estimate():
    # V1 (1795051648.87), from the centre: the estimate already lands on the stairs tile.
    n = _node((0.98, 1.96, 3.12))
    _views(n)
    assert n.tm.stairs == {(0, 2): 2}, n.log
    assert '0.48 m ahead' in n.log[-1], n.log


def test_two_views_are_not_enough():
    n = _node((1.24, 1.83, 3.119))
    _views(n, 2)
    assert not n.tm.stairs and n.stairs_votes == {(0, 2): 2}


def test_seen_from_the_other_side_the_reverse_heading_is_recorded():
    # 21 Nov review: the stairs are crossed either way along their axis; the step detector's
    # view from the landing side records that way too (three views in a row), the stairs kept
    n = _node((1.24, 1.83, 3.119))
    _views(n)
    assert n.tm.stairs == {(0, 2): 2}
    n.pose = (-1.24, 1.83, 0.022)                  # the same view from the far side
    n.stairs_votes = {}
    _views(n, 2)
    assert not getattr(n.tm, 'stairs_ways', {}), n.log
    _views(n, 1)
    assert n.tm.stairs == {(0, 2): 2}, n.log
    assert n.tm.stairs_ways == {(0, 2): {0, 2}}, n.log
    assert any('seen from the other side, facing ahead' in x for x in n.log), n.log
