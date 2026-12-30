"""
Regression tests from a real bag: manual_2 (6 Nov), the second manual run.

The dog was walked over the ladder, wedges and blocks twice, and at the end down
off the course platform onto the lab floor, about 10 cm lower. The whole bag was
replayed through the pipeline the way uneven_terrain_node feeds it (no planner,
the dog's own motion as the planner, and step mode): no exceptions, no command
over the limits, nothing moving during a gait switch or while waiting for
~/continue. It found two things, kept fixed here (maps in data/manual_2_maps.npz):

  * the floor never followed the dog down off the platform (a 10 cm jump is over
    ground.max_jump), so the lab floor stayed 'uneven'. A new level under the
    feet, smooth all around the robot, now becomes the floor after
    ground.relevel_count maps. The slot bottoms of the ladder must not: the
    rungs between them are not on that level.
  * single tall cells and floor cells flagged only for a steep edge stopped the
    crossing as 'walls'. Walls are now crossing.wall_min_cells solid cells.
"""

import os

from lite3_uneven_terrain.geometry import make_transform, quat_to_rot
from lite3_uneven_terrain.map_input import MapSnapshot
from lite3_uneven_terrain.params import Params
from lite3_uneven_terrain.pipeline import UnevenTerrainPipeline
import numpy as np
import pytest

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'manual_2_maps.npz')
PLATFORM = -0.357          # the floor the replay settled on while on the course platform


@pytest.fixture(scope='module')
def bag():
    return dict(np.load(DATA))


def _snap(z, name):
    return MapSnapshot(z[f'{name}_height'].astype(np.float64),
                       z[f'{name}_variance'].astype(np.float64),
                       tuple(int(v) for v in z[f'{name}_origin']), float(z['res']),
                       step=z[f'{name}_step'].astype(np.float64))


def _pose(z, name):
    x, y, zz, qx, qy, qz, qw = (float(v) for v in z[f'{name}_pose'])
    return make_transform(quat_to_rot(qx, qy, qz, qw), [x, y, zz])


def _on_platform(z):
    p = Params()
    p.safety.odom_jump_max = 5.0                     # the saved poses are metres apart
    pipe = UnevenTerrainPipeline(p)
    pipe.update_base_pose(0.0, _pose(z, 'start'))
    pipe.set_map(0.0, _snap(z, 'start'))
    pipe.tick(0.0)
    assert pipe.ground_source == 'map'
    assert pipe.ground_ref == pytest.approx(PLATFORM, abs=0.03)
    return pipe


def _stand(pipe, z, name, n, t0=1.0):
    events = []
    for k in range(n):
        t = t0 + 0.1 * k
        pipe.update_base_pose(t, _pose(z, name))
        pipe.set_map(t, _snap(z, name))
        events += pipe.tick(t).events
    return events


def test_floor_follows_the_robot_down_off_the_platform(bag):
    pipe = _on_platform(bag)
    events = _stand(pipe, bag, 'labfloor', pipe.p.ground.relevel_count + 3)
    assert pipe.ground_ref == pytest.approx(PLATFORM - 0.09, abs=0.03), events
    assert any('new level' in e for e in events), events


def test_floor_waits_for_relevel_count_maps(bag):
    pipe = _on_platform(bag)
    _stand(pipe, bag, 'labfloor', pipe.p.ground.relevel_count - 2)
    assert pipe.ground_ref == pytest.approx(PLATFORM, abs=0.03)


def test_ladder_slot_bottoms_are_not_a_new_floor(bag):
    pipe = _on_platform(bag)
    events = _stand(pipe, bag, 'ladder', 3 * pipe.p.ground.relevel_count)
    assert pipe.ground_ref == pytest.approx(PLATFORM, abs=0.03), events
    assert not any('new level' in e for e in events)
