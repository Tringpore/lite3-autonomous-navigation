"""
Regression tests from a real bag: manual_1 (6 Nov), the three course modules by hand.

The dog walked (remote, manual mode) from the approach corridor onto the slotted
ladder, turned left on it, crossed the crossed wedges and the block field, turned
on each module, and came back. The stack ran as usual (FAST-LIO /odom,
lite3_elevation_mapper). Saved in data/manual_1_maps.npz, cropped to 3.84 m:

    start      the robot standing in the corridor, before moving
    approach   0.5 m in front of the ladder, facing it
    ladder     standing on the ladder (slots 17 cm wide, 10 cm deep, 5 cm rungs,
               rungs flush with the platform the course stands on)
    wedge      standing on the wedges (four 46 x 46 cm slabs, 15 deg, 13 cm)
    blocks     standing on the blocks (12 x 12 cm, 1 to 10 cm high)
    imu_*      /imu/data excerpts: standing, walking on flat floor, ladder, blocks

What the bag showed (and what these tests keep fixed):
  * Every module's highest map cell is the foot of a wall the mapper only
    partly saw (21 to 25 cm), so with 'region height = highest cell' the
    modules were 'too high' and the feet read obstacle (blocks: 99% of the
    time). The region height is now a percentile of its interior.
  * Small flat blocks of wall passed the stairs check's 5 x 5 platform test, and
    the whole course was flagged as stairs: a stair now also needs a tread-sized
    platform and a region that is one flat raised level.
  * The course stands on a platform; the floor is the level nearest the feet.
  * The IMU exit check tells flat walking (94% of 1.2 s windows level) from the
    modules (0 to 13%). Roll and pitch peaked at 10 and 18 deg (0.4 s means),
    under the tip-over limits.
"""

import math
import os

from lite3_uneven_terrain.common import Cmd, FOOT_UNEVEN, State, TerrainClass
from lite3_uneven_terrain.geometry import make_transform, quat_to_rot
from lite3_uneven_terrain.imu_monitor import ImuMonitor
from lite3_uneven_terrain.map_input import MapSnapshot
from lite3_uneven_terrain.params import Params
from lite3_uneven_terrain.pipeline import UnevenTerrainPipeline
import numpy as np
import pytest

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'manual_1_maps.npz')
MODULES = ('ladder', 'wedge', 'blocks')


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


def _standing(pipe, z, t0=-1.5):
    for row in z['imu_stand']:
        t = t0 + float(row[0]) - float(z['imu_stand'][0][0])
        pipe.add_imu(t, *(float(v) for v in row[1:]))


def _pipe_on(z, name, p=None, planner=None):
    """Pipeline with the floor from the start map, then one tick on `name`'s map."""
    p = p or Params()
    pipe = UnevenTerrainPipeline(p)
    _standing(pipe, z)
    pipe.update_base_pose(0.0, _pose(z, 'start'))
    pipe.set_map(0.0, _snap(z, 'start'))
    pipe.tick(0.0)                                   # floor from the start map
    if name in MODULES:
        pipe.sm.state = State.CROSSING               # floor frozen, as on the terrain
    pipe.update_base_pose(0.1, _pose(z, name))
    pipe.set_map(0.1, _snap(z, name))
    if planner is not None:
        pipe.set_planner_cmd(0.1, planner)
    return pipe, pipe.tick(0.1)


def test_floor_is_the_platform_the_robot_stands_on(bag):
    pipe, _ = _pipe_on(bag, 'start')
    assert pipe.ground_source == 'map'
    base_h = float(bag['start_pose'][2]) - pipe.ground_ref
    assert 0.28 <= base_h <= 0.36, f'implied base height {base_h:.3f} m'


def test_ladder_ahead_is_eligible_and_triggers(bag):
    pipe, res = _pipe_on(bag, 'approach', planner=Cmd(0.15, 0.0, 0.0))
    hit = res.debug.get('hit')
    assert hit is not None, res.debug
    a = pipe.live_analysis
    assert hit['label'] in a.eligible and hit['label'] not in a.stairs
    assert 0.2 <= hit['distance'] <= 0.9
    assert res.plan is not None


def _ring_cells(pipe, res, r0=0.3, r1=0.8):
    """
    Uneven cells 0.3 to 0.8 m from the robot: the module it stands on.

    The map is blind under the robot; in the node, memory of earlier maps fills that in.
    """
    a = pipe.live_analysis
    g = pipe.map.geometry
    x, y = res.debug['pose'][:2]
    idx = np.argwhere(a.classes == TerrainClass.UNEVEN)
    xy = g.index_to_world(idx[:, 0], idx[:, 1])
    d = np.hypot(xy[:, 0] - x, xy[:, 1] - y)
    sel = idx[(d >= r0) & (d <= r1)]
    return a, a.labels[sel[:, 0], sel[:, 1]]


@pytest.mark.parametrize('name', MODULES)
def test_module_around_the_robot_is_eligible(bag, name):
    pipe, res = _pipe_on(bag, name)
    a, labels = _ring_cells(pipe, res)
    assert len(labels) >= 50, name
    share = float(np.isin(labels, list(a.eligible)).mean())
    assert share >= 0.8, (name, share)


@pytest.mark.parametrize('name', MODULES)
def test_no_module_is_taken_for_stairs(bag, name):
    pipe, res = _pipe_on(bag, name)
    a, labels = _ring_cells(pipe, res)
    assert not (set(labels.tolist()) & a.stairs), name


@pytest.mark.parametrize('name', MODULES)
def test_module_height_is_its_interior_not_the_wall_foot(bag, name):
    pipe, res = _pipe_on(bag, name)
    a, labels = _ring_cells(pipe, res)
    main = int(np.bincount(labels).argmax())
    assert a.region_height[main] <= 0.16, (name, a.region_height[main])
    assert a.region_max_height[main] > a.region_height[main]


def test_old_highest_cell_rule_failed_on_the_modules(bag):
    p = Params()
    p.classifier.region_height_percentile = 100.0
    p.classifier.fringe_cells = 0
    p.classifier.stairs_min_platform_cells = 1
    p.classifier.stairs_flat_share = 0.0
    shares = []
    for name in MODULES:
        pipe, res = _pipe_on(bag, name, p=p)
        a, labels = _ring_cells(pipe, res)
        shares.append(float(np.isin(labels, list(a.eligible)).mean()))
    assert min(shares) < 0.5, shares


def test_feet_on_the_ladder_read_uneven(bag):
    """From the corridor, then 0.5 m in front of the ladder, then standing on it."""
    p = Params()
    p.safety.odom_jump_max = 5.0          # the saved poses are a metre apart
    pipe = UnevenTerrainPipeline(p)
    _standing(pipe, bag)
    pipe.update_base_pose(0.0, _pose(bag, 'start'))
    pipe.set_map(0.0, _snap(bag, 'start'))
    pipe.tick(0.0)
    pipe.update_base_pose(0.1, _pose(bag, 'approach'))
    pipe.set_map(0.1, _snap(bag, 'approach'))
    pipe.tick(0.1)
    pipe.sm.state = State.CROSSING
    pipe.update_base_pose(0.2, _pose(bag, 'ladder'))
    pipe.set_map(0.2, _snap(bag, 'ladder'))
    res = pipe.tick(0.2)
    assert res.feet_status.count(FOOT_UNEVEN) >= 3, res.feet_status


# ---------------------------------------------------------------------- the IMU
def _windows_level(rows, p, window=1.2, step=0.3):
    base = rows[:, 1:3].mean(axis=0)
    t = rows[:, 0]
    out = []
    for a in np.arange(t[0], t[-1] - window, step):
        m = (t >= a) & (t < a + window)
        r = np.degrees(rows[m, 1] - base[0])
        pt = np.degrees(rows[m, 2] - base[1])
        ep = p.exit_check
        out.append(abs(r.mean()) <= ep.imu_mean_tol_deg and abs(pt.mean()) <= ep.imu_mean_tol_deg
                   and r.std() <= ep.imu_std_tol_deg and pt.std() <= ep.imu_std_tol_deg)
    return float(np.mean(out))


def _with_standing_base(z, rows):
    """Measure against the standing attitude, as the node does."""
    out = rows.copy()
    base = z['imu_stand'][:, 1:3].mean(axis=0)
    out[:, 1:3] = rows[:, 1:3] - base
    out = np.vstack([np.concatenate([[rows[0, 0] - 1.0], [0.0, 0.0], rows[0, 3:]]), out])
    return out


def test_exit_imu_check_tells_flat_floor_from_the_modules(bag):
    p = Params()
    flat = _windows_level(_with_standing_base(bag, bag['imu_flat']), p)
    ladder = _windows_level(_with_standing_base(bag, bag['imu_ladder']), p)
    blocks = _windows_level(_with_standing_base(bag, bag['imu_blocks']), p)
    assert flat >= 0.8, flat
    assert ladder <= 0.2 and blocks <= 0.2, (ladder, blocks)


@pytest.mark.parametrize('name', ['imu_flat', 'imu_ladder', 'imu_blocks'])
def test_walking_over_the_modules_is_not_tipping(bag, name):
    p = Params()
    mon = ImuMonitor(max_window=2.0)
    base = bag['imu_stand'][:, 1:3].mean(axis=0)
    worst = (0.0, 0.0)
    for row in bag[name]:
        t = float(row[0])
        mon.add(t, float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5]))
        s = mon.stats(t, p.safety.tilt_window)
        if s.n >= 10:
            worst = (max(worst[0], abs(s.mean_roll_deg - math.degrees(base[0]))),
                     max(worst[1], abs(s.mean_pitch_deg - math.degrees(base[1]))))
    assert worst[0] < p.safety.max_roll_deg - 5.0, worst
    assert worst[1] < p.safety.max_pitch_deg - 5.0, worst


def test_imu_rates_are_rad_per_second(bag):
    """Turning on the spot read ~1 rad/s while the yaw changed ~57 deg/s: rad/s."""
    rows = bag['imu_ladder']
    assert np.abs(rows[:, 5]).max() < 5.0          # deg/s would read in the tens or hundreds
    assert Params().node.imu_rate_units == 'rad'
