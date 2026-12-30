"""
Regression tests from a real bag: wedge_still (5 Nov), the crossed-ramps box.

The robot stood still in manual mode about 0.9 m in front of the box, square
to it. The bag (/livox/points, /camera/depth/image_raw, /odom, /tf,
/imu/data) was replayed offline through lite3_elevation_mapper's own fusion
(ElevationGrid, the node's prepare / self filter / noise model, TF at each
cloud's stamp), and the final map was saved here:

    data/wedge_still_map.npz       elevation, variance, origin, res, the robot
                                   pose (odom -> base_link) and its standing
                                   roll / pitch
    data/wedge_still_terrain.npz   the box heights from that map in the robot
                                   frame (box: 0.86 to 1.98 m ahead, walls at
                                   +0.52 and -0.42 m), for a closed-loop run

What the bag showed (and what these tests keep fixed):
  * The floor estimate took the box top (+0.09 m) for the floor (-0.08 m),
    so every region looked too high: the floor is now the lowest flat level.
  * The box peaks at 0.217 m at the high end of a slab, over the old 0.20 m
    max_region_height: raised to 0.24 m.
  * /imu/data header stamps are robot uptime (~600 s), not wall time. The node
    stamps IMU messages on arrival, so it is unaffected.
"""

import math
import os

from lite3_uneven_terrain.common import Cmd, GAIT_RUGGED, State
from lite3_uneven_terrain.map_input import MapSnapshot
from lite3_uneven_terrain.params import Params
from lite3_uneven_terrain.pipeline import UnevenTerrainPipeline
import numpy as np
import pytest
from sim_helpers import Episode, FnWorld, SimRobot

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
FLOOR = -0.08          # step detector in the bag: -0.082; base height: -0.078


def _bag():
    z = np.load(os.path.join(DATA, 'wedge_still_map.npz'))
    snap = MapSnapshot(z['elevation'], z['variance'], tuple(int(v) for v in z['origin']),
                       float(z['res']))
    return snap, z['pose'], tuple(z['level_rp'])


def _replay(p=None, ticks=12):
    """Pipeline on the bag's map, robot standing, a planner asking for 0.15 m/s ahead."""
    p = p or Params()
    snap, pose, level = _bag()
    pipe = UnevenTerrainPipeline(p)
    events = []
    res = None
    for k in range(ticks):
        t = 0.05 * k
        for j in range(8):                      # ~160 Hz IMU, standing still
            pipe.add_imu(t + j * 0.006, math.radians(level[0]), math.radians(level[1]))
        pipe.update_base_pose(t, pose)
        pipe.set_map(t, snap)
        pipe.set_planner_cmd(t, Cmd(0.15, 0.0, 0.0))
        res = pipe.tick(t)
        events += res.events
    return pipe, res, events


def test_floor_is_the_floor_not_the_box_top():
    pipe, _, events = _replay()
    assert pipe.ground_ref == pytest.approx(FLOOR, abs=0.015), events
    implied = float(_bag()[1][2, 3]) - pipe.ground_ref
    assert implied == pytest.approx(Params().robot.nominal_base_height, abs=0.02)


def test_box_is_eligible_and_triggers_the_approach():
    pipe, res, events = _replay()
    a = pipe.analysis
    hit = res.debug.get('hit')
    assert hit is not None, events
    assert hit['label'] in a.eligible
    assert hit['region_max_h'] > 0.20, 'the box peaks over the old 0.20 m limit'
    # Box front edge 0.86 m ahead of base_link = ~0.69 m ahead of the front feet.
    assert 0.55 <= hit['distance'] <= 0.75
    assert res.state == State.APPROACH, events


def test_entry_plan_on_the_real_box():
    pipe, res, _ = _replay()
    plan = res.plan
    assert plan is not None and plan.feasible
    yaw = math.atan2(_bag()[1][1, 0], _bag()[1][0, 0])
    err = math.degrees((plan.heading - yaw + math.pi) % (2 * math.pi) - math.pi)
    assert abs(err) < 5.0, 'the robot already stood square (step detector: -0.95 deg)'
    # The lip is 18 to 21 cm over most of the width; the 11 cm part is narrower than the
    # 0.33 m between the feet, so no lane has both front feet low.
    assert 0.15 <= plan.entry_step_height <= 0.23
    # Body stays clear of both side walls (0.85 m apart).
    pose = _bag()[1]
    left = np.array([-math.sin(yaw), math.cos(yaw)])
    lat = float((np.array(plan.staging_xy) - pose[:2, 3]) @ left)
    half = Params().robot.body_width / 2.0
    assert -0.42 + half < lat < 0.52 - half


def test_old_limits_would_never_have_triggered():
    """The old rule: a region is as high as its single highest cell, limit 0.20 m."""
    p = Params()
    p.classifier.max_region_height = 0.20
    p.classifier.region_height_percentile = 100.0
    p.classifier.fringe_cells = 0
    _, res, _ = _replay(p)
    assert res.state == State.FLAT and res.debug.get('hit') is None


def test_region_height_is_the_interior_not_the_highest_cell():
    """manual_1 bag (6 Nov): the highest cell is the foot of a wall, not the module."""
    _, res, _ = _replay()
    hit = res.debug['hit']
    assert hit['region_h'] < hit['region_max_h']
    assert 0.15 <= hit['region_h'] <= Params().classifier.max_region_height


def _measured_world():
    z = np.load(os.path.join(DATA, 'wedge_still_terrain.npz'))
    s_ax, l_ax = z['S'].astype(float), z['L'].astype(float)
    terrain = z['terrain'].astype(float)
    step = float(s_ax[1] - s_ax[0])

    def fn(x, y):
        i = np.clip(np.round((x - s_ax[0]) / step).astype(int), 0, len(s_ax) - 1)
        j = np.clip(np.round((y - l_ax[0]) / step).astype(int), 0, len(l_ax) - 1)
        inside = (x >= s_ax[0]) & (x <= s_ax[-1]) & (y >= l_ax[0]) & (y <= l_ax[-1])
        return np.where(inside, terrain[i, j], 0.0)

    def footprint(x, y):
        return (x >= 0.86) & (x <= 1.98) & (y >= -0.36) & (y <= 0.46)
    walls = [(0.80, 0.52, 2.0, 0.52, 0.6), (0.80, -0.42, 2.0, -0.42, 0.6)]
    return FnWorld(fn, footprint, walls, extent=((-1.5, 5.0), (-2.0, 2.0)))


def test_closed_loop_crossing_of_the_measured_box():
    p = Params()
    ep = Episode(_measured_world(), SimRobot(0.0, 0.0, 0.0, p), (3.6, 0.0), p).run(duration=90.0)
    on = [r for r in ep.log if r['on_patch']]
    assert on, ep.dump()
    assert all(r['gait'] == GAIT_RUGGED for r in on), ep.dump()
    assert ep.log[-1]['state'] == State.FLAT, ep.dump()
    half = p.robot.body_width / 2.0
    for r in on:
        assert -0.42 + half < r['y'] < 0.52 - half, 'body would touch a side wall'
    x, _, _, _ = ep.switch_poses['SWITCH_TO_FLAT']
    assert x - p.robot.foot_x - p.robot.foot_radius >= 1.98, ep.dump()


def test_first_map_with_only_the_box_top_does_not_set_the_floor():
    """In the bag, the first map at 0.9 s held the box top but no floor yet."""
    snap, pose, level = _bag()
    early = snap.height.copy()
    with np.errstate(invalid='ignore'):
        early[early < FLOOR + 0.10] = np.nan            # floor not seen yet
    first = MapSnapshot(early, snap.variance, snap.origin, snap.res)
    pipe = UnevenTerrainPipeline(Params())
    events = []
    for k, m in enumerate([first] * 3 + [snap] * 3):
        t = 0.05 * k
        pipe.add_imu(t, math.radians(level[0]), math.radians(level[1]))
        pipe.update_base_pose(t, pose)
        pipe.set_map(t, m)
        events += pipe.tick(t).events
    assert any('ignored a floor estimate' in e for e in events), events
    assert pipe.ground_ref == pytest.approx(FLOOR, abs=0.015), events
