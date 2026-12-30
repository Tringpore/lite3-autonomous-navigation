"""
How this package fits into korea_gt: its map, odometry filter, stairs, idle release.

The simulated runs build the map with lite3_elevation_mapper's own ElevationGrid
(sim_helpers.SimMapper), so they test the classifier on the map the robot will
actually get.
"""

import math

from conftest import analyze, make_map
from lite3_uneven_terrain.common import Cmd, FOOT_OBSTACLE, FOOT_UNEVEN, GAIT_RUGGED, State
from lite3_uneven_terrain.geometry import make_transform
from lite3_uneven_terrain.map_input import MapSnapshot
from lite3_uneven_terrain.params import Params
from lite3_uneven_terrain.pipeline import UnevenTerrainPipeline
from lite3_uneven_terrain.terrain_classifier import corridor_scan, feet_report
import numpy as np
import pytest
from sim_helpers import block_module, Episode, lab_stairs, SimMapper, SimRobot
from test_state_machine import Driver, FWD


def _pose(x, y=0.0, z=0.345):
    return make_transform(np.eye(3), [x, y, z])


def _lab_stairs_fn(x0=1.0, width=0.95, frames=0.55):
    def fn(x, y):
        up = sum(r * (x >= x0 + i * 0.2) for i, r in enumerate((0.14, 0.12, 0.12)))
        h = np.where(np.abs(y) < width / 2, up, 0.0)
        side = (np.abs(np.abs(y) - (width / 2 + 0.02)) < 0.02) & (x > x0 - 0.05) & (x < x0 + 0.8)
        return np.where(side, frames, h)
    return fn


# ------------------------------------------------------------------ the stairs
def test_first_stair_step_is_left_to_lite3_climb():
    """
    Leave the stairs to lite3_climb.

    Only the 14 cm first step is below obstacle_min_height; the 26 / 38 cm treads
    are obstacles. Without the stairs check that step alone is an eligible region.
    """
    p = Params()
    m = make_map(_lab_stairs_fn(), p)
    a = analyze(m, 0.0, p)
    assert a.stairs and not a.eligible, (a.eligible, a.stairs, a.region_max_height)
    assert corridor_scan(a, m.geometry, (0.4, 0.0), (1.0, 0.0), 1.2, 0.3) is None
    rep = feet_report(a, m.geometry, np.array([[1.05, 0.1]]), 0.06)
    assert rep.status == [FOOT_OBSTACLE], 'a foot on the first step does not force H-Step'

    p.classifier.stairs_check = False
    a = analyze(m, 0.0, p)
    assert a.eligible, 'without the check the first step looks like rough ground'


def test_walls_next_to_rough_ground_are_not_stairs():
    """0.6 m module walls (thin), also when the sensors only saw their lower part."""
    p = Params()
    for wall_h in (0.55, 0.35):
        def fn(x, y, wall_h=wall_h):
            blocks = np.where((x >= 1.0) & (x < 1.6) & (np.abs(y) < 0.5),
                              0.03 + 0.12 * ((np.floor(x / 0.17) + np.floor(y / 0.17)) % 2), 0.0)
            wall = (np.abs(np.abs(y) - 0.56) < 0.03) & (x > 0.95) & (x < 1.65)
            return np.where(wall, wall_h, blocks)
        a = analyze(make_map(fn, p), 0.0, p)
        assert a.eligible and not a.stairs, f'wall {wall_h} m: {a.region_max_height}'


def test_box_next_to_rough_ground_counts_as_a_platform():
    """A 30 cm box (a raised platform) beside rough ground: not crossed by this node."""
    p = Params()

    def fn(x, y):
        rough = np.where((x >= 1.0) & (x < 1.5) & (np.abs(y) < 0.4), 0.10, 0.0)
        box = (x >= 1.5) & (x < 1.9) & (np.abs(y) < 0.4)
        return np.where(box, 0.30, rough)
    a = analyze(make_map(fn, p), 0.0, p)
    assert a.stairs and not a.eligible


def test_walking_at_the_lab_stairs_never_takes_over():
    """End to end on the mapper's map: walk up to the lab stairs; stay FLAT, say why."""
    p = Params()
    world, x0 = lab_stairs()
    robot = SimRobot(0.0, 0.0, 0.0, p)
    ep = Episode(world, robot, (x0 - 0.25, 0.0), p)
    ep.run(duration=15.0, until_flat_after_crossing=False)
    assert ep.states_visited() == [State.FLAT], ep.dump()
    assert any('[STAIRS]' in e for _, e in ep.events), ep.dump()


def test_block_module_with_walls_is_crossed_in_h_step():
    p = Params()
    world, x0, x1 = block_module()
    robot = SimRobot(0.0, 0.0, 0.0, p)
    ep = Episode(world, robot, (x1 + 1.5, 0.0), p).run(duration=80.0)
    states = ep.states_visited()
    assert State.APPROACH in states and State.CROSSING in states, ep.dump()
    on_flat = [r for r in ep.log if r['on_patch'] and r['gait'] != GAIT_RUGGED]
    assert not on_flat, f'{len(on_flat)} ticks on the blocks in the flat gait\n{ep.dump()}'
    assert ep.log[-1]['state'] == State.FLAT, ep.dump()


# ------------------------------------------------------------ handing over /cmd_vel
def _ready_pipe(p=None):
    p = p or Params()
    pipe = UnevenTerrainPipeline(p)
    pipe.update_base_pose(0.0, _pose(0.0))
    pipe.set_map(0.0, make_map(lambda x, y: np.zeros_like(x), p))
    return pipe


def test_idle_without_a_planner_publishes_nothing():
    """climb_routine publishes /cmd_vel itself; a stream of zeros from here would stop it."""
    pipe = _ready_pipe()
    assert pipe.tick(0.05).publish_cmd is False
    pipe.set_planner_cmd(0.1, FWD)
    res = pipe.tick(0.1)
    assert res.publish_cmd and res.cmd.vx == pytest.approx(FWD.vx)
    res = pipe.tick(0.9)                     # planner silent 0.8 s: stop it, still ours
    assert res.publish_cmd and res.cmd.is_zero()
    assert pipe.tick(1.2).publish_cmd is False      # > idle_release_s: hands over


def test_disabled_node_also_releases_cmd_vel():
    pipe = _ready_pipe()
    pipe.enabled = False
    assert pipe.tick(0.05).publish_cmd is False
    pipe.set_planner_cmd(0.1, FWD)
    assert pipe.tick(0.1).publish_cmd is True


def test_feet_on_terrain_without_a_planner_do_not_take_over():
    """Someone else is walking the robot (climb_routine): never switch gait under it."""
    d = Driver()
    d.step(5, planner_cmd=None, feet=(FOOT_UNEVEN,) * 4)
    assert d.sm.state == State.FLAT and not d.gait_requests()
    d.step(1, planner_cmd=Cmd(0.0, 0.0, 0.0), feet=(FOOT_UNEVEN,) * 4)
    assert d.sm.state == State.SWITCH_TO_RUGGED


# ------------------------------------------------------------- odometry and map
def test_fast_lio_jump_is_ignored_like_lite3_climb_does():
    pipe = _ready_pipe()
    for k in range(5):
        pipe.update_base_pose(0.1 * k, _pose(0.015 * k))
    pipe.update_base_pose(0.5, _pose(0.30))                 # one bad update
    assert pipe.t_odom_base[0, 3] == pytest.approx(0.06)
    res = pipe.tick(0.5)
    assert any('jumped' in i for i in res.data_issues)
    assert any('[ODOM]' in e and 'ignored' in e for e in res.events)
    pipe.update_base_pose(0.6, _pose(0.075))                # back on track
    assert not any('jumped' in i for i in pipe.tick(0.6).data_issues)


def test_fast_lio_runaway_holds_until_reset():
    pipe = _ready_pipe()
    pipe.update_base_pose(0.0, _pose(0.0))
    for k in range(1, 12):
        pipe.update_base_pose(0.1 * k, _pose(0.5 * k * (-1) ** k))     # flying around
    res = pipe.tick(1.15)
    assert any('keeps jumping' in i for i in res.data_issues)
    pipe.reset_odometry_filter()
    pipe.update_base_pose(1.2, _pose(0.0))
    assert not any('keeps jumping' in i for i in pipe.tick(1.2).data_issues)


def test_stale_map_is_reported():
    pipe = _ready_pipe()
    pipe.update_base_pose(2.0, _pose(0.0))
    assert any('elevation map stale' in i for i in pipe.tick(2.0).data_issues)


def test_map_memory_under_the_feet():
    """
    Keep the cells under the robot through a crossing.

    They are only remembered (self filter, camera blind zone), so max_std must
    keep them that long.
    """
    mapper = SimMapper()
    pts = np.stack(np.meshgrid(np.arange(0.5, 2.0, 0.02), np.arange(-0.5, 0.5, 0.02)),
                   -1).reshape(-1, 2)
    pts = np.column_stack([pts, np.zeros(len(pts))])
    for _ in range(10):                                    # seen for 1 s from behind
        mapper.fuse(pts, _pose(0.0))
        seen = int(np.isfinite(mapper.publish().height).sum())
    for _ in range(150):                                   # then 15 s unseen
        snap = mapper.publish()
    p = Params()
    known = snap.known_mask(p.height_map.max_std, 0.0, p.height_map.band_below)
    assert seen > 900 and known.sum() == seen, 'memory gone within 15 s'
    known = snap.known_mask(0.02, 0.0, p.height_map.band_below)   # the step detector's value
    assert known.sum() == 0


def test_grid_map_message_round_trip():
    """The GridMap the mapper publishes, decoded with the step detector's decoder."""
    pytest.importorskip('grid_map_msgs.msg')
    mapper_node = pytest.importorskip('lite3_elevation_mapper.node')
    step_node = pytest.importorskip('lite3_step_detector.node')
    from builtin_interfaces.msg import Time as TimeMsg
    mapper = SimMapper()
    xy = np.stack(np.meshgrid(np.arange(-1.0, 2.5, 0.02), np.arange(-1.0, 1.0, 0.02)),
                  -1).reshape(-1, 2)
    pts = np.column_stack([xy, np.where(xy[:, 0] > 1.0, 0.12, 0.0)])
    mapper.fuse(pts, _pose(0.37, -0.21))
    g = mapper.grid
    msg = mapper_node.grid_to_msg(g, 'odom', TimeMsg())
    h, origin, res = step_node.msg_to_grid(msg, 'elevation')
    var, _, _ = step_node.msg_to_grid(msg, 'variance')
    snap = MapSnapshot(h, var, origin, res, msg.header.frame_id)
    assert tuple(snap.origin) == tuple(int(v) for v in g.origin) and snap.res == g.res
    assert np.array_equal(np.isnan(snap.height), np.isnan(g.height))
    assert np.allclose(np.nan_to_num(snap.height), np.nan_to_num(g.height))
    ix, iy, ok = snap.geometry.world_to_index(np.array([1.5, 0.0]))
    assert ok and snap.height[ix, iy] == pytest.approx(0.12, abs=0.02)


def test_node_uses_lite3_climbs_codes_and_qos():
    node = pytest.importorskip('lite3_uneven_terrain.uneven_terrain_node')
    climb = pytest.importorskip('lite3_climb.climb_test')
    assert node.SIMPLE_QOS is climb.SIMPLE_QOS
    assert node.MANUAL_CODE == 0x21010C02
    assert node.tilt_from_imu is climb.tilt_from_imu


def test_tilt_reader_matches_ours():
    """lite3_climb's tilt_from_imu (nose up +) vs the pipeline's ROS roll/pitch."""
    climb = pytest.importorskip('lite3_climb.climb_test')
    from sensor_msgs.msg import Imu
    m = Imu()
    half = math.radians(-12.0) / 2               # ROS pitch -12 deg = nose UP 12 deg
    m.orientation.w, m.orientation.y = math.cos(half), math.sin(half)
    pitch_up, roll, src = climb.tilt_from_imu(m)
    assert src == 'orientation' and pitch_up == pytest.approx(12.0) and roll == pytest.approx(0.0)


def test_disabled_still_classifies_the_map():
    """Pass-through (~/enable false) keeps the class map live (lite3_tiles uses it)."""
    from lite3_uneven_terrain.params import Params
    from lite3_uneven_terrain.pipeline import UnevenTerrainPipeline
    from sim_helpers import Episode, SimRobot, slot_ladder
    p = Params()
    world, _, _ = slot_ladder(1.0)
    ep = Episode(world, SimRobot(0.0, 0.0, 0.0, p), (2.0, 0.0), p, planner_on=False)
    ep.prime()
    pipe = ep.pipe
    assert isinstance(pipe, UnevenTerrainPipeline)
    pipe.enabled = False
    before = pipe.analysis
    ep._map_tick(0.0)
    pipe.update_base_pose(0.0, ep.pose())
    pipe.tick(0.0)
    assert pipe.analysis is not None and pipe.analysis is not before


def test_first_floor_estimate_below_the_feet_is_ignored():
    """
    Ladder slot bottoms are not the floor (8 Nov).

    Walls hiding the course and the start tile's floor out of view: the slot bottoms of a
    slotted ladder ahead (-0.10 m) were the only flat level in view and became the floor, so
    every flat tile read uneven. Launched standing on the floor, it is at the feet.
    """
    p = Params()
    p.ground.max_below_feet = 0.05                              # as uneven_terrain.yaml
    pipe = UnevenTerrainPipeline(p)
    pipe.update_base_pose(0.0, _pose(0.0))                      # feet at 0.0
    pits = make_map(lambda x, y: np.where((x > 0.5) & (x < 1.6), -0.10, np.nan), p)
    pipe.set_map(0.0, pits)
    res = pipe.tick(0.05)
    assert pipe.ground_ref == pytest.approx(0.0, abs=0.01)
    assert any('below the feet' in e for e in res.events)
    pipe.set_map(0.1, make_map(lambda x, y: np.zeros_like(x), p))
    pipe.tick(0.15)
    assert pipe.ground_source == 'map' and pipe.ground_ref == pytest.approx(0.0, abs=0.01)
