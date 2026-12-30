"""
End-to-end: the real pipeline driving a simulated Lite3 over the test patch.

These are the closest thing to a field test you can run on a laptop. Every
scenario checks the two properties that matter on the robot:
  1. the rugged gait is active whenever any foot is on the patch, and
  2. the robot ends past the patch, back in FLAT with the flat gait.
"""

import math

from lite3_uneven_terrain.common import GAIT_FLAT, GAIT_RUGGED, State
from lite3_uneven_terrain.geometry import make_transform
from lite3_uneven_terrain.params import Params
import numpy as np
import pytest
from sim_helpers import Episode, PATCH_HALF, SimRobot, World


def _assert_safe_crossing(ep: Episode):
    on_flat_gait = [row for row in ep.log if row['on_patch'] and row['gait'] != GAIT_RUGGED]
    assert not on_flat_gait, (f'{len(on_flat_gait)} ticks with a foot on the patch in '
                              f'the flat gait\n{ep.dump()}')
    assert ep.log[-1]['state'] == State.FLAT, ep.dump()
    assert ep.pipe.sm.believed_gait == GAIT_FLAT
    assert any(row['on_patch'] for row in ep.log), 'robot never crossed the patch'


def _front_gap_to_patch(ep: Episode, world: World, p: Params):
    """Distance from the front feet to the true patch edge when switching gait."""
    x, y, yaw, _ = ep.switch_poses['SWITCH_TO_RUGGED']
    front = np.array([x, y]) + p.robot.foot_x * np.array([math.cos(yaw), math.sin(yaw)])
    u, _ = world.to_patch(front[0], front[1])
    return -PATCH_HALF - float(u)


@pytest.fixture(scope='module')
def straight_run():
    p = Params()
    world = World()
    robot = SimRobot(0.0, 0.05, 0.0, p)
    return Episode(world, robot, (4.0, 0.0), p).run(duration=60.0), world, p


def test_straight_full_sequence(straight_run):
    ep, _, _ = straight_run
    assert ep.states_visited() == [State.FLAT, State.APPROACH, State.SWITCH_TO_RUGGED,
                                   State.CROSSING, State.EXIT_CONFIRM, State.SWITCH_TO_FLAT,
                                   State.FLAT], ep.dump()


def test_straight_rugged_whenever_on_patch(straight_run):
    _assert_safe_crossing(straight_run[0])


def test_straight_switch_pose_matches_standoff(straight_run):
    ep, world, p = straight_run
    gap = _front_gap_to_patch(ep, world, p)
    # standoff to the detected edge + up to one cell of growth + tolerance
    lo, hi = p.align.standoff - 0.03, p.align.standoff + 0.09
    assert lo <= gap <= hi, f'front feet {gap:.3f} m from the patch edge'
    _, _, yaw, _ = ep.switch_poses['SWITCH_TO_RUGGED']
    assert abs(math.degrees(yaw)) < 4.0


def test_straight_robot_stopped_while_switching(straight_run):
    ep, _, _ = straight_run
    for row in ep.log:
        if row['state'] in (State.SWITCH_TO_RUGGED, State.SWITCH_TO_FLAT):
            assert row['cmd'].is_zero()


def test_straight_ends_past_patch(straight_run):
    ep, world, p = straight_run
    last = ep.log[-1]
    u, _ = world.to_patch(last['x'], last['y'])
    assert u - p.robot.foot_x > PATCH_HALF, 'hind feet must be past the patch'


def test_angled_patch_robot_faces_it_squarely():
    p = Params()
    world = World(yaw=math.radians(20.0), walls=False)
    robot = SimRobot(0.2, -0.6, math.radians(20.0), p)
    goal = world.from_patch(1.6, 0.0)
    ep = Episode(world, robot, goal, p).run(duration=60.0)
    _assert_safe_crossing(ep)
    _, _, yaw, _ = ep.switch_poses['SWITCH_TO_RUGGED']
    assert math.degrees(yaw) == pytest.approx(20.0, abs=5.0), ep.dump()


def test_approach_at_an_angle_turns_square():
    """Robot walks toward the patch 25 deg off its normal; it must line up first."""
    p = Params()
    world = World(walls=False)
    robot = SimRobot(0.6, -0.55, math.radians(25.0), p)
    ep = Episode(world, robot, (4.0, 0.3), p).run(duration=60.0)
    _assert_safe_crossing(ep)
    _, _, yaw, _ = ep.switch_poses['SWITCH_TO_RUGGED']
    assert abs(math.degrees(yaw)) < 8.0, ep.dump()


def test_lateral_travel_triggers_and_crosses():
    """Planner walks sideways toward the patch: detection works in any direction."""
    p = Params()
    world = World(center=(0.0, 2.25), yaw=math.radians(90.0), walls=False)
    robot = SimRobot(0.0, 0.0, 0.0, p)
    ep = Episode(world, robot, (0.0, 4.0), p, mode='lateral').run(duration=70.0)
    states = ep.states_visited()
    assert State.APPROACH in states and State.CROSSING in states, ep.dump()
    _assert_safe_crossing(ep)


def test_start_on_the_patch_goes_rugged_first():
    p = Params()
    world = World(walls=False)
    robot = SimRobot(2.25, 0.0, 0.0, p)
    ep = Episode(world, robot, (4.0, 0.0), p)
    # Pre-fill the map as if the robot had seen the patch before stepping on it
    # (seen from 1.2 m back, so the mapper's self filter does not hide it).
    back = make_transform(np.eye(3), [1.05, 0.0, 0.345])
    near = world.ground_pts[np.hypot(world.ground_pts[:, 0] - 2.25, world.ground_pts[:, 1]) < 2.5]
    for _ in range(5):
        ep.mapper.fuse(near, back)
    ep.prime()
    ep.run(duration=40.0)
    states = ep.states_visited()
    assert states[0] == State.SWITCH_TO_RUGGED, ep.dump()     # on the very first tick
    assert State.APPROACH not in states
    assert ep.log[-1]['state'] == State.FLAT


def test_planner_silent_fallback_crosses_straight():
    p = Params()
    world = World()
    robot = SimRobot(0.0, 0.05, 0.0, p)
    ep = Episode(world, robot, (4.0, 0.0), p)
    # Planner drives up to the terrain, then goes silent once CROSSING starts.
    ep.prime()
    t, dt = 0.0, 0.05
    from sim_helpers import goal_planner
    while t < 60.0:
        pipe = ep.pipe
        pipe.update_base_pose(t, robot.t_odom_base(world))
        pipe.add_imu(t, *robot.imu(world))
        if int(round(t / dt)) % 2 == 0:
            ep._map_tick(t)
        if pipe.sm.state in (State.FLAT, State.APPROACH, State.SWITCH_TO_RUGGED) and \
                not any(r['state'] == State.CROSSING for r in ep.log):
            pipe.set_planner_cmd(t, goal_planner(robot, (4.0, 0.0)))
        res = pipe.tick(t)
        ep.log.append({'t': t, 'state': res.state, 'x': robot.x, 'y': robot.y,
                       'yaw': robot.yaw, 'cmd': res.cmd, 'gait': pipe.sm.believed_gait,
                       'on_patch': bool(np.any(world.on_patch(*robot.feet_world().T)))})
        if res.state == State.SWITCH_TO_FLAT:
            break
        robot.step(res.cmd, dt)
        t += dt
    assert any(r['state'] == State.EXIT_CONFIRM for r in ep.log)
    assert ep.log[-1]['state'] == State.SWITCH_TO_FLAT


def test_flat_course_never_triggers():
    p = Params()
    world = World(center=(50.0, 50.0), walls=False)    # patch far outside the course
    robot = SimRobot(0.0, 0.0, 0.0, p)
    ep = Episode(world, robot, (4.0, 0.0), p).run(duration=20.0,
                                                  until_flat_after_crossing=False)
    assert ep.states_visited() == [State.FLAT]
    assert math.hypot(robot.x - 4.0, robot.y) < 0.3


def test_step_mode_episode_with_auto_confirm():
    p = Params()
    p.node.step_mode = True
    world = World()
    robot = SimRobot(0.0, 0.05, 0.0, p)
    ep = Episode(world, robot, (4.0, 0.0), p).run(duration=80.0, confirm=True)
    _assert_safe_crossing(ep)
    assert any('[STEP MODE]' in e for _, e in ep.events)


def test_tall_obstacle_is_left_to_other_packages():
    """A 24 cm block (stairs-like) must not trigger the rough-ground routine."""
    p = Params()
    world = World(walls=False)
    world.ground_pts[:, 2] = np.where(world.on_patch(world.ground_pts[:, 0],
                                                     world.ground_pts[:, 1]), 0.24, 0.0)
    robot = SimRobot(0.0, 0.0, 0.0, p)
    ep = Episode(world, robot, (1.3, 0.0), p).run(duration=15.0,
                                                  until_flat_after_crossing=False)
    assert ep.states_visited() == [State.FLAT]
