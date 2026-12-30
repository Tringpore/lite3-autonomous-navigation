"""
Closed-loop runs on the measured modules, the course layout and unknown terrain.

The modules as measured on 6 Nov, the course layout of the manual_1 bag, and
randomly generated terrain of the same difficulty:

    slot ladder   rungs 5 cm, flush with the floor; slots 17 cm wide, 10 cm deep;
                  crossed over the rungs and along the slots
    cube field    12 x 12 cm blocks, 1 to 10 cm, two layouts
    wedges        four 46 x 46 cm wedges at 15 deg (12 cm), crossed
    L course      approach corridor onto the ladder, back wall straight ahead, a
                  90 deg left turn on the ladder, then wedges and blocks
    random        two or three of: block grids, wedges, trenches, bumps, stepping
                  stones, in any direction; -10 to +13 cm

Each run: rugged whenever a foot is on the terrain, the switches happen standing
still, the body never touches a wall, never ABORTED, and it ends past the
terrain in FLAT with the flat gait.
"""

import math

from lite3_uneven_terrain.common import GAIT_FLAT, GAIT_RUGGED, State
from lite3_uneven_terrain.params import Params
import pytest
from sim_helpers import (cube_field, Episode, l_course, random_module, SimRobot, slot_ladder,
                         wedge_field)


def _assert_safe(ep, x_end=None):
    on_flat = [r for r in ep.log if r['on_patch'] and r['gait'] != GAIT_RUGGED]
    assert not on_flat, f'{len(on_flat)} ticks on the terrain in the flat gait\n{ep.dump()}'
    assert any(r['on_patch'] for r in ep.log), 'never reached the terrain'
    assert State.ABORTED not in ep.states_visited(), ep.dump()
    assert ep.log[-1]['state'] == State.FLAT, ep.dump()
    assert ep.pipe.sm.believed_gait == GAIT_FLAT
    assert ep.wall_contact == 0, f'body touched a wall on {ep.wall_contact} ticks\n{ep.dump()}'
    for r in ep.log:
        if r['state'] in (State.SWITCH_TO_RUGGED, State.SWITCH_TO_FLAT):
            assert r['cmd'].is_zero(), 'gait switches happen standing still'
    if x_end is not None:
        x, _, yaw, _ = ep.switch_poses['SWITCH_TO_FLAT']
        rear = x - ep.p.robot.foot_x - ep.p.robot.foot_radius
        assert rear >= x_end - 0.02, f'flat again with the rear feet at {rear:.2f} < {x_end:.2f}'


def _rugged_switches(ep):
    return sum(1 for _, e in ep.events if e.startswith('[') and '-> SWITCH_TO_RUGGED]' in e)


def _cross(world, x1, duration=90.0, p=None):
    p = p or Params()
    ep = Episode(world, SimRobot(0.0, 0.0, 0.0, p), (x1 + 1.6, 0.0), p).run(duration=duration)
    return ep


@pytest.mark.parametrize('along', [False, True], ids=['over_the_rungs', 'along_the_slots'])
def test_slot_ladder_as_measured(along):
    world, x0, x1 = slot_ladder(along=along)
    ep = _cross(world, x1)
    _assert_safe(ep, x1)
    assert _rugged_switches(ep) == 1, ep.dump()


@pytest.mark.parametrize('seed', [0, 1])
def test_cube_field_as_measured(seed):
    world, x0, x1 = cube_field(seed=seed)
    ep = _cross(world, x1)
    _assert_safe(ep, x1)
    assert _rugged_switches(ep) == 1, ep.dump()


def test_crossed_wedges_as_measured():
    world, x0, x1 = wedge_field()
    ep = _cross(world, x1)
    _assert_safe(ep, x1)
    assert _rugged_switches(ep) == 1, ep.dump()


@pytest.fixture(scope='module')
def l_run():
    p = Params()
    world, waypoints, modules = l_course()
    ep = Episode(world, SimRobot(-0.3, 0.0, 0.0, p), waypoints, p).run(duration=120.0)
    return ep, modules


def test_l_course_is_one_safe_rugged_zone(l_run):
    ep, _ = l_run
    _assert_safe(ep)
    assert _rugged_switches(ep) == 1, ep.dump()


def test_l_course_turns_on_the_ladder_at_the_wall(l_run):
    ep, modules = l_run
    assert any('obstacle' in e and 'planner steers' in e for _, e in ep.events), ep.dump()
    xa, xb, y0, y1 = modules['ladder']
    turned = [r for r in ep.log if r['state'] == State.CROSSING
              and abs(math.degrees(r['yaw']) - 90.0) < 20.0]
    assert turned, 'never faced along the course'
    first = turned[0]
    assert xa <= first['x'] <= xb and y0 <= first['y'] <= y1, 'turned on the ladder'


def test_l_course_ends_past_the_blocks(l_run):
    ep, modules = l_run
    _, _, _, y_end = modules['cubes']
    x, y, yaw, _ = ep.switch_poses['SWITCH_TO_FLAT']
    rear = y - ep.p.robot.foot_x * math.sin(yaw) - ep.p.robot.foot_radius
    assert rear >= y_end - 0.02, ep.dump()


@pytest.mark.parametrize('seed', range(8))
def test_unknown_terrain_of_the_same_difficulty(seed):
    world, x0, x1 = random_module(seed)
    ep = _cross(world, x1)
    _assert_safe(ep, x1)
    assert _rugged_switches(ep) == 1, f'{world.kinds}\n{ep.dump()}'


@pytest.mark.parametrize('seed', [3, 5])
def test_unknown_terrain_entered_at_an_angle(seed):
    """Approached 20 deg off square and 15 cm off centre: squares up, still one zone."""
    p = Params()
    world, x0, x1 = random_module(seed)
    robot = SimRobot(-0.2, -0.35, math.radians(20.0), p)
    ep = Episode(world, robot, (x1 + 1.6, 0.0), p).run(duration=90.0)
    _assert_safe(ep, x1)
    x, y, yaw, _ = ep.switch_poses['SWITCH_TO_RUGGED']
    assert abs(math.degrees(yaw)) < 8.0, 'squared up before the switch'
