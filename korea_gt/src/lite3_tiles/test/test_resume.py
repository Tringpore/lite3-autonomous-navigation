"""
Resume after a stop and a drive by hand: Mission(resume=...) and its helpers.

22 Nov: the competition's teleop at a penalty; the command again on the same map.
"""

import math
import os
import re

from lite3_tiles.executor import ARRIVED, ExecParams
from lite3_tiles.fake_robot import FakeRobot
from lite3_tiles.mission import (EXPLORED, hand_tile, Mission, resume_flat, resume_pose,
                                 resume_terrain)
from lite3_tiles.routines import RUNNING
from lite3_tiles.tiles import edge_key, EdgeInfo, TileGrid
import pytest

from test_executor import obs, tile_map
from test_mission import enclosed

HERE = os.path.dirname(os.path.abspath(__file__))
MISSION_PY = os.path.join(HERE, '..', 'lite3_tiles', 'mission.py')


def drive(m, r, limit=600.0, until=None):
    st = RUNNING
    while r.t < limit and st == RUNNING:
        cmd, st = m.step(obs(r))
        r.step(cmd)
        if until is not None and until(m):
            break
    return st


def corridor(n=4):
    """Tiles (0, 0) .. (n - 1, 0) in a row, walls round them."""
    return enclosed({(i, 0): 'flat' for i in range(n)})


def mission_attrs():
    """Return every attribute Mission's code sets or reads by name (self.x =, getattr)."""
    src = open(MISSION_PY).read()
    body = src[src.index('class Mission:'):]
    names = set()
    for line in body.splitlines():
        m = re.match(r'\s*((?:self\.\w+\s*,\s*)*self\.\w+)\s*(?::[^=]*)?=[^=]', line)
        if m:
            names |= set(re.findall(r'self\.(\w+)', m.group(1)))
        names |= set(re.findall(r"self\.__dict__\.get\('(\w+)'", line))
        names |= set(re.findall(r"getattr\(self, '(\w+)'", line))
    return names


def test_every_mission_attribute_is_kept_or_fresh_on_a_resume():
    keep, fresh = set(Mission.RESUME_KEEP), set(Mission.RESUME_FRESH)
    assert not keep & fresh, keep & fresh
    names = mission_attrs()
    assert names - keep - fresh == set(), (
        'sort these into Mission.RESUME_KEEP / RESUME_FRESH: '
        f'{sorted(names - keep - fresh)}')
    assert (keep | fresh) - names == set(), f'not in mission.py: {sorted((keep | fresh) - names)}'


def test_a_run_mission_has_no_attribute_left_unsorted():
    tm = corridor()
    m = Mission(tm, (0, 0), 0, use_terrain_node=False)
    drive(m, FakeRobot(seed=3), limit=120.0)
    left = set(m.__dict__) - set(Mission.RESUME_KEEP) - set(Mission.RESUME_FRESH)
    assert not left, sorted(left)


def test_resume_starts_where_the_robot_is_and_keeps_the_run():
    tm = corridor()
    old = Mission(tm, (0, 0), 0, goal=(3, 0), use_terrain_node=False)
    r = FakeRobot(seed=1)
    drive(old, r, until=lambda m: m.tile == (1, 0))
    assert old.tile == (1, 0)
    old.room_done.add((9, 9))
    old.tried.add(edge_key((1, 0), (1, 1)))
    old.t_start = 3.0
    old.kind_votes[(2, 0)] = {'flat': 4}
    old.skip.add((7, 7))
    r.x, r.y = 2.0, 0.0                             # driven by hand onto (2, 0)
    m = Mission(tm, (2, 0), 0, goal=(3, 0), use_terrain_node=False, resume=old,
                teleop_path=[(1, 0), (2, 0)])
    assert m.tile == (2, 0) and m.start_tile == (0, 0)
    assert (9, 9) in m.room_done and edge_key((1, 0), (1, 1)) in m.tried
    assert m.t_start == 3.0 and m.kind_votes[(2, 0)] == {'flat': 4}
    assert m.skip == set()                          # moved: goals given up get another go
    assert m.tile_path[-2:] == [(1, 0), (2, 0)]
    assert m.resumed['moved'] and m.resumed['from'] == (1, 0)
    assert any('resume: moved by hand from (1, 0) to (2, 0)' in ln for ln in m.log), m.log
    assert drive(m, r) == ARRIVED
    assert m.tile == (3, 0)


def test_resume_in_place_keeps_the_goals_given_up():
    tm = corridor()
    old = Mission(tm, (0, 0), 0, use_terrain_node=False)
    old.skip.add((5, 5))
    m = Mission(tm, (0, 0), 0, use_terrain_node=False, resume=old)
    assert m.skip == {(5, 5)} and not m.resumed['moved']
    assert any('still on (0, 0)' in ln for ln in m.log)


def test_the_goals_count_and_the_deadline_clock_go_on():
    tm = corridor()
    old = Mission(tm, (0, 0), 0, goal=(3, 0), use_terrain_node=False)
    r = FakeRobot(seed=2)
    drive(old, r, until=lambda m: m.tile == (2, 0))
    old.goals.append(((5, 5), 'FAILED'))
    t0 = old.t_start
    assert t0 is not None
    m = Mission(tm, old.tile, old.heading, goal=(3, 0), use_terrain_node=False, resume=old)
    assert m.goals[:1] == [((5, 5), 'FAILED')] and m.t_start == t0
    assert drive(m, r) == ARRIVED and m.t_start == t0


def test_edges_driven_over_by_hand_are_walked_over():
    tm = tile_map({(i, j): 'flat' for i in range(4) for j in range(2)},
                  walls=[((1, 0), (2, 0)), ((0, 0), (0, 1))])
    tm.close_edge((2, 0), (3, 0), virtual='curtain')       # a virtual wall: left as it is
    old = Mission(tm, (0, 0), 0, use_terrain_node=False)
    m = Mission(tm, (3, 0), 0, use_terrain_node=False, resume=old,
                teleop_path=[(1, 0), (2, 0), (3, 0)])
    assert edge_key((1, 0), (2, 0)) in tm.passed
    assert tm.edges[edge_key((1, 0), (2, 0))].state == 'open'
    assert edge_key((2, 0), (3, 0)) not in tm.passed
    assert tm.edges[edge_key((2, 0), (3, 0))].state == 'wall'
    assert edge_key((0, 0), (0, 1)) not in tm.passed      # never driven over
    assert set(m.resumed['opened']) == {edge_key((0, 0), (1, 0)), edge_key((1, 0), (2, 0))}


def test_a_jump_or_a_diagonal_in_the_hand_path_opens_nothing():
    tm = tile_map({(i, j): 'flat' for i in range(6) for j in range(2)},
                  walls=[((0, 0), (0, 1)), ((0, 1), (1, 1))])
    old = Mission(tm, (0, 0), 0, use_terrain_node=False)
    Mission(tm, (1, 1), 0, use_terrain_node=False, resume=old, teleop_path=[(1, 1)])
    assert tm.passed == set()                       # (0, 0) -> (1, 1): a corner cut
    tm2 = tile_map({(i, 0): 'flat' for i in range(6)}, walls=[((1, 0), (2, 0))])
    old2 = Mission(tm2, (0, 0), 0, use_terrain_node=False)
    Mission(tm2, (5, 0), 0, use_terrain_node=False, resume=old2, teleop_path=[(5, 0)])
    assert tm2.passed == set()                      # five tiles in one go: not one line
    tm3 = tile_map({(i, 0): 'flat' for i in range(4)}, walls=[((1, 0), (2, 0))])
    old3 = Mission(tm3, (0, 0), 0, use_terrain_node=False)
    Mission(tm3, (3, 0), 0, use_terrain_node=False, resume=old3, teleop_path=[(3, 0)])
    assert edge_key((1, 0), (2, 0)) in tm3.passed   # three in a line (a module crossed whole)


def test_what_was_under_way_is_done_again():
    tm = corridor()
    old = Mission(tm, (1, 0), 0, use_terrain_node=False)
    old.room_done.add((1, 1))
    old.room_look = {'room': (1, 1), 'door': (1, 0), 'd': 1, 'k': 0}
    old.n_looks = 2
    old.stairs_looking, old.look_dir = (2, 0), 0
    old.last_resort_done.add(((2, 0), 0))
    old.last_resort_n = 1
    old.junction_done.add((1, 0))
    old.junction = {'dirs': [1, 3], 'hold': None}
    key = edge_key((1, 0), (1, -1))
    old.tried.add(key)
    old.targeted_n = 1
    old.curtain_round = {'key': key, 'stops': [((1, 0), 3)], 'i': 0}
    old.peeked.add((0, 1))
    old.peek = {'tile': (0, 1), 'door': (0, 0), 'hold': None}
    m = Mission(tm, (1, 0), 0, use_terrain_node=False, resume=old)
    assert (1, 1) not in m.room_done
    assert m.n_looks == 1 and ((2, 0), 0) not in m.last_resort_done and m.last_resort_n == 0
    assert (1, 0) not in m.junction_done
    assert key not in m.tried and m.targeted_n == 0
    assert (0, 1) not in m.peeked
    line = [ln for ln in m.log if 'resume:' in ln][0]
    for what in ("room (1, 1)'s photos", 'the stairs look at (2, 0)', 'the junction looks',
                 'the curtain round', 'the look into (0, 1)'):
        assert what in line, line


def test_a_finished_room_stays_photographed():
    tm = corridor()
    old = Mission(tm, (1, 0), 0, use_terrain_node=False)
    old.room_done |= {(1, 1), (2, 1)}
    old.room_look = {'room': (2, 1), 'door': (2, 0), 'd': 1, 'k': 0}
    m = Mission(tm, (1, 0), 0, use_terrain_node=False, resume=old)
    assert m.room_done == {(1, 1)}


@pytest.mark.parametrize('xy,yaw_deg,tile,heading', [
    ((0.0, 0.0), 0.0, (0, 0), 0), ((1.4, 0.1), 89.0, (1, 0), 1), ((2.0, -1.0), 180.0, (2, -1), 2),
    ((0.2, 0.3), -91.0, (0, 0), 3), ((0.0, 0.0), 269.0, (0, 0), 3),
    ((0.0, 0.0), -136.0, (0, 0), 2),
    ((0.0, 0.0), -134.0, (0, 0), 3),
    ((0.49, 0.0), 44.0, (0, 0), 0), ((0.51, 0.0), 46.0, (1, 0), 1)])
def test_resume_pose(xy, yaw_deg, tile, heading):
    g = TileGrid(0.0, 0.0, 0.0)
    t, h, off, err = resume_pose(g, xy, math.radians(yaw_deg))
    assert (t, h) == (tile, heading)
    assert off == pytest.approx(math.hypot(xy[0] - tile[0], xy[1] - tile[1]), abs=1e-6)
    assert abs(err) <= 45.0 + 1e-6


def test_resume_pose_on_a_turned_grid():
    g = TileGrid(1.0, 2.0, math.radians(90.0))      # tile (1, 0) is at (1, 3)
    t, h, off, err = resume_pose(g, (1.05, 3.0), math.radians(180.0))
    assert t == (1, 0) and h == 1 and off == pytest.approx(0.05) and err == pytest.approx(0.0)


def test_hand_tile_ignores_the_edges():
    g = TileGrid(0.0, 0.0, 0.0)
    assert hand_tile(g, (0.3, -0.3)) == (0, 0)
    assert hand_tile(g, (0.45, 0.0)) is None and hand_tile(g, (0.55, 0.0)) is None
    assert hand_tile(g, (0.7, 0.0)) == (1, 0)
    assert hand_tile(g, (0.0, -0.7)) == (0, -1) and hand_tile(g, (0.0, -0.62)) is None


def test_resume_flat():
    tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat', (3, 0): 'uneven',
                   (4, 0): 'unknown', (5, 0): 'uneven'})
    tm.modules = {(1, 0): ('blocks', 1.0), (2, 0): ('ladder', 1.0), (3, 0): ('flat', 1.0)}
    tm.stairs[(5, 0)] = 0
    assert resume_flat(tm, (0, 0))
    assert not resume_flat(tm, (1, 0))              # blocks
    assert not resume_flat(tm, (2, 0))              # a ladder the map reads flat
    assert resume_flat(tm, (3, 0))                  # the identifier's flat (a low tile)
    assert resume_flat(tm, (4, 0))                  # not read yet: floor (the feet decide)
    assert not resume_flat(tm, (5, 0))              # stairs
    tm.stood_flat = {(4, 0)}
    assert resume_flat(tm, (4, 0))


def _sm(state, gait):
    pytest.importorskip('lite3_uneven_terrain.state_machine')
    from lite3_uneven_terrain.common import State
    from lite3_uneven_terrain.params import Params
    from lite3_uneven_terrain.state_machine import TerrainStateMachine
    sm = TerrainStateMachine(Params())
    sm.state, sm.believed_gait = State[state], gait
    return sm


@pytest.mark.parametrize('state,gait,flat,want_state,want_code', [
    ('FLAT', 'flat', True, 'FLAT', 'flat'),
    ('FLAT', 'rugged', True, 'FLAT', 'flat'),
    ('CROSSING', 'rugged', True, 'SWITCH_TO_FLAT', None),
    ('RUGGED_HOLD', 'rugged', True, 'SWITCH_TO_FLAT', None),
    ('ABORTED', 'rugged', True, 'SWITCH_TO_FLAT', None),
    ('ABORTED', 'flat', True, 'FLAT', 'flat'),
    ('APPROACH', 'flat', True, 'FLAT', 'flat'),
    ('CROSSING', 'rugged', False, 'RUGGED_HOLD', 'rugged'),
    ('SWITCH_TO_RUGGED', 'flat', False, 'RUGGED_HOLD', 'rugged'),
    ('FLAT', 'flat', False, 'RUGGED_HOLD', 'rugged'),
    ('ABORTED', 'rugged', False, 'RUGGED_HOLD', 'rugged')])
def test_resume_terrain(state, gait, flat, want_state, want_code):
    sm = _sm(state, gait)
    note, code = resume_terrain(sm, flat, 10.0, by_hand=True)
    assert sm.state.value == want_state and code == want_code, (note, sm.state)
    if want_state == 'RUGGED_HOLD':
        assert sm.keep_rugged and sm.believed_gait == 'rugged'
        assert not getattr(sm, '_reset_gait_flat', False)     # never the flat gait there
    if want_state != state:
        assert note


def test_a_resume_of_a_resume_keeps_the_first_start_and_the_whole_path():
    tm = corridor(5)
    a = Mission(tm, (0, 0), 0, use_terrain_node=False)
    b = Mission(tm, (2, 0), 0, use_terrain_node=False, resume=a, teleop_path=[(1, 0), (2, 0)])
    c = Mission(tm, (4, 0), 2, use_terrain_node=False, resume=b, teleop_path=[(3, 0), (4, 0)])
    assert c.start_tile == (0, 0)
    assert c.tile_path == [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]
    assert all(edge_key((i, 0), (i + 1, 0)) in tm.passed for i in range(4))


def test_a_stopped_goal_resumed_as_explore():
    tm = corridor()
    old = Mission(tm, (0, 0), 0, goal=(3, 0), use_terrain_node=False)
    r = FakeRobot(seed=4)
    drive(old, r, until=lambda m: m.tile == (1, 0))
    m = Mission(tm, old.tile, old.heading, use_terrain_node=False, resume=old)
    assert m.mode == 'EXPLORE'
    assert drive(m, r) == EXPLORED                  # (every tile seen: nothing left)
    assert m.tile_path[:2] == [(0, 0), (1, 0)] and m.start_tile == (0, 0)


def test_edge_info_virtual_and_fixed_walls_stay_closed():
    tm = tile_map({(0, 0): 'flat', (1, 0): 'flat', (2, 0): 'flat'})
    tm.close_edge((0, 0), (1, 0))                   # by hand: fixed
    tm.edges[edge_key((1, 0), (2, 0))] = EdgeInfo('wall')
    tm.edges[edge_key((1, 0), (2, 0))].virtual = 'start'
    old = Mission(tm, (0, 0), 0, use_terrain_node=False)
    Mission(tm, (2, 0), 0, use_terrain_node=False, resume=old, teleop_path=[(1, 0), (2, 0)])
    assert tm.edges[edge_key((0, 0), (1, 0))].state == 'wall'
    assert tm.edges[edge_key((1, 0), (2, 0))].state == 'wall'
    assert not tm.passed


@pytest.mark.parametrize('state,gait,flat,want_state,want_code', [
    ('FLAT', 'flat', True, 'FLAT', None),
    ('CROSSING', 'rugged', True, 'CROSSING', None),     # where it stopped: left as it is
    ('RUGGED_HOLD', 'rugged', False, 'RUGGED_HOLD', None),
    ('ABORTED', 'rugged', True, 'SWITCH_TO_FLAT', None),
    ('ABORTED', 'rugged', False, 'RUGGED_HOLD', 'rugged')])
def test_resume_terrain_not_moved_leaves_the_node_but_an_abort(state, gait, flat, want_state,
                                                               want_code):
    sm = _sm(state, gait)
    note, code = resume_terrain(sm, flat, 10.0, by_hand=False)
    assert sm.state.value == want_state and code == want_code, (note, sm.state)


def test_only_single_steps_by_hand_open_edges_after_the_first():
    tm = tile_map({(i, 0): 'flat' for i in range(5)},
                  walls=[((1, 0), (2, 0)), ((2, 0), (3, 0))])
    old = Mission(tm, (0, 0), 0, use_terrain_node=False)
    Mission(tm, (3, 0), 0, use_terrain_node=False, resume=old, teleop_path=[(1, 0), (3, 0)])
    assert edge_key((0, 0), (1, 0)) in tm.passed
    assert edge_key((1, 0), (2, 0)) not in tm.passed       # a two-tile gap: the odometry
    assert tm.edges[edge_key((2, 0), (3, 0))].state == 'wall'


def test_exit_curtains_found_by_the_camera_are_kept():
    tm = corridor()
    key = edge_key((3, 0), (4, 0))
    p = ExecParams(curtain_last=(((0, 0), (-1, 0)),))
    old = Mission(tm, (0, 0), 0, p=p, use_terrain_node=False)
    old.exit_curtains.append(key)                   # as _curtain_found / _open_pending
    m = Mission(tm, (1, 0), 0, p=p, use_terrain_node=False, resume=old)
    assert key in m.exit_curtains and edge_key((0, 0), (-1, 0)) in m.exit_curtains
    assert len(m.exit_curtains) == len(set(m.exit_curtains))


def test_the_steps_done_are_kept_with_the_leg_under_way():
    tm = corridor()
    old = Mission(tm, (0, 0), 0, goal=(3, 0), use_terrain_node=False)
    old.done_steps = ['CLIMB->(2, 0)']
    old.ex.done_steps = ['WALK->(1, 0)']
    m = Mission(tm, (1, 0), 0, use_terrain_node=False, resume=old)
    assert m.done_steps == ['CLIMB->(2, 0)', 'WALK->(1, 0)']
    assert m._steps_climbed()


def test_now_gives_the_first_choice_the_time():
    tm = corridor()
    m = Mission(tm, (0, 0), 0, use_terrain_node=False, now=42.0)
    assert m.last_t == 42.0


def test_stairs_driven_over_by_hand_count_as_climbed():
    """Overnight, the teleop guide's gap G4: from the landing it went back down to climb."""
    tm = corridor()
    tm.stairs[(1, 0)] = 0
    old = Mission(tm, (0, 0), 0, use_terrain_node=False)
    m = Mission(tm, (2, 0), 0, use_terrain_node=False, resume=old, teleop_path=[(1, 0)])
    assert any(s.startswith('CLIMB->') for s in m.done_steps), m.log
    assert m._steps_climbed()
