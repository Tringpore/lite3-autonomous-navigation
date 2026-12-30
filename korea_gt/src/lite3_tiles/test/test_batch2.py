"""
22 Nov batch 2 fixes (the competition reviews).

- a suspect edge the plan walks into: back off, LOOK once more, a wall if still unseen
  (sim_random with curtains, seeds 3 and 10; robot V15);
- a turn on a module the terrain node would carry the robot through: the CROSS stops on it;
  a crossing that overshot stops there next time; the same step round and round with nothing
  new learnt gives the goal up (sim_random35 seeds 3, 4, 9, 12);
- the robot-down watch: 'down' only with the body tilted; level and not turning is 'not
  responding' (auto mode off?), a message of its own (a teammate, C12 / C13);
"""

from lite3_tiles.executor import ExecParams, Executor, FAILED, StandBack
from lite3_tiles.fake_robot import FakeRobot
from lite3_tiles.routines import RUNNING
from lite3_tiles.tiles import edge_key, TileInfo

from test_executor import drive, obs, tile_map


def _drive_live(ex, r, tm, limit=60.0, each=None):
    """Drive, with a map update every 0.5 s that sees nothing new (the map is live)."""
    import numpy as np
    from lite3_tiles.tiles import ClassGrid, UNKNOWN
    cls = ClassGrid(np.full((10, 10), UNKNOWN, dtype=np.int8), (-20.0, -20.0), 0.1)
    st, k = RUNNING, 0
    while r.t < limit and st == RUNNING:
        if k % 10 == 0:
            tm.update(cls, r.t, (r.x, r.y))
        if each is not None:
            each()
        cmd, st = ex.step(obs(r))
        r.step(cmd)
        k += 1
    return st


def _blind_wall_ahead():
    """(0, 0) flat, the edge into (1, 0) and (1, 0) unseen, the edge suspect (LOOK + photo)."""
    tm = tile_map({(0, 0): 'flat', (-1, 0): 'flat'})
    for a, b in (((0, 0), (0, 1)), ((0, 0), (0, -1)), ((-1, 0), (-2, 0)), ((-1, 0), (-1, 1)),
                 ((-1, 0), (-1, -1))):
        tm.close_edge(a, b)
    key = edge_key((0, 0), (1, 0))
    tm.suspect.add(key)
    return tm, key


def test_suspect_edge_ahead_backs_off_looks_again_and_closes_it():
    # 22 Nov, sim_random --curtains 0.3 seeds 3 / 10: 'edge ... still unseen: suspect, re-plan',
    # then 'WALK forward -> (-1, -2) (unknown)' straight into a wall the lidar never read.
    tm, key = _blind_wall_ahead()
    ex = Executor(tm, (0, 0), 0, (1, 0), use_terrain_node=False)
    r = FakeRobot(seed=1)
    cmd, st = ex.step(obs(r))
    assert isinstance(ex.routine, StandBack), ex.log
    x0 = r.x
    st = _drive_live(ex, r, tm)
    assert st == FAILED and ex.fail_reason == 'no way', ex.log
    assert r.x < x0 - 0.05, (x0, r.x)                     # backed off, never walked on
    e = tm.edges[key]
    assert e.state == 'wall' and not e.fixed and not e.checked, e
    assert not any(n.startswith('WALK') for n in ex.done_steps), ex.done_steps
    assert any('a wall (not fixed)' in m for m in ex.log), ex.log


def test_suspect_edge_read_open_after_backing_off_is_walked():
    tm, key = _blind_wall_ahead()
    ex = Executor(tm, (0, 0), 0, (1, 0), use_terrain_node=False)
    r = FakeRobot(seed=1)
    st, seen = RUNNING, False
    while r.t < 60.0 and st == RUNNING:
        if not seen and ex.routine is None and tm.__dict__.get('relook', {}).get(key):
            # backed off: from further away the lidar reads the opening and the tile
            from lite3_tiles.tiles import EdgeInfo, TileInfo
            tm.edges[key] = EdgeInfo('open')
            tm.tiles[(1, 0)] = TileInfo(kind='flat')
            seen = True
        cmd, st = ex.step(obs(r))
        r.step(cmd)
    assert seen and ex.status == 'ARRIVED', ex.log
    assert tm.edges[key].state == 'open'


def test_suspect_relook_off_walks_on_as_before():
    tm, key = _blind_wall_ahead()
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(suspect_back_m=0.0),
                  use_terrain_node=False)
    assert drive(ex, FakeRobot(seed=1), limit=60.0) == 'ARRIVED', ex.log


def test_a_later_open_read_reopens_the_blind_wall():
    import numpy as np
    from lite3_tiles.tiles import ClassGrid, EdgeInfo
    tm, key = _blind_wall_ahead()
    tm.edges[key] = EdgeInfo('wall', seen_t=1.0)            # as the relook closes it
    res = 0.05
    n = int(4.0 / res)
    cls = ClassGrid(np.zeros((n, n), dtype=np.int8), (-2.0, -2.0), res)   # all flat floor
    for t in (2.0, 2.5, 3.0):
        tm.update(cls, t, (-1.0, 0.0))
    assert tm.edges[key].state == 'open', tm.edges[key]


# -- rooms entered via a module carried over (sim_random35 seeds 3 / 4 / 12) ---------------

def _module_before_room():
    """(0, 0) flat, (1, 0) blocks, the room (2, 0) past it (open), the way on left (1, 1)."""
    from lite3_tiles.tiles import TileInfo
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat', (1, 1): 'flat'}
    tm = tile_map(kinds)
    for a, b in (((1, 0), (1, -1)), ((2, 0), (2, 1)), ((2, 0), (2, -1)), ((2, 0), (3, 0)),
                 ((0, 0), (0, 1)), ((0, 0), (0, -1)), ((0, 0), (-1, 0)), ((1, 1), (2, 1)),
                 ((0, 1), (1, 1)), ((1, 1), (1, 2))):
        tm.close_edge(a, b)
    tm.modules[(1, 0)] = ('blocks', None)
    tm.rooms[(2, 0)] = (1, 0)
    tm.room_off_limits = {(2, 0)}
    tm.tiles[(2, 0)] = TileInfo(kind='flat')
    return tm


def test_cross_before_an_open_room_stops_on_the_module_for_the_turn():
    # 22 Nov sim_random35 seed 3: 'CROSS 1 tile(s) to (1, 4)' then a turn there (the room (0, 4)
    # past it off limits, taken as a wall by the plan); the node went on over the module into
    # the room: 'ended on (0, 4)', back over two modules, for 700 s.
    from lite3_tiles.executor import Cross, ExecObs
    tm = _module_before_room()
    ex = Executor(tm, (0, 0), 0, (1, 1), ExecParams(), use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='FLAT'))
    assert isinstance(ex.routine, Cross) and ex.after.tile == (1, 0), ex.log
    assert ex.routine.stop_on, ex.log
    assert any('the room (2, 0) past it is open' in m for m in ex.log), ex.log


def test_cross_before_a_wall_is_not_stopped_on():
    from lite3_tiles.executor import Cross, ExecObs
    tm = _module_before_room()
    tm.close_edge((1, 0), (2, 0))                      # a wall past the module: the node stops
    ex = Executor(tm, (0, 0), 0, (1, 1), ExecParams(), use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='FLAT'))
    assert isinstance(ex.routine, Cross) and not ex.routine.stop_on, ex.log


def test_a_crossing_that_overshot_stops_on_the_module_next_time():
    # 22 Nov sim_random35 seed 4: 'CROSS 1 tile(s) to (-1, -3)' (props), the node went on over
    # the flat and the low tile after it: 'ended on (-1, 0)', the same CROSS again and again.
    from lite3_tiles.executor import Cross, ExecObs
    from lite3_tiles.tiles import TileInfo
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat', (3, 0): 'uneven', (4, 0): 'flat',
             (2, 1): 'flat'}
    tm = tile_map(kinds)
    tm.tiles[(2, 1)] = TileInfo(kind='flat')
    ex = Executor(tm, (0, 0), 0, (2, 1), ExecParams(), use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='FLAT'))
    assert isinstance(ex.routine, Cross) and ex.after.tile == (1, 0), ex.log
    assert not ex.routine.stop_on
    ex._note_overshoot((4, 0))                         # as 'ended on (4, 0) (planned (1, 0))'
    assert ((1, 0), 0) in tm.overshot
    ex2 = Executor(tm, (0, 0), 0, (2, 1), ExecParams(), use_terrain_node=True)
    ex2.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='FLAT'))
    assert isinstance(ex2.routine, Cross) and ex2.routine.stop_on, ex2.log


def test_the_same_step_again_and_again_with_nothing_new_gives_the_goal_up():
    # 22 Nov sim_random35 seeds 3 / 4 / 12: RUNNING to 900 s, one goal, the same CROSS round.
    from lite3_tiles.executor import ExecObs
    kinds = {(0, 0): 'flat', (1, 0): 'flat', (2, 0): 'flat'}
    tm = tile_map(kinds)
    ex = Executor(tm, (0, 0), 0, (2, 0), ExecParams(), use_terrain_node=False)
    o = ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2))
    for k in range(4):
        ex.routine = None
        ex.tile, ex.heading = (0, 0), 0        # back where it began (carried back), nothing new
        cmd, st = ex.step(o)
    assert st == FAILED and ex.fail_reason == 'loop', ex.log
    assert any('a loop, giving up (2, 0)' in m for m in ex.log), ex.log


def test_the_same_step_with_something_new_learnt_is_no_loop():
    from lite3_tiles.executor import ExecObs
    from lite3_tiles.tiles import TileInfo
    kinds = {(0, 0): 'flat', (1, 0): 'flat', (2, 0): 'flat'}
    tm = tile_map(kinds)
    ex = Executor(tm, (0, 0), 0, (2, 0), ExecParams(), use_terrain_node=False)
    o = ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2))
    for k in range(6):
        ex.routine = None
        ex.tile, ex.heading = (0, 0), 0
        tm.tiles[(5, k)] = TileInfo(kind='flat')        # the map learnt a tile meanwhile
        cmd, st = ex.step(o)
    assert st == RUNNING, ex.log


# -- the robot-down watch: down only when tilted (a teammate, C12 / C13) ------------------

def _stuck(roll, pitch, s=6.0):
    from lite3_tiles.executor import DownWatch, ExecObs
    w, t = DownWatch(), 0.0
    while t < s:
        o = ExecObs(t, 0.0, 0.0, 0.0, (0.0, 0.0, 0.0))
        o.roll_deg, o.pitch_deg = roll, pitch
        why = w.update(o, 0.32, False)
        if why:
            return w.kind, why
        t += 0.05
    return None


def test_a_turn_that_does_not_turn_with_the_body_level_is_not_responding():
    # 22 Nov, a teammate: C12 / C13 'ROBOT DOWN' was the robot simply not in auto mode.
    kind, why = _stuck(2.0, 3.0)
    assert kind == 'not responding' and 'auto mode on (lite3_auto)' in why, why
    assert 'lying' not in why
    kind, why = _stuck(35.0, 4.0)                       # tilted: lying (V49)
    assert kind == 'down' and 'lying, not turning' in why, why


def test_the_mission_says_not_responding_not_robot_down():
    from lite3_tiles.executor import ExecObs
    from test_fall_fixes import _mission_turning
    m, r = _mission_turning()
    t0, yaw = r.t, r.yaw
    st = RUNNING
    while st == RUNNING and r.t < t0 + 6.0:
        o = ExecObs(r.t, r.x, r.y, yaw, (0.0, 0.0, 0.0))
        o.roll_deg, o.pitch_deg = 1.0, 2.0
        cmd, st = m.step(o)
        r.t += 0.05
    assert st == FAILED and m.fail_reason == 'not responding', m.log[-3:]
    assert any('[MISSION] ROBOT NOT RESPONDING' in x for x in m.log), m.log[-3:]
    assert not any('ROBOT DOWN' in x for x in m.log)


def test_the_node_logs_not_responding_with_the_auto_mode_hint():
    from types import SimpleNamespace
    from lite3_tiles.tile_executor_node import TileExecutorNode
    said, halted, stopped = [], [], []
    log = SimpleNamespace(error=lambda s: said.append(s), info=lambda s: None,
                          warn=lambda s: None)
    sm = SimpleNamespace(halt=lambda t, why: halted.append(why) or 'halted')
    node = SimpleNamespace(
        ex=SimpleNamespace(log=[], down_why='... robot not responding: is auto mode on '
                           '(lite3_auto)?', fail_reason='not responding'), logged=0,
        tn=SimpleNamespace(pipe=SimpleNamespace(sm=sm)), get_logger=lambda: log,
        _send=lambda cmd, now: None, _stop=lambda why: stopped.append(why),
        _publish_status=lambda: None, status='RUNNING')
    TileExecutorNode._robot_down(node, 5.0)
    assert said[0].startswith('ROBOT NOT RESPONDING') and 'auto mode' in said[0], said
    assert not any(s.startswith('ROBOT DOWN') for s in said)
    assert stopped == ['robot not responding'] and halted == ['robot not responding']


# -- the mission's wrapped kind / edge functions keep the planner's attributes -------------

def test_inside_frontier_and_look_ways_keep_the_rooms_off_limits():
    # 22 Nov review: _inside_frontier's kind wrapper kept only stairs_dir: the rooms were no
    # walls in its plans (nor in the stairs looks' ways, _over_flat), and its edge wrapper lost
    # the ladder test, the opening widths and the module kinds.
    from lite3_tiles.mission import Mission
    from lite3_tiles.planner import from_tile_map
    from test_mission import enclosed
    kinds = {(0, 0): 'flat', (1, 0): 'flat', (2, 0): 'flat', (1, 1): 'flat', (2, 1): 'flat'}
    tm = enclosed(kinds)
    tm.edges.pop(edge_key((2, 0), (3, 0)))             # the room's back edge not read ...
    tm.edges.pop(edge_key((2, 1), (3, 1)))             # ... and a way on round it
    tm.close_edge((2, 0), (2, 1))
    tm.rooms[(2, 0)] = (1, 0)
    tm.room_off_limits = {(2, 0)}
    m = Mission(tm, (0, 0), 0, use_terrain_node=False)
    fr = m._inside_frontier()
    assert fr is not None and all(s.tile != (2, 0) for s in fr[1].steps), \
        [str(s) for s in fr[1].steps]
    kind, edge = from_tile_map(tm)
    assert m._over_flat(kind).off_limits == {(2, 0)}


# -- the time budget (deadline_s), the map-change wait cap -------------------------------

def _deadline_mission(**kw):
    from lite3_tiles.mission import Mission
    from test_mission import enclosed
    kinds = {(0, 0): 'flat', (1, 0): 'flat', (2, 0): 'flat', (1, 1): 'flat'}
    tm = enclosed(kinds)
    tm.edges.pop(edge_key((2, 0), (3, 0)))             # unseen ground on past (2, 0)
    m = Mission(tm, (0, 0), 0, p=ExecParams(**{'deadline_s': 60.0, **kw}),
                use_terrain_node=False)
    m.t_start, m.last_t = 0.0, 61.0                    # the deadline has passed
    return m, tm


def test_after_the_deadline_no_more_exploring():
    m, tm = _deadline_mission()
    m._new(None)
    assert m.status == 'EXPLORED', m.log[-3:]
    assert any('[MISSION] deadline: 61 s gone' in x for x in m.log), m.log
    assert any('no way out known: stop' in x for x in m.log), m.log
    m2, _ = _deadline_mission(deadline_s=0.0)          # off: exploring goes on
    m2._new(None)
    assert m2.status == 'RUNNING' and m2.ex.goal == (3, 0), m2.log[-2:]


def test_after_the_deadline_the_room_photos_in_reach_then_the_way_out():
    m, tm = _deadline_mission()
    tm.rooms[(1, 1)] = (1, 0)
    m._new(None)
    assert m.room_look is not None and m.room_look['room'] == (1, 1), m.log[-3:]
    m.room_look = None
    m.exit_edge = ((2, 0), (3, 0))                     # a way out known
    m._new(None)
    assert m.ex.goal == (3, 0) and m.exit_beyond == (3, 0), m.log[-3:]
    assert any('deadline: out through (2, 0)-(3, 0)' in x for x in m.log), m.log[-3:]


def test_after_the_deadline_a_far_room_is_left():
    m, tm = _deadline_mission(deadline_room_cost=0.5)
    tm.rooms[(1, 1)] = (1, 0)
    m._new(None)
    assert m.room_look is None and m.status == 'EXPLORED', m.log[-3:]
    assert any('deadline: room (1, 1) left' in x for x in m.log), m.log


def test_the_map_change_wait_is_capped_and_ignores_the_outside():
    # 22 Nov review: 'nothing left right after a map change: wait 3 s' could repeat as long as
    # the map kept changing (the hall round the course).
    from lite3_tiles.mission import Mission
    from test_mission import enclosed
    tm = enclosed({(0, 0): 'flat', (1, 0): 'flat'})
    m = Mission(tm, (0, 0), 0, p=ExecParams(map_change_waits=2, arena=(1, 2)),
                use_terrain_node=False)
    waits = 0
    for k in range(5):
        m.status, m.wait_until = 'RUNNING', None
        m.last_t = 10.0 * (k + 1)
        tm.last_change_t, tm.last_change_at = m.last_t - 1.0, (1, 0)
        m._new(None)
        waits += m.wait_until is not None
    assert waits == 2, m.log
    m.status, m.wait_until, m.change_waits = 'RUNNING', None, 0
    m.last_t = 100.0
    tm.last_change_t, tm.last_change_at = 99.0, (5, 5)  # outside the 1 x 2 arena
    m._new(None)
    assert m.wait_until is None and m.status == 'EXPLORED', m.log[-2:]


def test_trips_outside_the_arena_are_bounded():
    from lite3_tiles.mission import Mission
    from test_mission import enclosed
    tm = enclosed({(0, 0): 'flat', (1, 0): 'flat'})
    tm.edges.pop(edge_key((1, 0), (2, 0)))             # on past the 1 x 2 arena: outside
    m = Mission(tm, (0, 0), 0, p=ExecParams(arena=(1, 2), max_outside_goals=1),
                use_terrain_node=False, exit_mode=True)
    assert m.ex.goal == (2, 0), m.log                  # the first trip out: allowed
    m._new(None)
    assert (2, 0) in m.skip and any('1 trips outside already, skipped' in x for x in m.log), \
        m.log[-3:]


def test_a_suspect_edge_that_is_the_only_way_out_is_walked_as_before():
    # 22 Nov, sim_random --curtains 0.3 seeds 1 / 16: the start room's exit read 50 % wall
    # from its centre (the doorway's posts) and the re-look closed it: EXPLORED at 6.5 s.
    tm, key = _blind_wall_ahead()
    tm.close_edge((0, 0), (-1, 0))                     # the start room: walls left, right, behind
    ex = Executor(tm, (0, 0), 0, (1, 0), use_terrain_node=False)
    r = FakeRobot(seed=1)
    st = _drive_live(ex, r, tm)
    assert st == 'ARRIVED' and tm.edge((0, 0), (1, 0)).state != 'wall', ex.log
    assert not any('back first, LOOK once more' in m for m in ex.log), ex.log


def test_a_map_frozen_through_the_whole_re_look_closes_the_suspect_edge():
    # 22 Nov sim_random curtains seed 10: the robot stood tilted 13 deg on a module drawn flat
    # behind a curtain, the map frozen 40 s: 'no map update during the look, on as before' and
    # the walk went into the wall (149 ticks of contact).
    tm, key = _blind_wall_ahead()
    tm.map_frozen_since = 0.0
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(look_frozen_max_s=5.0),
                  use_terrain_node=False)
    st = drive(ex, FakeRobot(seed=1), limit=60.0)
    assert st == FAILED and tm.edges[key].state == 'wall', ex.log
    assert any('the map frozen the whole look' in m for m in ex.log), ex.log


# -- a fatal SideCross / arc stops the mission ------------------------------------------

def test_a_fatal_side_or_arc_failure_stops_the_mission():
    # 22 Nov review: 'the sideways crossing did not finish (the robot may be on the module):
    # stop' from the executor, and the mission skipped the goal and planned on from the module.
    from lite3_tiles.mission import Mission
    from test_mission import enclosed
    for why in ('side', 'arc'):
        tm = enclosed({(0, 0): 'flat', (1, 0): 'flat', (2, 0): 'flat'})
        tm.edges.pop(edge_key((2, 0), (3, 0)))
        m = Mission(tm, (0, 0), 0, use_terrain_node=False)
        m.ex.status, m.ex.fail_reason = FAILED, why
        cmd, st = m.step(obs(FakeRobot(seed=1)))
        assert st == FAILED and m.status == FAILED and m.fail_reason == why, m.log[-2:]
        assert cmd.is_zero() and 'did not finish' in m.log[-1], m.log[-2:]


# -- junction looks only from flat floor ----------------------------------------------------

def test_no_junction_look_from_a_module():
    # 22 Nov review: a junction look is turns on the spot for no step of the route; on blocks
    # or ramps every one is a turn on the terrain (V49 fell on the blocks in such a look).
    from lite3_tiles.mission import Mission
    from test_mission import _junction_map
    tm = _junction_map()
    tm.tiles[(1, 0)].kind = 'uneven'
    m = Mission(tm, (1, 0), 0, None, ExecParams(junction_look=True), use_terrain_node=False)
    assert m.junction is None and not any('junction at' in x for x in m.log), m.log
    tm = _junction_map()
    tm.modules[(1, 0)] = ('blocks', None)                 # identified, read flat on the map
    m = Mission(tm, (1, 0), 0, None, ExecParams(junction_look=True), use_terrain_node=False)
    assert m.junction is None, m.log
    tm = _junction_map()
    tm.tiles[(1, 0)].kind = 'uneven'
    tm.modules[(1, 0)] = ('flat', None)                   # a low floor tile: floor
    m = Mission(tm, (1, 0), 0, None, ExecParams(junction_look=True), use_terrain_node=False)
    assert m.junction is not None, m.log


# -- a low tile next to a module: the edge not closed after three refusals -----------------

def test_a_low_tile_next_to_a_module_is_not_closed_after_three_refusals():
    # 22 Nov sim_random35 seed 6: from the low tile (2, 0) the wedges (3, 0) read as a wall to
    # the terrain node; 'blocked on the terrain 3 times: closed', EXPLORED with half unseen.
    from lite3_tiles.executor import ExecObs
    from test_executor import _fenced, _refused
    tm = _fenced({(0, 0): 'uneven', (1, 0): 'uneven', (2, 0): 'flat', (0, 1): 'flat'})
    tm.modules[(0, 0)] = ('flat', None)                  # the low floor tile
    tm.modules[(1, 0)] = ('ramps', None)
    ex = Executor(tm, (0, 0), 0, (2, 0))
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='FLAT'))
    t, key = 0.05, edge_key((0, 0), (1, 0))
    while tm.blocked.get(key, 0) < 4:
        ex.push_next = False
        t = _refused(ex, t)
        assert tm.edge((0, 0), (1, 0)).state != 'wall', (tm.blocked, ex.log[-3:])
    assert any('3 times, a low tile next to a module' in m for m in ex.log), ex.log[-4:]
    ex.push_next = False
    _refused(ex, t)
    assert tm.blocked[key] == 5 and tm.edge((0, 0), (1, 0)).state == 'wall', ex.log[-3:]


# -- rooms: the photos before leaving ------------------------------------------------------

def test_out_of_the_maze_a_room_not_photographed_is_photographed_before_exiting():
    # 22 Nov review: the room photos came only in the goal choice inside; out of the maze
    # with a room found (seen on the way out) the run ended EXITED without them.
    from lite3_tiles.mission import Mission
    from test_mission import _finish_map, _out_at
    tm = _finish_map()
    tm.tiles[(1, 1)] = TileInfo(kind='flat')
    for b in ((1, 2), (0, 1), (2, 1)):
        tm.close_edge((1, 1), b)
    tm.rooms[(1, 1)] = (1, 0)
    for fi in (False, True):
        p = ExecParams(finish_inside=fi, arena=(2, 2))
        m = Mission(tm, (2, 0), 0, None, p, use_terrain_node=False, exit_mode=True)
        m.room_look, m.room_done = None, set()
        _out_at(m, (2, 0))
        m._new(None)
        assert m.status == 'RUNNING' and m.room_look is not None, (fi, m.log[-3:])
        assert m.room_look['room'] == (1, 1) and m.ex.goal == (1, 0), m.log[-3:]


def _room_photo_asks(module):
    from lite3_tiles.mission import Mission
    from lite3_tiles.tiles import EdgeInfo
    from test_mission import _room_course
    tm = _room_course('uneven')
    tm.modules[(1, 0)] = (module, 'u' if module == 'ladder' else None)
    back = edge_key((1, 1), (1, 2))
    tm.edges[back] = EdgeInfo('wall')
    tm.edges[edge_key((1, 0), (1, 1))] = EdgeInfo('open', gap=1.0, gap_xy=(1.0, 0.5))
    m = Mission(tm, (0, 0), 0, None, ExecParams(curtain_checks=True), use_terrain_node=False)
    r = FakeRobot()
    asked, st = [], RUNNING
    while r.t < 200 and st == RUNNING and not any('photos done' in x for x in m.log):
        cmd, st = m.step(obs(r))
        r.step(cmd)
        req = m.curtain_request
        if req is not None:
            asked.append((m.room_look is not None, sorted(req)))
            m.curtain_result([])
    done = any('photos done' in x for x in m.log)
    return done, [w for in_look, w in asked if in_look and back in w]


def test_room_photos_from_a_module_check_the_back_wall_for_a_curtain():
    # 22 Nov sim_random35 seed 12: the 'room' (2, 1) photographed from the props (1, 1) had
    # the course's only curtain for its back wall; no curtain check from a module: half the
    # course never seen, EXITED at 124 s.
    done, asks = _room_photo_asks('blocks')
    assert done and asks
    done, asks = _room_photo_asks('ramps')
    assert done and asks
    assert not _room_photo_asks('ladder')[1]        # never from the slats (C15 / C16)


def test_an_explore_goal_seen_as_a_dead_end_is_not_entered():
    # 22 Nov sim_random35 seed 8: the goal (0, -3) read three walls 2.6 s before the WALK into
    # it; the room finder's 3 s hold had not passed: walked in, never photographed.
    from lite3_tiles.tiles import EdgeInfo
    tm = tile_map({(0, 0): 'flat', (1, 0): 'flat', (2, 0): 'flat'})
    for b in ((2, 1), (2, -1), (3, 0)):
        tm.edges[edge_key((2, 0), b)] = EdgeInfo('wall')
    ex = Executor(tm, (0, 0), 0, (2, 0), ExecParams(room_door_look_s=3.0),
                  use_terrain_node=False)
    r = FakeRobot(seed=1)
    assert drive(ex, r, limit=60.0) == 'ARRIVED', ex.log
    assert ex.tile == (1, 0) and any('not entered, arrived by sight' in m for m in ex.log), \
        ex.log
    # goal mode's own goal: walked into as before
    tm2 = tile_map({(0, 0): 'flat', (1, 0): 'flat', (2, 0): 'flat'})
    for b in ((2, 1), (2, -1), (3, 0)):
        tm2.edges[edge_key((2, 0), b)] = EdgeInfo('wall')
    ex2 = Executor(tm2, (0, 0), 0, (2, 0), ExecParams(room_door_look_s=3.0),
                   use_terrain_node=False)
    ex2.final_goal = True
    assert drive(ex2, FakeRobot(seed=1), limit=60.0) == 'ARRIVED' and ex2.tile == (2, 0)


# -- no free curtain photos on a map frozen or just re-made ---------------------------------

def test_no_free_curtain_photo_while_the_map_is_frozen_or_just_live_again():
    # 22 Nov sim_random35 seed 11: a free photo right after the exit curtain's crossing, the
    # map just cleared: the detection was pinned on the outer wall 2.5 m on, a false curtain
    # opened at the end (wall contact).
    from lite3_tiles.executor import ExecObs
    from test_curtains import room

    def first(tm):
        ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(curtain_checks=True))
        ex.step(ExecObs(5.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='FLAT'))
        return ex.routine.name if ex.routine is not None else None
    assert first(room(walls=[((0, 0), (1, 0))])) == 'CHECK'
    tm = room(walls=[((0, 0), (1, 0))])
    tm.cleared_t = 3.0                                 # the height map cleared 2 s ago
    assert first(tm) != 'CHECK'
    tm = room(walls=[((0, 0), (1, 0))])
    tm.map_frozen_since = 4.0                          # (a freeze of unknown cause)
    assert first(tm) != 'CHECK'
    tm.map_frozen_why = 'WALK (through a curtain)'     # ... one that ends in a clear
    assert first(tm) != 'CHECK'
    # 23 Nov curtain review (R2a): not after every tilt / rocking freeze, only after a clear
    tm = room(walls=[((0, 0), (1, 0))])
    tm.protect_until = 6.0                             # live again 1 s ago (protect_s 3)
    assert first(tm) == 'CHECK'
    tm = room(walls=[((0, 0), (1, 0))])
    tm.map_frozen_since, tm.map_frozen_why = 4.0, 'body tilted 14 deg'
    assert first(tm) == 'CHECK'
    tm = room(walls=[((0, 0), (1, 0))])
    tm.cleared_t = 0.5                                 # 4.5 s ago: a new map since
    assert first(tm) == 'CHECK'


def test_exploring_onto_a_module_with_unseen_ground_past_it_stops_on_it():
    # 22 Nov sim_random35 seed 9: the first goal, the module (1, 0) at the start's exit; the
    # node carried the robot over it into the room (2, 0), unseen.
    from lite3_tiles.executor import Cross, ExecObs
    tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven'})
    tm.modules[(1, 0)] = ('blocks', None)
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(), use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='FLAT'))
    assert isinstance(ex.routine, Cross) and ex.routine.stop_on, ex.log
    assert any('(2, 0) past it not seen yet' in m for m in ex.log), ex.log
    # the goal further on, the unseen tile past the module (a ladder too: a stop, no turn)
    tm.modules[(1, 0)] = ('ladder', 'v')
    ex = Executor(tm, (0, 0), 0, (2, 0), ExecParams(ladder_peek=False), use_terrain_node=True)
    t = 0.0
    while ex.routine is None and t < 6.0:              # (the ladder's far look first, 3 s)
        ex.step(ExecObs(t, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='FLAT'))
        t += 0.05
    assert isinstance(ex.routine, Cross) and ex.routine.stop_on, ex.log
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(), use_terrain_node=True)
    ex.final_goal = True                               # goal mode's own goal: as before
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='FLAT'))
    assert isinstance(ex.routine, Cross) and not ex.routine.stop_on, ex.log


def test_no_pass_through_push_from_a_low_tile_onto_a_module_walked_before():
    # 22 Nov sim_random35 seed 7: back up from the low tile (0, 1) onto the wedges (1, 1), the
    # node held the robot; 'a way walked before': pushed in pass-through, roll -30 deg, ABORTED.
    from lite3_tiles.executor import Cross, ExecObs
    for low in (True, False):
        tm = tile_map({(0, 0): 'uneven' if low else 'flat', (1, 0): 'uneven', (2, 0): 'flat'})
        if low:
            tm.modules[(0, 0)] = ('flat', None)
        tm.modules[(1, 0)] = ('ramps', None)
        tm.passed.add(edge_key((0, 0), (1, 0)))
        ex = Executor(tm, (0, 0), 0, (2, 0), ExecParams(), use_terrain_node=True)
        ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='FLAT'))
        assert isinstance(ex.routine, Cross), ex.log
        assert ex.routine.curtain == (not low), (low, ex.log)


def test_the_tile_ahead_of_the_start_is_never_a_room_nor_left_unentered():
    # 22 Nov sim_random35 seed 10: (1, 0) ahead of the start read three walls (one the course's
    # curtain): a room with the start for its way in, photographed from the start and never
    # entered; the curtain beside it was never found, EXPLORED at 30 s with 15 % seen.
    from lite3_tiles.rooms import RoomFinder
    from lite3_tiles.tiles import EdgeInfo
    tm = tile_map({(0, 0): 'flat', (1, 0): 'flat'})
    for b in ((0, 1), (0, -1), (-1, 0)):
        tm.close_edge((0, 0), b)
    for b in ((1, 1), (1, -1), (2, 0)):
        tm.edges[edge_key((1, 0), b)] = EdgeInfo('wall')
    tm.tiles[(0, 0)].visited = True
    rf = RoomFinder()
    for t in (0.0, 2.0, 4.0):
        rf.update(tm, t)
    assert (1, 0) not in tm.rooms and (1, 0) not in tm.room_candidates
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(room_door_look_s=3.0),
                  use_terrain_node=False)
    r = FakeRobot(seed=1)
    assert drive(ex, r, limit=60.0) == 'ARRIVED' and ex.tile == (1, 0), ex.log


def test_exploring_onto_a_module_with_a_possible_room_past_it_stops_on_it():
    # 22 Nov sim_random35 seed 9: the room (2, 0) past the goal module (1, 0) read flat from
    # the start before its walls: the node carried the robot in.
    from lite3_tiles.executor import Cross, ExecObs
    from lite3_tiles.tiles import TileInfo as TI
    tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven'})
    tm.tiles[(2, 0)] = TI(kind='flat')
    tm.modules[(1, 0)] = ('blocks', None)
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(), use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='FLAT'))
    assert isinstance(ex.routine, Cross) and ex.routine.stop_on, ex.log
    tm.tiles[(3, 0)] = TI(kind='flat')
    from lite3_tiles.tiles import EdgeInfo
    tm.edges[edge_key((2, 0), (3, 0))] = EdgeInfo('open')     # a way on past it: as before
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(), use_terrain_node=True)
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='FLAT'))
    assert isinstance(ex.routine, Cross) and not ex.routine.stop_on, ex.log


def test_a_low_tile_read_flat_again_under_the_robot_is_still_low():
    # 22 Nov sim_random35 seed 7 (with a309b15): the low tile (0, 1) read flat again under the
    # robot (relabel_flat_here) and the pass-through push onto the wedges went on.
    from lite3_tiles.executor import Cross, ExecObs
    tm = tile_map({(0, 0): 'uneven', (1, 0): 'uneven', (2, 0): 'flat'})
    tm.modules[(0, 0)] = ('flat', None)
    tm.modules[(1, 0)] = ('ramps', None)
    tm.passed.add(edge_key((0, 0), (1, 0)))
    ex = Executor(tm, (0, 0), 0, (2, 0), ExecParams(), use_terrain_node=True)
    assert ex._low_by_module((0, 0), (1, 0))
    tm.tiles[(0, 0)].kind = 'flat'                      # relabelled under the robot
    ex.step(ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='FLAT'))
    assert isinstance(ex.routine, Cross) and not ex.routine.curtain, ex.log


def test_no_stairs_look_from_inside_a_room_candidate():
    # 22 Nov sim_random35 seed 9: the room (2, 0) a candidate, not confirmed yet (the room
    # finder's 3 s hold): the stairs look at (2, 1) was taken from inside it.
    import test_v58 as v
    tm = v.course2(floor_seen=True)
    for t in ((0, 0), v.SLOPES, v.LADDER, v.FLOOR):
        tm.tiles[t].visited = True
    tm.passed |= {edge_key(v.SLOPES, v.LADDER), edge_key(v.LADDER, v.FLOOR)}
    from lite3_tiles.tiles import EdgeInfo
    tm.tiles[v.ROOM] = TileInfo(kind='flat')
    tm.modules[v.ROOM] = ('flat', None)
    tm.tiles[(1, 2)] = TileInfo(kind='uneven')
    tm.edges[edge_key(v.FLOOR, v.ROOM)] = EdgeInfo('open')
    for a, b in ((v.ROOM, (-1, 2)), (v.ROOM, (0, 3)), (v.ROOM, (1, 2)), ((1, 2), (1, 3)),
                 ((1, 2), (2, 2)), (v.FLOOR, (-1, 1))):
        tm.edges[edge_key(a, b)] = EdgeInfo('wall')
    tm.room_candidates = {v.ROOM: (v.FLOOR, 0.0)}      # reading as a room, not held 3 s yet
    from lite3_tiles.mission import Mission
    m = Mission(tm, v.FLOOR, 1, p=v.params(arena=(2, 3)), use_terrain_node=False)
    m.room_done.add(v.ROOM)
    m.ex.goal = None
    m.log.clear()
    m._new(None)
    assert m.stairs_looking is None and m.ex.goal != v.ROOM, m.log


def test_over_a_ladder_into_a_possible_room_stops_on_the_ladder():
    # 22 Nov sim_extreme ladder_to_room: (2, 2) past the ladder read flat from (2, 0), its walls
    # not all read; the plan went on into it, over the ladder: the room entered, no photos.
    from lite3_tiles.executor import Cross, ExecObs
    from lite3_tiles.tiles import TileInfo as TI
    tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven'})
    tm.tiles[(2, 0)] = TI(kind='flat')
    tm.modules[(1, 0)] = ('ladder', 'v')
    from lite3_tiles.tiles import EdgeInfo
    tm.edges[edge_key((1, 0), (2, 0))] = EdgeInfo('open')
    ex = Executor(tm, (0, 0), 0, (3, 0), ExecParams(ladder_peek=False),
                  use_terrain_node=True)                   # (the ladder look: its own tests)
    t = 0.0
    while ex.routine is None and t < 6.0:
        ex.step(ExecObs(t, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2), node_state='FLAT'))
        t += 0.05
    assert isinstance(ex.routine, Cross) and ex.after.tile == (1, 0), ex.log
    assert ex.routine.stop_on and any('no way on known' in m for m in ex.log), ex.log


def test_a_turn_towards_stairs_is_not_cut_by_their_riser_read_as_a_wall():
    # 22 Nov sim_random35 seed 11: the turn to the stairs (2, 1) along their axis ended at once
    # ('the way to (2, 1) reads as a wall now'), planned again, four times in 0.3 s (the loop
    # guard then gave up the climb and (4, *) past the stairs were never seen).
    from lite3_tiles.executor import ExecObs
    from lite3_tiles.routines import Turn
    from lite3_tiles.tiles import EdgeInfo
    tm = tile_map({(0, 0): 'flat', (0, 1): 'flat', (0, 2): 'flat'})
    tm.set_stairs((0, 1), 1)
    tm.edges[edge_key((0, 0), (0, 1))] = EdgeInfo('wall')      # the riser, read as a wall
    ex = Executor(tm, (0, 0), 0, (0, 2), ExecParams(), use_terrain_node=False)
    o = ExecObs(0.0, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2))
    ex.step(o)
    assert isinstance(ex.routine, Turn) and ex.turn_toward == (0, 1), ex.log
    ex.step(ExecObs(0.05, 0.0, 0.0, 0.0, (0.5, 0.5, 0.2)))
    assert not any('reads as a wall now' in m for m in ex.log), ex.log
