"""
21 Nov V49 (the robot fell on the blocks after the arc) and V51: the fixes.

- the next look / turn after the arc (SideCross / SideOff / BackOff on a module) waits until
  the body is calm (SettleWait), at most ExecParams.settle_s;
- looks on a module turn on the spot (no centring); right after the arc a module turn centres
  at most module_centre_max in one go;
- the robot-down watch (DownWatch, Mission.step): tilted over 40 deg for 0.3 s, or a turn that
  does not turn with the gyro at 0, stops everything (mission FAILED, 'robot down');
- every routine's log lines reach the executor's log as they come.
"""

import math
from types import SimpleNamespace

from lite3_tiles.arc import ArcCross, ArcParams, ArcPath
from lite3_tiles.executor import (DownParams, DownWatch, ExecObs, ExecParams, Executor,
                                  LookBack, SettleWait)
from lite3_tiles.fake_robot import FakeRobot
from lite3_tiles.mission import Mission
from lite3_tiles.planner import Step
from lite3_tiles.routines import Cmd, DONE, FAILED, Obs, RUNNING, Turn, TurnParams

from test_executor import _arc_end_map, _room_beside_map, obs, tile_map
from test_mission import enclosed

ROCKING = (80.0, 60.0, 20.0)       # deg/s: V49's body at the arc's end (75-93 deg/s)
CALM = (0.5, 0.5, 0.2)


class _ArcDone(ArcCross):
    """An ArcCross that is over at once (the executor's end-of-arc handling)."""

    def __init__(self):
        super().__init__(ArcPath((0.0, 0.0), 0.0, 1, 1.0, ArcParams()))

    def _run(self, o):
        return Cmd(), DONE


def _after_the_arc(next_step=True):
    """V49: the arc over (1, 0) ended on the blocks (1, 1), 12 cm off and -6.7 deg off."""
    tm = _arc_end_map()
    tm.look_back_at = None
    ex = Executor(tm, (0, 0), 0, (1, 2), ExecParams(), use_terrain_node=True)
    ex.routine, ex.after = _ArcDone(), Step('forward', (1, 0), 1, 'uneven')
    yaw = math.pi / 2 - math.radians(6.7)
    o = ExecObs(10.0, 1.12, 0.92, yaw, ROCKING, node_state='RUGGED_HOLD')
    cmd, st = ex.step(o)
    assert st == RUNNING and ex.tile == (1, 1) and cmd.is_zero(), ex.log
    if next_step:                                      # the next routine (chosen, held)
        cmd, st = ex.step(ExecObs(10.05, 1.12, 0.92, yaw, ROCKING, node_state='RUGGED_HOLD'))
        assert cmd.is_zero()
    return tm, ex, yaw


def test_after_the_arc_the_look_back_waits_for_the_body_to_calm():
    # 21 Nov V49: the look-back's TURN began 0.04 s after the arc, the body still rocking on
    # the blocks; it centred forward and sideways at once and the robot fell. Now: still first.
    tm, ex, yaw = _after_the_arc()
    assert isinstance(tm.settle_due, SettleWait)
    t, cmds = 10.05, []
    while t < 11.0:                                    # rocking: standing still
        t += 0.05
        cmd, st = ex.step(ExecObs(t, 1.12, 0.92, yaw, ROCKING, node_state='RUGGED_HOLD'))
        cmds.append(cmd)
    assert all(c.is_zero() for c in cmds)
    assert isinstance(ex.routine, LookBack) and ex.routine.t0 is None, ex.log
    assert any('standing still until the body is calm (at most 2.0 s) before the LOOK' in m
               for m in ex.log), ex.log
    while tm.__dict__.get('settle_due') is not None and t < 13.0:     # calm now
        t += 0.05
        cmd, st = ex.step(ExecObs(t, 1.12, 0.92, yaw, CALM, node_state='RUGGED_HOLD'))
    assert 11.7 < t < 12.1, t                           # calm 0.8 s (SlipMonitor.calm)
    assert any('after the ARC on (1, 1): body calm after' in m for m in ex.log), ex.log
    ex.step(ExecObs(t + 0.05, 1.12, 0.92, yaw, CALM, node_state='RUGGED_HOLD'))
    assert ex.routine.t0 is not None                    # the look is under way


def test_the_settle_waits_at_most_settle_s():
    tm, ex, yaw = _after_the_arc()
    t = 10.0
    while tm.__dict__.get('settle_due') is not None and t < 15.0:
        t += 0.05
        ex.step(ExecObs(t, 1.12, 0.92, yaw, ROCKING, node_state='RUGGED_HOLD'))
    assert abs(t - 12.0) < 0.06, t
    assert any('not calm after 2.0 s' in m and 'on all the same' in m for m in ex.log), ex.log


def test_no_settle_wait_before_a_crossing_off_the_module():
    # Only a look or a turn waits: the CROSS off the module goes at once (the node walks).
    tm, ex, yaw = _after_the_arc(next_step=False)
    tm.close_edge((1, 1), (0, 1))                       # nothing unread: no look-back
    tm.look_back_at = None
    ex.step(ExecObs(10.05, 1.12, 0.92, yaw, ROCKING, node_state='RUGGED_HOLD'))
    assert not isinstance(ex.routine, (Turn, LookBack)), ex.log
    assert tm.__dict__.get('settle_due') is None


def test_the_settle_is_off_with_settle_s_zero():
    tm = _arc_end_map()
    tm.look_back_at = None
    ex = Executor(tm, (0, 0), 0, (1, 2), ExecParams(settle_s=0.0), use_terrain_node=True)
    ex.routine, ex.after = _ArcDone(), Step('forward', (1, 0), 1, 'uneven')
    ex.step(ExecObs(10.0, 1.12, 0.92, math.pi / 2, ROCKING, node_state='RUGGED_HOLD'))
    assert tm.__dict__.get('settle_due') is None


def test_a_new_executor_waits_on_the_settle_too():
    # The arc may end the leg: the mission's next executor starts with the look-back.
    tm, ex, yaw = _after_the_arc(next_step=False)
    ex2 = Executor(tm, (1, 1), 1, (1, 2), ExecParams(), use_terrain_node=True)
    cmd, _ = ex2.step(ExecObs(10.05, 1.12, 0.92, yaw, ROCKING, node_state='RUGGED_HOLD'))
    assert cmd.is_zero() and isinstance(ex2.routine, LookBack) and ex2.routine.t0 is None


def test_the_look_back_on_a_module_turns_on_the_spot():
    # 21 Nov V49 / V51: the look-back centred on the blocks (V51: '-46 cm left' after a FAST-LIO
    # jump). On a module: no centre, never a linear command.
    tm, ex, yaw = _after_the_arc()
    look = ex.routine
    assert isinstance(look, LookBack) and look.turn.centre is None
    assert any('on the spot (a module: no centring)' in m for m in ex.log), ex.log
    r = FakeRobot(x=1.12, y=0.92, yaw=yaw, seed=2)
    r.t = 10.1
    while ex.routine is look and r.t < 60.0:
        o = obs(r)
        o.node_state = 'RUGGED_HOLD'
        cmd, st = ex.step(o)
        assert cmd.vx == 0.0 and cmd.vy == 0.0, (cmd, ex.log[-3:])
        r.step(cmd)
    assert ex.heading == 2, ex.log


def test_the_look_back_on_a_flat_tile_still_centres():
    tm = _arc_end_map()
    tm.tiles[(1, 1)].kind = 'flat'
    ex = Executor(tm, (1, 1), 1, (1, 2), ExecParams(), use_terrain_node=True)
    ex.step(ExecObs(0.0, 1.1, 0.9, math.pi / 2, CALM, node_state='FLAT'))
    assert isinstance(ex.routine, LookBack) and ex.routine.turn.centre is not None


def test_the_look_round_on_a_module_turns_on_the_spot():
    tm = _room_beside_map()
    tm.tiles[(0, 0)].kind = 'uneven'
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(), use_terrain_node=False)
    ex.step(ExecObs(0.0, 0.1, 0.05, 0.0, CALM))
    assert isinstance(ex.routine, LookBack) and ex.routine.turn.centre is None, ex.log
    tm = _room_beside_map()                                 # flat: centred as before
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(), use_terrain_node=False)
    ex.step(ExecObs(0.0, 0.1, 0.05, 0.0, CALM))
    assert isinstance(ex.routine, LookBack) and ex.routine.turn.centre is not None


def test_a_junction_look_on_a_module_turns_on_the_spot():
    tm = tile_map({(0, 0): 'uneven', (1, 0): 'flat', (0, 1): 'flat'})
    for t in ((0, 0), (1, 0), (0, 1)):
        tm.tiles[t].visited = True
    ex = Executor(tm, (0, 0), 0, (0, 0), ExecParams(), use_terrain_node=True, face=1,
                  face_why='junction look')
    ex.step(ExecObs(0.0, 0.1, 0.1, 0.0, CALM, node_state='RUGGED_HOLD'))
    assert isinstance(ex.routine, Turn) and ex.routine.centre is None, ex.log
    ex = Executor(tm, (0, 0), 0, (0, 0), ExecParams(), use_terrain_node=True, face=1,
                  face_why='stairs look')                   # other facings: as before
    ex.step(ExecObs(0.0, 0.1, 0.1, 0.0, CALM, node_state='RUGGED_HOLD'))
    assert isinstance(ex.routine, Turn) and ex.routine.centre is not None, ex.log


def test_a_module_turn_never_centres_more_than_the_cap_in_one_go():
    # 21 Nov V51: '-46 cm left' after a 53 cm FAST-LIO jump: no centring, turn on the spot.
    tp = TurnParams(phases=1, rate=0.3, centre_max_module=0.20)
    turn = Turn(math.pi / 2, tp, centre=(0.0, 0.46))
    cmd, st = turn.step(Obs(0.0, 0.0, 0.0, 0.0, CALM))
    assert turn.centre is None and cmd.vx == 0.0 and cmd.vy == 0.0 and cmd.wz > 0.0
    assert any('46 cm away on a module' in m and 'no centring' in m for m in turn.log)
    turn = Turn(math.pi / 2, tp, centre=(0.0, 0.15))         # within the cap: centred
    cmd, st = turn.step(Obs(0.0, 0.0, 0.0, 0.0, CALM))
    assert turn.centre is not None and cmd.vy > 0.0 and cmd.wz == 0.0


def test_a_turn_right_after_the_arc_gets_the_cap():
    tm, ex, yaw = _after_the_arc()
    assert ex.routine.turn.p.centre_max_module == ExecParams().module_centre_max == 0.20
    # ... but a plan turn on a module otherwise not (a CROSS held at a wall stops 30-36 cm
    # off: test_the_turn_to_the_stairs_on_the_dead_end_clears_the_walls)
    assert ExecParams().steps.turn_uneven.centre_max_module == 0.0


# ------------------------------------------------------------------------- robot down
def _watch(seq, climbing=False, wz=0.0, p=None):
    w = DownWatch(p)
    for t, roll, pitch in seq:
        o = ExecObs(t, 0.0, 0.0, 0.0, (5.0, 5.0, 5.0))
        o.roll_deg, o.pitch_deg = roll, pitch
        why = w.update(o, wz, climbing)
        if why:
            return t, why
    return None


def _ramp(t0, t1, roll, pitch=0.0, dt=0.05):
    n = int(round((t1 - t0) / dt))
    return [(t0 + k * dt, roll, pitch) for k in range(n + 1)]


def test_down_watch_tilt_over_40_deg_for_0_3_s():
    # V49: roll +2 -> -58 deg in 0.37 s (12.05-12.42 s), then down.
    seq = _ramp(12.0, 12.05, 2.0) + [(12.1, 15.0, 0.0), (12.2, 24.0, 1.0), (12.3, 38.0, 4.0)] \
        + _ramp(12.35, 13.0, 58.0, 9.0)
    t, why = _watch(seq)
    assert abs(t - 12.65) < 0.06 and 'roll 58 deg' in why, (t, why)


def test_down_watch_quiet_on_modules_stairs_and_short_tilts():
    assert _watch(_ramp(0.0, 10.0, 20.0, 18.0)) is None          # ramps ~15-20 deg
    assert _watch(_ramp(0.0, 0.25, 58.0)) is None                 # under 0.3 s
    assert _watch(_ramp(0.0, 5.0, 8.0, 39.0)) is None             # under the limit
    assert _watch(_ramp(0.0, 5.0, 3.0, 50.0), climbing=True) is None   # the AI climb's own
    assert _watch(_ramp(0.0, 5.0, 58.0), p=DownParams(tilt_deg=60.0)) is None


def _stuck_watch(rates, yaw_rate=0.0, wz=0.32, s=6.0, state=None):
    w = DownWatch()
    t = 0.0
    while t < s:
        o = ExecObs(t, 0.0, 0.0, yaw_rate * t, rates, node_state=state)
        why = w.update(o, wz, False)
        if why:
            return t, why
        t += 0.05
    return None


def test_down_watch_a_turn_that_does_not_turn_with_the_gyro_at_zero():
    # V49 from 15.9 s: lying, the gyro 0, the TURN commanding 0.32 rad/s, the heading fixed.
    t, why = _stuck_watch((0.0, 0.0, 0.0))
    assert abs(t - 4.0) < 0.06 and 'lying, not turning' in why, (t, why)
    assert _stuck_watch((6.0, 4.0, 2.0)) is None              # standing in the gait: rates
    assert _stuck_watch((0.0, 0.0, 0.0), yaw_rate=0.15) is None   # turning
    assert _stuck_watch((0.0, 0.0, 0.0), wz=0.15) is None      # not over 0.15 rad/s
    assert _stuck_watch((0.0, 0.0, 0.0), state='SWITCH_TO_FLAT') is None   # the node holds
    w = DownWatch()                                            # not stepped for a while: anew
    assert w.update(ExecObs(0.0, 0.0, 0.0, 0.0, (0.0, 0.0, 0.0)), 0.32, False) is None
    assert w.update(ExecObs(5.0, 0.0, 0.0, 0.0, (0.0, 0.0, 0.0)), 0.32, False) is None


def _mission_turning():
    tm = enclosed({(0, 0): 'flat', (0, 1): 'flat'})
    m = Mission(tm, (0, 0), 0, goal=(0, 1), use_terrain_node=False)
    r = FakeRobot(seed=1)
    for _ in range(200):
        cmd, st = m.step(obs(r))
        r.step(cmd)
        if isinstance(m.ex.routine, Turn) and m.ex.routine.t0 is not None:
            break
    assert isinstance(m.ex.routine, Turn), m.log
    return m, r


def test_robot_down_during_a_turn_stops_the_mission():
    # 21 Nov V49: fallen (roll -58 deg) during the look-back's TURN, which went on 15 s.
    m, r = _mission_turning()
    t0 = r.t
    st = RUNNING
    while st == RUNNING and r.t < t0 + 1.0:
        o = obs(r)
        o.roll_deg, o.pitch_deg = 58.0, 9.0
        cmd, st = m.step(o)
        r.step(cmd)
    assert st == FAILED and cmd.is_zero() and 0.25 < r.t - t0 < 0.4, (r.t - t0, m.log[-3:])
    assert m.fail_reason == 'robot down' and m.ex.fail_reason == 'robot down'
    assert 'roll 58 deg' in m.down_why
    assert any('[MISSION] ROBOT DOWN: body roll 58 deg' in m_ and 'during TURN' in m_
               and 'mission FAILED' in m_ for m_ in m.log), m.log[-3:]
    assert any('[TURN]' in m_ for m_ in m.log), 'the turn lines so far are in the log'
    cmd, st = m.step(obs(r))
    assert st == FAILED and cmd.is_zero()


def test_robot_lying_while_the_turn_commands_stops_the_mission():
    m, r = _mission_turning()
    t0, yaw = r.t, r.yaw
    st = RUNNING
    while st == RUNNING and r.t < t0 + 6.0:
        cmd, st = m.step(ExecObs(r.t, r.x, r.y, yaw, (0.0, 0.0, 0.0)))
        r.t += 0.05
    assert st == FAILED and m.fail_reason == 'robot down', m.log[-3:]
    assert 'lying, not turning' in m.down_why and 3.9 < r.t - t0 < 4.5, (r.t - t0, m.down_why)


def test_no_robot_down_on_a_normal_mission():
    tm = enclosed({(0, 0): 'flat', (0, 1): 'flat', (1, 1): 'flat'})
    m = Mission(tm, (0, 0), 0, goal=(1, 1), use_terrain_node=False)
    r = FakeRobot(seed=3)
    st = RUNNING
    while st == RUNNING and r.t < 120.0:
        o = obs(r)
        o.roll_deg, o.pitch_deg = 3.0, 4.0
        cmd, st = m.step(o)
        r.step(cmd)
    assert st != FAILED and m.down_why is None, m.log


def test_the_node_stops_and_halts_the_terrain_node_on_robot_down():
    from lite3_tiles.tile_executor_node import TileExecutorNode
    said = []
    log = SimpleNamespace(error=lambda s: said.append(('E', s)),
                          info=lambda s: said.append(('I', s)), warn=lambda s: None)
    halted, sent, stopped = [], [], []
    sm = SimpleNamespace(halt=lambda t, why: halted.append(why) or 'halted in RUGGED_HOLD')
    node = SimpleNamespace(
        ex=SimpleNamespace(log=['a', 'b'], down_why='body roll 58 deg'), logged=1,
        tn=SimpleNamespace(pipe=SimpleNamespace(sm=sm)), get_logger=lambda: log,
        _send=lambda cmd, now: sent.append(cmd), _stop=lambda why: stopped.append(why),
        _publish_status=lambda: None, status='RUNNING')
    TileExecutorNode._robot_down(node, 5.0)
    assert halted == ['robot down'] and stopped == ['robot down'] and sent[0].is_zero()
    assert node.status == FAILED and node.logged == 2
    assert any(k == 'E' and s.startswith('ROBOT DOWN: body roll 58 deg') for k, s in said)


# ------------------------------------------------------------------------- the log
def test_routine_lines_reach_the_log_as_they_come():
    # 21 Nov V49: the TURN ran 20 s until the user's stop and none of its lines were written.
    tm = tile_map({(0, 0): 'flat', (0, 1): 'flat'})
    ex = Executor(tm, (0, 0), 0, (0, 1), use_terrain_node=False)
    r = FakeRobot(seed=1)
    while not isinstance(ex.routine, Turn) and r.t < 10.0:
        r.step(ex.step(obs(r))[0])
    for _ in range(3):
        r.step(ex.step(obs(r))[0])
    assert ex.routine.status == RUNNING
    first = [m for m in ex.log if '[TURN]' in m]
    assert first and first[0] == ex.routine.log[0], ex.log
    st = RUNNING
    while st == RUNNING and r.t < 60.0:
        cmd, st = ex.step(obs(r))
        r.step(cmd)
    turn_lines = [m for m in ex.log if '[TURN]' in m]
    assert len(turn_lines) == len(set(turn_lines)), 'no line twice'
    assert any('done at' in m for m in turn_lines), turn_lines


def test_the_walk_tilt_stop_writes_the_walk_lines_once():
    from lite3_tiles.routines import Walk
    tm = tile_map({(0, 0): 'flat', (1, 0): 'flat'})
    ex = Executor(tm, (0, 0), 0, (1, 0), use_terrain_node=True)
    r = FakeRobot(seed=1)
    for _ in range(5):
        o = obs(r)
        o.node_state = 'FLAT'
        r.step(ex.step(o)[0])
    assert type(ex.routine) is Walk
    ex.routine.say(r.t, 'a walk line')
    t = r.t
    while ex.routine is not None and t < r.t + 5.0:
        t += 0.05
        o = ExecObs(t, r.x, r.y, r.yaw, CALM, node_state='FLAT', tilt_deg=30.0)
        ex.step(o)
    assert sum('a walk line' in m for m in ex.log) == 1, ex.log


def test_a_flat_walk_stops_before_a_step_up_and_crosses_it_rugged_at_1_5x():
    """22 Nov F21: the high flat tile (1, 0) read 'flat', the WALK went onto the 12 cm step."""
    from lite3_tiles.routines import Walk
    from lite3_tiles.executor import Cross
    tm = tile_map({(0, 0): 'flat', (1, 0): 'flat', (2, 0): 'flat'})
    tm.modules[(1, 0)] = ('flat', None)
    tm.tiles[(0, 0)].visited = True
    tm.__dict__['stood_flat'] = {(0, 0)}
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(ladder_peek=False), use_terrain_node=True)
    r = FakeRobot(seed=1)
    t = 0.0
    while type(ex.routine) is not Walk and t < 10.0:
        o = obs(r)
        o.node_state = 'FLAT'
        r.step(ex.step(o)[0])
        t = r.t
    assert type(ex.routine) is Walk, ex.log
    o = ExecObs(r.t, r.x, r.y, r.yaw, CALM, node_state='FLAT', tilt_deg=1.0)
    o.step_up_m, o.step_up_h = 0.25, 0.12          # 'up +12 cm HIDDEN somewhere before 0.5 m'
    ex.step(o)
    assert ex.routine is None or type(ex.routine) is not Walk, ex.log
    assert (1, 0) in tm.tilt_marked and ex.keep_rugged and ex.hold_request, ex.log
    assert any('a step up +12 cm' in m for m in ex.log), ex.log
    for k in range(60):                             # the re-plan: a CROSS onto (1, 0)
        o = ExecObs(r.t + 0.05 * (k + 1), r.x, r.y, r.yaw, CALM, node_state='RUGGED_HOLD',
                    tilt_deg=1.0)
        ex.step(o)
        if isinstance(ex.routine, Cross):
            break
    assert isinstance(ex.routine, Cross), ex.log
    assert ex.cross_speed_scale == 1.5


def test_no_walk_stop_for_a_step_past_the_target_a_low_step_or_on_the_target():
    from lite3_tiles.routines import Walk
    tm = tile_map({(0, 0): 'flat', (1, 0): 'flat', (2, 0): 'flat'})
    tm.tiles[(0, 0)].visited = True
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(ladder_peek=False), use_terrain_node=True)
    r = FakeRobot(seed=1)
    while type(ex.routine) is not Walk and r.t < 10.0:
        o = obs(r)
        o.node_state = 'FLAT'
        r.step(ex.step(o)[0])
    for d, h in ((1.6, 0.12), (0.25, 0.04), (0.25, 0.30)):
        o = ExecObs(r.t, r.x, r.y, r.yaw, CALM, node_state='FLAT', tilt_deg=1.0)
        o.step_up_m, o.step_up_h = d, h
        ex.step(o)
        assert type(ex.routine) is Walk, (d, h, ex.log)
    assert not tm.__dict__.get('tilt_marked')


def test_a_wall_the_terrain_node_stops_at_is_kept_for_the_run():
    """22 Nov F23: the node's obstacle stop made (2, 0)-(3, 0) a wall; the map reopened it."""
    from lite3_tiles.tiles import edge_key
    tm = tile_map({(0, 0): 'flat'})
    tm.tiles[(0, 0)].visited = True
    tm.tiles[(1, 0)] = __import__('lite3_tiles.tiles', fromlist=['TileInfo']).TileInfo()
    from lite3_tiles.tiles import EdgeInfo
    tm.edges[edge_key((0, 0), (1, 0))] = EdgeInfo('open')     # the map: open (F23 at 731)
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(ladder_peek=False), use_terrain_node=True)
    t = 0.0
    while t < 20.0:
        t += 0.05
        ex.step(ExecObs(t, 0.0, 0.0, 0.0, CALM, node_state='CROSSING', node_blocked=True,
                        tilt_deg=1.0))
        if any('is a wall (kept for the run)' in m for m in ex.log):
            break
    e = tm.edges.get(edge_key((0, 0), (1, 0)))
    assert e is not None and e.state == 'wall' and e.fixed, ex.log


def test_the_centre_lane_onto_a_flat_tile_not_onto_ramps_f24():
    """22 Nov F24: onto the high flat tile the node's lane search went 8 cm off the centre."""
    from lite3_tiles.executor import Cross
    tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat'})
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(ladder_peek=False, centre_lane_all=False),
                  use_terrain_node=True)
    ex.routine, ex.after = Cross((1.0, 0.0), 0.0), Step('forward', (1, 0), 0, 'uneven')
    assert not ex.lane_centre, 'unknown, no step seen: the lane search'
    ex.last_obs = ExecObs(0.0, 0.0, 0.0, 0.0, CALM)
    ex.last_obs.step_up_m, ex.last_obs.step_up_h = 0.25, 0.12
    assert ex.lane_centre, 'not identified, a 12 cm step up ahead'
    tm.modules[(1, 0)] = ('ramps', None)
    assert not ex.lane_centre, 'ramps: the lane search'
    tm.modules[(1, 0)] = ('flat', None)
    ex.last_obs = None
    assert ex.lane_centre, 'identified flat'


def test_a_high_flat_tile_is_held_rugged_and_crossed_on_and_off_f25():
    """22 Nov F25: on (1, 0), 13 cm up, the flat gait, then a WALK down off it."""
    from lite3_tiles.planner import from_tile_map
    tm = tile_map({(0, 0): 'flat', (1, 0): 'flat', (1, -1): 'flat'})
    for t in tm.tiles:
        tm.modules[t] = ('flat', None)
    tm.__dict__['stood_flat'] = {(0, 0)}
    tm.levels = {(0, 0): -0.34, (1, 0): -0.21, (1, -1): -0.34}
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(ladder_peek=False), use_terrain_node=True)
    ex._mark_high_tiles(ExecObs(0.0, 0.0, 0.0, 0.0, CALM))
    assert tm.step_marked == {(1, 0)} and (1, 0) in tm.tilt_marked, ex.log
    assert from_tile_map(tm)[0]((1, 0)) == 'uneven', 'crossed on and off'
    assert ex._terrain_module((1, 0)) and ex._stop_on_goal(), 'held rugged on it'
    assert not ex._high_flat((1, -1)) and not ex._high_flat((0, 0))


def test_the_after_climb_wait_comes_before_the_back_out_f25():
    from lite3_tiles.mission import Mission
    tm = tile_map({(0, 0): 'flat'})
    m = Mission(tm, (0, 0), 0, None, ExecParams(), use_terrain_node=False)
    m.last_t = 10.0
    tm.climb_end_t = 8.5
    assert m._after_climb_wait() and m.wait_until == 8.5 + m.p.after_climb_map_s
    assert not m._after_climb_wait(), 'once per climb'
    m.last_t, tm.climb_end_t = 30.0, 20.0
    assert not m._after_climb_wait(), 'long after the climb: no wait'


def test_the_centre_lane_for_every_crossing_by_default_f26():
    """22 Nov F26: onto (1, 0), read 'ramps', the lane search went 20 cm right."""
    from lite3_tiles.executor import Cross
    tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven'})
    tm.modules[(1, 0)] = ('ramps', None)
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(ladder_peek=False), use_terrain_node=True)
    ex.routine, ex.after = Cross((1.0, 0.0), 0.0), Step('forward', (1, 0), 0, 'uneven')
    assert ex.lane_centre
    ex.routine = None
    assert not ex.lane_centre, 'no crossing: nothing to say'


def test_a_flat_walk_stops_at_a_wall_the_step_detector_sees_at_the_next_edge_f31():
    """22 Nov F31: on the landing, the WALK into the unseen room went into its wall for 19 s."""
    from lite3_tiles.routines import Walk
    tm = tile_map({(0, 0): 'flat', (1, 0): 'flat'})
    tm.tiles[(0, 0)].visited = True
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(ladder_peek=False), use_terrain_node=True)
    r = FakeRobot(seed=1)
    while type(ex.routine) is not Walk and r.t < 10.0:
        o = obs(r)
        o.node_state = 'FLAT'
        r.step(ex.step(o)[0])
    assert type(ex.routine) is Walk, ex.log
    o = ExecObs(r.t, 0.08, 0.0, 0.0, CALM, node_state='FLAT', tilt_deg=1.0)
    o.step_wall_m = 1.3                                  # a wall past the next tile: walk on
    ex.step(o)
    assert type(ex.routine) is Walk
    o = ExecObs(r.t + 0.05, 0.08, 0.0, 0.0, CALM, node_state='FLAT', tilt_deg=1.0)
    o.step_wall_m = 0.40                                 # at the edge (0.42 m): stop
    ex.step(o)
    e = tm.edge((0, 0), (1, 0))
    assert e.state == 'wall' and e.fixed, ex.log
    assert any('a wall 0.40 m ahead' in m for m in ex.log), ex.log


def test_after_a_climb_the_robot_walks_back_to_the_landings_centre_first_f31():
    """22 Nov F31: the AI gait coasted 0.22 m past the landing's centre, 0.39 m from the wall."""
    from lite3_tiles.routines import Walk
    tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat', (3, 0): 'unknown'})
    tm.stairs[(1, 0)] = 0
    for t in ((0, 0), (1, 0), (2, 0)):
        tm.tiles[t].visited = True
    ex = Executor(tm, (2, 0), 0, (3, 0), ExecParams(ladder_peek=False), use_terrain_node=True)
    tm.centre_after_climb = (2, 0)
    ex.step(ExecObs(0.0, 2.22, 0.0, 0.0, CALM, node_state='FLAT', tilt_deg=1.0))
    assert type(ex.routine) is Walk and ex.routine.target == (2.0, 0.0), ex.log
    assert any("from the landing's centre: back to it first" in m for m in ex.log), ex.log
    assert tm.centre_after_climb is None, 'once'


def test_a_cross_from_the_rugged_hold_on_floor_centres_sideways_first():
    """22 Nov overnight audit: 29 of 35 crossings from the hold started over 5 cm off."""
    from lite3_tiles.executor import Cross
    tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat'})
    tm.modules[(0, 0)] = ('flat', None)
    tm.modules[(1, 0)] = ('blocks', None)
    tm.tiles[(0, 0)].visited = True
    ex = Executor(tm, (0, 0), 0, (1, 0), ExecParams(ladder_peek=False), use_terrain_node=True)
    o = ExecObs(0.0, 0.0, 0.10, 0.0, CALM, node_state='RUGGED_HOLD', tilt_deg=1.0)
    ex.step(o)
    assert isinstance(ex.routine, Cross) and ex.routine.pre_centring(), ex.log
    assert not ex.terrain_wanted(o), 'pass-through while it centres'
    tm.modules[(0, 0)] = ('blocks', None)                 # on a module: never sideways
    ex2 = Executor(tm, (0, 0), 0, (1, 0), ExecParams(ladder_peek=False), use_terrain_node=True)
    ex2.step(o)
    assert isinstance(ex2.routine, Cross) and not ex2.routine.pre_centring(), ex2.log


def test_a_walk_that_goes_nowhere_with_a_quiet_gyro_stops_the_mission_f18():
    """22 Nov F18: lying after the sidestep slipped, SIDE commanded 0.25 m/s for 12 s."""
    w = DownWatch(DownParams())
    why = None
    for k in range(100):
        o = ExecObs(0.05 * k, 0.39, 0.0, 0.0, (0.0, 0.0, 0.0), node_state='RUGGED_HOLD',
                    tilt_deg=2.0)
        why = w.update(o, 0.0, False, v=0.25) or why
    assert why is not None and 'walking at 0.25 m/s' in why, why
    w2 = DownWatch(DownParams())
    for k in range(100):                      # pushing at a wall: the gait marches (gyro)
        o = ExecObs(0.05 * k, 0.39, 0.0, 0.0, (4.0, 3.0, 1.0), node_state='FLAT', tilt_deg=2.0)
        assert w2.update(o, 0.0, False, v=0.25) is None


def test_a_small_centring_move_that_does_not_move_is_not_not_responding_f35():
    # 23 Nov F35: the turn's centring at 0.10 m/s, blocked by an edge in the rugged gait.
    w = DownWatch(DownParams())
    why = None
    for k in range(160):
        o = ExecObs(0.05 * k, 0.39, 0.0, 0.0, (0.0, 0.0, 0.0), node_state='RUGGED_HOLD',
                    tilt_deg=2.0)
        why = w.update(o, 0.0, False, v=0.10) or why
    assert why is None, why
