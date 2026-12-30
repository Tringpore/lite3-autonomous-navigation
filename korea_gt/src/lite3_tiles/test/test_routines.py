"""WALK and TURN against the fake robot (lag, deadband, walk-on after a stop, drift, slips)."""

import math

from lite3_tiles.fake_robot import FakeRobot
from lite3_tiles.routines import (DONE, FAILED, Obs, run, SlipMonitor, SlipParams, Turn,
                                  TurnParams, Walk, WalkParams)
import pytest


def at_rest(robot):
    return robot.x, robot.y, math.degrees(robot.yaw)


@pytest.mark.parametrize('seed', range(5))
def test_walk_one_tile_lands_on_the_centre(seed):
    r = FakeRobot(seed=seed)
    tr = run(Walk((1.0, 0.0), 0.0), r)
    x, y, yaw = at_rest(r)
    assert tr.status == DONE, tr.log
    assert abs(x - 1.0) <= 0.1 and abs(y) <= 0.08 and abs(yaw) <= 5.0, (x, y, yaw, tr.log)


def test_walk_stops_early_for_the_walk_on():
    """It stops early by the walk-on, so no nudging back is needed."""
    r = FakeRobot(seed=1, drift=0.0, yaw_noise=0.0)
    tr = run(Walk((1.0, 0.0), 0.0), r)
    assert tr.status == DONE and abs(r.x - 1.0) <= 0.05, (r.x, tr.log)
    assert not any(c.vx < 0 for c in tr.cmds), 'never had to back up'


def test_walk_corrects_an_offset_start():
    r = FakeRobot(x=0.05, y=0.12, yaw=math.radians(-8), seed=2)
    tr = run(Walk((1.0, 0.0), 0.0), r)
    x, y, yaw = at_rest(r)
    assert tr.status == DONE and abs(y) <= 0.08 and abs(yaw) <= 5.0, (x, y, yaw, tr.log)


def test_walk_along_another_axis():
    r = FakeRobot(yaw=math.pi / 2, seed=3)
    tr = run(Walk((0.0, 2.0), math.pi / 2), r)
    assert tr.status == DONE and abs(r.y - 2.0) <= 0.1 and abs(r.x) <= 0.08, tr.log


def test_walk_holds_still_through_a_slip_then_carries_on():
    r = FakeRobot(seed=4)
    r.schedule_slip(2.0, -25.0)
    tr = run(Walk((1.0, 0.0), 0.0), r)
    x, y, yaw = at_rest(r)
    assert tr.status == DONE and abs(x - 1.0) <= 0.1 and abs(yaw) <= 5.0, (x, y, yaw, tr.log)
    assert any('SLIP' in line for line in tr.log) and any('still again' in line
                                                          for line in tr.log)


def test_walk_times_out_when_it_cannot_move():
    r = FakeRobot(min_lin=1.0, min_ang=5.0)          # obeys nothing
    tr = run(Walk((1.0, 0.0), 0.0, WalkParams(timeout=5.0)), r)
    assert tr.status == FAILED


@pytest.mark.parametrize('phases', [1, 2, 3])
@pytest.mark.parametrize('deg', [90, -90])
def test_turn_reaches_the_heading(phases, deg):
    r = FakeRobot(seed=phases)
    tr = run(Turn(math.radians(deg), TurnParams(phases=phases)), r)
    assert tr.status == DONE, tr.log
    assert abs(math.degrees(r.yaw) - deg) <= 5.0, (math.degrees(r.yaw), tr.log)
    assert sum('heading fixed' in line for line in tr.log) == phases


def test_turn_recovers_from_a_wrong_way_slip():
    """ladder_6: 27 deg the wrong way at the start of the turn."""
    r = FakeRobot(seed=5)
    r.schedule_slip(1.0, -27.0, 200.0)
    tr = run(Turn(math.radians(90), TurnParams(phases=3)), r)
    assert tr.status == DONE and abs(math.degrees(r.yaw) - 90) <= 5.0, tr.log
    assert any('SLIP' in line for line in tr.log)


def test_turn_sidesteps_towards_the_turn_side():
    r = FakeRobot(seed=6, drift=0.0)
    tr = run(Turn(math.radians(90), TurnParams(phases=3, pre_side=0.08, side=0.08)), r)
    assert tr.status == DONE
    # Sidesteps go left of each heading on the way round: away from the right wall, back from
    # the end wall. The robot ends up back from where it stood (-x) and to the left (+y).
    assert r.x < -0.05 and r.y > 0.03, (r.x, r.y)
    assert not any('settled' in line and 'correct' in line for line in tr.log), \
        'each phase turns straight after its sidestep'


def test_turn_across_the_wrap():
    r = FakeRobot(yaw=math.radians(170), seed=7)
    tr = run(Turn(math.radians(-100), TurnParams(phases=2)), r)
    assert tr.status == DONE and abs(math.degrees(r.yaw) + 100) <= 5.0, tr.log


def test_slip_monitor_thresholds():
    m = SlipMonitor(SlipParams())
    for k in range(5):
        m.add(Obs(t=0.05 * k, x=0, y=0, yaw=0, rates_dps=(67.0, 49.0, 37.0)))   # walking
    assert m.slipping() is None
    for k in range(5, 10):
        m.add(Obs(t=0.05 * k, x=0, y=0, yaw=0, rates_dps=(143.0, 87.0, 200.0)))  # ladder_6
    assert m.slipping() is not None


def test_walk_with_a_longer_walk_on_still_lands():
    """A robot that walks on more than WALK expects (rugged gait: ~0.8 m per m/s) nudges back."""
    r = FakeRobot(seed=8, stop_carry=0.8)
    tr = run(Walk((1.0, 0.0), 0.0), r)
    assert tr.status == DONE and abs(r.x - 1.0) <= 0.1, (r.x, tr.log)


def test_turn_recentres_on_the_tile():
    """Off-centre by 20 cm: TURN moves back to the centre before and between phases."""
    r = FakeRobot(x=0.15, y=-0.12, seed=11, drift=0.0)
    tr = run(Turn(math.radians(90), TurnParams(phases=3), centre=(0.0, 0.0)), r)
    assert tr.status == DONE
    assert math.hypot(r.x, r.y) <= 0.08, (r.x, r.y)
    assert abs(math.degrees(r.yaw) - 90) <= 5.0


def test_walk_goes_through_an_off_centre_doorway():
    """Doorway middle 10 cm left of the tile line: the robot passes it there, ends centred."""
    r = FakeRobot(seed=12, drift=0.0, yaw_noise=0.0)
    w = Walk((1.0, 0.0), 0.0, door_xy=(0.5, 0.10))
    ys_at_door = []
    from lite3_tiles.routines import RUNNING
    st = RUNNING
    while st == RUNNING and r.t < 60:
        cmd, st = w.step(r.obs())
        if abs(r.x - 0.5) < 0.03:
            ys_at_door.append(r.y)
        r.step(cmd)
    assert st == DONE and abs(r.y) <= 0.06
    assert ys_at_door and max(ys_at_door) >= 0.05, ys_at_door


def test_turn_goes_on_when_the_body_never_reads_still():
    """IMU noise above the 'still' threshold (the rugged gait marching): no endless wait."""
    class Noisy(FakeRobot):
        def obs(self):
            o = super().obs()
            return Obs(o.t, o.x, o.y, o.yaw, (12.0, 12.0, 9.0))
    r = Noisy(seed=13)
    tr = run(Turn(math.radians(90), TurnParams(phases=3)), r, limit=60.0)
    assert tr.status == DONE and abs(math.degrees(r.yaw) - 90) <= 5.0, tr.log


def test_turn_does_not_recentre_forward_into_a_wall_the_node_holds_it_from():
    """12 Nov, T9: re-centring asked to go forward, the node held the robot: 6 s lost."""
    from lite3_tiles.executor import ExecObs
    t = Turn(math.radians(-90.0), TurnParams(phases=3), centre=(0.3, 0.0))
    o = ExecObs(0.0, 0.0, 0.0, 0.0, (0.0, 0.0, 0.0), node_state='CROSSING', node_blocked=True)
    assert t._centre_cmd(o) is None, 'only forward is off: nothing to do'
    o = ExecObs(0.0, 0.0, -0.10, 0.0, (0.0, 0.0, 0.0), node_state='CROSSING', node_blocked=True)
    cmd = t._centre_cmd(o)
    assert cmd is not None and cmd.vx == 0.0 and cmd.vy > 0.0, 'sideways only'


@pytest.mark.parametrize('seed', range(4))
def test_flat_turns_are_fast_and_still_land_on_the_heading(seed):
    # 13 Nov: a 90 deg turn on flat ground took ~10 s at 0.3 rad/s; flat turns now run at
    # 0.8 rad/s and slow down over the last 25 deg.
    from lite3_tiles.steps import StepParams
    fast, slow = StepParams().turn_flat, TurnParams(phases=1)
    times = []
    for p in (fast, slow):
        r = FakeRobot(seed=seed)
        tr = run(Turn(math.pi / 2, p), r)
        assert tr.status == DONE, tr.log
        assert abs(math.degrees(r.yaw) - 90.0) <= 5.0, (math.degrees(r.yaw), tr.log)
        times.append(r.t)
        assert max(abs(c.wz) for c in tr.cmds) <= p.rate + 1e-9
    assert times[0] < 0.7 * times[1], times


def test_turn_does_not_centre_on_a_point_off_the_tile():
    """17 Nov C1: FAST-LIO lost, 'centring first: -559 cm ahead, +563 cm left'."""
    r = FakeRobot(x=5.6, y=-5.6, seed=3, drift=0.0)
    turn = Turn(math.radians(45), TurnParams(phases=1), centre=(0.0, 0.0))
    tr = run(turn, r)
    assert tr.status == DONE, tr.log
    assert math.hypot(r.x - 5.6, r.y + 5.6) <= 0.1, 'turned where it stood'
    assert any('not on this tile (odometry?), no centring' in x for x in tr.log), tr.log
    r = FakeRobot(x=0.3, y=-0.2, seed=3, drift=0.0)              # 36 cm: centres as before
    tr = run(Turn(math.radians(45), TurnParams(phases=1), centre=(0.0, 0.0)), r)
    assert tr.status == DONE and math.hypot(r.x, r.y) <= 0.08, (r.x, r.y)


def test_a_turn_holds_still_while_the_odometry_jumps():
    # 20 Nov V17: a module turn (terrain node in pass-through) went on correcting and
    # sidestepping on the ladder with FAST-LIO lost. Now it holds, logs once, then goes on.
    t = Turn(math.radians(90), TurnParams(phases=1))
    o = Obs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1))
    o.odom_bad = True
    for k in range(5):
        o.t = 0.1 * k
        cmd, st = t.step(o)
        assert st == 'RUNNING' and cmd.vx == cmd.vy == cmd.wz == 0.0
    assert sum('odometry jumping (FAST-LIO): holding still' in m for m in t.log) == 1, t.log
    o.odom_bad, o.t = False, 0.6
    cmd, st = t.step(o)
    assert cmd.wz > 0.0 and any('odometry steady again' in m for m in t.log), t.log


def _stuck_walk(x, y):
    """Run a WALK in NUDGE with the robot standing still at (x, y) (F24: on the landing)."""
    w = Walk((3.0, -1.0), 0.0)
    w.phase = 'NUDGE'
    st, t = 'RUNNING', 0.0
    while st == 'RUNNING' and t < 10.0:
        t += 0.05
        _, st = w.step(Obs(t, x, y, 0.0, (0.2, 0.2, 0.1)))
    return w, st, t


def test_a_nudge_within_the_tolerances_is_done_at_once_f24():
    w, st, t = _stuck_walk(3.07, -0.96)
    assert st == DONE and t < 0.2, w.log


def test_a_nudge_that_does_not_move_the_robot_ends_close_enough():
    w, st, t = _stuck_walk(3.12, -0.96)
    assert st == DONE and 3.0 <= t < 3.5, w.log
    assert any('does not move the robot' in m for m in w.log), w.log
    w, st, t = _stuck_walk(3.30, -0.96)
    assert st != DONE, 'too far: no close enough'
