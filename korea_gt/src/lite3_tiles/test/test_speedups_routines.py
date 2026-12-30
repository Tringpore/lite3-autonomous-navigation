"""The 21 Nov speed-ups and fixes in the routines (review_logic / review_timing findings)."""

import math

from lite3_tiles.fake_robot import FakeRobot
from lite3_tiles.routines import (DONE, Obs, odom_hold, RUNNING, Turn, TurnParams, Walk,
                                  WalkParams)
from lite3_tiles.steps import StepParams


def still(t, x=0.0, y=0.0, yaw=0.0):
    return Obs(t, x, y, yaw, (0.1, 0.1, 0.1))


# --- (logic 11): hold for the odometry only when latched or 2+ updates ignored ---------------

def test_odom_hold_falls_back_to_odom_bad():
    o = Obs(0.0, 0.0, 0.0, 0.0, (0.1, 0.1, 0.1))
    assert not odom_hold(o)
    o.odom_bad = True
    assert odom_hold(o)
    o.odom_hold = False
    assert not odom_hold(o), 'one ignored update: no hold'
    o.odom_bad, o.odom_hold = False, True
    assert odom_hold(o)


def test_a_walk_goes_on_through_a_single_ignored_odometry_update():
    w = Walk((1.0, 0.0), 0.0)
    o = still(0.0)
    o.odom_bad, o.odom_hold = True, False
    cmd, st = w.step(o)
    assert st == RUNNING and cmd.vx > 0.0 and not any('holding still' in m for m in w.log)
    o.odom_hold, o.t = True, 0.1
    cmd, st = w.step(o)
    assert cmd.vx == cmd.wz == 0.0 and any('holding still' in m for m in w.log)


# --- (timing 5, 10): module turns settle 0.8 s, re-centre only when far, not before a climb

def _phases(turn, robot, limit=60.0):
    seen = []
    st = RUNNING
    while st == RUNNING and robot.t < limit:
        cmd, st = turn.step(robot.obs())
        if not seen or seen[-1] != turn.phase:
            seen.append(turn.phase)
        robot.step(cmd)
    return st, seen


def test_the_module_turn_params():
    p = StepParams().turn_uneven
    assert p.settle_max == 0.8 and p.recentre_tol == 0.07 and p.recentre_time == 3.0
    assert p.centre_tol < 0.12 and p.centre_time == 3.0 and p.recentre_last


def test_no_re_centring_after_the_last_phase_when_told_so():
    for last, ends_recentring in ((True, True), (False, False)):
        r = FakeRobot(seed=2, drift=0.0)
        t = Turn(math.radians(90), TurnParams(phases=2, recentre_last=last),
                 centre=(0.0, 0.0))
        st, seen = _phases(t, r)
        assert st == DONE and seen.count('RECENTRE') == (2 if last else 1), seen
        assert (seen[-1] == 'RECENTRE') == ends_recentring, seen


def test_re_centring_uses_its_own_tolerance_and_time():
    t = Turn(math.radians(90), TurnParams(phases=1, centre_tol=0.06, recentre_tol=0.12,
                                          recentre_time=1.5), centre=(0.0, 0.0))
    o = Obs(0.0, 0.10, 0.0, math.radians(90), (0.1, 0.1, 0.1))
    t.step(o)
    t.k, t.phase, t.phase_t = 1, 'RECENTRE', 0.0
    o.t = 0.1
    cmd, st = t.step(o)
    assert st == DONE, '10 cm off: within the re-centring tolerance'
    t = Turn(math.radians(90), TurnParams(phases=2, recentre_tol=0.12, recentre_time=1.5),
             centre=(0.0, 0.0))
    o = Obs(0.0, 0.30, 0.0, 0.0, (0.1, 0.1, 0.1))
    t.step(o)
    t.k, t.phase, t.phase_t = 1, 'RECENTRE', 0.0
    o.t = 1.0
    cmd, st = t.step(o)
    assert abs(cmd.vx) + abs(cmd.vy) > 0.0 and t.phase == 'RECENTRE'
    o.t = 1.6
    t.step(o)
    assert t.phase == 'TURN' and t.k == 2, 'at most 1.5 s'


def test_the_module_turn_settles_at_most_0_8_s():
    t = Turn(math.radians(90), TurnParams(phases=1, settle_max=0.8))
    o = Obs(0.0, 0.0, 0.0, math.radians(90), (40.0, 40.0, 40.0))   # never calm
    t.step(o)
    t.phase, t.phase_t, t.k = 'SETTLE', 0.0, 1
    for k in range(1, 8):
        o.t = 0.1 * k
        _, st = t.step(o)
        assert st == RUNNING
    o.t = 0.85
    _, st = t.step(o)
    assert st == DONE


# --- (logic 12): a routine's clocks move on by an odometry hold ------------------------------

def test_a_routines_timeout_does_not_count_an_odometry_hold():
    w = Walk((1.0, 0.0), 0.0, WalkParams(timeout=5.0))
    o = still(0.0)
    w.step(o)
    o.odom_hold = True
    for k in range(1, 100):                      # 9.9 s held
        o.t = 0.1 * k
        w.step(o)
    o.odom_hold, o.t = False, 10.0
    cmd, st = w.step(o)
    assert st == RUNNING and cmd.vx > 0.0, w.log
    assert abs(w.t0 - 9.9) < 1e-6


def test_shift_clocks_reaches_routines_inside():
    class Outer(Walk):
        pass
    w = Outer((1.0, 0.0), 0.0)
    w.inner = Turn(0.0)
    w.t0, w.inner.t0, w.inner.phase_t = 1.0, 2.0, 3.0
    w.shift_clocks(0.5)
    assert (w.t0, w.inner.t0, w.inner.phase_t) == (1.5, 2.5, 3.5)


def test_a_big_turn_on_rough_terrain_goes_in_two_phases_f37():
    # 23 Nov F37 (the user: two phases on all rough terrain): 151 deg in one phase on the
    # slope slid the robot 0.4 m down it. Over 90 deg: split; a 30 deg photo turn: one.
    from dataclasses import replace
    from types import SimpleNamespace
    tp = replace(StepParams().turn_uneven, phases=1)
    assert tp.phase_max_deg == 90.0
    big = Turn(math.radians(151.0), tp)
    big.start(SimpleNamespace(t=0.0, x=0.0, y=0.0, yaw=0.0))
    assert big.p.phases == 2 and tp.phases == 1, 'the shared params unchanged'
    small = Turn(math.radians(30.0), tp)
    small.start(SimpleNamespace(t=0.0, x=0.0, y=0.0, yaw=0.0))
    assert small.p.phases == 1
