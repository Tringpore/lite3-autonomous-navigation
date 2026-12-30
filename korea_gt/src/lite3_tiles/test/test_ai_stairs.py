"""The stairs in the AI gait (AIStairs, 17 Nov): codes in order, only around the stairs."""

from dataclasses import replace
import math

from lite3_tiles.executor import (AIStairs, Climb, ENTER_AI_CODE, ExecObs, ExecParams,
                                  Executor, EXIT_AI_CODE)
from lite3_tiles.fake_robot import FakeRobot
from lite3_tiles.routines import FAILED, RUNNING

from test_executor import tile_map


def course():
    """(0,0) flat, stairs (1,0) climbed ahead, landing (2,0) flat; walls round it."""
    tm = tile_map({(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat'})
    tm.set_stairs((1, 0), 0, 1)
    return tm


def stairs_tilt(r):
    """Return the body's tilt over the stairs (1, 0): pitched on them, level elsewhere."""
    return 20.0 if 0.6 < r.x < 1.4 else 0.0


def run(ex, r, limit=120.0, tilt=stairs_tilt):
    """Drive; returns (status, [(t, request, x)] in order)."""
    reqs = []
    st = RUNNING
    while r.t < limit and st == RUNNING:
        o = r.obs()
        tl = tilt(r) if tilt else 0.0
        cmd, st = ex.step(ExecObs(o.t, o.x, o.y, o.yaw, o.rates_dps, tilt_deg=tl))
        q = ex.take_ai_request()
        while q is not None:
            reqs.append((round(r.t, 1), q, round(r.x, 2)))
            q = ex.take_ai_request()
        r.step(cmd)
    return st, reqs


def test_codes_are_the_course_teams():
    assert ENTER_AI_CODE == 0x21010528 and EXIT_AI_CODE == 0x2101052B


def test_off_by_default_the_climb_action_as_before():
    ex = Executor(course(), (0, 0), 0, (2, 0), ExecParams(), use_terrain_node=False)
    r = FakeRobot()
    for _ in range(5):
        o = r.obs()
        ex.step(ExecObs(o.t, o.x, o.y, o.yaw, o.rates_dps))
    assert isinstance(ex.routine, Climb) and not isinstance(ex.routine, AIStairs)


def test_ai_stairs_enter_before_exit_on_the_landing_then_flat():
    ex = Executor(course(), (0, 0), 0, (2, 0), ExecParams(stairs_ai=True),
                  use_terrain_node=False)
    r = FakeRobot()
    st, reqs = run(ex, r)
    assert st == 'ARRIVED', ex.log[-6:]
    assert [q for _, q, _ in reqs] == ['enter', 'exit', 'flat'], reqs
    # Enter AI on the tile before the stairs (x < 0.5), Exit AI on the landing (x > 1.5).
    assert reqs[0][2] < 0.5 and reqs[1][2] > 1.5, reqs
    assert not ex.ai_on
    assert ex.tm.tile((1, 0)).visited and ex.tile == (2, 0)


def test_tilt_on_the_stairs_exits_ai_and_stops():
    p = ExecParams(stairs_ai=True)
    ex = Executor(course(), (0, 0), 0, (2, 0), p, use_terrain_node=False)
    r = FakeRobot()
    st, reqs = run(ex, r, tilt=lambda r: 60.0 if r.x > 0.8 else 0.0)
    assert st == FAILED and ex.fail_reason == 'climb', ex.log[-6:]
    assert [q for _, q, _ in reqs] == ['enter', 'exit', 'flat'], reqs
    assert any('body tilted 60 deg: stop, Exit AI' in x for x in ex.log), ex.log[-6:]


def test_no_progress_on_the_floor_exits_ai_and_closes_that_way():
    p = ExecParams(stairs_ai=True, ai=replace(ExecParams().ai, stall_s=3.0))
    ex = Executor(course(), (0, 0), 0, (2, 0), p, use_terrain_node=False)
    r = FakeRobot()
    real = r.step

    def stuck(cmd):                           # the robot never moves once in the AI gait
        if not ex.ai_on:
            real(cmd)
        else:
            r.t += 0.05
    r.step = stuck
    st, reqs = run(ex, r, limit=60.0)
    assert [q for _, q, _ in reqs] == ['enter', 'exit', 'flat'], reqs
    assert any('no progress' in x for x in ex.log), ex.log[-6:]
    assert not ex.ai_on


def run_lost(ex, r, tilt, lost_after=0.3, limit=60.0):
    """
    Drive with FAST-LIO lost lost_after s into the AI walk (the pose jumps).

    The IMU's yaw and tilt stay true. Returns (status, requests, AI-climbing seen, landing told).
    """
    reqs, st, walk_t, seen, told = [], RUNNING, None, False, None
    k = 0
    while r.t < limit and st == RUNNING:
        o = r.obs()
        rt = ex.routine
        if isinstance(rt, AIStairs) and rt.phase == 'WALK' and walk_t is None:
            walk_t = r.t
        bad = walk_t is not None and r.t - walk_t >= lost_after and not (
            st != RUNNING or (isinstance(rt, AIStairs) and rt.phase in ('FLAT', 'FLAT_FAIL')))
        x, y = o.x, o.y
        if bad:
            k += 1
            x, y = o.x + 0.15 * k, o.y - 0.1 * k      # FAST-LIO running away
        obs = ExecObs(o.t, x, y, o.yaw, o.rates_dps, tilt_deg=tilt(r))
        obs.odom_bad = bad
        cmd, st = ex.step(obs)
        seen = seen or ex.ai_climbing
        told = ex.take_ai_crossed() or told
        q = ex.take_ai_request()
        while q is not None:
            reqs.append((round(r.t, 1), q, round(r.x, 2)))
            q = ex.take_ai_request()
        r.step(cmd)
    return st, reqs, seen, told


def ai_ex():
    return Executor(course(), (0, 0), 0, (2, 0), ExecParams(stairs_ai=True),
                    use_terrain_node=False)


def test_fastlio_lost_in_the_ai_walk_walks_on_to_the_landing_by_the_body():
    # 20 Nov V29 / V31: FAST-LIO lost ~0.5 s into the AI walk, at the first riser; the watchdog
    # held the robot and the climb started again (a loop). Now: on by the IMU, the landing by
    # the body (tilted, then level), Exit AI there; the watchdog is told the landing.
    ex, r = ai_ex(), FakeRobot()
    st, reqs, seen, told = run_lost(ex, r, lambda r: 20.0 if 0.6 < r.x < 1.4 else 0.0)
    assert st == 'ARRIVED', ex.log[-8:]
    assert [q for _, q, _ in reqs] == ['enter', 'exit', 'flat'], reqs
    assert 1.6 <= reqs[1][2] <= 2.4, reqs                 # Exit AI near the landing's centre
    assert seen and told == (2, 0) and ex.tile == (2, 0), (seen, told, ex.tile)
    assert any('walking on by the IMU' in m for m in ex.log), ex.log
    assert any('by the body: tilted then level' in m for m in ex.log), ex.log


def test_a_level_moment_on_top_of_the_stairs_is_not_the_landing():
    # up 0.6-0.9 m, level on top 0.9-1.1 m, down 1.1-1.4 m: the top comes before 70% of the
    # expected walk, so the landing only after the way down
    ex, r = ai_ex(), FakeRobot()
    st, reqs, _, _ = run_lost(
        ex, r, lambda r: 20.0 if 0.6 < r.x < 0.9 or 1.1 < r.x < 1.4 else 0.0)
    assert st == 'ARRIVED' and reqs[1][2] >= 1.6, (reqs, ex.log[-6:])


def test_lost_with_the_body_swaying_on_the_landing_stops_at_70_percent_of_v40():
    # 21 Nov V40: the AI gait sways the body 3-5 deg on the level, so 'level' (under 4 deg)
    # came late and the robot walked a tile past the landing (5.7 s, expected 3.4 s). Once
    # tilted and back under the stairs' tilt: stopped at blind_stop_frac x the expected walk.
    ex, r = ai_ex(), FakeRobot()
    st, reqs, _, told = run_lost(ex, r, lambda r: 20.0 if 0.6 < r.x < 1.4 else 5.0)
    assert st == 'ARRIVED' and told == (2, 0), ex.log[-6:]
    # (Exit AI after the 0.6 s walk on, V44: ~0.36 m on at 0.6 m/s; not a tile past it)
    assert 1.6 <= reqs[1][2] <= 2.7, reqs
    line = [m for m in ex.log if 'on the landing (2, 0) by the time' in m]
    assert line, ex.log[-6:]


def test_odom_jump_limit_raised_only_while_the_ai_climb_walks():
    from lite3_tiles.executor import AIStairsParams, odom_jump_limit
    a = AIStairsParams()
    assert odom_jump_limit(0.05, False, a) == 0.05
    assert odom_jump_limit(0.05, True, None) == 0.05
    assert abs(odom_jump_limit(0.05, True, a) - (0.05 + 0.6 * 0.15)) < 1e-9
    assert odom_jump_limit(0.05, True, a) > 0.06 * 1.5     # V40: ~6 cm per update at 0.6 m/s


def test_lost_and_never_tilted_stops_at_the_time_limit():
    ex, r = ai_ex(), FakeRobot()
    st, reqs, _, told = run_lost(ex, r, lambda r: 0.0)
    assert st == FAILED and told is None, ex.log[-6:]
    assert [q for _, q, _ in reqs] == ['enter', 'exit', 'flat'], reqs
    assert any('the body not tilted yet: stop, Exit AI' in m for m in ex.log), ex.log[-6:]


def test_lost_and_still_tilted_at_the_time_limit_stops_too():
    ex, r = ai_ex(), FakeRobot()
    st, _, _, told = run_lost(ex, r, lambda r: 20.0 if r.x > 0.6 else 0.0)
    assert st == FAILED and told is None, ex.log[-6:]
    assert any('the body not level again: stop, Exit AI' in m for m in ex.log), ex.log[-6:]


def test_ai_climbing_from_enter_ai_to_the_end_only():
    ex, r = ai_ex(), FakeRobot()
    assert not ex.ai_climbing
    phases = set()
    st = RUNNING
    while r.t < 60 and st == RUNNING:
        o = r.obs()
        cmd, st = ex.step(ExecObs(o.t, o.x, o.y, o.yaw, o.rates_dps, tilt_deg=stairs_tilt(r)))
        rt = ex.routine
        if isinstance(rt, AIStairs):
            phases.add((rt.phase, ex.ai_climbing))
        while ex.take_ai_request() is not None:
            pass
        r.step(cmd)
    assert st == 'ARRIVED'
    assert ('CENTRE', False) in phases and ('WALK', True) in phases, phases
    assert ('FLAT', True) in phases and not ex.ai_climbing, phases


def run_lost_on_landing(ex, r, phase, limit=60.0, tilt=stairs_tilt):
    """Drive; FAST-LIO lost (the pose back 1.5 m: onto the stairs' near side) from `phase` on."""
    st, told, bad = RUNNING, None, False
    while r.t < limit and st == RUNNING:
        o = r.obs()
        rt = ex.routine
        bad = bad or (isinstance(rt, AIStairs) and rt.phase == phase)
        obs = ExecObs(o.t, o.x - (1.5 if bad else 0.0), o.y, o.yaw, o.rates_dps,
                      tilt_deg=tilt(r))
        obs.odom_bad = bad
        cmd, st = ex.step(obs)
        told = ex.take_ai_crossed() or told
        while ex.take_ai_request() is not None:
            pass
        r.step(cmd)
    return st, told


def test_fastlio_lost_after_the_landing_keeps_the_landing():
    # 21 Nov (course 2, diverge 1.2 s after the landing): the odometry jumped during Exit AI /
    # the flat code; the step ended 'said CROSSED but the robot is on (1, 1)': the run stopped.
    # On the landing is decided: CROSSED on the planned landing, the watchdog told it.
    for phase in ('EXIT', 'FLAT'):
        ex, r = ai_ex(), FakeRobot()
        st, told = run_lost_on_landing(ex, r, phase)
        assert st == 'ARRIVED' and ex.tile == (2, 0), (phase, ex.log[-6:])
        assert told == (2, 0), phase
        assert any('after the landing: on (2, 0) as decided' in m for m in ex.log), ex.log
        assert not any('said CROSSED but the robot is on' in m for m in ex.log), ex.log


def test_before_the_landing_a_bad_odometry_is_not_a_landing():
    # (the walk's own blind path: the landing only by the body; nothing kept before it)
    ex, r = ai_ex(), FakeRobot()
    st, told = run_lost_on_landing(ex, r, 'ENTER', tilt=lambda r: 0.0)
    assert not any('after the landing' in m for m in ex.log), ex.log
    assert st == FAILED and told is None, ex.log[-6:]


def test_after_the_landing_by_the_body_no_walk_on_by_the_time_a_short_one():
    # 21 Nov: by the body (level 0.5 s after the stairs' tilt) all four feet are on the landing:
    # no walk on (the full 0.6 s put the course 2 copy into the wall past the landing). By the
    # time: at most landing_past_m past the reckoned centre. By the odometry: none.
    ex, r = ai_ex(), FakeRobot()
    st, reqs, _, _ = run_lost(ex, r, lambda r: 20.0 if 0.6 < r.x < 1.4 else 0.0)
    assert st == 'ARRIVED', ex.log[-6:]
    assert any('by the body' in m and 'on 0.0 s more' in m for m in ex.log), ex.log[-8:]
    ex, r = ai_ex(), FakeRobot()
    st, reqs, _, _ = run_lost(ex, r, lambda r: 20.0 if 0.6 < r.x < 1.4 else 5.0)
    line = [m for m in ex.log if 'by the time' in m]
    assert st == 'ARRIVED' and line, ex.log[-6:]
    more = float(line[0].split(' on ')[-1].split(' s more')[0])
    assert 0.0 <= more <= 0.6, line
    ex, r = ai_ex(), FakeRobot()
    st, reqs = run(ex, r)
    assert st == 'ARRIVED' and not any('walked on' in m for m in ex.log), ex.log[-6:]


# ------------------------------------------------------- 21 Nov review: the AI gait's safety

def feet_on_stairs(r):
    """Return a tilt while any foot is on the stairs (1, 0) (feet ~0.2 m round the centre)."""
    return 20.0 if 0.3 < r.x < 1.7 else 0.0


def run_scaled(ex, r, scale=1.3, tilt=feet_on_stairs, limit=60.0):
    """Drive with the odometry running `scale` x ahead along x (FAST-LIO not lost)."""
    reqs, st = [], RUNNING
    while r.t < limit and st == RUNNING:
        o = r.obs()
        cmd, st = ex.step(ExecObs(o.t, scale * o.x, o.y, o.yaw, o.rates_dps, tilt_deg=tilt(r)))
        q = ex.take_ai_request()
        while q is not None:
            reqs.append((round(r.t, 1), q, round(r.x, 2)))
            q = ex.take_ai_request()
        r.step(cmd)
    return st, reqs


def test_odometry_30_percent_ahead_no_exit_ai_on_the_stairs():
    # The odometry's landing centre came at x = 2.0 / 1.3 = 1.54 m, the rear feet still on the
    # stairs (tilted): Exit AI there stood the robot up on them. Now on until the body is level
    # (0.3 s), off the stairs.
    ex, r = ai_ex(), FakeRobot()
    st, reqs = run_scaled(ex, r)
    assert [q for _, q, _ in reqs] == ['enter', 'exit', 'flat'], reqs
    assert reqs[1][2] >= 1.7, reqs                       # Exit AI with all feet off the stairs
    assert st == 'ARRIVED' and ex.tile == (2, 0), ex.log[-6:]
    assert any('the odometry says the landing (2, 0)' in m and 'the body still tilted' in m
               for m in ex.log), ex.log
    assert any('the body tilted, now' in m and 'Exit AI' in m for m in ex.log), ex.log


def real_tilt(r):
    """V52's body tilt along the walk (22 Nov, /imu/data): up, the top, down, 9 deg falling."""
    for x, d in ((0.3, 1.0), (0.5, 11.0), (0.8, 23.0), (1.0, 2.0), (1.3, 18.0), (1.7, 16.0),
                 (1.85, 9.4)):
        if r.x < x:
            return d
    return 3.0


def test_real_tilt_exit_ai_at_the_odometry_landing_no_walk_on():
    # V46 / V48 / V52 / V53 / V54: the odometry's landing was right and the body read under
    # 10 deg there, falling. Exit AI at once: a level-for-0.3 s wait walked 6-40 cm on.
    ex, r = ai_ex(), FakeRobot()
    st, reqs = run(ex, r, tilt=real_tilt)
    assert [q for _, q, _ in reqs] == ['enter', 'exit', 'flat'], reqs
    assert st == 'ARRIVED' and ex.tile == (2, 0), ex.log[-6:]
    assert not any('waiting for the body' in m for m in ex.log), ex.log
    assert reqs[1][2] <= 2.0 + 0.10 + 0.05, reqs        # no further than arrive_tol past


def test_odometry_ahead_and_the_body_never_level_stops_at_the_time_limit():
    ex, r = ai_ex(), FakeRobot()
    st, reqs = run_scaled(ex, r, tilt=lambda r: 20.0 if r.x > 0.3 else 0.0)
    assert [q for _, q, _ in reqs] == ['enter', 'exit', 'flat'], reqs
    assert st == FAILED and ex.fail_reason == 'climb', ex.log[-6:]
    line = [m for m in ex.log if 'the body still tilted' in m and 'into the walk (the limit' in m]
    assert line and 'stop, Exit AI' in line[0], ex.log[-6:]


def test_never_tilted_by_the_odometry_at_most_landing_past_m_on():
    ex, r = ai_ex(), FakeRobot()
    st, reqs = run(ex, r, tilt=lambda r: 0.0)
    assert reqs[1][1] == 'exit' and reqs[1][2] <= 2.0 + 0.10 + 0.12, reqs
    assert any('the body never tilted, the odometry' in m and '(the limit, 10 cm)' in m
               for m in ex.log), ex.log


def test_no_tilt_reading_by_the_odometry_as_before():
    ex, r = ai_ex(), FakeRobot()
    st = RUNNING
    while r.t < 60 and st == RUNNING:
        o = r.obs()
        cmd, st = ex.step(ExecObs(o.t, o.x, o.y, o.yaw, o.rates_dps))
        while ex.take_ai_request() is not None:
            pass
        r.step(cmd)
    assert st == 'ARRIVED' and any('no tilt reading: by the odometry alone' in m
                                   for m in ex.log), ex.log[-6:]


def run_off_line(ex, r, limit=60.0):
    """Drive; the robot cannot sidestep or turn in the flat gait (stuck off the line)."""
    real = r.step

    def no_side(cmd):
        if not ex.ai_on:
            cmd = type(cmd)(cmd.vx, 0.0, 0.0)
        real(cmd)
    r.step = no_side
    return run(ex, r, limit=limit)


def test_lining_up_timed_out_far_off_the_line_no_ai_gait():
    for y, yaw in ((0.15, 0.0), (0.0, math.radians(12.0))):
        ex, r = ai_ex(), FakeRobot(y=y, yaw=yaw)
        _, reqs = run_off_line(ex, r, limit=40.0)
        assert not reqs, (y, yaw, reqs)                    # no Enter AI (nor Exit AI)
        assert any('not climbed from (0, 0): that way closed' in m for m in ex.log), ex.log
        assert any('lining up timed out' in m and 'no Enter AI, not climbed' in m
                   for m in ex.log), ex.log
        assert any('not lined up for the AI gait (1): once more' in m for m in ex.log), ex.log


def test_lining_up_timed_out_close_to_the_line_enters_ai():
    ex, r = ai_ex(), FakeRobot(y=0.07)
    st, reqs = run_off_line(ex, r)
    assert [q for _, q, _ in reqs] == ['enter', 'exit', 'flat'], (reqs, ex.log[-6:])
    assert any('lining up timed out +7 cm' in m or 'lining up timed out -7 cm' in m
               for m in ex.log), ex.log


def test_stairs_crossed_the_other_way_heading_of_travel():
    # 21 Nov review: the stairs go up and down the other side, the same both ways; from the
    # landing (2, 0) back to the foot (0, 0), facing behind: the AI gait in that heading.
    ex = Executor(course(), (2, 0), 2, (0, 0), ExecParams(stairs_ai=True),
                  use_terrain_node=False)
    r = FakeRobot(x=2.0, yaw=math.pi)
    st, reqs = run(ex, r)
    assert st == 'ARRIVED' and ex.tile == (0, 0), ex.log[-6:]
    assert [q for _, q, _ in reqs] == ['enter', 'exit', 'flat'], reqs
    assert reqs[0][2] > 1.5 and reqs[1][2] < 0.5, reqs  # Enter on (2, 0), Exit on (0, 0)
    assert any('CLIMB over 1 stairs tile(s) to (0, 0) in the AI gait' in m for m in ex.log)
