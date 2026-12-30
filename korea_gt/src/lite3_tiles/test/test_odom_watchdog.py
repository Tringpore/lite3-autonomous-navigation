"""FAST-LIO restart and re-anchoring (odom_watchdog.py, 17 Nov)."""

import math
import subprocess
import time

from lite3_tiles.executor import ExecObs, ExecParams
from lite3_tiles.fake_robot import FakeRobot
from lite3_tiles.mission import EXPLORED, Mission
from lite3_tiles.odom_watchdog import (compose, FAILED, inverse, MapHistory, OdomWatchdog,
                                       OK, ProcessRestarter, reanchor_tile_map, RESTARTING,
                                       resume_mission, SETTLING, to_new_frame, TROUBLE,
                                       WatchdogParams)
from lite3_tiles.routines import RUNNING
from lite3_tiles.tiles import edge_key, EdgeInfo, TileGrid, TileInfo, TileMap
import pytest


def close(a, b, tol=1e-6):
    return all(abs(x - y) <= tol for x, y in zip(a, b))


def test_compose_inverse():
    a = (1.0, -2.0, 0.7)
    assert close(compose(a, inverse(a)), (0.0, 0.0, 0.0))
    assert close(compose(inverse(a), a), (0.0, 0.0, 0.0))
    b = (0.3, 0.4, -1.1)
    q = compose(a, b)
    assert close(compose(inverse(a), q), b)


class Calls:
    def __init__(self):
        self.n = 0

    def __call__(self):
        self.n += 1
        return 'fake restart'


def run_restart(wd, t0, pose_new=(0.02, -0.01, 0.1), heading=math.pi / 2):
    """Drive the watchdog through the restart with steady new poses; returns (anchor, t)."""
    t = t0
    anchor = None
    while anchor is None and t < t0 + 60.0:
        t += 0.05
        anchor = wd.update(t, False, True, pose_new, t, heading)
    return anchor, t


def test_restart_after_the_latch_holds_then_re_anchor_on_the_last_good_pose():
    calls = Calls()
    wd = OdomWatchdog(calls, WatchdogParams(restart_after_s=10.0))
    # Fine: the last good pose (old frame) and the IMU heading (90 deg).
    for k in range(20):
        wd.update(k * 0.05, True, False, (2.0, 1.0, 0.0), k * 0.05, math.pi / 2)
    assert wd.state == OK and close(wd.last_good, (2.0, 1.0, math.pi / 2))
    # Latched: garbage poses do not move the last good one.
    wd.update(1.0, False, True, (-300.0, 50.0, 2.0), 1.0, math.pi / 2)
    assert wd.state == TROUBLE and wd.busy
    for k in range(1, 199):
        wd.update(1.0 + k * 0.05, False, True, (-300.0 - k, 50.0, 2.0), 1.0 + k * 0.05,
                  math.pi / 2)
    assert calls.n == 0, 'not before restart_after_s'
    wd.update(11.05, False, True, (-500.0, 50.0, 2.0), 11.05, math.pi / 2)
    assert calls.n == 1 and wd.state == RESTARTING
    # Old-run poses (far from 0) are not the new frame.
    wd.update(14.0, False, True, (-600.0, 50.0, 2.0), 14.0, math.pi / 2)
    assert wd.state == RESTARTING
    anchor, t = run_restart(wd, 14.0)
    assert anchor is not None and wd.state == OK and not wd.busy
    # The robot's new-frame pose maps onto the last good position, at the IMU heading.
    back = compose(anchor, (0.02, -0.01, 0.1))
    assert close(back[:2], (2.0, 1.0), 1e-9)
    assert abs(math.atan2(math.sin(back[2] - math.pi / 2), math.cos(back[2] - math.pi / 2))) \
        < 1e-9
    assert any('re-anchored' in x for x in wd.log), wd.log


def test_the_last_good_pose_follows_only_walkable_steps():
    # 18 Nov, the first course-2 fault run: a run-away's first jumps (taken by the filter as a
    # lasting shift before it latched) became the last good pose: re-anchored a tile off.
    wd = OdomWatchdog(Calls())
    t = 0.0
    for k in range(20):                       # walking 0.15 m/s along x
        t += 0.05
        wd.update(t, True, False, (0.15 * t, 0.0, 0.0), t, 0.0)
    good = wd.last_good
    for k in range(5):                        # taken by the filter, but 1 m away: not good
        t += 0.05
        wd.update(t, True, False, (good[0] + 0.2 * (k + 1), 1.0, 0.0), t, 0.0)
    assert close(wd.last_good, good), wd.last_good
    # A real relocalisation: consistent at the new place for shift_s: taken.
    for k in range(50):
        t += 0.05
        wd.update(t, True, False, (good[0] + 1.0, 1.0, 0.0), t, 0.0)
    assert close(wd.last_good[:2], (good[0] + 1.0, 1.0)), wd.last_good


def test_the_terrain_node_letting_go_means_no_restart():
    calls = Calls()
    wd = OdomWatchdog(calls)
    wd.update(0.0, True, False, (1.0, 0.0, 0.0), 0.0, 0.0)
    wd.update(0.1, False, True, (5.0, 0.0, 0.0), 0.1, 0.0)
    assert wd.state == TROUBLE
    wd.update(3.5, True, False, (1.1, 0.0, 0.0), 3.5, 0.0)   # 29dac87: steady again, let go
    assert wd.state == OK and calls.n == 0


def test_good_until_is_the_last_good_pose_before_the_trouble():
    wd = OdomWatchdog(Calls())
    for k in range(20):
        wd.update(k * 0.05, True, False, (1.0, 0.0, 0.0), k * 0.05, 0.0)
    for k in range(3):                        # jumps the filter takes: not good (too far)
        wd.update(1.0 + k * 0.05, True, False, (3.0 + k, 0.0, 0.0), 1.0 + k * 0.05, 0.0)
    wd.update(1.2, False, True, (9.0, 0.0, 0.0), 1.2, 0.0)
    assert wd.state == TROUBLE
    assert abs(wd.good_until - 0.95) < 1e-9, wd.good_until


def test_a_climb_while_lost_re_anchors_on_the_landing():
    # 18 Nov fault sweep (lost at 80-90 s): /climb_stairs carries on over the stairs by pitch;
    # re-anchored on the last good pose (before the stairs) the map was a tile off.
    wd = OdomWatchdog(Calls(), WatchdogParams(restart_after_s=10.0))
    assert wd.carried_to((5.0, 5.0), 'x') is None, 'only while lost'
    for k in range(20):
        wd.update(k * 0.05, True, False, (0.2, 2.0, 0.0), k * 0.05, math.pi)
    t = 1.0
    wd.update(t, False, True, (40.0, 2.0, 0.0), t, math.pi)
    while t < 9.0:                              # climbing: no restart yet
        t += 0.05
        wd.update(t, False, True, (40.0 + t, 2.0, 0.0), t, math.pi, climbing=True)
    assert wd.state == TROUBLE
    note = wd.carried_to((-1.0, 2.0), '/climb_stairs crossed to (-1, 2) while FAST-LIO was lost')
    assert note and 'instead' in note
    while wd.state == TROUBLE:
        t += 0.05
        wd.update(t, False, True, (60.0, 2.0, 0.0), t, math.pi)
    anchor, t = run_restart(wd, t, pose_new=(0.0, 0.0, 0.0), heading=math.pi)
    assert anchor is not None
    assert close(compose(anchor, (0.0, 0.0, 0.0))[:2], (-1.0, 2.0), 1e-9)


def test_map_history_undoes_what_the_jumps_drew():
    # 18 Nov, course-2 fault sim at 50 s (merged code): the jumps before the latch marked the
    # flat floor (1, 2) blocked and walled it off; kept through the re-anchoring, the mission
    # ended 'nothing left to explore' at 66 s, before the stairs.
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    tm.tiles[(1, 2)] = TileInfo(kind='flat', known=1.0)
    tm.edges[edge_key((1, 1), (1, 2))] = EdgeInfo(state='open')
    h = MapHistory(period_s=1.0, keep_s=30.0, margin_s=0.5)
    t = 0.0
    while t < 10.0:                            # good odometry: a snapshot a second
        h.note(t, tm)
        t += 0.05
    assert len(h.snaps) == 10
    tm.tiles[(1, 2)].kind = 'blocked'          # the jumps (after the last good pose, 9.9 s)
    tm.edges[edge_key((1, 1), (1, 2))].state = 'wall'
    tm.rooms[(1, 2)] = (1, 1)
    assert h.snaps[-1][1]['tiles'][(1, 2)].kind == 'flat', 'a snapshot is a copy'
    back = h.restore(tm, 9.9)
    assert back is not None and back <= 9.4
    assert tm.tile((1, 2)).kind == 'flat'
    assert tm.edge((1, 1), (1, 2)).state == 'open'
    assert (1, 2) not in tm.rooms
    tm.tiles[(1, 2)].kind = 'uneven'           # the restored map is not the snapshot itself
    assert h.snaps[-1][1]['tiles'][(1, 2)].kind == 'flat'


def _v50_timeline(h, tm):
    """
    Play V50's explore start on a MapHistory: the arc's jumps, the freeze, the bad map, the loss.

    0-6.5 s good; 6.5-11 s FAST-LIO jumps (rejected updates), the map frozen from 6.8 s (a
    height jump) until the clear at 14.9 s and 1 s after it; 15.96 s the map live again draws
    walls (1, 1)-(1, 2), (0, 2)-(1, 2) and (1, 2) blocked, in the same tick as a snapshot
    (the odometry was fine then); 16.7 s a jump, 17.55 s lost (the watchdog busy) until the
    re-anchoring at 32.8 s. As tile_executor: trouble() each tick of trouble, note() when OK.
    """
    t = 0.0
    while t < 32.8:
        rejected = 6.5 <= t < 11.0 or 16.7 <= t < 17.55
        frozen = 6.8 <= t < 15.95
        busy = t >= 17.55
        if abs(t - 15.96) < 0.026:                 # the bad update, then the snapshot
            tm.tiles[(1, 2)].kind = 'blocked'
            tm.edges[edge_key((1, 1), (1, 2))] = EdgeInfo(state='wall')
            tm.edges[edge_key((0, 2), (1, 2))] = EdgeInfo(state='wall')
        if hasattr(h, 'trouble') and (rejected or frozen or busy):
            h.trouble(t)
        if not (rejected or busy):
            h.note(t, tm)
        if 6.5 <= t < 6.55:
            tm.tiles[(1, 0)] = TileInfo(kind='uneven', visited=True)   # on the ladder
        t = round(t + 0.05, 2)


def test_map_history_goes_back_before_the_first_trouble_v50():
    # 21 Nov V50: 'tile map back to 16.9 s ago' kept the walls drawn 1 s after the clear: the
    # restore went back 0.5 s before the last good pose (16.65 s), to the snapshot taken in the
    # same tick as the bad update (15.96 s). The mission then ended 'nothing left to explore'.
    def course():
        tm = TileMap(TileGrid(0.0, 0.0, 0.0))
        tm.tiles[(1, 2)] = TileInfo(kind='uneven', known=1.0)
        tm.edges[edge_key((1, 1), (1, 2))] = EdgeInfo(state='open')
        return tm
    old = MapHistory(period_s=1.0, keep_s=30.0, margin_s=0.5, quiet_s=0.0)   # as before
    tm = course()
    _v50_timeline(old, tm)
    old.trouble_since = -math.inf                  # (before: no trouble() calls)
    back = old.restore(tm, 16.65)
    assert back is not None and back >= 15.9, back
    assert tm.edge((1, 1), (1, 2)).state == 'wall', 'before: the bad walls kept'
    h = MapHistory()                               # now: 2.5 s before the first sign
    tm = course()
    _v50_timeline(h, tm)
    assert not [s for s in h.snaps if 6.5 <= s[0] <= 18.95], 'no snapshot in or after trouble'
    back = h.restore(tm, 16.65, visited=[(0, 0), (1, 0), (1, 1)], now=32.8)
    assert back is not None and back <= 6.5 - 2.5, back
    assert tm.edge((1, 1), (1, 2)).state == 'open' and tm.tile((1, 2)).kind == 'uneven'
    assert edge_key((0, 2), (1, 2)) not in tm.edges
    assert all(tm.tile(t).visited for t in ((1, 0), (1, 1))), 'the tiles stood on stay visited'
    assert {edge_key((0, 0), (1, 0)), edge_key((1, 0), (1, 1))} <= tm.passed, \
        'and the edges walked through stay passed (never walls)'
    h.note(33.0, tm)
    assert h.snaps[-1][0] == back, 'none in the first 3 s after the re-anchoring'
    h.note(36.0, tm)
    assert h.snaps[-1][0] == 36.0


def test_map_history_keeps_keep_s_and_needs_an_old_enough_snapshot():
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    h = MapHistory(period_s=1.0, keep_s=5.0, margin_s=0.5)
    for k in range(20):
        h.note(float(k), tm)
    assert h.snaps[0][0] >= 14.0 and len(h.snaps) <= 6
    assert h.restore(tm, 14.2) is None, 'nothing from before then: the map is left as it is'
    assert h.restore(None, 30.0) is None


def test_no_restart_while_climbing_and_failed_without_new_odometry():
    calls = Calls()
    wd = OdomWatchdog(calls, WatchdogParams(restart_after_s=1.0, restart_timeout_s=5.0))
    wd.update(0.0, True, False, (1.0, 0.0, 0.0), 0.0, 0.0)
    wd.update(0.1, False, True, (9.0, 0.0, 0.0), 0.1, 0.0)
    wd.update(2.0, False, True, (9.0, 0.0, 0.0), 2.0, 0.0, climbing=True)
    assert calls.n == 0, 'not during a climb'
    wd.update(2.1, False, True, (9.0, 0.0, 0.0), 2.1, 0.0)
    assert calls.n == 1 and wd.state == RESTARTING
    wd.update(8.0, False, True, None, None, 0.0)             # nothing from FAST-LIO
    assert wd.state == FAILED and wd.busy
    assert any('no steady odometry' in x for x in wd.log), wd.log


def test_max_restarts_then_held():
    calls = Calls()
    p = WatchdogParams(restart_after_s=1.0, max_restarts=1)
    wd = OdomWatchdog(calls, p)
    wd.update(0.0, True, False, (1.0, 0.0, 0.0), 0.0, 0.0)
    wd.update(0.1, False, True, (9.0, 0.0, 0.0), 0.1, 0.0)
    wd.update(1.2, False, True, (9.0, 0.0, 0.0), 1.2, 0.0)
    anchor, t = run_restart(wd, 1.2, heading=0.0)
    assert anchor is not None and calls.n == 1
    wd.update(t + 0.1, True, False, (0.0, 0.0, 0.0), t + 0.1, 0.0)
    wd.update(t + 0.2, False, True, (9.0, 0.0, 0.0), t + 0.2, 0.0)
    wd.update(t + 2.0, False, True, (9.0, 0.0, 0.0), t + 2.0, 0.0)
    assert wd.state == FAILED and calls.n == 1


def test_fastlio_stopping_by_itself_is_a_gap_or_a_new_frame():
    calls = Calls()
    wd = OdomWatchdog(calls, WatchdogParams(stale_s=1.5))
    for k in range(10):
        wd.update(k * 0.1, True, False, (3.0, 2.0, 0.0), k * 0.1, 0.5)
    wd.update(3.0, True, False, (3.0, 2.0, 0.0), 0.9, 0.5)      # no /odom since 0.9 s
    assert wd.state == RESTARTING and wd.busy and calls.n == 0, wd.log
    wd.update(3.5, True, False, (3.02, 2.0, 0.0), 3.5, 0.5)     # back where it was
    assert wd.state == OK and any('back where it was' in x for x in wd.log)
    # Again, but FAST-LIO comes back in a new frame (restarted by hand): re-anchor.
    wd.update(6.0, True, False, (3.0, 2.0, 0.0), 4.0, 0.5)
    assert wd.state == RESTARTING
    anchor = None
    t = 6.0
    while anchor is None and t < 20.0:
        t += 0.05
        anchor = wd.update(t, False, False, (0.01, 0.0, 0.0), t, 0.5)
    assert anchor is not None and calls.n == 0
    assert close(compose(anchor, (0.01, 0.0, 0.0))[:2], (3.0, 2.0), 1e-9)


def test_settling_needs_steady_poses():
    wd = OdomWatchdog(Calls(), WatchdogParams(restart_after_s=0.5))
    wd.update(0.0, True, False, (1.0, 0.0, 0.0), 0.0, 0.0)
    wd.update(0.1, False, True, (9.0, 0.0, 0.0), 0.1, 0.0)
    wd.update(0.7, False, True, (9.0, 0.0, 0.0), 0.7, 0.0)
    t = 3.0
    for k in range(80):                       # wandering 5 cm every tick: never steady
        t += 0.05
        a = wd.update(t, False, True, (0.05 * (k % 2), 0.0, 0.0), t, 0.0)
        assert a is None
    assert wd.state == SETTLING


def test_reanchor_tile_map_keeps_the_world_points():
    tm = TileMap(TileGrid(0.3, -0.2, 0.25))
    tm.tiles[(1, 2)] = TileInfo(kind='flat', visited=True)
    tm.edges[edge_key((1, 2), (1, 3))] = EdgeInfo('open', gap_xy=(1.5, 2.0))
    old_centre = tm.grid.centre((1, 2))
    anchor = (4.0, -1.0, 1.2)                 # old <- new
    reanchor_tile_map(tm, anchor)
    new_centre = tm.grid.centre((1, 2))
    back = compose(anchor, (float(new_centre[0]), float(new_centre[1]), 0.0))
    assert close(back[:2], old_centre, 1e-9)
    gx, gy = tm.edges[edge_key((1, 2), (1, 3))].gap_xy
    assert close(compose(anchor, (gx, gy, 0.0))[:2], (1.5, 2.0), 1e-9)
    assert tm.tiles[(1, 2)].visited and tm.tiles[(1, 2)].kind == 'flat'
    assert close(to_new_frame(anchor, *compose(anchor, (0.5, 0.5, 0.0))[:2]), (0.5, 0.5))


def _course():
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    kinds = {(0, 0): 'flat', (1, 0): 'flat', (2, 0): 'flat', (2, 1): 'flat'}
    for t, k in kinds.items():
        tm.tiles[t] = TileInfo(kind=k)
    for a in kinds:
        for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            b = (a[0] + d[0], a[1] + d[1])
            tm.edges[edge_key(a, b)] = EdgeInfo('open' if b in kinds else 'wall')
    return tm


def test_mission_resumes_in_the_new_frame_and_finishes():
    """Explore; mid-way FAST-LIO restarts in a new frame; the mission carries on to the end."""
    tm = _course()
    m = Mission(tm, (0, 0), 0, (2, 1), ExecParams(), use_terrain_node=False)
    r = FakeRobot()
    anchor = None
    frame = (0.0, 0.0, 0.0)                   # odom (reported) <- world (the fake's own frame)
    st = RUNNING
    while r.t < 300 and st == RUNNING:
        o = r.obs()
        x, y, yaw = compose(frame, (o.x, o.y, o.yaw))
        cmd, st = m.step(ExecObs(o.t, x, y, yaw, o.rates_dps))
        if anchor is None and r.x > 1.6:      # mid-step onto (2, 0): FAST-LIO restarts here
            assert m.ex.tile == (1, 0), 'the step onto (2, 0) is not finished yet'
            # the new frame starts where the robot stands, facing 0
            new_origin = (r.x, r.y, r.yaw)
            frame = inverse(new_origin)       # new odom <- world
            anchor = new_origin               # old (= world) <- new
            reanchor_tile_map(tm, anchor)
            here = compose(frame, (r.x, r.y, r.yaw))
            note = resume_mission(m, anchor, here)
            assert 'started again' in note, note
            assert m.tile == (2, 0), 'from the tile it is on, not the one it left'
            continue                          # (stood still for the restart)
        r.step(cmd)
    assert anchor is not None
    assert st in ('ARRIVED', EXPLORED), (st, m.log[-6:])
    assert math.hypot(r.x - 2.0, r.y - 1.0) < 0.3, (r.x, r.y)
    assert tm.tiles[(2, 1)].kind == 'flat'


def test_process_restarter_sends_sigint_to_the_named_process():
    p = subprocess.Popen(['bash', '-c', 'exec -a fastlio_mapping sleep 30'])
    try:
        deadline = time.time() + 3.0
        r = ProcessRestarter('fastlio_mapping')
        while p.pid not in r.pids() and time.time() < deadline:
            time.sleep(0.05)
        assert p.pid in r.pids()
        msg = r()
        assert 'SIGINT' in msg and str(p.pid) in msg
        assert p.wait(timeout=3.0) != 0
    finally:
        if p.poll() is None:
            p.kill()
    assert ProcessRestarter('no_such_process_xyz')() .startswith('no no_such_process_xyz')


def test_reset_terrain_node_keeps_a_floor_height():
    # (the first course-2 fault run: ground_ref None at the next tick -> TypeError)
    pytest.importorskip('lite3_elevation_mapper')
    from lite3_tiles.odom_watchdog import reset_terrain_node
    from lite3_uneven_terrain.params import Params
    from lite3_uneven_terrain.pipeline import UnevenTerrainPipeline
    pipe = UnevenTerrainPipeline(Params())
    pipe.ground_ref, pipe._ground_from_map = 4.2, True
    pipe.odom_filter.bad = True
    reset_terrain_node(pipe, 0.30)
    assert abs(pipe.ground_ref - (0.30 - pipe.p.robot.nominal_base_height)) < 1e-9
    assert not pipe._ground_from_map and not pipe.odom_filter.bad


def test_sim_odom_fault_and_restart():
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
    from odom_fault import SimOdom
    o = SimOdom('')
    assert o.tick(1.0, (1.0, 2.0, 0.3)) == (1.0, 2.0, 0.3), 'no fault: the world frame'
    o = SimOdom('diverge@2')
    assert o.tick(1.0, (1.0, 2.0, 0.3)) == (1.0, 2.0, 0.3)
    a = o.tick(2.0, (1.0, 2.0, 0.3))
    b = o.tick(2.05, (1.0, 2.0, 0.3))
    # more than the terrain node's odom_jump_max (0.05 m) every update: its filter latches
    assert math.hypot(b[0] - a[0], b[1] - a[1]) > 0.06, 'runs away: jumps every update'
    o.restart()
    assert o.tick(3.0, (1.0, 2.0, 0.3)) is None, 'down while it starts'
    c = o.tick(5.1, (1.0, 2.0, 0.3))
    assert close(c, (0.0, 0.0, 0.0), 1e-9), 'the new frame: the robot at the origin'
    d = o.tick(5.2, (1.5, 2.0, 0.3))
    assert abs(math.hypot(d[0], d[1]) - 0.5) < 1e-9, 'no more fault after the restart'


@pytest.mark.parametrize('anchor', [(0.0, 0.0, 0.0), (3.0, -2.0, -2.5)])
def test_room_look_turn_targets_move_with_the_anchor(anchor):
    from lite3_tiles.routines import Turn
    tm = _course()
    m = Mission(tm, (0, 0), 0, (2, 1), ExecParams(), use_terrain_node=False)
    m.room_look = {'base': 1.0, 'turn': Turn(1.2, centre=(1.0, 0.0))}
    m.room_look['turn'].start_yaw = 0.5
    resume_mission(m, anchor)
    rl = m.room_look
    assert abs(math.remainder(rl['base'] + anchor[2] - 1.0, 2 * math.pi)) < 1e-9
    assert abs(math.remainder(rl['turn'].goal + anchor[2] - 1.2, 2 * math.pi)) < 1e-9
    c = compose(anchor, (rl['turn'].centre[0], rl['turn'].centre[1], 0.0))
    assert close(c[:2], (1.0, 0.0), 1e-9)


def test_no_restore_to_before_a_reanchor_or_a_tile_reached_v57():
    # 21 Nov V57: the second restore went back 56 s to a snapshot from before the first
    # FAST-LIO restart (its grid in the old frame): the robot was put back a tile.
    from types import SimpleNamespace
    from lite3_tiles.odom_watchdog import MapHistory
    h = MapHistory(period_s=1.0, margin_s=0.5, quiet_s=0.5)
    tm = SimpleNamespace(grid='frame0', tiles={}, edges={})
    for t in range(0, 10):
        h.note(float(t), tm)
    tm.grid = 'frame1'
    h.fence(10.0)                       # re-anchored at 10 s
    for t in range(11, 15):
        h.note(float(t), tm)
    h.trouble(2.0)                      # (an old run of trouble, before the fence)
    tm.grid = 'bad'
    back = h.restore(tm, good_until=20.0)
    assert back is not None and back >= 10.0 and tm.grid == 'frame1', (back, tm.grid)
    h2 = MapHistory(period_s=1.0, margin_s=0.5, quiet_s=0.5)
    for t in range(0, 5):
        h2.note(float(t), tm)
    h2.fence(6.0)                       # a tile reached after the last snapshot
    tm.grid = 'now'
    assert h2.restore(tm, good_until=8.0) is None and tm.grid == 'now'


def test_no_last_good_pose_right_after_a_jump_the_filter_ignored_v60():
    # 21 Nov V60: the filter ignored some of the run-away's first jumps and took others as
    # lasting shifts; the last good pose followed them 0.55 m off before the latch.
    wd = OdomWatchdog(Calls())
    t = 0.0
    for k in range(20):                       # crossing at 0.2 m/s along -x
        t += 0.1
        wd.update(t, True, False, (1.0 - 0.02 * k, 0.9, math.pi), t, math.pi, z=-0.18)
    good = wd.last_good
    t += 0.1
    wd.update(t, False, False, (good[0] - 0.05, 0.9, math.pi), t, math.pi, z=-0.18)  # ignored
    for k in range(12):                       # then "shifted and stayed: accepted", running away
        t += 0.1
        wd.update(t, True, False, (good[0] - 0.05 * (k + 2), 0.9 - 0.03 * k, math.pi), t,
                  math.pi, z=-0.18)
    assert close(wd.last_good, good), wd.last_good
    wd.update(t + 0.1, False, True, (-5.0, 3.0, math.pi), t + 0.1, math.pi)       # latched
    assert wd.state == 'TROUBLE' and close(wd.last_good, good), wd.last_good


def test_a_height_jump_is_not_a_good_pose_nor_a_relocalisation_v60():
    wd = OdomWatchdog(Calls())
    t = 0.0
    for k in range(10):
        t += 0.1
        wd.update(t, True, False, (0.65, 0.8, math.pi), t, math.pi, z=-0.19)
    good = wd.last_good
    for k in range(40):                       # 40 cm down and a little sideways, steady there
        t += 0.1
        wd.update(t, True, False, (0.6, 0.45, math.pi), t, math.pi, z=-0.59)
    assert close(wd.last_good, good), wd.last_good
    # On a slope the height follows the walk: taken.
    for k in range(10):
        t += 0.1
        wd.update(t, True, False, (0.65 + 0.02 * (k + 1), 0.8, math.pi), t, math.pi,
                  z=-0.19 + 0.01 * (k + 1))
    assert abs(wd.last_good[0] - 0.85) < 1e-6, wd.last_good
    # Climbing: no height check.
    wd2 = OdomWatchdog(Calls())
    wd2.update(0.1, True, False, (0.0, 0.0, 0.0), 0.1, 0.0, z=0.0)
    wd2.update(0.2, True, False, (0.05, 0.0, 0.0), 0.2, 0.0, climbing=True, z=0.15)
    assert abs(wd2.last_good[0] - 0.05) < 1e-9


def test_the_re_anchor_is_moved_onto_a_tile_the_robot_can_be_on_v60():
    from lite3_tiles.odom_watchdog import anchor_on_tiles, known_tiles
    from lite3_tiles.tiles import TileGrid
    g = TileGrid(0.0, 0.0, 0.0)
    g.size = 0.9
    pose = (0.0, 0.0, 0.0)                    # the new frame's origin: the robot
    # V60: anchored at the start tile's edge; it stood between the ladder (1, 1) and (0, 1)
    a, note = anchor_on_tiles((0.21, 0.30, math.pi), pose, g, [(1, 1), (0, 1)])
    assert note is not None and 'moved' in note, note
    assert g.tile_of((a[0], a[1])) == (0, 1), a
    assert abs(a[2] - math.pi) < 1e-9
    # Already on one of them: unchanged.
    b, note = anchor_on_tiles((0.85, 0.96, math.pi), pose, g, [(1, 1), (0, 1)])
    assert note is None and b == (0.85, 0.96, math.pi)
    assert anchor_on_tiles((5.0, 5.0, 0.0), pose, g, [])[1] is None

    class Ex:
        tile, routine = (1, 1), None

    class M:
        tile_path = [(0, 0), (1, 0), (1, 1), (0, 1)]
        ex, tm = Ex(), None
    assert known_tiles(M()) == [(1, 1), (0, 1)]


def test_a_climb_crossed_while_lost_stays_on_its_landing():
    # 22 Nov course-2 fault sims at 60 / 70 s: FAST-LIO lost during /climb_stairs from (1, 2)
    # over the stairs (0, 2); CROSSED, so carried_to re-anchored on the landing (-1, 2). The
    # landing was not among known_tiles (a Climb has no `target`; the step's end is the
    # executor's `after`) and anchor_on_tiles moved the robot 1.65 m back onto (1, 2): the
    # step climbed again from there, into the wall.
    from lite3_tiles.executor import Climb
    from lite3_tiles.odom_watchdog import anchor_on_tiles, known_tiles
    from lite3_tiles.planner import Step
    from lite3_tiles.tiles import TileGrid
    g = TileGrid(0.0, 0.0, 0.0)
    g.size = 1.0

    class Ex:
        tile = (1, 2)
        routine = Climb((1.0, 2.0), math.pi, (-1, 2))
        after = Step('forward', (-1, 2), 2, 'flat')

    class M:
        tile_path = [(1, 0), (1, 1), (1, 2)]
        ex, tm = Ex(), None
    tiles = known_tiles(M())
    assert set(tiles) == {(1, 1), (1, 2), (0, 2), (-1, 2)}, tiles   # the stairs in between
    # The ARC over the ladder (ladder_arc, lost at 10 s): its routine has no target; the
    # step's end (`after`) is the ladder, where the robot was held
    Ex.tile, Ex.routine, Ex.after = (0, 0), object(), Step('forward', (1, 0), 0, 'uneven')
    M.tile_path = [(0, 0)]
    assert set(known_tiles(M())) == {(0, 0), (1, 0)}
    wd = OdomWatchdog(Calls())
    for k in range(20):                       # standing before the stairs, facing them
        wd.update(k * 0.05, True, False, (1.0, 2.0, math.pi), k * 0.05, math.pi)
    wd.update(1.0, False, True, (5.0, 5.0, 0.0), 1.0, math.pi)     # lost
    assert wd.busy
    note = wd.carried_to(g.centre((-1, 2)), '/climb_stairs crossed to (-1, 2) while lost')
    assert note is not None
    t = 1.0
    for k in range(260):                      # still lost: restart
        t += 0.05
        wd.update(t, False, True, (5.0 + k, 5.0, 0.0), t, math.pi)
    assert wd.state == RESTARTING
    anchor, t = run_restart(wd, t, heading=math.pi)
    assert anchor is not None
    a, note = anchor_on_tiles(anchor, (0.0, 0.0, 0.0), g, tiles)
    assert note is None, note                 # on the landing: kept there
    assert g.tile_of((a[0], a[1])) == (-1, 2), a


def test_no_restart_while_tilted_and_a_tilted_new_frame_is_restarted_again_r6w():
    """22 Nov review, R6w: restarted 14 deg nose down on the pipe; the new frame not level."""
    calls = Calls()
    wd = OdomWatchdog(calls, WatchdogParams(restart_after_s=10.0))
    for k in range(20):
        wd.update(k * 0.05, True, False, (2.0, 1.0, 0.0), k * 0.05, math.pi / 2)
    wd.update(1.0, False, True, (5.0, 1.0, 0.0), 1.0, math.pi / 2, tilt=14.0)
    t = 1.0
    while t < 15.0:
        t += 0.05
        wd.update(t, False, True, (5.0, 1.0, 0.0), t, math.pi / 2, tilt=14.0)
    assert calls.n == 0 and wd.state == TROUBLE, wd.log[-2:]
    assert any('restart waits until it is level' in x for x in wd.log)
    wd.update(15.1, False, True, (5.0, 1.0, 0.0), 15.1, math.pi / 2, tilt=1.0)
    assert calls.n == 1 and wd.state == RESTARTING
    # the new frame 15 deg off the IMU: restarted again, not taken
    t = 15.1
    anchor = None
    while anchor is None and calls.n < 2 and t < 40.0:
        t += 0.05
        anchor = wd.update(t, False, True, (0.02, -0.01, 0.1), t, math.pi / 2, tilt=1.0,
                           level_err=15.0)
    assert anchor is None and calls.n == 2, wd.log[-2:]
    assert any('off the IMU (not level)' in x for x in wd.log)
    # level: taken
    anchor, t = None, t
    while anchor is None and t < 80.0:
        t += 0.05
        anchor = wd.update(t, False, True, (0.02, -0.01, 0.1), t, math.pi / 2, tilt=1.0,
                           level_err=0.5)
    assert anchor is not None and wd.state == OK


def test_the_tilted_wait_is_capped_then_restarted_anyway_23nov():
    """23 Nov review: lost on a ramp or wedge tile, the tilted wait held the robot for good."""
    calls = Calls()
    wd = OdomWatchdog(calls, WatchdogParams(restart_after_s=10.0, restart_tilt_max_s=30.0))
    for k in range(20):
        wd.update(k * 0.05, True, False, (2.0, 1.0, 0.0), k * 0.05, math.pi / 2)
    wd.update(1.0, False, True, (5.0, 1.0, 0.0), 1.0, math.pi / 2, tilt=8.0)
    t = 1.0
    while t < 40.0:                           # tilted since 11 s: 30 s is at 41 s
        t += 0.05
        wd.update(t, False, True, (5.0, 1.0, 0.0), t, math.pi / 2, tilt=8.0)
    assert calls.n == 0 and wd.state == TROUBLE, wd.log[-2:]
    assert sum('restart waits until it is level' in x for x in wd.log) == 1
    while t < 41.5:
        t += 0.05
        wd.update(t, False, True, (5.0, 1.0, 0.0), t, math.pi / 2, tilt=8.0)
    assert calls.n == 1 and wd.state == RESTARTING, wd.log[-2:]
    assert any('restart anyway' in x for x in wd.log)


def test_a_steady_odom_imu_offset_does_not_refuse_the_restart_23nov():
    """23 Nov review: /odom reads 4 deg more pitch than the IMU all run: the frame is level."""
    calls = Calls()
    wd = OdomWatchdog(calls, WatchdogParams(restart_after_s=10.0))
    t = 0.0
    while t < 30.0:                           # good odometry, the steady 4 deg offset
        t += 0.05
        wd.update(t, True, False, (2.0, 1.0, 0.0), t, math.pi / 2, level_off=(0.5, 4.0))
    assert wd.level_base[1] == pytest.approx(4.0, abs=0.1)
    wd.update(t, False, True, (5.0, 1.0, 0.0), t, math.pi / 2, tilt=1.0, level_off=(0.5, 4.0))
    t0 = t
    while calls.n == 0 and t < t0 + 12.0:
        t += 0.05
        wd.update(t, False, True, (5.0, 1.0, 0.0), t, math.pi / 2, tilt=1.0,
                  level_off=(0.5, 4.0))
    assert calls.n == 1
    anchor = None
    while anchor is None and t < t0 + 40.0:   # the new frame keeps the same offset: taken
        t += 0.05
        anchor = wd.update(t, False, True, (0.02, -0.01, 0.1), t, math.pi / 2, tilt=1.0,
                           level_off=(0.6, 4.2))
    assert anchor is not None and calls.n == 1, wd.log[-2:]


def test_a_new_frame_off_the_steady_offset_is_still_restarted_23nov():
    calls = Calls()
    wd = OdomWatchdog(calls, WatchdogParams(restart_after_s=10.0))
    t = 0.0
    while t < 30.0:
        t += 0.05
        wd.update(t, True, False, (2.0, 1.0, 0.0), t, math.pi / 2, level_off=(0.5, 4.0))
    wd.update(t, False, True, (5.0, 1.0, 0.0), t, math.pi / 2, tilt=1.0, level_off=(0.5, 4.0))
    t0 = t
    anchor = None
    while anchor is None and calls.n < 2 and t < t0 + 40.0:   # 14 deg off the offset (R6w)
        t += 0.05
        anchor = wd.update(t, False, True, (0.02, -0.01, 0.1), t, math.pi / 2, tilt=1.0,
                           level_off=(0.5, -10.0) if calls.n else (0.5, 4.0))
    assert anchor is None and calls.n == 2, wd.log[-3:]
    assert any('off the IMU (not level)' in x for x in wd.log)


def test_a_diverging_frame_before_the_latch_is_not_learned_as_the_offset_f32():
    # 23 Nov F32: 15 s of 15-21 deg off before the latch became the 'steady offset'; three
    # new frames level with the IMU (0.1 deg) were refused as 13 deg off and the robot held.
    calls = Calls()
    wd = OdomWatchdog(calls, WatchdogParams(restart_after_s=10.0))
    t = 0.0
    while t < 40.0:                           # good, level
        t += 0.05
        wd.update(t, True, False, (1.0, 0.0, 0.0), t, 0.0, level_off=(0.1, 0.2))
    while t < 55.0:                           # diverging, not latched yet: 15 / 20 deg off
        t += 0.05
        wd.update(t, True, False, (1.0, 0.0, 0.0), t, 0.0, level_off=(-15.0, 20.0))
    assert max(abs(v) for v in wd.level_base) < 1.0, wd.level_base
    wd.update(t, False, True, (1.0, 0.0, 0.0), t, 0.0, tilt=1.0, level_off=(-15.0, 20.0))
    t0 = t
    anchor = None
    while anchor is None and t < t0 + 40.0:
        t += 0.05
        anchor = wd.update(t, False, True, (0.01, -0.01, 0.0), t, 0.0, tilt=1.0,
                           level_off=(0.0, 0.1) if calls.n else (-15.0, 20.0))
    assert anchor is not None and calls.n == 1, wd.log[-3:]
