"""
Regression tests from the live runs terrain_3, terrain_4 and terrain_5 (6 Nov, step mode).

All three stalled and aborted:

  terrain_4, terrain_5   APPROACH -> ABORTED (20 s timeout). Standing at the staging
                         pose the dog's reported position wanders 3 to 4 cm, so the
                         step-mode request 'APPROACH -> SWITCH_TO_RUGGED' was up for
                         0.5 to 1 s at a time and withdrawn again; every ~/continue
                         (1 to 2 s to start from the shell) arrived while nothing was
                         pending. Fixed by 6 cm / 5 deg tolerances, a 'close enough
                         for 3 s' fallback, and a request that stays up while the dog
                         is near the staging pose.
  terrain_3              CROSSING -> ABORTED (blocked 10 s). The doorway into the
                         ladder area has posts 18 to 26 cm either side of the centre
                         line; the wall scan (body width + 3 cm) took them for a wall
                         ahead. Only cells in front of the middle of the body are a
                         wall now; posts beside it make the robot sidestep instead.

Data (data/terrain_345.npz): the old node's locked staging pose and the dog's recorded
poses through each approach, and the map in the doorway.
"""

import math
import os

from lite3_uneven_terrain.alignment import EntryPlan
from lite3_uneven_terrain.common import Cmd, State
from lite3_uneven_terrain.geometry import make_transform, quat_to_rot
from lite3_uneven_terrain.map_input import MapSnapshot
from lite3_uneven_terrain.params import Params
from lite3_uneven_terrain.pipeline import UnevenTerrainPipeline
from lite3_uneven_terrain.state_machine import Observation, TerrainStateMachine
import numpy as np
import pytest

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'terrain_345.npz')


@pytest.fixture(scope='module')
def bag():
    return dict(np.load(DATA))


def _operator_run(z, name, p):
    """
    Replay one approach in step mode with an operator.

    ~/continue lands 1.5 s after a request appears; on 'nothing pending' the operator
    tries again 3 s later. Returns (final state, continue calls, calls that missed).
    """
    sx, sy, hdg = (float(v) for v in z[f'{name}_plan'])
    plan = EntryPlan(staging_xy=(sx, sy), heading=hdg, entry_xy=(0.0, 0.0), normal=(0.0, 0.0),
                     entry_step_height=0.03, lateral_offset=0.0, edge_quality='snapped',
                     edge_angle_deg=0.0, feasible=True, label=1)
    poses = z[f'{name}_poses'].astype(float)
    sm = TerrainStateMachine(p, step_mode=True)
    sm.state, sm.enter_t, sm.locked_plan, sm.last_seen_t = State.APPROACH, 0.0, plan, 0.0
    t, k, due, calls, missed = 0.0, 0, None, 0, 0
    while t < 20.5:
        while k + 1 < len(poses) and poses[k + 1][0] <= t:
            k += 1
        _, x, y, yaw = poses[k]
        res = sm.step(Observation(t=t, planner_cmd=Cmd(0.15, 0.0, 0.0), robot_xy=(x, y),
                                  robot_yaw=yaw, uneven_ahead=0.4, plan=plan))
        if res.state != State.APPROACH:
            return res.state, calls, missed
        if res.awaiting_confirm and due is None:
            due = t + 1.5
        if due is not None and t >= due:
            calls += 1
            if 'nothing pending' in sm.confirm():
                missed += 1
                due = t + 3.0
            else:
                due = None
        t += 0.05
    return sm.state, calls, missed


@pytest.mark.parametrize('name', ['terrain_4', 'terrain_5'])
def test_approach_switches_on_the_first_continue(bag, name):
    state, calls, missed = _operator_run(bag, name, Params())
    assert state == State.SWITCH_TO_RUGGED, (calls, missed)
    assert calls == 1 and missed == 0


@pytest.mark.parametrize('name', ['terrain_4', 'terrain_5'])
def test_old_tolerances_reproduce_the_stall(bag, name):
    p = Params()
    p.align.pos_tolerance, p.align.yaw_tolerance_deg = 0.03, 3.0
    p.align.converge_factor, p.align.converge_time = 1.0, 99.0      # no latch, no fallback
    state, calls, missed = _operator_run(bag, name, p)
    assert state == State.ABORTED
    assert missed == calls and calls >= 3, 'every ~/continue arrived with nothing pending'


def _door(z):
    snap = MapSnapshot(z['door_height'].astype(np.float64), z['door_variance'].astype(np.float64),
                       tuple(int(v) for v in z['door_origin']), float(z['res']),
                       step=z['door_step'].astype(np.float64))
    x, y, zz, qx, qy, qz, qw = (float(v) for v in z['door_pose'])
    p = Params()
    pipe = UnevenTerrainPipeline(p)
    pipe.update_base_pose(0.0, make_transform(quat_to_rot(qx, qy, qz, qw), [x, y, zz]))
    pipe.ground_ref, pipe._ground_from_map = float(z['door_ground']), True
    pipe.sm.state = State.CROSSING                     # floor frozen, as it was
    pipe.set_map(0.0, snap)
    pipe.tick(0.0)
    yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    return pipe, x, y, yaw


def test_doorway_posts_are_not_a_wall_ahead(bag):
    pipe, x, y, yaw = _door(bag)
    g = pipe.map.geometry
    assert pipe._wall_ahead(pipe.analysis, g, x, y, yaw) is None
    left, right = pipe._side_gap(pipe.analysis, g, x, y, yaw)
    assert left < 0.05 and right < 0.05, 'posts close on both sides'

    pipe.p.crossing.wall_core_half_width = 1.0         # the old rule: the whole scan width
    assert pipe._wall_ahead(pipe.analysis, g, x, y, yaw) is not None


def test_robot_walks_through_the_doorway_centred(bag):
    """
    Gaps 0.5 / 1.1 cm in this map: centred, straight on. Lopsided, it sidesteps.

    In the full replay, a remembered cell made the right gap -2.2 cm: move left.
    """
    pipe, x, y, yaw = _door(bag)
    gaps = pipe._side_gap(pipe.analysis, pipe.map.geometry, x, y, yaw)
    sm = pipe.sm
    sm.crossing_heading, sm.crossing_origin = yaw, (x, y)

    def cmd(side_gap):
        return sm._terrain_cmd(Observation(t=1.0, robot_xy=(x, y), robot_yaw=yaw,
                                           side_gap=side_gap), [])
    straight = cmd(gaps)
    assert straight.vx > 0.0 and straight.vy == 0.0
    assert cmd((0.006, -0.022)).vy > 0.0
