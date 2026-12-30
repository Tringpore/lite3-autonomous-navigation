"""~/halt: the software stop on the terrain (ported from terrain_tuning a8e90aa, 14 Nov)."""

import math

from lite3_uneven_terrain.common import Cmd, State
from lite3_uneven_terrain.params import Params
from lite3_uneven_terrain.pipeline import UnevenTerrainPipeline
from lite3_uneven_terrain.state_machine import Observation, TerrainStateMachine
import pytest


@pytest.mark.parametrize('state', [State.APPROACH, State.SWITCH_TO_RUGGED, State.CROSSING,
                                   State.EXIT_CONFIRM, State.SWITCH_TO_FLAT,
                                   State.RUGGED_HOLD])
def test_halt_works_in_every_driving_state(state):
    sm = TerrainStateMachine(Params())
    sm.state = state
    assert 'ABORTED' in sm.halt(1.0, 'test')
    res = sm.step(Observation(t=1.05, planner_cmd=Cmd(0.3, 0.0, 0.0)))
    assert res.state == State.ABORTED and res.cmd.is_zero()
    assert any('halt requested: test' in e for e in res.events)
    res = sm.step(Observation(t=2.0, planner_cmd=Cmd(0.3, 0.0, 0.0)))
    assert res.state == State.ABORTED and res.cmd.is_zero(), 'stays halted until ~/reset'


def test_halt_in_flat_leaves_the_planner_in_charge():
    sm = TerrainStateMachine(Params())
    assert 'nothing to halt' in sm.halt(0.0, 'test')
    assert sm.state == State.FLAT


def test_aborted_passes_nothing_through_in_pass_through():
    """Disabled (~/enable false: lite3_tiles' WALK / TURN / SideCross), but not once halted."""
    pipe = UnevenTerrainPipeline(Params())
    pipe.enabled = False
    pipe.sm.state = State.RUGGED_HOLD
    pipe.set_planner_cmd(0.0, Cmd(0.0, 0.1, 0.0))
    assert not pipe.tick(0.05).cmd.is_zero()
    pipe.sm.halt(0.1, 'test')
    pipe.set_planner_cmd(0.1, Cmd(0.0, 0.1, 0.0))
    res = pipe.tick(0.15)
    assert res.state == State.ABORTED and res.cmd.is_zero()
    assert any('halt requested' in e for e in res.events)


def _tick_tilted(pipe, pitch_deg, planner=True):
    """1 s in pass-through, the body pitched pitch_deg, the planner walking (or silent)."""
    res = None
    for k in range(20):
        t = 0.05 * k
        pipe.add_imu(t, 0.0, math.radians(pitch_deg))
        if planner:
            pipe.set_planner_cmd(t, Cmd(0.2, 0.0, 0.0))
        res = pipe.tick(t)
    return res


def _pass_through(tip_watch=True):
    pipe = UnevenTerrainPipeline(Params())
    pipe.enabled, pipe.tip_watch = False, tip_watch
    return pipe


def test_tipping_over_aborts_in_pass_through_too():
    """
    21 Nov gait audit (finding 5): lite3_tiles' WALK / TURN pass through this node.

    The state machine never stepped there, so its tip-over abort never ran (V42: onto the
    ladder in the flat gait; the +35.5 deg abort fired only once the stop made the node active).
    """
    pipe = _pass_through()
    res = _tick_tilted(pipe, 40.0)
    assert res.state == State.ABORTED and res.cmd.is_zero()
    assert 'tipping over' in pipe.sm.abort_reason and 'pass-through' in pipe.sm.abort_reason
    # a module's tilt (manual_1 peaks 18 deg): nothing
    assert _tick_tilted(_pass_through(), 18.0).state == State.FLAT
    # no planner through this node (lite3_climb has the robot), or the owner's tip_watch off
    # (a stairs climb drives): not this node's business
    assert _tick_tilted(_pass_through(), 40.0, planner=False).state == State.FLAT
    assert _tick_tilted(_pass_through(tip_watch=False), 40.0).state == State.FLAT
