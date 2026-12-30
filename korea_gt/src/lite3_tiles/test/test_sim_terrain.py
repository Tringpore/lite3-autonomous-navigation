"""
The executor driving the terrain teammate's node in their simulator (tools/sim_l_course.py).

Needs lite3_uneven_terrain (branch mark_terrain) next to this repo, or TERRAIN_PKG pointing at
it; skipped otherwise.
"""

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'tools'))
from sim_l_course import DEFAULT_PKG, run  # noqa: E402

PKG = os.environ.get('TERRAIN_PKG', DEFAULT_PKG)
pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(PKG, 'lite3_uneven_terrain')),
                                reason='lite3_uneven_terrain not found')


@pytest.mark.parametrize('seed', [1, 4])
def test_l_course_start_to_past_the_blocks(seed):
    out = run(goal=(1, 3), seed=seed, pkg=PKG)
    log = '\n'.join(out['ex'].log)
    assert out['status'] == 'ARRIVED', log
    assert out['contact'] == 0, 'the body touched a wall'
    # 17 Nov: the turn on (1, 0) in the rugged hold (pass-through, full rate); the CROSS after
    # it goes on until the node is back to FLAT, which can be on (1, 3) itself (then the walk
    # to its centre): 47 s instead of 51-52 s.
    steps = out['ex'].done_steps
    assert steps[:2] == ['CROSS->(1, 0)', 'TURN->(1, 0)'], log
    assert steps[2] in ('CROSS->(1, 2)', 'CROSS->(1, 3)') and steps[-1] == 'WALK->(1, 3)', log
    assert len(steps) == 4, log
    assert out['states'].count('SWITCH_TO_RUGGED') == 1, 'one rugged zone'
    assert 'ABORTED' not in out['states']
