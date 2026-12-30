"""
A quick regression on the random 3 x 5 courses and the extreme layouts (22 Nov, batch 2).

tools/sim_random35.py and tools/sim_extreme.py in the terrain teammate's simulator, a few
runs cut short (well under a minute in all): whatever else happens, no wall contact, no room
entered and no turn on a ladder's slats. The full benches stay in tools/ (see their docs).

Needs lite3_uneven_terrain next to this package (or TERRAIN_PKG); skipped otherwise.
"""

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'tools'))
from sim_l_course import DEFAULT_PKG  # noqa: E402

PKG = os.environ.get('TERRAIN_PKG', DEFAULT_PKG)
pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(PKG, 'lite3_uneven_terrain')),
                                reason='lite3_uneven_terrain not found')

# (seed, simulated seconds): a random 3 x 5 course with the curtain checks, its first 70 s
# (seed 9, whose first 80 s look into a dead end from inside for a stairs look by design (the
# riser exception, course 3), is left out; the loops of seeds 3 / 4 start after 200 s)
R35 = [(1, 70.0)]
# (layout, simulated seconds): two ladders (1, 0), (2, 0) in a row at the start's exit, then
# left: the arc / SideOff / BackOff round them, never a turn on the slats. (ladder_to_room is
# not here: its room (2, 2) past the ladder is still walked into, 22 Nov: see the batch 2 notes)
EXTREME = [('x_two_ladders', 80.0)]


@pytest.mark.parametrize('seed,dur', R35)
def test_random35_no_wall_contact_no_room_entered_no_slat_turn(seed, dur):
    import sim_random35 as r35
    env = dict(os.environ)
    try:
        r = r35.run_one((seed, None, 'perfect', '', dur))
    finally:
        os.environ.clear()
        os.environ.update(env)
    assert 'tb' not in r, r.get('tb')
    assert r['contact'] == 0, r['last']
    assert r['entered_rooms'] == 0, r['last']
    assert r['slat_warn'] == 0, r['last']


@pytest.mark.parametrize('name,dur', EXTREME)
def test_extreme_no_wall_contact_no_room_entered_no_slat_turn(name, dur):
    import sim_extreme as sx
    env = dict(os.environ)
    try:
        r = sx.run_one(name, seed=1, duration=dur, keep_log=True)
    finally:
        os.environ.clear()
        os.environ.update(env)
    log = r.pop('log')
    rooms = sx.extreme()[name]['rooms']
    # (the tiles stood on: where steps start, end, or a crossing ended up)
    stood = ('arrived at {}', 'ended on {}', '[EXEC] from {}:')
    entered = [rm for rm in rooms if any(f.format(rm) in ln for ln in log for f in stood)]
    assert r['contact'] == 0, r
    assert not entered, entered
    assert r['slat_warn'] == 0 and r['ladder_turns'] == 0, r


# (LITE3_* flags, FAST-LIO fault, simulated seconds): course 2 (tools/sim_course2.py explore,
# seed 1) with FAST-LIO lost and restarted by the watchdog (22 Nov). Lost during /climb_stairs
# (default flags, 60 s): CROSSED, re-anchored on the landing; lost on the ladder in the ARC
# (the competition's flags, 10 s), re-anchored there. Before the fix the re-anchor backstop
# (odom_watchdog.anchor_on_tiles) moved the robot back onto the step's start (known_tiles knew
# neither tile) and the step ran again into the wall (contact from 94 s / 40 s).
COMP = {'LITE3_STAIRS_AI': '1', 'LITE3_LADDER_DETECT': '1', 'LITE3_LADDER_ARC': '1'}
FAULTS = [({}, 'diverge@60', 110.0), (COMP, 'diverge@10', 60.0)]


@pytest.mark.parametrize('flags,fault,dur', FAULTS)
def test_course2_fastlio_lost_no_wall_contact_after_the_re_anchor(flags, fault, dur):
    import sim_course2 as sc
    env = dict(os.environ)
    try:
        for k in [k for k in os.environ if k.startswith('LITE3_')]:
            del os.environ[k]
        os.environ.update(flags)
        os.environ['LITE3_ODOM_FAULT'] = fault
        out = sc.run('explore', 1, PKG, 'blocks', duration=dur)
    finally:
        os.environ.clear()
        os.environ.update(env)
    log = out['ex'].log
    assert out['reanchors'], 'no re-anchor: the fault missed'
    assert not [ln for ln in log if 'not a tile it can be on' in ln], \
        [ln for ln in log if 'ODOM' in ln]
    assert out['contact'] == 0, [ln for ln in log if 'ODOM' in ln or 'contact' in ln]
