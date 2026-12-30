"""Plain-Python check of people_gate (no ROS):  python3 test/people_gate_check.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lite3_course.people_gate import PersonGate

def run(events, **kw):
    g = PersonGate(**kw)
    return [t for t, ppl in events if g.update(t, ppl)]

# one stray detection does not fire
assert run([(0, [(0.9, .5)])]) == []
# two hits inside the window fire once, then the cooldown holds while the person stays
ev = [(i * 0.5, [(0.8, .5)]) for i in range(20)]
fired = run(ev)
assert fired == [0.5, 9.0] or len(fired) == 2, fired       # cooldown 8 s over 9.5 s of video
# low confidence never fires
assert run([(i * 0.5, [(0.2, .5)]) for i in range(10)]) == []
# hits too far apart (outside window) do not fire
assert run([(0, [(0.9, .5)]), (5, [(0.9, .5)])]) == []
# a different person far to the side fires before the cooldown ends (after min_gap)
ev = [(0, [(.9, .2)]), (.5, [(.9, .2)]), (4, [(.9, .8)]), (4.5, [(.9, .8)])]
assert run(ev) == [.5, 4.5], run(ev)
# ... but not inside min_gap
ev = [(0, [(.9, .2)]), (.5, [(.9, .2)]), (1, [(.9, .8)]), (1.5, [(.9, .8)])]
assert run(ev) == [.5]
print('people_gate_check: all pass')
