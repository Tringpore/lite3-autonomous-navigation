"""23 Nov fixes (no ROS, no OpenCV): python3 test/test_fixes_23nov.py
1. CentreFallback names a room from its side views when the centre photo has had no answer for wait_s
   (not only once scene_node drops it, 5-9 minutes later); a later centre answer still wins.
2. A centre photo with no camera frame (no_image) counts as lost, like a dropped one.
5. check_tasks tidies task ids ('m01', 'M02 ', 'M1' -> 'M01' ...) and flags what it can't."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lite3_course import findings as F, report as R  # noqa: E402

ROOM = [1, 0]


def trig(view):
    return {'reason': 'room_entered', 'view': view, 'room': ROOM, 'room_xy': [1.02, 0.0]}


def side(view, scene='clinic', conf=0.9, ev=('bed', 'medical kit')):
    return {'ok': True, 'trigger': trig(view), 'image': f'{view}.jpg', 'photo_stamp': 10.0,
            'scene': {'room_type': scene, 'room_evidence': list(ev), 'confidence': conf}}


def centre_ok(scene='market', conf=0.65, ev=('shelves', 'produce')):
    return {'ok': True, 'trigger': trig('centre'), 'image': 'c.jpg', 'photo_stamp': 9.0,
            'scene': {'room_type': scene, 'room_evidence': list(ev), 'confidence': conf}}


# ---- 1. no centre answer after wait_s: named from the side views ----------------------------------------
cf = F.CentreFallback(F.FindingIds(), wait_s=25.0)
assert cf.add(side('left'), now=100.0) is None                 # the room's first result at t=100
assert cf.add(side('right'), now=103.0) is None
assert cf.tick(now=124.0) == []                                # 24 s: not yet
due = cf.tick(now=125.5)
assert len(due) == 1, due
room = due[0]
assert room['id'] == 'room_cell1_0_sides' and room['label'] == 'clinic' and F.cell_of(room['evidence']) == (1, 0)
assert F.is_side_named(room) and 'no centre answer after 26 s' in room['evidence'], room['evidence']   # 25.5 s
assert room['confidence'] == 0.72                              # 0.8 x the lowest side confidence (0.9)
assert cf.tick(now=200.0) == []                                # once per room
# the centre answers late (another room type, lower confidence): it wins in the reports
cf.add(centre_ok(), now=140.0)
real = F.make_finding('room', 'market', 0.65, 9.0, 'scene_node', (1.02, 0.0), None, 'VLM: shelves', '', F.FindingIds(),
                      scene_type='market', room=((1, 0), (1.02, 0.0)))
assert real['id'] == 'room_cell1_0' and real['id'] != room['id']    # task_reporter keeps both (by id)
assert R.room_scenes([room, real]) == {(1, 0): 'market'}
assert R.room_scenes([real, room]) == {(1, 0): 'market'}          # order does not matter
assert R.room_scenes([room]) == {(1, 0): 'clinic'}               # until then, the side-view name stands
# a survivor seen in that room gets the room's current scene
surv = F.make_finding('survivor', 'person', 0.9, 10.0, 'scene_node', (1.02, 0.0), None, 'VLM: person', '',
                      F.FindingIds(), room=((1, 0), (1.02, 0.0)))
tasks = {'M03': {'task_type': 'survivor'}}
assert R.build_all(tasks, [surv, room], 'group06_AB12')[0][0]['scene_type'] == 'clinic'
assert R.build_all(tasks, [surv, room, real], 'group06_AB12')[0][0]['scene_type'] == 'market'

# a centre answered BEFORE the wait: never overruled, whatever it said
cf = F.CentreFallback(F.FindingIds(), wait_s=25.0)
cf.add(dict(centre_ok(), scene={'room_type': 'other', 'room_evidence': [], 'confidence': 0.3}), now=100.0)
cf.add(side('left'), now=101.0)
assert cf.tick(now=500.0) == []
# side views that disagree, or name nothing: no name
cf = F.CentreFallback(F.FindingIds(), wait_s=25.0)
cf.add(side('left', 'clinic'), now=100.0)
cf.add(side('right', 'kitchen', ev=('stove', 'sink')), now=101.0)
assert cf.tick(now=500.0) == []
cf = F.CentreFallback(F.FindingIds(), wait_s=25.0)
cf.add(side('left', 'other', ev=()), now=100.0)
assert cf.tick(now=500.0) == []
# the side views come in after the wait has passed: named on the add itself
cf = F.CentreFallback(F.FindingIds(), wait_s=25.0)
cf.add({'ok': False, 'status': 'dropped', 'trigger': trig('right'), 'image': 'r.jpg'}, now=100.0)
r = cf.add(side('left'), now=130.0)
assert r is not None and r['label'] == 'clinic'

# ---- 1 / 2. a centre dropped or with no camera frame: at once ---------------------------------------------
for status, why in (('dropped', 'the centre photo was lost'), ('no_image', 'the centre photo had no camera frame')):
    cf = F.CentreFallback(F.FindingIds(), wait_s=25.0)
    assert cf.add(side('left'), now=100.0) is None
    r = cf.add({'ok': False, 'status': status, 'trigger': trig('centre')}, now=101.0)
    assert r is not None and why in r['evidence'] and r['id'].endswith('_sides'), (status, r)
    cf = F.CentreFallback(F.FindingIds(), wait_s=25.0)       # the other order: centre first, then a side
    assert cf.add({'ok': False, 'status': status, 'trigger': trig('centre')}, now=100.0) is None
    assert cf.add(side('right'), now=102.0) is not None

# no trigger room (a photo outside a room): nothing to do
cf = F.CentreFallback(F.FindingIds())
assert cf.add({'ok': True, 'trigger': {'reason': 'manual'}, 'scene': {}}) is None and cf.tick() == []
assert cf.add({'ok': False, 'status': 'no_image', 'trigger': None}) is None

# ---- 5. task ids ------------------------------------------------------------------------------------------
clean, probs = R.check_tasks({'m01': {'task_type': 'object', 'label': 'Medical Kit'}, 'M02 ': {'task_type': 'hazard'},
                              'M3': {'task_type': 'survivor', 'near': 'm 01'},
                              'M05': {'task_type': 'survivor', 'exclude': ['m3', 'M05', 'M03']}})
assert sorted(clean) == ['M01', 'M02', 'M03', 'M05'], clean
assert clean['M03']['near'] == 'M01' and clean['M05']['exclude'] == ['M03'], clean
assert ('fixed', "task id 'm01' -> 'M01'") in probs and ('fixed', "task id 'M02 ' -> 'M02'") in probs
assert not [p for p in probs if p[0] == 'error'], probs
# a duplicate after tidying: the one written as the booklet writes it is kept, the other left out
clean, probs = R.check_tasks({'m01': {'task_type': 'hazard'}, 'M01': {'task_type': 'object'}})
assert clean == {'M01': {'task_type': 'object'}} and any("'m01': the same task as 'M01'" in t for _, t in probs)
# not a mission id: kept (it may still be what the day's sheet says) but flagged
clean, probs = R.check_tasks({'Task1': {'task_type': 'qr'}, 'M04': {'task_type': 'qr', 'near': 'M04'}})
assert 'TASK1' in clean and any("not a mission id" in t for l, t in probs if l == 'error')
assert 'near' not in clean['M04'] and any('near itself' in t for _, t in probs)
# the payload's task_id is the tidied id
p = R.build_all(R.check_tasks({' m4 ': {'task_type': 'qr'}})[0],
                [{'id': 'qr_a', 'kind': 'qr', 'label': 'My friend is in the market.', 'x': 0, 'y': 0, 'confidence': 1.0,
                  'stamp': 1.0, 'evidence': 'decoded', 'position_known': False}], 'group06_AB12')[0][0]
assert p['task_id'] == 'M04' and R.validate(p) == [], p
print('all 23 Nov fix tests passed')
