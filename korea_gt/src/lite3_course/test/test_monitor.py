"""Offline tests for mission_monitor's state (monitor.py) and task_reporter's /task_reports events
(report.report_event). Run: python3 test/test_monitor.py   (plain asserts; no ROS needed)"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lite3_course import report as R  # noqa: E402
from lite3_course.monitor import MonitorState  # noqa: E402

PIN = 'group06_AB12'

# ---- report_event: never the pin; the reply's evaluation / reason ----------------------------------------
p = {'group_id': PIN, 'task_id': 'M01', 'task_type': 'object', 'scene_type': 'clinic', 'label': 'medical_kit',
     'pos': [3.06, 2.04], 'message': ''}
info = {'finding': 'object_medical_kit@clinic', 'confidence': 0.91, 'guess': ''}
ACC = ('{"status":"accepted","group_id":"group06","task_id":"M01","mode":"practice",'
       '"evaluation":{"scene_type":true,"pos":true,"label":true},"score":10,"max_score":10}')
ev = R.report_event(p, info, R.ACCEPTED, ACC, 100.0)
assert ev['payload']['group_id'] == 'group06' and PIN not in json.dumps(ev), ev
assert ev['status'] == 'accepted' and ev['evaluation'] == {'scene_type': True, 'pos': True, 'label': True}
assert ev['score'] == 10 and ev['max_score'] == 10 and ev['mode'] == 'practice' and 'reason' not in ev
REJ = 'HTTP 422: {"status":"rejected","group_id":"group06","task_id":"M01","reason":"Invalid scene_type"}'
ev = R.report_event(dict(p, scene_type='corridor'), info, R.REJECTED, REJ, 101.0)
assert ev['status'] == 'rejected' and ev['reason'] == 'Invalid scene_type' and 'evaluation' not in ev
ev = R.report_event(p, dict(info, guess='room of that scene'), 'dry run', '', 102.0)
assert ev['status'] == 'dry run' and ev['guess'] == 'room of that scene'
ev = R.report_event(p, info, R.ERROR, 'URLError: <urlopen error refused>', 103.0)
assert ev['status'] == 'error' and 'refused' in ev['reason']
assert R.report_event(p, info, R.ACCEPTED, '<html>', 1.0)['status'] == 'accepted'   # unreadable reply: no crash
json.dumps(R.report_event(p, {}, R.ACCEPTED, '[1]', 1.0))                            # plain JSON types

# ---- MonitorState: a room look of three photos -----------------------------------------------------------
tasks = {'M01': {'task_type': 'object', 'label': 'medical_kit'}, 'M03': {'task_type': 'survivor'},
         'M04': {'task_type': 'qr'}}
s = MonitorState(tasks)
for k, view in enumerate(('centre', 'left', 'right')):
    tr = {'reason': 'room_entered', 'view': view, 'room': [1, 2], 'room_xy': [1.0, 2.0], 'pose': [0, 0, 0]}
    e = s.on_trigger(tr, t=10.0 + k)
    assert e['kind'] == 'trigger' and e['room'] == f'room (1, 2) {view}'
trig = lambda v: {'room': [1, 2], 'view': v, 'room_xy': [1.0, 2.0]}                 # noqa: E731
e = s.on_result({'reason': 'room_entered', 'status': 'queued', 'trigger': trig('centre'),
                 'image': '101010_001_room_entered_centre.jpg', 'queued': 1, 'breaker': 'closed'}, t=10.7)
assert e['status'] == 'queued' and s.queries[0].state == 'waiting'
e = s.on_result({'reason': 'room_entered', 'ok': False, 'status': 'no_image', 'trigger': trig('left')}, t=11.7)
assert e['status'] == 'no_image' and s.queries[1].state == 'no_image'                # matched by room + view
s.on_result({'reason': 'room_entered', 'status': 'queued', 'trigger': trig('right'),
             'image': '101012_002_room_entered_right.jpg'}, t=12.7)
answer = {'reason': 'room_entered', 'ok': True, 'trigger': trig('centre'), 'image': '101010_001_room_entered_centre.jpg',
          'seconds': 8.4, 'late_s': 9.1,
          'scene': {'room_type': 'clinic', 'confidence': 0.95, 'survivors': [{'x_frac': 0.5}],
                    'hazard': {'type': 'biological', 'x_frac': 0.2},
                    'objects': [{'label': 'medical_kit'}, {'label': 'medical_kit'}], 'qr_code_visible': True}}
e = s.on_result(answer, t=19.0)
assert e['status'] == 'answered' and 'clinic 0.95' in e['summary'] and '1 survivor' in e['summary']
assert 'hazard biological' in e['summary'] and 'objects medical_kit' in e['summary'] and '8.4 s' in e['summary']
assert s.queries[0].state == 'answered' and s.queries[2].state == 'waiting'          # matched by image name
assert s.counts == {'triggers': 3, 'queued': 2, 'answered': 1, 'no_image': 1, 'dropped': 0, 'other': 0}, s.counts
assert len(s.waiting()) == 1
e = s.on_result({'reason': 'room_entered', 'ok': False, 'status': 'dropped', 'error': 'VLM down',
                 'image': '101012_002_room_entered_right.jpg', 'trigger': trig('right')}, t=40.0)
assert e['status'] == 'dropped' and s.queries[2].state == 'dropped' and not s.waiting()
# a result for a trigger sent before the monitor started: shown, not lost
s.on_result({'reason': 'manual', 'ok': True, 'image': 'x.jpg', 'scene': {'room_type': 'other'}}, t=41.0)
assert s.queries[-1].state == 'answered' and s.counts['answered'] == 2

e = s.on_qr({'text': 'My friend is in the market.', 'x_frac': 0.4, 'source': 'colour', 'trigger': trig('centre')}, t=20)
assert e['room'] == 'room (1, 2) centre'

# ---- reports: the latest per task counts; the pin never kept --------------------------------------------
s.on_report(R.report_event(dict(p, task_id='M03', task_type='survivor', label='', scene_type='kitchen', pos=[0, 0]),
                           dict(info, guess='no room seen'), R.ACCEPTED,
                           ACC.replace('"pos":true', '"pos":false').replace('"score":10', '"score":0'), 30.0))
s.on_report(R.report_event(dict(p, task_id='M03', task_type='survivor', label='', scene_type='clinic',
                                pos=[1.02, 2.04]), info, R.ACCEPTED, ACC, 45.0))
s.on_report(R.report_event(p, info, R.ACCEPTED, ACC, 46.0))
assert s.reports['M03']['payload']['scene_type'] == 'clinic' and not s.reports['M03']['guess'] and s.n_reports == 3
s.on_report({'task_id': 'M09', 'payload': {'group_id': PIN, 'task_type': 'hazard'}, 'status': 'accepted'})
assert s.reports['M09']['payload']['group_id'] == 'group06'                           # cut even if sent with it

lines = s.render(now=50.0)
text = '\n'.join(lines)
assert PIN not in text
assert lines[0].startswith('SCENE QUERIES  triggers 3 | photos 2 | answered 2 | waiting 0 | no_image 1 | dropped 1')
assert 'room (1, 2) centre' in text and 'answered: clinic 0.95' in text and 'no_image' in text
assert "QR CODES  'My friend is in the market.' (room (1, 2) centre)" in text
row = [ln for ln in lines if ln.strip().startswith('M01')][0]
assert 'ACCEPTED' in row and 'label:ok' in row and '10/10' in row, row
assert [ln for ln in lines if ln.strip().startswith('M04')][0].strip().endswith('not sent yet')
assert 'GUESS' not in [ln for ln in lines if ln.strip().startswith('M03')][0]           # the real one replaced it
s.on_report(R.report_event(dict(p, scene_type='corridor'), info, R.REJECTED, REJ, 47.0))
row = [ln for ln in s.render() if ln.strip().startswith('M01')][0]
# a rejected try replaces nothing: the accepted one still counts, the rejection shown beside it
assert 'ACCEPTED' in row and 'clinic' in row and '[last try REJECTED: Invalid scene_type]' in row, row
assert s.counted['M01']['status'] == 'accepted' and s.reports['M01']['status'] == 'rejected'
# a task whose only try was rejected shows the rejection
s.on_report(R.report_event(dict(p, task_id='M02', task_type='hazard', label='laser'), info, R.REJECTED,
                           REJ.replace('scene_type', 'label'), 48.0))
row = [ln for ln in s.render() if ln.strip().startswith('M02')][0]
assert 'REJECTED Invalid label' in row and 'last try' not in row, row

# ---- garbage never raises ---------------------------------------------------------------------------------
r = random.Random(1)
junk = [None, 1, 'x', [], {}, {'status': 'queued'}, {'ok': True, 'scene': 'x'}, {'ok': True, 'scene': {'confidence': 'hi'}},
        {'trigger': {'room': 'nope'}}, {'trigger': {'room': [1]}}, {'task_id': 5, 'payload': 'x'}, {'text': ''},
        {'ok': True, 'scene': {'objects': [1, None, {'label': 3}], 'survivors': 'many', 'hazard': 'yes'}}]
g = MonitorState({'M01': 'not a dict'})
for _ in range(3000):
    d = r.choice(junk)
    r.choice([g.on_trigger, g.on_result, g.on_qr, g.on_report])(d, t=r.uniform(0, 100))
g.render()
assert g.bad > 0
print('all monitor tests passed')
