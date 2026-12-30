"""The run logs (23 Nov): run_files.JsonlLog (scene_node's vlm_queries_<RUN>.jsonl) and run_log (the reader).
python3 test/test_run_log.py   (no ROS)"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lite3_course import run_files, run_log  # noqa: E402

PIN = 'group06_AB12'
tmp = tempfile.mkdtemp()

# ---- JsonlLog: one line per write, never raises -----------------------------------------------------------
assert run_files.vlm_log('V9').endswith('vlm_queries_V9.jsonl') and run_files.vlm_log('').endswith('vlm_queries.jsonl')
assert run_files.vlm_log('V9', os.path.join(tmp, 'q.jsonl')) == os.path.join(tmp, 'q.jsonl')
q = run_files.JsonlLog(os.path.join(tmp, 'vlm_queries_V9.jsonl'))
T0 = __import__("time").time()
recs = [('start', dict(server='http://vlm', mission='find food')),
        ('trigger', dict(reason='room_entered', room=[1, 0], view='centre', tile=[0, 0], pose=[0, 0, 0])),
        ('photo', dict(reason='room_entered', room=[1, 0], view='centre', image='a.jpg', queued=1)),
        ('query', dict(image='a.jpg', room=[1, 0], view='centre', attempt=1, outcome='down', error='timeout')),
        ('query', dict(image='a.jpg', room=[1, 0], view='centre', attempt=2, outcome='ok', seconds=7.5)),
        ('answered', dict(room=[1, 0], view='centre', image='a.jpg', room_type='clinic', confidence=0.9,
                          survivors=1, hazard='biological', objects=['medical_kit'], seconds=7.5)),
        ('trigger', dict(reason='room_entered', room=[1, 0], view='left')),
        ('no_image', dict(reason='room_entered', room=[1, 0], view='left', error=None))]
for k, f in recs:
    assert q.write(k, **f)
assert q.write('weird', obj=object())                  # not JSON-able: written with str()
lines = open(q.path).read().splitlines()
assert len(lines) == len(recs) + 1 and q.n == len(recs) + 1
assert all(json.loads(x)['kind'] for x in lines) and isinstance(json.loads(lines[0])['t'], float)
bad = run_files.JsonlLog(os.path.join(tmp, 'no_such_dir', 'x.jsonl'))
assert bad.write('trigger') is False and bad.error       # a bad path: False, no exception

# ---- the reader -------------------------------------------------------------------------------------------
reports = os.path.join(tmp, 'task_reports_V9.jsonl')
P = {'group_id': PIN, 'task_id': 'M01', 'task_type': 'object', 'scene_type': 'clinic', 'label': 'medical_kit',
     'pos': [1.02, 0.0], 'message': ''}
ACC = ('{"status":"accepted","group_id":"group06","task_id":"M01","mode":"practice",'
       '"evaluation":{"scene_type":true,"pos":true,"label":true},"score":10,"max_score":10}')
REJ = 'HTTP 422: {"status":"rejected","group_id":"group06","task_id":"M01","reason":"Invalid scene_type"}'
with open(reports, 'w') as f:
    for t, p, info, posted, reply in (
            (T0 + 30, dict(P, scene_type='kitchen', pos=[1.02, 0.0]), {'guess': 'no room seen'}, 'accepted',
             ACC.replace('"scene_type":true', '"scene_type":false').replace('"score":10', '"score":0')),
            (T0 + 40, P, {'finding': 'object_medical_kit@clinic'}, 'accepted', ACC),
            (T0 + 50, dict(P, scene_type='corridor'), {}, 'rejected', REJ),
            (T0 + 60, dict(P, task_id='M04', task_type='qr', scene_type='', label='', pos=None, message='Hi there'),
             {}, 'error', 'URLError: refused')):
        f.write(json.dumps({'t': t, 'payload': p, 'info': info, 'posted': posted, 'reply': reply}) + '\n')
    f.write('not json\n')
qs, bq = run_log.read_jsonl(q.path)
rs, br = run_log.read_jsonl(reports)
assert len(qs) == len(recs) + 1 and bq == 0 and len(rs) == 4 and br == 1
out = run_log.render(qs, rs, True, (bq, br), (q.path, reports))
text = '\n'.join(out)
assert PIN not in text and 'AB12' not in text, 'the pin must never be printed'
assert 'triggers 2 | photos 1 | no_image 1 | answered 1 | dropped 0' in text, text
assert 'sends to the VLM: down 1, ok 1; answer time 7.5-7.5 s' in text, text
assert 'NO_IMAGE' in text
m01 = [x for x in out if x.strip().startswith('M01:')][0]
assert '3 send(s)' in m01 and 'ACCEPTED' in m01 and 'medical_kit clinic' in m01, m01   # the accepted one counts
assert any('REJECTED' in x and 'Invalid scene_type' in x for x in out)
assert any('GUESS (no room seen)' in x and 'scene_type:NO' in x for x in out)
assert [x for x in out if x.strip().startswith('M04:')][0].endswith('NOTHING ACCEPTED')
assert 'TIMELINE' in text and 'query     room (1, 0) centre  try 1: down (timeout)' in text, text
tl = text.split('TIMELINE')[1]
assert tl.index('trigger') < tl.index('REPORT    M01')    # in time order (the reports came later)
assert '1 bad line(s)' in text

# paths: a run name -> the robot's ~ files; a fetched folder -> its files
assert run_log.paths_for('V9', home=tmp) == (q.path, reports)
fold = os.path.join(tmp, 'vision_V9')
os.makedirs(fold)
open(os.path.join(fold, 'vlm_queries.jsonl'), 'w').write(open(q.path).read())
open(os.path.join(fold, 'task_reports.jsonl'), 'w').write(open(reports).read())
assert run_log.paths_for(fold) == (os.path.join(fold, 'vlm_queries.jsonl'), os.path.join(fold, 'task_reports.jsonl'))
assert run_log.main([fold]) == 0 and run_log.main([os.path.join(tmp, 'nope')]) == 1
assert run_log.mask('x group06_AB12 y') == 'x group06_**** y'
print('all run log tests passed')
