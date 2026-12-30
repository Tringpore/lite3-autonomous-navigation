"""Offline tests for findings (objects, scene_type), arena positions and the task_report builder.
Run: python3 test/test_report.py   (plain asserts, like test_localise.py; no ROS needed)"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lite3_course import arena, findings as F, report as R
from lite3_course.localise import Located

# ---- arena: the booklet's cell grid (1.02 m, centre = pos) -------------------------------------------
assert arena.pos_for(3.0, 2.1) == [3.06, 2.04]                  # cell (3, 2): the booklet's M01 example
assert arena.pos_for(0.2, -0.3) == [0.0, 0.0]                   # still the start cell
assert arena.pos_for(0.6, 0.0) == [1.02, 0.0]                   # past half a cell: the next one
assert arena.pos_for(-0.4, 0.0) == [0.0, 0.0] and arena.pos_for(-0.6, 0.0) == [-1.02, 0.0]
# start cell rotated 90 deg left in the map: map +y is arena forward
ax, ay = arena.to_arena(0.0, 2.0, (0.0, 0.0, math.pi / 2))
assert abs(ax - 2.0) < 1e-9 and abs(ay) < 1e-9
# start cell not at the map origin
assert arena.pos_for(5.0, 5.0, (2.0, 5.0, 0.0)) == [3.06, 0.0]

# ---- nudged: a wall point is moved towards the robot --------------------------------------------------
x, y = F.nudged(3.0, 0.0, (1.0, 0.0), 0.25)
assert abs(x - 2.75) < 1e-9 and y == 0.0
assert F.nudged(3.0, 0.0, (2.9, 0.0), 0.25) == (3.0, 0.0)       # robot closer than d: no overshoot
assert F.nudged(3.0, 0.0, None, 0.25) == (3.0, 0.0)

# ---- scene_type_of: today's real answers (15-16 Nov, toy market) --------------------------------------
test1 = {'room_type': 'market', 'room_evidence': ['market sign', 'produce display', 'shopping cart', 'bread display'],
         'confidence': 0.99, 'survivors': [], 'hazard': None, 'curtain': None,
         'objects': [{'label': 'food', 'x_frac': 0.49, 'confidence': 0.95}, {'label': 'food', 'x_frac': 0.68, 'confidence': 0.96},
                     {'label': 'food', 'x_frac': 0.67, 'confidence': 0.97}, {'label': 'food', 'x_frac': 0.85, 'confidence': 0.85}]}
test4 = {'room_type': 'market', 'room_evidence': ['shopping cart'], 'confidence': 0.7, 'survivors': [],
         'hazard': None, 'objects': [], 'curtain': None}
assert F.scene_type_of(test1) == 'market'
assert F.scene_type_of(test4) == 'market'                      # one prop at 0.7: named (22 Nov; it was
                                                                # the real toy market, refused at 0.8)
assert F.scene_type_of(dict(test4, confidence=0.5)) is None     # one prop, unsure: not reportable
assert F.scene_type_of(dict(test4, confidence=0.85)) == 'market'  # one prop but sure
assert F.scene_type_of(dict(test1, room_type='other')) is None
assert F.scene_type_of(dict(test1, room_type='corridor')) is None
assert F.scene_type_of(dict(test1, room_evidence=[])) is None   # no evidence at all
assert F.scene_of('scene_type=market | VLM: x') == 'market' and F.scene_of('VLM: x') is None

# ---- from_scene_result: one room, one food (not four), scene tagged -----------------------------------
loc = lambda xf, wt: Located(x=3.0 + (xf - 0.5), y=0.0, z=0.3, rng=2.0, sigma=0.1)
ids = F.FindingIds()
res = {'ok': True, 'photo_stamp': 100.0, 'pose': [1.0, 0.0, 0.0], 'image': 'a.jpg', 'scene': test1}
out = F.from_scene_result(res, loc, ids, None, '/log')
assert sorted(o['kind'] for o in out) == ['object', 'room'], out
obj = [o for o in out if o['kind'] == 'object'][0]
assert obj['label'] == 'food' and obj['id'] == 'object_food@market' and F.scene_of(obj['evidence']) == 'market'
assert obj['confidence'] == 0.97 and abs(obj['x'] - 3.17) < 1e-6      # the 0.67 box, floor props are not nudged
rm = [o for o in out if o['kind'] == 'room'][0]
assert rm['label'] == 'market' and rm['id'].startswith('room_')
assert F.from_scene_result(dict(res, scene=dict(test4, confidence=0.5)), loc, ids, None, '/log') == []  # nothing reportable

# a hazard on a wall: nudged 0.25 m towards the robot, id by label + scene
hz = dict(test1, hazard={'type': 'high_voltage', 'x_frac': 0.5, 'confidence': 0.99, 'description': 'sign'}, objects=[])
out = F.from_scene_result(dict(res, scene=hz), loc, F.FindingIds(), None, '/log')
h = [o for o in out if o['kind'] == 'hazard'][0]
assert h['id'] == 'hazard_high_voltage@market' and abs(h['x'] - 2.75) < 1e-6, h
# the same sign seen again merges (one id), and a hazard without an accepted scene carries no tag
i2 = F.FindingIds()
a = F.make_finding('hazard', 'flammable', 0.9, 1.0, 's', (0, 0), Located(2, 0, 0, 2, .1), ids=i2, scene_type='kitchen')
b = F.make_finding('hazard', 'flammable', 0.8, 2.0, 's', (0, 0), Located(2.4, 0, 0, 2, .1), ids=i2, scene_type='kitchen')
assert a['id'] == b['id'] == 'hazard_flammable@kitchen' and b['hits'] == 2
c = F.make_finding('hazard', 'flammable', 0.9, 3.0, 's', (0, 0), Located(2, 0, 0, 2, .1), ids=i2)
assert F.scene_of(c['evidence']) is None and c['id'] == 'hazard_flammable@any'
# QR: id by text, nudged like any wall item
q = F.from_qr({'text': 'My friend is in the market.', 'x_frac': 0.5, 'stamp': 5.0}, loc, F.FindingIds(), (1.0, 0.0))
assert q['id'] == 'qr_My friend is in the market.' and abs(q['x'] - 2.75) < 1e-6

# ---- build_all: the booklet's five example tasks ------------------------------------------------------
def fd(kind, label, x, y, conf, scene, stamp=1.0, known=True, fid=None):
    return {'id': fid or f'{kind}_{label}@{scene}', 'kind': kind, 'label': label, 'x': x, 'y': y,
            'position_known': known, 'position_sigma': 0.1, 'confidence': conf, 'stamp': stamp,
            'evidence': F.tag_scene('VLM: test', scene), 'photo': '', 'source': 'scene_node'}


finds = [fd('object', 'medical_kit', 3.0, 2.1, 0.9, 'clinic'),
         fd('object', 'food', 5.0, 0.0, 0.95, 'market'),
         fd('hazard', 'high_voltage', 4.1, 2.0, 0.99, 'kitchen'),
         fd('hazard', 'flammable', 1.0, 1.0, 0.99, 'kitchen'),
         fd('survivor', 'person on wall', 2.0, 3.1, 0.9, 'kitchen', fid='survivor_1'),
         fd('survivor', 'person on wall', 3.1, 3.0, 0.8, 'market', fid='survivor_2'),
         fd('survivor', 'person', 9.0, 9.0, 0.4, 'market', fid='survivor_3'),                # below min_conf
         fd('qr', 'My friend is in the market.', 2.1, 3.4, 1.0, None, fid='qr_a'),
         fd('qr', 'far away code', 8.0, 8.0, 1.0, None, fid='qr_b')]
finds[-1]['evidence'] = finds[-2]['evidence'] = 'decoded by OpenCV'
tasks = json.load(open(os.path.join(os.path.dirname(__file__), '..', 'config', 'tasks.example.json')))
got = {p['task_id']: (p, i) for p, i in R.build_all(tasks, finds, 'group01_A7K2')}
assert sorted(got) == ['M01', 'M02', 'M03', 'M04', 'M05'], sorted(got)
assert got['M01'][0] == {'group_id': 'group01_A7K2', 'task_id': 'M01', 'task_type': 'object', 'scene_type': 'clinic',
                         'label': 'medical_kit', 'pos': [3.06, 2.04], 'message': ''}
assert got['M02'][0]['label'] == 'high_voltage' and got['M02'][0]['pos'] == [4.08, 2.04]     # the booklet's M02
assert got['M03'][0]['pos'] == [2.04, 3.06] and got['M03'][0]['label'] == '' and got['M03'][0]['scene_type'] == 'kitchen'
assert got['M04'][0]['task_type'] == 'qr' and got['M04'][0]['pos'] is None
# 22 Nov: the example has M04 first and M03 'near' it (booklet: the QR is the first survivor's), so M04
# has no room of its own here; a qr report is scored on its message only
assert got['M04'][0]['message'] == 'My friend is in the market.'
assert got['M05'][0]['pos'] == [3.06, 3.06] and got['M05'][1]['finding'] == 'survivor_2'
assert all(not i['problems'] for _, i in got.values()), [i['problems'] for _, i in got.values()]
# a task without a usable finding is left out; so is a survivor in a room with no accepted scene type
assert R.build_all({'M09': {'task_type': 'hazard', 'label': 'chemical'}}, finds, 'group01_A7K2') == []
nosc = fd('survivor', 'p', 1.0, 1.0, 0.9, None)
assert R.build_all({'M03': {'task_type': 'survivor'}}, [nosc], 'group01_A7K2') == []

# ---- validate: what the server rejects -----------------------------------------------------------------
ok = got['M01'][0]
assert R.validate(ok) == []
assert R.validate(dict(ok, scene_type='corridor')) and R.validate(dict(ok, scene_type=''))
assert R.validate(dict(ok, label='high_voltage'))                   # a hazard word on an object task
assert R.validate(dict(ok, group_id='robot-pc')) and R.validate(dict(ok, pos=None)) and R.validate(dict(ok, task_type='x'))
assert R.validate(dict(got['M04'][0], message=' '))
assert R.validate(dict(got['M03'][0], label='person'))

# ---- guess_all: best guesses for tasks with no real report --------------------------------------------
def rf(kind, label, cell, conf, scene=None, fid=None):
    """A finding from a room photo: tagged with its room cell (and scene, when the VLM was sure)."""
    ev = (f'scene_type={scene} | ' if scene else '') + f'cell={cell[0]},{cell[1]} | VLM: test'
    return {'id': fid or f'{kind}_{label}_cell{cell[0]}_{cell[1]}', 'kind': kind, 'label': label,
            'x': cell[0] * 1.02, 'y': cell[1] * 1.02, 'position_known': True, 'position_sigma': 0.3,
            'confidence': conf, 'stamp': 1.0, 'evidence': ev, 'photo': '', 'source': 'scene_node'}


G = 'group01_A7K2'
guess = lambda tasks, finds, skip=(): {p['task_id']: (p, i) for p, i in R.guess_all(tasks, finds, G, skip)}
T = {'M01': {'task_type': 'object', 'label': 'medical_kit'},
     'M02': {'task_type': 'hazard', 'label': 'high_voltage', 'scene_type': 'kitchen'},
     'M03': {'task_type': 'survivor', 'scene_type': 'kitchen'},
     'M04': {'task_type': 'qr', 'near': 'M03'},
     'M05': {'task_type': 'survivor', 'exclude': ['M03']}}

# nothing seen at all: every task but the QR guessed at the default cell, scene from the task or the prior
g = guess(T, [])
assert sorted(g) == ['M01', 'M02', 'M03', 'M05'], sorted(g)               # no message: no QR guess
assert g['M01'][0] == {'group_id': G, 'task_id': 'M01', 'task_type': 'object', 'scene_type': 'clinic',
                       'label': 'medical_kit', 'pos': [1.02, 0.0], 'message': ''}, g['M01'][0]
assert g['M02'][0]['scene_type'] == 'kitchen' and g['M03'][0]['scene_type'] == 'kitchen'
assert all(i['guess'] == 'no room seen' and not i['problems'] for _, i in g.values())
assert R.guess_all(T, [], G, skip=['M01', 'M02', 'M03', 'M04', 'M05']) == []
assert 'M01' not in guess(T, [], skip=['M01'])                              # a real report is never guessed over

# a real finding at min_conf: no guess for that task
real = [rf('object', 'medical_kit', (2, 1), 0.9, 'clinic'), rf('room', 'clinic', (2, 1), 0.9, 'clinic')]
assert 'M01' not in guess(T, real)

# below min_conf but above the guess floor: that finding, as a guess
low = [rf('object', 'medical_kit', (2, 1), 0.4, 'clinic'), rf('room', 'clinic', (2, 1), 0.9, 'clinic')]
p, i = guess(T, low)['M01']
assert i['guess'] == 'low confidence finding' and p['pos'] == [2.04, 1.02] and p['scene_type'] == 'clinic'
# below the guess floor (0.2): ignored altogether
assert guess(T, [rf('object', 'medical_kit', (2, 1), 0.1, 'clinic')])['M01'][1]['guess'] == 'no room seen'

# the item seen, but in a room the VLM could not name: its cell, scene from the prior (medical_kit -> clinic)
p, i = guess(T, [rf('object', 'medical_kit', (1, 2), 0.9)])['M01']
assert i['guess'] == 'seen in an unnamed room' and p['pos'] == [1.02, 2.04] and p['scene_type'] == 'clinic', (p, i)

# no item: a room of the right scene; for a survivor with no scene in the task, the most confident room
rooms = [rf('room', 'clinic', (3, 2), 0.95, 'clinic'), rf('room', 'kitchen', (0, 2), 0.9, 'kitchen'),
         rf('room', 'market', (2, -1), 0.7, 'market')]
g = guess(T, rooms)
assert g['M01'][0]['pos'] == [3.06, 2.04] and g['M01'][1]['guess'] == 'room of that scene'
assert g['M02'][0]['pos'] == [0.0, 2.04] and g['M02'][0]['scene_type'] == 'kitchen'
assert g['M03'][0]['pos'] == [0.0, 2.04] and g['M03'][0]['scene_type'] == 'kitchen'
# M05 excludes M03: not the kitchen's cell; the most confident other room, with that room's scene
assert g['M05'][0]['pos'] == [3.06, 2.04] and g['M05'][0]['scene_type'] == 'clinic', g['M05']
# M05 excluding a REAL M03 report: avoids the real one's cell
withreal = rooms + [rf('survivor', 'person', (0, 2), 0.9, 'kitchen')]
g = guess(T, withreal, skip=['M03'])
assert 'M03' not in g and g['M05'][0]['pos'] != [0.0, 2.04]

# no room of that scene, but a room whose scene is unknown: that cell
g = guess(T, [rf('survivor', 'person', (2, 0), 0.3), rf('room', 'market', (2, -1), 0.9, 'market')])
assert g['M01'][0]['pos'] == [2.04, 0.0] and g['M01'][1]['guess'] == 'unnamed room' and g['M01'][0]['scene_type'] == 'clinic'
# a survivor seen (low) in that unnamed room: M03's guess uses it, scene from the task
assert g['M03'][0]['pos'] == [2.04, 0.0] and g['M03'][1]['guess'] == 'seen in an unnamed room'

# a QR task: guessed only from a QR finding (below min_conf), never invented
q = dict(rf('qr', 'Go to the clinic.', (1, 1), 0.5), evidence='decoded')
g = guess({'M04': {'task_type': 'qr'}}, [q])
assert g['M04'][0]['message'] == 'Go to the clinic.' and g['M04'][0]['pos'] is None
assert guess({'M04': {'task_type': 'qr'}}, []) == {}

# no label in an object / hazard task: the booklet's example label, valid
g = guess({'M01': {'task_type': 'object'}, 'M02': {'task_type': 'hazard'}}, [])
assert g['M01'][0]['label'] == 'medical_kit' and g['M02'][0]['label'] == 'high_voltage'
# a real finding whose payload is invalid (no label in the task, the finding's label not a booklet word)
# is never sent: the task is still guessed, and a low one with the same problem is not used as the guess
bad = [rf('object', 'torch', (2, 1), 0.9, 'clinic'), rf('room', 'clinic', (2, 1), 0.9, 'clinic')]
assert R.build_all({'M01': {'task_type': 'object'}}, bad, G)[0][1]['problems']
p, i = guess({'M01': {'task_type': 'object'}}, bad)['M01']
assert R.validate(p) == [] and p['label'] == 'medical_kit' and i['guess'] != 'low confidence finding', (p, i)
# every guess is a valid payload, whatever the findings (the fuzz covers garbage)
for finds_ in ([], low, rooms, withreal):
    for p, i in R.guess_all(T, finds_, G):
        assert R.validate(p) == [], (p, R.validate(p))

# ---- post: the server's verdict, and a failed network never raises --------------------------------------
import io
import urllib.error

class Resp:
    def __init__(self, body, status=200): self.body, self.status = body, status
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def read(self): return self.body.encode()

def reply(body, status=200):
    return R.post(ok, 'http://x/task_report', urlopen=lambda req, timeout: Resp(body, status))

ACC = '{"status": "accepted", "group_id": "group01", "task_id": "M01", "message": "Submission recorded"}'
REJ = '{"status": "rejected", "group_id": "group01", "task_id": "M01", "reason": "Invalid scene_type"}'
assert reply(ACC) == (R.ACCEPTED, ACC)
st, text = reply(REJ)                                    # HTTP 200 but rejected: not a success
assert st == R.REJECTED and R.reply_reason(text) == 'Invalid scene_type'
assert reply('{"status": "ok"}')[0] == R.ERROR           # anything but "accepted" is not proof it was recorded
assert reply('{"ok": true}')[0] == R.ERROR
assert reply('<html>busy</html>')[0] == R.ERROR
assert reply('')[0] == R.ERROR
assert reply('[1, 2]')[0] == R.ERROR                     # JSON, but not an object

def http_error(code, body):
    def f(req, timeout):
        raise urllib.error.HTTPError('http://x/task_report', code, 'x', {}, io.BytesIO(body.encode()))
    return R.post(ok, 'http://x/task_report', urlopen=f)

st, text = http_error(400, REJ)                          # a rejection sent as a 4xx
assert st == R.REJECTED and R.reply_reason(text) == 'Invalid scene_type', R.reply_reason(text)
# the real server (19 Nov, practice mode): a rejection is HTTP 422 with this body
REAL_REJ = '{"status":"rejected","group_id":"group06","task_id":"M01","reason":"Invalid scene_type"}'
st, text = http_error(422, REAL_REJ)
assert st == R.REJECTED and R.reply_reason(text) == 'Invalid scene_type', (st, text)
# ... and an acceptance carries the practice evaluation and score
REAL_ACC = ('{"status":"accepted","group_id":"group06","task_id":"M01","mode":"practice",'
            '"evaluation":{"scene_type":true,"pos":true,"label":true},"score":10,"max_score":10}')
assert reply(REAL_ACC) == (R.ACCEPTED, REAL_ACC)
assert R.reply_reason('HTTP 503: <html>') == 'HTTP 503: <html>'
assert http_error(422, '{"detail": "bad"}')[0] == R.REJECTED
assert http_error(429, '{"detail": "slow down"}')[0] == R.ERROR    # busy: try again
assert http_error(503, '{"detail": "down"}')[0] == R.ERROR
assert R.reply_reason('not json') == 'not json'

def boom(req, timeout): raise OSError('Connection refused')
st, text = R.post(ok, 'http://x/task_report', urlopen=boom)
assert st == R.ERROR and 'Connection refused' in text
print('all report / findings / arena tests passed')
