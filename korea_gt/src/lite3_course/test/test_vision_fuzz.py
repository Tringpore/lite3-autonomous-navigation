"""Odd inputs through the vision's pure code (no ROS): nothing raises, and nothing invalid is reported.

Run: python3 test/test_vision_fuzz.py [n]   (or pytest; n random cases per check, default 3000)

The VLM's answers are free text: wrong types, missing fields, out-of-range numbers, words outside the
booklet's vocabulary, fences and prose round the JSON. The triggers and results come over topics from
other nodes. And the tasks file is typed by hand on the day. For each, random cases (fixed seed):
- vlm.parse_result never raises, returns a dict or None;
- prompts.check never raises, always returns every field with its type, x_frac in 0..1, confidences
  in 0..1, words only from the vocabulary;
- findings.from_scene_result / from_qr never raise; every finding has a known kind, a finite position,
  confidence in 0..1;
- report.build_all never raises; every payload it marks valid passes validate(), pos is a cell centre,
  and the label / scene_type are booklet words.
"""
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lite3_course import arena, findings as F, prompts as P, report as R, vlm  # noqa: E402
from lite3_course.localise import Located  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 and __name__ == '__main__' else 3000
WORDS = (P.ROOM_TYPES + P.HAZARD_TYPES + P.OBJECT_LABELS
         + ['Cleaning Room', 'medical kit', 'HIGH-VOLTAGE', 'shop', '', ' kitchen ', 'Food', 'laser'])


def junk(r, depth=0):
    """A random JSON-able value."""
    k = r.randrange(9 if depth < 3 else 6)
    if k == 0:
        return None
    if k == 1:
        return r.choice([True, False])
    if k == 2:
        return r.choice([0, 1, -1, 2, 0.5, 1.5, -0.2, 1e9, float('nan'), float('inf')])
    if k == 3:
        return r.choice(WORDS)
    if k == 4:
        return ''.join(r.choice('ab {}[]",:x_0.9') for _ in range(r.randrange(12)))
    if k == 5:
        return r.choice(['0.3', '1', 'high', 'null'])
    if k in (6, 7):
        return [junk(r, depth + 1) for _ in range(r.randrange(4))]
    return {r.choice(['x_frac', 'confidence', 'label', 'type', 'description', 'room_type', 'z']):
            junk(r, depth + 1) for _ in range(r.randrange(5))}


def good_answer(r):
    """A well-formed answer (a room type with evidence, items with the booklet's words)."""
    return {'room_type': r.choice(P.SCENE_TYPES), 'room_evidence': r.sample(['a', 'b', 'c', 'd'], r.randrange(1, 4)),
            'confidence': r.choice([0.5, 0.7, 0.9, 1.0]),
            'survivors': [{'x_frac': r.random(), 'description': 'man', 'confidence': r.random()}
                          for _ in range(r.randrange(3))],
            'hazard': r.choice([None, {'type': r.choice(P.HAZARD_TYPES), 'x_frac': r.random(),
                                       'confidence': r.random()}]),
            'objects': [{'label': r.choice(P.OBJECT_LABELS), 'x_frac': r.random(), 'confidence': r.random()}
                        for _ in range(r.randrange(3))], 'qr_code_visible': False, 'curtain': None}


def scene_answer(r):
    """A VLM answer: half well-formed, half the right shape with random parts wrong."""
    if r.random() < 0.5:
        return good_answer(r)
    def item(keys):
        d = {k: r.choice([r.random(), junk(r)]) if k in ('x_frac', 'confidence') else
             r.choice([r.choice(WORDS), junk(r)]) for k in keys if r.random() < 0.9}
        return d if r.random() < 0.85 else junk(r)
    a = {'room_type': r.choice(WORDS + [junk(r)]),
         'room_evidence': r.choice([[r.choice(WORDS) for _ in range(r.randrange(4))], junk(r)]),
         'survivors': r.choice([[item(['x_frac', 'description', 'confidence'])
                                 for _ in range(r.randrange(3))], junk(r)]),
         'hazard': r.choice([None, item(['type', 'x_frac', 'description', 'confidence']), junk(r)]),
         'objects': r.choice([[item(['label', 'x_frac', 'confidence']) for _ in range(r.randrange(4))],
                              junk(r)]),
         'qr_code_visible': junk(r), 'curtain': r.choice([None, item(['x_frac', 'confidence'])]),
         'confidence': r.choice([r.random(), junk(r)])}
    for k in list(a):
        if r.random() < 0.1:
            del a[k]
    return a


def wrapped(r, a):
    """The answer as the model might write it."""
    try:
        t = json.dumps(a)
    except ValueError:
        t = str(a)
    return r.choice([t, f'```json\n{t}\n```', f'Here is the JSON: {t} Hope this helps.', t[:len(t) // 2],
                     '', 'I cannot see anything.', '{"room_type": "kitchen",}', '[1, 2, 3]', None, 42])


def check_clean(sc):
    assert set(sc) == {'room_type', 'room_evidence', 'survivors', 'hazard', 'objects',
                       'qr_code_visible', 'curtain', 'confidence', 'problems'}, sc
    assert sc['room_type'] is None or sc['room_type'] in P.ROOM_TYPES
    assert isinstance(sc['room_evidence'], list) and all(isinstance(e, str) for e in sc['room_evidence'])
    assert 0.0 <= sc['confidence'] <= 1.0 and isinstance(sc['qr_code_visible'], bool)
    for s in sc['survivors']:
        assert 0.0 <= s['x_frac'] <= 1.0 and (s['confidence'] is None or 0.0 <= s['confidence'] <= 1.0)
    if sc['hazard'] is not None:
        assert sc['hazard']['type'] in P.HAZARD_TYPES and 0.0 <= sc['hazard']['x_frac'] <= 1.0
    for o in sc['objects']:
        assert o['label'] in P.OBJECT_LABELS and 0.0 <= o['x_frac'] <= 1.0
    if sc['curtain'] is not None:
        assert 0.0 <= sc['curtain']['x_frac'] <= 1.0


def trigger(r):
    room = {'room': [r.randrange(-2, 5), r.randrange(-2, 5)], 'room_xy': [r.uniform(-2, 5), r.uniform(-2, 5)],
            'view': r.choice(['centre', 'left', 'right', None, junk(r)])}
    # 19 Nov V2: views, and the map pair (whole, half, junk) for the ray-in-room check
    mapped = dict(room, pose_map=r.choice([[r.uniform(-2, 5), r.uniform(-2, 5), r.uniform(-4, 4)], junk(r)]),
                  room_xy_map=r.choice([[r.uniform(-2, 5), r.uniform(-2, 5)], None, junk(r)]))
    return r.choice([{}, None, junk(r), room, room, mapped,
                     {'room': 'x', 'room_xy': [1, 2]}, {'room': [1, 2], 'room_xy': None}, {'room': [1]}])


def locate(r):
    def f(x_frac, t):
        return r.choice([None, Located(r.uniform(-3, 5), r.uniform(-3, 5), 0.5, 2.0, 0.2)])
    return f


def test_parse_result_never_raises():
    r = random.Random(1)
    for _ in range(N):
        v = vlm.parse_result(wrapped(r, scene_answer(r)))
        assert v is None or isinstance(v, dict)


def test_check_always_gives_a_clean_answer():
    r = random.Random(2)
    for _ in range(N):
        check_clean(P.check(r.choice([scene_answer(r), junk(r)])))


def _finds(r, n):
    ids, out = F.FindingIds(), []
    for _ in range(n):
        res = {'ok': r.random() < 0.9, 'scene': P.check(scene_answer(r)), 'trigger': trigger(r),
               'pose': r.choice([None, [r.uniform(-1, 4), r.uniform(-1, 4), r.uniform(-4, 4)],
                                 [1.0, 2.0, junk(r)]]),
               'photo_stamp': r.choice([r.uniform(0, 100), None]), 'image': r.choice(['', 'a.jpg', None])}
        K = r.choice([None, [[459.4, 0, 321.4], [0, 459.4, 240], [0, 0, 1]], [[0, 0, 0]], junk(r)])
        out += F.from_scene_result(res, locate(r), ids, r.choice([None, (0.5, 0.5)]),
                                   K_colour=K, colour_w=r.choice([None, 640, 0, junk(r)]))
        if r.random() < 0.3:
            q = F.from_qr({'text': r.choice(['A', 'B', 'go left']), 'x_frac': r.choice([0.3, None, 'x']),
                           'stamp': r.uniform(0, 100), 'trigger': trigger(r)},
                          locate(r), ids, r.choice([None, (1.0, 1.0)]))
            out += [q] if q else []
    return out


def test_findings_never_raise_and_stay_sane():
    r = random.Random(3)
    for _ in range(N // 10):
        for d in _finds(r, 6):
            assert d['kind'] in F.KINDS and math.isfinite(d['x']) and math.isfinite(d['y']), d
            assert 0.0 <= d['confidence'] <= 1.0 and isinstance(d['id'], str) and d['id'], d
            cell = F.cell_of(d['evidence'])
            if cell is not None:
                assert d['position_known'] and d['position_sigma'] == F.ROOM_SIGMA, d


def random_tasks(r):
    tasks = {}
    for k in range(r.randrange(7)):
        spec = {'task_type': r.choice(list(R.TASK_TYPES) + ['nonsense'])}
        if r.random() < 0.4:
            spec['label'] = r.choice(P.OBJECT_LABELS + P.HAZARD_TYPES + ['x'])
        if r.random() < 0.4:
            spec['scene_type'] = r.choice(P.SCENE_TYPES + ['shop'])
        if r.random() < 0.3:
            spec['near'] = f'M{r.randrange(7):02d}'
        if r.random() < 0.3:
            spec['exclude'] = [f'M{r.randrange(7):02d}']
        tasks[f'M{k:02d}'] = spec if r.random() < 0.95 else 'not a dict'
    return tasks


def test_reports_never_raise_and_only_valid_ones_are_sent():
    r = random.Random(4)
    cells = {round(i * arena.CELL, 2) for i in range(-20, 21)}
    for _ in range(N // 10):
        finds = {}
        for d in _finds(r, 8):              # as task_reporter: the most confident per id
            old = finds.get(d['id'])
            if old is None or (d['confidence'], d['stamp']) >= (old['confidence'], old['stamp']):
                finds[d['id']] = d
        for p, info in R.build_all(random_tasks(r), list(finds.values()), 'group06_AB12'):
            if info['problems']:
                continue                     # task_reporter logs these and never sends them
            assert R.validate(p) == [], p
            if p['task_type'] == 'qr':
                assert p['pos'] is None and p['message']
            else:
                assert p['scene_type'] in P.SCENE_TYPES, p
                assert all(v in cells for v in p['pos']), p
            if p['task_type'] in R.LABELS:
                assert p['label'] in R.LABELS[p['task_type']], p


def test_guesses_never_raise_never_replace_a_real_report_and_are_valid():
    r = random.Random(5)
    cells = {round(i * arena.CELL, 2) for i in range(-20, 21)}
    kinds = set()
    for _ in range(N // 10):
        finds = {}
        for d in _finds(r, 8):
            old = finds.get(d['id'])
            if old is None or (d['confidence'], d['stamp']) >= (old['confidence'], old['stamp']):
                finds[d['id']] = d
        tasks = random_tasks(r)
        fl = list(finds.values())
        real = {p['task_id'] for p, _ in R.build_all(tasks, fl, 'group06_AB12')}
        skip = set(r.sample(sorted(tasks), r.randrange(len(tasks) + 1))) if tasks else set()
        floor = r.choice([0.0, 0.2, 0.5, 0.6])
        default = r.choice([(1.02, 0.0), (0.0, 0.0), (-3.06, 2.04)])
        for p, info in R.guess_all(tasks, fl, 'group06_AB12', skip, guess_min_conf=floor, default_pos=default):
            tid = p['task_id']
            assert tid not in skip and tid not in real, (tid, skip, real)
            assert info['guess']
            kinds.add(info['guess'])
            if info['problems']:
                continue                     # the task file asked for a word off the list: logged, not sent
            assert R.validate(p) == [], p
            if p['task_type'] == 'qr':
                assert p['pos'] is None and p['message']
            else:
                assert p['scene_type'] in P.SCENE_TYPES, p
                assert all(v in cells for v in p['pos']), p
    assert {'no room seen', 'room of that scene'} <= kinds, kinds      # the fuzz reaches the main branches


if __name__ == '__main__':
    k = 0
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            k += 1
    print(f'{k} fuzz tests passed ({N} cases each)')
