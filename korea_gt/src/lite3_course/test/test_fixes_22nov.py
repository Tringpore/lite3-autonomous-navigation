"""The 22 Nov fixes (booklet v6.2 + the vision audit), one test each. No ROS: scene_node's worker
is run with stand-ins for rclpy and the message types."""
import os
import sys
import threading
import types

import cv2

from lite3_course import deep_qr, findings as F, prompts as P, report as R, scene_queue as Q

HERE = os.path.dirname(os.path.abspath(__file__))
GROUP = 'group06_TEST'


# ---- 1. booklet v6.2: eight room types --------------------------------------------------------------
def test_eight_scene_types_and_the_prompt_names_them():
    new = ['clothes_shop', 'fitness_centre', 'furniture_shop']
    assert len(P.SCENE_TYPES) == 8 and all(s in P.SCENE_TYPES for s in new)
    prompt = P.scene_prompt()
    assert all(f'"{s}"' in prompt for s in new) and 'dumbbells' in prompt
    p = {'group_id': GROUP, 'task_id': 'M03', 'task_type': 'survivor', 'scene_type': 'clothes_shop',
         'label': '', 'pos': [1.02, 2.04], 'message': ''}
    assert R.validate(p) == []
    sc = P.check({'room_type': 'fitness_centre', 'room_evidence': ['dumbbells'], 'confidence': 0.9})
    assert F.scene_type_of(sc) == 'fitness_centre'


# ---- 2. the worker survives any error (audit 3) -----------------------------------------------------
def _scene_node_module():
    """Import scene_node with stand-ins for rclpy and the message packages."""
    stub = {}
    for name in ('rclpy', 'rclpy.executors', 'rclpy.node', 'rclpy.qos', 'sensor_msgs', 'sensor_msgs.msg',
                 'std_msgs', 'std_msgs.msg'):
        stub[name] = sys.modules.get(name)
        sys.modules[name] = types.ModuleType(name)
    sys.modules['rclpy'].ok = lambda: True
    sys.modules['rclpy.executors'].ExternalShutdownException = type('E', (Exception,), {})
    sys.modules['rclpy.executors'].SingleThreadedExecutor = object
    sys.modules['rclpy.node'].Node = object
    sys.modules['rclpy.qos'].qos_profile_sensor_data = None
    sys.modules['sensor_msgs.msg'].CompressedImage = object
    sys.modules['std_msgs.msg'].String = object
    sys.modules.pop('lite3_course.scene_node', None)
    try:
        from lite3_course import scene_node
    finally:
        for name, mod in stub.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod
    return scene_node


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, m, **k):
        self.lines.append(('info', m))

    warn = error = info


def _fake_node(scene_node, answers, answered=None):
    """A SceneNode with only what work_once() uses; answers: what client.ask returns / raises, in turn."""
    n = scene_node.SceneNode.__new__(scene_node.SceneNode)
    n.lock, n.queue, n.mission, n.running = threading.Lock(), Q.SceneQueue(Q.Config(retry_s=0.0)), '', True
    n.log, n.published, n.got = _Log(), [], []
    n.get_logger = lambda: n.log
    n.flush_events = lambda: None
    n.publish = n.published.append
    n.qlog = types.SimpleNamespace(write=lambda *a, **k: None, path="")   # (the query log)
    seq = iter(answers)

    def ask(jpeg, prompt):
        a = next(seq)
        if isinstance(a, Exception):
            raise a
        return a

    n.client = types.SimpleNamespace(ask=ask)
    n.answered = answered or (lambda job, r: n.got.append((job.name, r['data']['room_type'])))
    return n


GOOD = {'ok': True, 'result': '{...}', 'data': {'room_type': 'kitchen'}}


def test_worker_carries_on_after_a_crash_and_a_prose_answer():
    sn = _scene_node_module()
    n = _fake_node(sn, [RuntimeError('cut-off reply'), {'ok': True, 'result': 'Sorry, I cannot help.', 'data': None},
                        {'ok': True, 'result': '{"x": 1}', 'data': {'x': 1}}, GOOD])
    n.queue.add(Q.Job(t=0.0, reason='room_entered', jpeg=b'', name='a', trigger={'view': 'centre'}), 0.0)
    for _ in range(4):
        n.work_once()
    assert n.got == [('a', 'kitchen')], (n.got, n.log.lines)       # the fourth try answered it
    outs = [m for lvl, m in n.log.lines if 'a: ' in m]
    assert any('down' in m for m in outs) and sum('retry' in m for m in outs) == 2, outs


def test_worker_retries_when_our_own_handling_of_an_answer_breaks():
    sn = _scene_node_module()
    calls = []

    def answered(job, r):
        calls.append(job.name)
        if len(calls) == 1:
            raise KeyError('survivors')
    n = _fake_node(sn, [GOOD, GOOD], answered)
    n.queue.add(Q.Job(t=0.0, reason='room_entered', jpeg=b'', name='b'), 0.0)
    n.work_once()
    n.work_once()
    assert calls == ['b', 'b'], calls


def test_worker_loop_never_ends_on_an_error():
    sn = _scene_node_module()
    n = _fake_node(sn, [])
    rounds = []

    def boom():
        rounds.append(1)
        if len(rounds) >= 3:
            n.running = False
        raise ValueError('bug')
    n.work_once = boom
    sn.time.sleep, saved = (lambda s: None), sn.time.sleep
    try:
        n.worker()
    finally:
        sn.time.sleep = saved
    assert len(rounds) == 3


# ---- 3. unreadable answers are retried; centre photos get more tries (audit 4) ----------------------
def test_unreadable_answer_is_retried_without_tripping_the_breaker():
    q = Q.SceneQueue(Q.Config(retry_s=1.0, max_tries=2, centre_extra_tries=3))
    side = Q.Job(t=0, reason='r', jpeg=b'', name='side', trigger={'view': 'left'})
    centre = Q.Job(t=0, reason='r', jpeg=b'', name='centre', trigger={'view': 'centre'})
    bad = Q.usable({'ok': True, 'result': 'Sorry', 'data': None})
    assert Q.classify(bad) == Q.RETRY
    for job in (side, centre):
        q.add(job, 0.0)
    t = 0.0
    while q.jobs:
        t += 100.0
        job = q.next_job(t)
        assert q.done(job, bad, t) == Q.RETRY
    assert q.state == 'closed' and q.down_run == 0
    assert {j.name: j.tries for j, _ in q.dropped} == {'side': 2, 'centre': 5}


# ---- 4. the tasks file is checked (audit 6, V61) -----------------------------------------------------
def test_tasks_file_words_fixed_and_wrong_task_types_flagged():
    raw = {'M01': {'task_type': 'Object', 'label': 'Medical Kit'},
           'M02': {'task_type': 'survivor', 'scene_type': 'Workshop'},
           'M03': {'task_type': 'survivor', 'near': 'm04'},
           'M04': {'task_type': 'qr'},
           'M05': {'task_type': 'survivor', 'exclude': 'M03', 'label': 'x'}}
    clean, probs = R.check_tasks(raw)
    assert clean['M01'] == {'task_type': 'object', 'label': 'medical_kit'}
    assert clean['M03'] == {'task_type': 'survivor', 'near': 'M04'}
    assert clean['M05'] == {'task_type': 'survivor', 'exclude': ['M03']}
    errors = [t for lvl, t in probs if lvl == 'error']
    assert any("M02" in t and "'hazard'" in t for t in errors), errors       # V61: M02 sent as a survivor
    assert any('M05' in t and 'no label' in t for t in errors), errors
    clean, probs = R.check_tasks({'M01': {'task_type': 'object', 'label': 'medicine'}})
    assert clean == {'M01': {'task_type': 'object'}} and probs[0][0] == 'error'   # still reports, any object
    assert R.check_tasks([1, 2])[0] == {}


def test_the_competition_tasks_example_is_clean():
    import json
    with open(os.path.join(HERE, '..', 'config', 'tasks.example.json')) as f:
        clean, probs = R.check_tasks(json.load(f))
    assert probs == [] and set(clean) == {'M01', 'M02', 'M03', 'M04', 'M05'}, probs
    assert 'scene_type' not in clean['M01'] and 'scene_type' not in clean['M02']


# ---- 6. a lost centre photo: the side views name the room (audit 2) ----------------------------------
ROOM = {'reason': 'room_entered', 'room': [2, 3], 'room_xy': [2.04, 3.06], 'tile': [1, 3], 'pose': [1.0, 3.0, 0.0]}


def _res(view, ok=True, room_type='market', conf=0.9, status=None):
    r = {'ok': ok, 'trigger': dict(ROOM, view=view), 'photo_stamp': 10.0, 'image': f'{view}.jpg'}
    if ok:
        r['scene'] = P.check({'room_type': room_type, 'room_evidence': ['shelves', 'produce'], 'confidence': conf})
    if status:
        r['status'] = status
    return r


def test_lost_centre_named_by_agreeing_side_views():
    cf = F.CentreFallback(F.FindingIds())
    assert cf.add(_res('left')) is None and cf.add(_res('right')) is None      # centre not lost (yet)
    room = cf.add(_res('centre', ok=False, status='dropped'))
    assert room['kind'] == 'room' and room['label'] == 'market' and F.cell_of(room['evidence']) == (2, 3)
    assert 0.6 <= room['confidence'] <= 0.9
    assert R.room_scenes([room]) == {(2, 3): 'market'}
    assert cf.add(_res('right')) is None                                       # only once


def test_answered_centre_is_never_overruled_and_disagreeing_sides_name_nothing():
    cf = F.CentreFallback(F.FindingIds())
    cf.add(_res('centre', room_type='other'))                                  # answered: not a room
    cf.add(_res('left'))
    assert cf.add(_res('centre', ok=False, status='dropped')) is None
    cf = F.CentreFallback(F.FindingIds())
    cf.add(_res('left', room_type='market'))
    cf.add(_res('right', room_type='kitchen'))
    assert cf.add(_res('centre', ok=False, status='dropped')) is None


# ---- 7. QR: a sentence beats a code, then the first read wins (audit 1) ------------------------------
def _qr(text, stamp, x=2.0):
    return {'id': f'qr_{text}', 'kind': 'qr', 'label': text, 'confidence': 1.0, 'stamp': stamp,
            'x': x, 'y': 3.0, 'position_known': True, 'evidence': 'cell=2,3 | QR'}


def test_qr_message_is_not_replaced_by_a_later_code():
    tasks = {'M04': {'task_type': 'qr'}}
    finds = [_qr('My friend is in the market.', 1.0), _qr('J', 2.0)]
    (p, _), = R.build_all(tasks, finds, GROUP)
    assert p['message'] == 'My friend is in the market.'
    finds = [_qr('J', 1.0), _qr('K', 2.0)]
    (p, _), = R.build_all(tasks, finds, GROUP)
    assert p['message'] == 'J'                                                 # the first read stays


# ---- the right-wall QR seen at a steep angle (21 Nov frames) ----------------------------------------
def test_deep_read_straightens_the_steep_right_wall_code():
    if deep_qr.zxingcpp is None:
        print('skip: no zxing-cpp')
        return
    for name in ('n21_body_right_J.jpg', 'n21_colour_right_J.jpg'):
        img = cv2.imread(os.path.join(HERE, 'data', 'qr', name))
        texts, tries, dt = deep_qr.deep_read(img)
        assert texts == ['J'], (name, texts, tries)
        assert dt < 8.0
