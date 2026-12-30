"""Offline tests (no ROS) for the 21 Nov fixes of the vision run files and the node spin loop.

Run: python3 test/test_run_files.py   (or pytest)

- V50 / V52: per-run file names (run_files): ~/scene_log_<RUN>/, ~/findings_<RUN>.csv,
  ~/task_reports_<RUN>.jsonl; the old names without a run; an explicit path wins.
- V52: cv_findings' CSV is on disk after every finding (atomic rewrite), so a stop loses none.
- V50: the guarded spin loop goes on after a take_message RuntimeError.
- the depth image's on-demand window.
"""
import csv
import io
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lite3_course import findings as F, localise as L, prompts as P, run_files as RF  # noqa: E402
from lite3_course.spin_guard import spin_guarded  # noqa: E402

HOME = os.path.expanduser('~')


def test_per_run_names():
    assert RF.scene_dir('V53') == os.path.join(HOME, 'scene_log_V53')
    assert RF.task_reports('V53') == os.path.join(HOME, 'task_reports_V53.jsonl')
    assert RF.findings_csv('V53') == os.path.join(HOME, 'findings_V53.csv')
    # an old-style start (no run): the old names; cv_findings' CSV gets its start time
    assert RF.scene_dir('') == os.path.join(HOME, 'scene_log')
    assert RF.task_reports(None) == os.path.join(HOME, 'task_reports.jsonl')
    assert RF.findings_csv('', now=0.0).startswith(os.path.join(HOME, 'findings_cvf_'))
    assert RF.findings_csv('', now=0.0).endswith('.csv')
    # an explicit path wins (the tests' save_dir:=<tmp>/scene_log), ~ expanded
    assert RF.scene_dir('V53', '/tmp/x/scene_log') == '/tmp/x/scene_log'
    assert RF.task_reports('V53', '~/r.jsonl') == os.path.join(HOME, 'r.jsonl')
    assert RF.findings_csv('V53', '/tmp/f.csv') == '/tmp/f.csv'
    assert RF.run_name(' V53 ') == 'V53' and RF.run_name(53) == '53'
    for bad in ('V5;rm', '../V5', 'V 5', '*'):
        try:
            RF.scene_dir(bad)
        except ValueError:
            continue
        raise AssertionError(f'{bad!r} accepted')


def test_write_atomic_never_leaves_half_a_file():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'sub', 'f.csv')
        RF.write_atomic(p, 'old\n')                    # (makes the folder)
        assert open(p).read() == 'old\n'

        real_open = open

        def failing_open(path, *a, **k):              # the write dies half way (as a kill would)
            f = real_open(path, *a, **k)
            if path.endswith('.tmp'):
                f.write('half')
                f.close()
                raise OSError('disk gone')
            return f
        import builtins
        builtins.open = failing_open
        try:
            RF.write_atomic(p, 'new\n')
        except OSError:
            pass
        finally:
            builtins.open = real_open
        assert open(p).read() == 'old\n', 'the old file, not half of the new one'
        assert os.listdir(os.path.dirname(p)) == ['f.csv'], 'no temporary file left'


def _room_result(scene, stamp, view='centre', pose=(1.062, 0.991, -3.14), image='a.jpg'):
    trig = {'room': [0, 1], 'room_xy': [-0.036, 0.985], 'view': view, 'tile': [1, 1], 'frame': 'odom'}
    return {'reason': 'room_entered', 'ok': True, 'scene': P.check(scene), 'pose': list(pose),
            'trigger': trig, 'photo_stamp': stamp, 'image': image}


def _rows(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def test_findings_csv_is_written_on_every_finding():
    # 21 Nov V52: findings were logged, but the only CSV (bt_runner's, at the tree's end) never came:
    # the stop ended the tree first. cv_findings' own CSV is complete after each finding.
    with tempfile.TemporaryDirectory() as d:
        path = RF.findings_csv('V52', os.path.join(d, 'findings_V52.csv'))
        out = RF.FindingsCsv(path)
        ids = F.FindingIds()
        qr = F.from_qr({'text': 'My friend is in the market.', 'x_frac': 0.5, 'stamp': 77.0,
                        'trigger': {'room': [0, 1], 'room_xy': [-0.036, 0.985]}}, lambda *a: None, ids, None)
        out.add(qr)
        rows = _rows(path)
        assert [r['id'] for r in rows] == ['qr_My friend is in the market.'], rows
        assert tuple(rows[0]) == RF.CSV_FIELDS
        centre = {'room_type': 'market', 'room_evidence': ['shelves', 'food'], 'confidence': 0.99,
                  'survivors': [{'x_frac': 0.958, 'description': 'Printed photo of a person, "right" wall',
                                 'confidence': 0.99}],
                  'objects': [{'label': 'food', 'x_frac': 0.5, 'confidence': 0.95}]}
        for d_ in F.from_scene_result(_room_result(centre, 82.0), lambda *a: None, ids, None, photo_dir=d):
            out.add(d_)
        rows = {r['id']: r for r in _rows(path)}
        assert set(rows) == {'qr_My friend is in the market.', 'room_cell0_1', 'survivor_cell0_1',
                             'object_food@market'}, rows
        s = rows['survivor_cell0_1']
        assert s['label'] == 'Printed photo of a person, "right" wall', 'commas and quotes survive'
        assert s['kind'] == 'survivor' and s['position_known'] == '1' and s['reports'] == '1'
        assert 'cell=0,1' in s['evidence'] and s['photo'] == os.path.join(d, 'a.jpg')
        # seen again, less sure: counted, the more confident one kept
        again = dict(qr, confidence=0.5, stamp=90.0)
        out.add(again)
        r = {x['id']: x for x in _rows(path)}['qr_My friend is in the market.']
        assert r['reports'] == '2' and float(r['confidence']) == 1.0, r
        assert sorted(os.listdir(d)) == ['findings_V52.csv'], 'no temporary files left'


def test_findings_table_without_findings_has_the_header():
    text = RF.findings_table({}, {})
    assert next(csv.reader(io.StringIO(text))) == list(RF.CSV_FIELDS)


def test_guarded_spin_goes_on_after_a_bad_message():
    # 21 Nov V50: take_message raised RuntimeError inside rclpy.spin, and cv_findings ended
    calls, logs, sleeps = [], [], []
    plan = ['ok', RuntimeError('Unable to convert call argument to Python object'), 'ok',
            RuntimeError('sequence size exceeds remaining buffer'), 'ok']

    def spin_once():
        step = plan[len(calls)]
        calls.append(step)
        if isinstance(step, Exception):
            raise step
    n = spin_guarded(spin_once, lambda: len(calls) < len(plan), logs.append, name='cv_findings',
                     sleep=sleeps.append)
    assert n == 2 and len(calls) == 5, (n, calls)
    assert len(logs) == 2 and 'RuntimeError' in logs[0] and 'cv_findings' in logs[0], logs
    assert sleeps == [0.05, 0.05], 'a short pause after an error, none otherwise'


def test_guarded_spin_logs_a_storm_sparingly_and_stops_on_ctrl_c():
    logs, count = [], [0]

    def always_bad():
        count[0] += 1
        raise RuntimeError('bad')
    n = spin_guarded(always_bad, lambda: count[0] < 200, logs.append, sleep=lambda s: None)
    assert n == 200 and len(logs) == 5 + 4, len(logs)      # the first 5, then every 50th

    class Shutdown(Exception):
        pass
    for exc, passthrough in ((KeyboardInterrupt(), ()), (Shutdown(), (Shutdown,))):
        def spin_once(e=exc):
            raise e
        try:
            spin_guarded(spin_once, lambda: True, logs.append, passthrough=passthrough, sleep=lambda s: None)
        except (KeyboardInterrupt, Shutdown):
            continue
        raise AssertionError(f'{exc!r} did not end the loop')


def test_depth_window():
    w = L.Window(5.0)
    assert not w.wanted(0.0), 'nothing before the first trigger'
    w.touch(10.0)
    assert w.wanted(10.0) and w.wanted(15.0) and not w.wanted(15.1)
    w.touch(12.0)                                     # a second view's trigger: on until 17
    assert w.wanted(16.9) and not w.wanted(17.1)
    w.touch(11.0)                                     # (an older time never shortens it)
    assert w.wanted(16.9)


if __name__ == '__main__':
    n = 0
    for k, v in list(globals().items()):
        if k.startswith('test_') and callable(v):
            v()
            n += 1
    print(f'{n} tests passed')
