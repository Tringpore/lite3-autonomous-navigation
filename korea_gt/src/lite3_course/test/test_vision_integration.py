"""Offline tests for the 18 Nov integration with the tile stack (no ROS needed).

Run: python3 test/test_vision_integration.py   (or pytest)

- tile_executor's room photos name the room: everything found in one is placed at the room tile's
  centre and tagged with its cell; the report's pos is that cell's centre;
- the scene type is the room's (best 'room' finding in that cell), not only the one photo's;
- "near" / "exclude" work whatever the task ids' order;
- the model's spelling of the fixed words ("Cleaning room", "medical kit") is accepted;
- the VLM's x_frac (colour image) goes to the depth image through both cameras' intrinsics;
- 19 Nov V2: an item is in the room only if its ray (photo yaw + x_frac through the colour intrinsics)
  passes through the room's cell; the room type only from the centre view. The lab run's real results
  (test/data/v2_results: room (0, 2)'s left photo looked back into room (0, 1)) are replayed.
"""
import glob
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lite3_course import finding_markers as M, findings as F, localise as L, prompts as P, report as R  # noqa: E402

GROUP = 'group06_AB12'
# tiles_F3's first room photo (17 Nov): the robot on (1, 1), the room (0, 1) beside it.
TRIGGER = {'view': 'centre', 'room': [0, 1], 'tile': [1, 1], 'frame': 'odom',
           'room_pos': [0.0, 1.02], 'room_xy': [0.02, 0.95]}


def _result(scene, trigger=TRIGGER, stamp=100.0, image='a.jpg', pose=(0.954, 0.926, -3.11)):
    return {'reason': 'room_entered', 'ok': True, 'scene': P.check(scene),
            'pose': list(pose), 'trigger': trigger, 'photo_stamp': stamp, 'image': image}


def _never(*a):
    raise AssertionError('a room photo must not need depth')


def test_spelling_of_the_fixed_words():
    sc = P.check({'room_type': 'Cleaning room', 'room_evidence': ['mop', 'bucket'],
                  'hazard': {'type': 'High-Voltage', 'x_frac': 0.5, 'confidence': 0.9},
                  'objects': [{'label': 'Medical Kit', 'x_frac': 0.3, 'confidence': 0.8},
                              {'label': 'hand-tools', 'x_frac': 0.6}],
                  'confidence': 0.9})
    assert sc['room_type'] == 'cleaning_room', sc
    assert sc['hazard']['type'] == 'high_voltage', sc
    assert [o['label'] for o in sc['objects']] == ['medical_kit', 'hand_tools'], sc


def test_fields_that_are_not_lists_are_ignored():
    sc = P.check({'room_type': 'kitchen', 'survivors': 'none', 'objects': {'label': 'food'},
                  'room_evidence': 'stove'})
    assert sc['survivors'] == [] and sc['objects'] == [] and sc['room_evidence'] == []
    assert not any('survivor without' in p for p in sc['problems']), sc['problems']


def test_colour_x_frac_to_depth():
    kc = [[459.4, 0, 321.4], [0, 459.4, 240.0], [0, 0, 1]]      # tiles_F3 /camera/color/camera_info
    kd = [[188.1, 0, 158.5], [0, 188.1, 121.2], [0, 0, 1]]      # /camera/depth_relay/camera_info
    mid = L.colour_to_depth_frac(321.4 / 639, kc, 640, kd, 320)
    assert abs(mid - 158.5 / 319) < 1e-9, 'the optical axis is the same bearing'
    left = L.colour_to_depth_frac(0.0, kc, 640, kd, 320)
    assert abs(left - 0.084) < 0.002, left            # the colour image's edge, 34.9 deg: well inside
    right = L.colour_to_depth_frac(1.0, kc, 640, kd, 320)
    assert 0.90 < right < 0.92, right


def test_a_room_photo_places_everything_in_the_room():
    ids = F.FindingIds()
    out = F.from_scene_result(_result({
        'room_type': 'kitchen', 'room_evidence': ['stove', 'sink'], 'confidence': 0.9,
        'survivors': [{'x_frac': 0.1, 'description': 'photo of a man', 'confidence': 0.8}],
        'hazard': {'type': 'flammable', 'x_frac': 0.7, 'confidence': 0.85},
        'objects': [{'label': 'food', 'x_frac': 0.5, 'confidence': 0.9}]}), _never, ids, (5.0, 5.0))
    assert sorted(d['kind'] for d in out) == ['hazard', 'object', 'room', 'survivor'], out
    for d in out:
        assert (d['x'], d['y']) == (0.02, 0.95) and d['position_known'], d
        assert d['position_sigma'] == F.ROOM_SIGMA
        assert F.cell_of(d['evidence']) == (0, 1), d['evidence']
        assert F.scene_of(d['evidence']) == 'kitchen', d['evidence']
        assert d['evidence'].startswith('scene_type=kitchen | cell=0,1 | VLM: '), d['evidence']


def test_a_curtain_in_a_room_photo_is_not_put_in_the_room():
    from lite3_course.localise import Located
    out = F.from_scene_result(_result({'room_type': 'other', 'curtain': {'x_frac': 0.9, 'confidence': 0.8}}),
                              lambda *a: Located(1.6, 0.4, 0.5, 1.0, 0.1), F.FindingIds(), None)
    assert len(out) == 1 and out[0]['kind'] == 'curtain' and F.cell_of(out[0]['evidence']) is None, out
    assert abs(out[0]['x'] - 1.6) < 0.3 and out[0]['position_known']


def test_a_photo_without_a_room_still_uses_depth():
    from lite3_course.localise import Located
    calls = []

    def locate(xf, t):
        calls.append((xf, t))
        return Located(3.0, 0.0, 0.5, 2.0, 0.1)
    res = _result({'room_type': 'other', 'survivors': [
        {'x_frac': 0.4, 'description': 'a person', 'confidence': 0.9}]}, trigger={})
    res['pose'] = [1.0, 0.0, 0.0]                      # the robot when the photo was taken
    out = F.from_scene_result(res, locate, F.FindingIds(), (9.0, 9.0))
    assert calls == [(0.4, 100.0)] and len(out) == 1, (calls, out)
    assert out[0]['position_known'] and F.cell_of(out[0]['evidence']) is None
    assert abs(out[0]['x'] - 2.75) < 1e-9, 'a wall point, nudged 0.25 m towards the robot'


def test_a_qr_read_during_a_room_look_is_in_that_room():
    from lite3_course.localise import Located
    d = F.from_qr({'text': 'go to the clinic', 'x_frac': 0.3, 'stamp': 101.0, 'trigger': TRIGGER},
                  lambda *a: None, F.FindingIds(), (5.0, 5.0))
    assert d['kind'] == 'qr' and (d['x'], d['y']) == (0.02, 0.95), d
    assert F.cell_of(d['evidence']) == (0, 1)
    inside = F.from_qr({'text': 'J', 'x_frac': 0.7, 'stamp': 101.0, 'trigger': TRIGGER},
                       lambda *a: Located(0.43, 1.20, 0.5, 1.0, 0.07), F.FindingIds(), (0.9, 0.9))
    assert F.cell_of(inside['evidence']) == (0, 1), 'depth agrees: in the room'
    outside = F.from_qr({'text': 'K', 'x_frac': 0.1, 'stamp': 101.0, 'trigger': TRIGGER},
                        lambda *a: Located(1.9, 0.9, 0.5, 1.2, 0.07), F.FindingIds(), (0.9, 0.9))
    assert F.cell_of(outside['evidence']) is None and outside['x'] > 1.4, \
        'seen from the doorway but 1.9 m off the room centre: not in the room'
    d = F.from_qr({'text': 'x', 'x_frac': 0.3, 'stamp': 1.0}, lambda *a: None, F.FindingIds(), (5.0, 5.0))
    assert not d['position_known'] and (d['x'], d['y']) == (5.0, 5.0), 'no room, no depth: the robot'


def test_cell_tags():
    assert F.cell_of('scene_type=market | cell=-2,3 | VLM: x') == (-2, 3)
    assert F.cell_of('cell=0,1 | VLM: x') == (0, 1)
    assert F.cell_of('VLM: a cell=1,2 sign') is None, 'only a tag counts'
    assert F.cell_of(None) is None and F.room_of({'room': [1]}) is None
    assert F.room_of({'room': [1, 2], 'room_xy': [1.0, 2.0], 'room_xy_map': [1.5, 2.5]}) == \
        ((1, 2), (1.5, 2.5)), 'the map frame one first (FAST-LIO restarted)'


def _finds(*results):
    ids, out = F.FindingIds(), {}
    for r in results:
        for d in F.from_scene_result(r, _never, ids, None):
            old = out.get(d['id'])
            if old is None or (d['confidence'], d['stamp']) >= (old['confidence'], old['stamp']):
                out[d['id']] = d                       # as task_reporter.on_finding
    return list(out.values())


def test_the_room_scene_reaches_a_survivor_seen_in_another_photo():
    # The centre view names the room (2 objects); the left view sees the survivor and one object only.
    centre = _result({'room_type': 'clinic', 'room_evidence': ['bed', 'drip stand'], 'confidence': 0.9})
    left = _result({'room_type': 'clinic', 'room_evidence': ['bed'], 'confidence': 0.5,
                    'survivors': [{'x_frac': 0.2, 'description': 'man', 'confidence': 0.9}]}, stamp=105.0)
    finds = _finds(centre, left)
    surv = [f for f in finds if f['kind'] == 'survivor']
    assert surv and F.scene_of(surv[0]['evidence']) is None, 'its own photo had no scene'
    out = R.build_all({'M03': {'task_type': 'survivor', 'scene_type': 'clinic'}}, finds, GROUP)
    assert len(out) == 1, out
    p, info = out[0]
    assert p == {'group_id': GROUP, 'task_id': 'M03', 'task_type': 'survivor', 'scene_type': 'clinic',
                 'label': '', 'pos': [0.0, 1.02], 'message': ''}, p
    assert info['problems'] == []


def test_pos_is_the_room_cell_even_far_from_the_start():
    trig = dict(TRIGGER, room=[3, 2], room_xy=[2.83, 1.91])      # the grid fitted 7 cm short
    # (19 Nov: the robot on (3, 1) facing the room (+y), so the food's ray passes through it)
    finds = _finds(_result({'room_type': 'market', 'room_evidence': ['cart', 'shelf'], 'confidence': 0.9,
                            'objects': [{'label': 'food', 'x_frac': 0.5, 'confidence': 0.9}]}, trig,
                           pose=(2.83, 0.95, math.pi / 2)))
    out = R.build_all({'M01': {'task_type': 'object', 'label': 'food'}}, finds, GROUP)
    assert out and out[0][0]['pos'] == [3.06, 2.04], out


def test_near_and_exclude_whatever_the_task_ids():
    a = dict(TRIGGER, room=[0, 1], room_xy=[0.0, 1.0])
    b = dict(TRIGGER, room=[2, 1], room_xy=[2.0, 1.0])
    kitchen = {'room_type': 'kitchen', 'room_evidence': ['stove', 'sink'], 'confidence': 0.9,
               'survivors': [{'x_frac': 0.5, 'description': 'man', 'confidence': 0.95}]}
    market = {'room_type': 'market', 'room_evidence': ['cart', 'shelf'], 'confidence': 0.9,
              'survivors': [{'x_frac': 0.5, 'description': 'woman', 'confidence': 0.7}]}
    # (19 Nov: room b photographed from (1, 1) facing it (+x), not from a pose that has it behind)
    finds = _finds(_result(kitchen, a, 100.0), _result(market, b, 110.0, pose=(1.0, 1.0, 0.0)))
    ids = F.FindingIds()
    finds += [F.from_qr({'text': 'QR in the market', 'x_frac': 0.5, 'stamp': 111.0, 'trigger': b},
                        lambda *a: None, ids, None),
              F.from_qr({'text': 'QR in the kitchen', 'x_frac': 0.5, 'stamp': 101.0, 'trigger': a},
                        lambda *a: None, ids, None)]
    tasks = {'A1': {'task_type': 'qr', 'near': 'Z9'},                 # sorts before the task it names
             'B1': {'task_type': 'survivor', 'exclude': ['Z9']},
             'Z9': {'task_type': 'survivor', 'scene_type': 'kitchen'}}
    assert R.task_order(tasks) == ['Z9', 'A1', 'B1'], R.task_order(tasks)
    got = {p['task_id']: p for p, info in R.build_all(tasks, finds, GROUP)}
    assert got['Z9']['pos'] == [0.0, 1.02] and got['Z9']['scene_type'] == 'kitchen', got
    assert got['A1']['message'] == 'QR in the kitchen' and got['A1']['pos'] is None, got['A1']
    assert got['A1']['scene_type'] == 'kitchen'
    assert got['B1']['pos'] == [2.04, 1.02] and got['B1']['scene_type'] == 'market', got['B1']
    for p in got.values():
        assert R.validate(p) == [], (p, R.validate(p))


def test_a_sighting_outside_the_room_keeps_its_own_id():
    from lite3_course.localise import Located
    ids = F.FindingIds()
    inside = F.from_scene_result(_result({'room_type': 'other', 'survivors': [
        {'x_frac': 0.3, 'description': 'man', 'confidence': 0.9}]}), _never, ids, None)
    res = _result({'room_type': 'corridor', 'survivors': [
        {'x_frac': 0.5, 'description': 'person', 'confidence': 0.9}]}, trigger={}, stamp=130.0)
    outside = F.from_scene_result(res, lambda *a: Located(0.21, 0.83, 0.4, 1.5, 0.1), ids, None)
    assert inside[0]['id'] == 'survivor_cell0_1' and outside[0]['id'] == 'survivor_1', (inside, outside)


def test_rviz_markers_for_a_room_and_a_stray_finding():
    finds = F.from_scene_result(_result({
        'room_type': 'kitchen', 'room_evidence': ['stove', 'sink'], 'confidence': 0.9,
        'survivors': [{'x_frac': 0.1, 'description': 'man', 'confidence': 0.8}],
        'hazard': {'type': 'flammable', 'x_frac': 0.7, 'confidence': 0.85},
        'objects': [{'label': 'food', 'x_frac': 0.5, 'confidence': 0.9}]}), _never, F.FindingIds(), None)
    finds.append({'id': 'qr_x', 'kind': 'qr', 'label': 'a very long clue text that goes on and on',
                  'x': 3.0, 'y': 0.0, 'confidence': 1.0, 'position_known': False})
    specs = M.layout(finds)
    assert len(specs) == 2 * len(finds), specs
    room = [s for s in specs if s['ns'] == 'room']
    assert [s['shape'] for s in room] == ['cube', 'text'] and room[1]['text'] == 'kitchen'
    assert (room[0]['x'], room[0]['y']) == (0.02, 0.95), 'the square on the room centre'
    balls = [s for s in specs if s['shape'] == 'sphere']
    in_room = [b for b in balls if b['ns'] != 'qr']
    assert {b['ns'] for b in in_room} == {'survivor', 'hazard', 'object'}
    for a in in_room:                                  # spread round the centre, apart
        assert abs(((a['x'] - 0.02) ** 2 + (a['y'] - 0.95) ** 2) ** 0.5 - M.SPREAD) < 1e-9
        for b in in_room:
            if a is not b:
                assert ((a['x'] - b['x']) ** 2 + (a['y'] - b['y']) ** 2) ** 0.5 > 2 * M.BALL
    qr = [s for s in specs if s['ns'] == 'qr']
    assert (qr[0]['x'], qr[0]['y']) == (3.0, 0.0) and qr[0]['rgba'][3] < 0.5, 'alone: not moved; unknown: faint'
    assert qr[1]['text'].startswith('QR: a very long') and qr[1]['text'].endswith('... ?'), qr[1]['text']
    texts = {s['text'] for s in specs if s['shape'] == 'text'}
    assert {'survivor 0.80', 'flammable 0.85', 'food 0.90'} <= texts, texts
    assert M.layout([]) == []


def test_task_order_survives_a_cycle_and_bad_specs():
    tasks = {'A': {'task_type': 'qr', 'near': 'B'}, 'B': {'task_type': 'qr', 'near': 'A'},
             'C': 'not a dict', 'D': {'task_type': 'survivor', 'near': 'D'}}
    order = R.task_order(tasks)
    assert sorted(order) == ['A', 'B', 'C', 'D'], order
    assert R.build_all(tasks, [], GROUP) == []


# ---- 19 Nov V2: in the room only along a ray through its cell ---------------------------------------
KC = [[459.4, 0, 321.4], [0, 459.4, 240.0], [0, 0, 1]]          # the robot's /camera/color/camera_info
V2 = os.path.join(os.path.dirname(__file__), 'data', 'v2_results')


def _xfrac_for(angle_off):
    """The x_frac seen angle_off rad left of the optical axis (the robot's colour intrinsics)."""
    return (321.4 - 459.4 * math.tan(angle_off)) / 639


def test_bearing_and_the_ray_rule():
    assert abs(F.bearing(0.0, 321.4 / 639) - 0.0) < 1e-12, 'the optical axis'
    assert F.bearing(0.0, 0.0) > 0.6 > -0.6 > F.bearing(0.0, 1.0), 'left edge: a larger angle (69.7 deg wide)'
    assert F.colour_intrinsics() == (459.4, 321.4, 640) == F.colour_intrinsics(None, 640)
    assert F.colour_intrinsics([[500.0, 0, 300.0], [0, 500, 200], [0, 0, 1]], 600) == (500.0, 300.0, 600)
    assert F.colour_intrinsics([[0.0, 0, 0], [0, 0, 0], [0, 0, 1]], 640) == (459.4, 321.4, 640), 'K all zero'
    view = ((1.0, 1.0, math.pi), (0.0, 1.0))         # from (1, 1) facing the room (0, 1) at -x
    assert F.seen_in_room(view, 0.5) is True, 'straight ahead'
    assert F.seen_in_room(view, _xfrac_for(math.radians(30))) is True, 'to its side wall (0.49 m off at 0.98 m)'
    back = ((1.6, 1.0, math.pi), (0.0, 1.0))         # 0.6 m further back
    assert F.seen_in_room(back, 0.0) is False, '34.9 deg left: passes beside the room (0.71 m off at 1.0 m)'
    assert F.seen_in_room(back, 1.0) is False and F.seen_in_room(back, 0.3) is True
    # the wall margin: a ray past the room's near corner (0.51, 1.51), 2 cm beyond it
    side = ((1.0, 1.0, 2.6), (0.0, 1.0))              # turned a little right of the corner
    graze = math.atan2(0.53, -0.49) - 2.6             # through (0.51, 1.53)
    assert F.seen_in_room(side, _xfrac_for(graze)) is True, 'within ROOM_MARGIN of the wall'
    assert F.seen_in_room(side, _xfrac_for(graze), half=F.ROOM_HALF) is False, '... and without it, not'
    assert F.seen_in_room(side, _xfrac_for(math.atan2(0.70, -0.49) - 2.6)) is False, '0.19 m past it: not'
    far = ((6.0, 1.0, math.pi), (0.0, 1.0))           # 5.5 m to the cell: beyond ROOM_RANGE
    assert F.seen_in_room(far, 0.5) is False and F.seen_in_room(far, 0.5, max_range=6.0) is True
    behind = ((1.0, 1.0, 0.0), (0.0, 1.0))
    assert F.seen_in_room(behind, 0.5) is False, 'the room behind the camera'
    inside = ((0.1, 1.1, 0.0), (0.0, 1.0))
    assert F.seen_in_room(inside, 0.5) is True, 'from inside the cell'
    assert F.seen_in_room(None, 0.5) is None and F.seen_in_room(view, None) is None
    assert F.seen_in_room(view, 'x') is None and F.seen_in_room(view, 1.5) is None


def test_the_view_frame_map_when_both_are_given():
    trig = dict(TRIGGER, room_xy=[0.0, 1.0], pose_map=[5.0, 5.0, 0.0], room_xy_map=[6.0, 5.0])
    res = _result({}, trig, pose=(1.0, 1.0, math.pi))
    assert F.photo_view(res) == ((5.0, 5.0, 0.0), (6.0, 5.0)), 'map: pose_map with room_xy_map'
    assert F.photo_view(dict(res, trigger=dict(TRIGGER, room_xy=[0.0, 1.0], room_xy_map=[6.0, 5.0]))) == \
        ((1.0, 1.0, math.pi), (0.0, 1.0)), 'no pose_map: the odom pair, never one of each'
    assert F.photo_view(dict(res, trigger={})) is None
    assert F.photo_view(dict(res, pose=None)) == ((5.0, 5.0, 0.0), (6.0, 5.0)), 'the map pair needs no odom pose'
    assert F.photo_view(dict(res, pose=None, trigger=TRIGGER)) is None
    # a survivor straight ahead: in the room in the map frame (room 1 m ahead there); with the odom pose
    # mixed with the map room centre it would be 5 m off
    sc = {'room_type': 'kitchen', 'room_evidence': ['stove', 'sink'], 'confidence': 0.9,
          'survivors': [{'x_frac': 0.5, 'description': 'man', 'confidence': 0.9}]}
    out = F.from_scene_result(_result(sc, trig, pose=(1.0, 1.0, math.pi)), _never, F.FindingIds(), None)
    surv = [d for d in out if d['kind'] == 'survivor']
    assert surv and F.cell_of(surv[0]['evidence']) == (0, 1) and (surv[0]['x'], surv[0]['y']) == (6.0, 5.0), out
    bad = dict(trig, pose_map=[5.0, 5.0, math.pi])    # map pose facing away from the map room centre
    out = F.from_scene_result(_result(sc, bad, pose=(1.0, 1.0, math.pi)), lambda *a: None, F.FindingIds(), None)
    surv = [d for d in out if d['kind'] == 'survivor']
    assert surv and F.cell_of(surv[0]['evidence']) is None and not surv[0]['position_known'], out


def test_room_photo_items_outside_the_room_use_depth():
    from lite3_course.localise import Located
    calls = []

    def locate(xf, t):
        calls.append(xf)
        return Located(2.0, -0.5, 0.4, 1.5, 0.1)
    sc = {'room_type': 'kitchen', 'room_evidence': ['stove', 'sink'], 'confidence': 0.9,
          'survivors': [{'x_frac': 0.5, 'description': 'in', 'confidence': 0.9},
                        {'x_frac': 0.02, 'description': 'out', 'confidence': 0.8}],
          'objects': [{'label': 'food', 'x_frac': 0.5, 'confidence': 0.7},
                      {'label': 'food', 'x_frac': 0.98, 'confidence': 0.95}]}
    out = F.from_scene_result(_result(sc, dict(TRIGGER, room_xy=[0.0, 1.0]), pose=(1.6, 1.0, math.pi)),
                              locate, F.FindingIds(), None)
    got = {(d['kind'], d['label']): d for d in out}
    assert F.cell_of(got[('survivor', 'in')]['evidence']) == (0, 1)
    o = got[('survivor', 'out')]
    assert F.cell_of(o['evidence']) is None and F.scene_of(o['evidence']) is None and o['position_known'], o
    foods = [d for d in out if d['kind'] == 'object']
    assert len(foods) == 2, 'one food in the room, one outside (not only the most confident)'
    assert {F.cell_of(d['evidence']) for d in foods} == {(0, 1), None}
    assert sorted(calls) == [0.02, 0.98], 'depth only for what is outside the room'
    assert F.scene_of(got[('room', 'kitchen')]['evidence']) == 'kitchen'


def test_only_the_centre_view_names_the_room():
    sc = {'room_type': 'market', 'room_evidence': ['cart', 'shelf'], 'confidence': 0.95,
          'survivors': [{'x_frac': 0.5, 'description': 'man', 'confidence': 0.9}],
          'objects': [{'label': 'food', 'x_frac': 0.5, 'confidence': 0.9}]}
    trig = dict(TRIGGER, room_xy=[0.0, 1.0])
    for view in ('left', 'right'):
        out = F.from_scene_result(_result(sc, dict(trig, view=view), pose=(1.0, 1.0, math.pi)), _never,
                                  F.FindingIds(), None)
        assert sorted(d['kind'] for d in out) == ['object', 'survivor'], (view, out)
        for d in out:
            assert F.cell_of(d['evidence']) == (0, 1) and F.scene_of(d['evidence']) is None, d
        assert [d['id'] for d in out if d['kind'] == 'object'] == ['object_food@cell0_1']
    out = F.from_scene_result(_result(sc, trig, pose=(1.0, 1.0, math.pi)), _never, F.FindingIds(), None)
    assert sorted(d['kind'] for d in out) == ['object', 'room', 'survivor'], out
    assert all(F.scene_of(d['evidence']) == 'market' for d in out)
    # a room photo without a view (one photo of the room): as the centre view
    no_view = {k: v for k, v in trig.items() if k != 'view'}
    out = F.from_scene_result(_result(sc, no_view, pose=(1.0, 1.0, math.pi)), _never, F.FindingIds(), None)
    assert 'room' in {d['kind'] for d in out}
    # no pose at all: the centre view keeps everything in the room (cannot check), a side view nothing
    res = dict(_result(sc, trig), pose=None)
    assert all(F.cell_of(d['evidence']) == (0, 1)
               for d in F.from_scene_result(res, _never, F.FindingIds(), None))
    res = dict(_result(sc, dict(trig, view='left')), pose=None)
    assert F.from_scene_result(res, lambda *a: None, F.FindingIds(), None) == [], 'no pose, no depth: skipped'


def _v2(intr=(KC, 640)):
    """The lab run V2's six room photos (scene_node's saved /scene/result) -> {id: best finding}, all."""
    ids, best, allf = F.FindingIds(), {}, []
    for path in sorted(glob.glob(os.path.join(V2, '*_room_entered_*.json'))):
        with open(path) as f:
            res = json.load(f)
        for d in F.from_scene_result(res, lambda *a: None, ids, None, K_colour=intr[0], colour_w=intr[1]):
            d['file'] = os.path.basename(path)
            allf.append(d)
            old = best.get(d['id'])
            if old is None or (d['confidence'], d['stamp']) >= (old['confidence'], old['stamp']):
                best[d['id']] = d                      # as task_reporter.on_finding
    return best, allf


def test_v2_room_0_2s_left_photo_files_nothing_in_room_0_2():
    assert len(glob.glob(os.path.join(V2, '*.json'))) == 6
    for intr in ((KC, 640), (None, None)):            # camera_info, or the defaults before it arrives
        best, allf = _v2(intr)
        left = [d for d in allf if d['file'].startswith('014355_006')]
        assert left and all(F.cell_of(d['evidence']) is None for d in left), left
        assert not any(d['kind'] == 'room' for d in left), 'a side view names no room'
        assert not any(F.cell_of(d['evidence']) == (0, 2) for d in allf), [d['id'] for d in allf]
        assert not any(F.scene_of(d['evidence']) for d in left), 'and tags no scene of its own'
        # room (0, 1) keeps its market, its survivors and its food
        rooms = R.room_scenes(list(best.values()))
        assert rooms == {(0, 1): 'market'}, rooms
        in01 = {d['kind'] for d in best.values() if F.cell_of(d['evidence']) == (0, 1)}
        assert {'room', 'survivor', 'object'} <= in01, in01
        assert any(d['kind'] == 'object' and d['label'] == 'food' and F.cell_of(d['evidence']) == (0, 1)
                   for d in best.values())
        # room (0, 1)'s own left photo: the poster at x_frac 0.325 is beyond the room, the one at 0.85 in it
        own = {d['label']: F.cell_of(d['evidence']) for d in allf if d['file'].startswith('014304_003')
               and d['kind'] == 'survivor'}
        assert own == {'printed photo of a woman': None, 'person in a printed photo on the panel': (0, 1)}, own
        tasks = {'M01': {'task_type': 'survivor', 'scene_type': 'market'},
                 'M02': {'task_type': 'object', 'label': 'food', 'scene_type': 'market'}}
        got = {p['task_id']: (p, info) for p, info in R.build_all(tasks, list(best.values()), GROUP)}
        assert got['M01'][0]['pos'] == [0.0, 1.02] and got['M01'][1]['problems'] == [], got['M01']
        assert got['M02'][0]['pos'] == [0.0, 1.02] and got['M02'][1]['problems'] == [], got['M02']
        specs = M.layout(list(best.values()))          # the RViz markers still draw all of it
        assert len(specs) == 2 * len(best)
        # 22 Nov, booklet v6.2 FAQ 7: at most one survivor per scene cell, so room (0, 1)'s two posters
        # are one survivor finding (21 Nov they were split by wall spot into two)
        people = sorted(d['id'] for d in best.values() if d['kind'] == 'survivor' and F.cell_of(d['evidence']))
        assert people == ['survivor_cell0_1'], people


# ---- 21 Nov V52: two posters in one room. 22 Nov: one survivor per cell (booklet v6.2 FAQ 7) -------
V52_ROOM = dict(TRIGGER, room=[0, 1], room_xy=[-0.036, 0.985], tile=[1, 1])
V52_MARKET = {'room_type': 'market', 'room_evidence': ['shelves', 'food stalls'], 'confidence': 0.99}


def _v52():
    """V52's room look (scene_log/0637*_room_entered_*.json): poses, x_frac and words as logged."""
    centre = _result(dict(V52_MARKET, survivors=[
        {'x_frac': 0.958, 'description': 'Printed photo of a person on the right wall', 'confidence': 0.99}]),
        dict(V52_ROOM, view='centre'), 1795243072.0, pose=(1.062, 0.991, -3.14))
    left = _result({'room_type': 'market', 'room_evidence': ['food'], 'confidence': 0.9, 'survivors': [
        {'x_frac': 0.375, 'description': 'printed photo of a seated person', 'confidence': 0.99}]},
        dict(V52_ROOM, view='left'), 1795243078.0, pose=(0.957, 1.044, -2.613))
    right = _result({'room_type': 'market', 'room_evidence': ['food'], 'confidence': 0.9, 'survivors': [
        {'x_frac': 0.469, 'description': 'photo of a person on the wall', 'confidence': 0.99}]},
        dict(V52_ROOM, view='right'), 1795243085.0, pose=(0.915, 0.997, 2.615))
    return centre, left, right


def test_v52_two_posters_in_one_room_are_one_survivor():
    centre, left, right = _v52()
    for intr in ((KC, 640), ([[461.6, 0, 320.0], [0, 461.6, 240.0], [0, 0, 1]], 640), (None, None)):
        ids, got = F.FindingIds(), []
        for res in (centre, left, right):
            got += [(d['id'], d['label']) for d in F.from_scene_result(res, _never, ids, None, K_colour=intr[0],
                                                                       colour_w=intr[1])
                    if d['kind'] == 'survivor']
        assert got == [('survivor_cell0_1', 'Printed photo of a person on the right wall'),
                       ('survivor_cell0_1', 'printed photo of a seated person'),
                       ('survivor_cell0_1', 'photo of a person on the wall')], (intr, got)
    # the right view's person is the centre view's (0.30 m apart on the +y wall), the seated one 1.02 m
    a = F.wall_spot(F.photo_view(centre), 0.958)
    b = F.wall_spot(F.photo_view(right), 0.469)
    c = F.wall_spot(F.photo_view(left), 0.375)
    assert math.hypot(a[0] - b[0], a[1] - b[1]) < 0.35 and math.hypot(a[0] - c[0], a[1] - c[1]) > 1.0, (a, b, c)
    # one survivor reaches the scoring; the second survivor task (exclude the first) finds no other
    # person in this cell, so it can never report the same cell twice
    finds = _finds(centre, left, right)
    tasks = {'M03': {'task_type': 'survivor', 'scene_type': 'market'},
             'M05': {'task_type': 'survivor', 'scene_type': 'market', 'exclude': ['M03']}}
    out = {p['task_id']: (p, info) for p, info in R.build_all(tasks, finds, GROUP)}
    assert set(out) == {'M03'} and out['M03'][1]['finding'] == 'survivor_cell0_1', out
    p, info = out['M03']
    assert p['pos'] == [0.0, 1.02] and p['scene_type'] == 'market' and info['problems'] == [], (p, info)


def test_room_survivor_one_per_cell_by_default():
    ids = F.FindingIds()                              # 22 Nov: SPOT_KINDS = (), one survivor per room cell
    for t, spot in enumerate([None, (2.5, 1.0), (1.5, 1.0), (2.0, 0.5)]):
        assert ids.assign('survivor', 'p', 0, 0, float(t), cell=(2, 1), spot=spot)[0] == 'survivor_cell2_1'


def test_room_survivor_ids_by_wall_spot(monkeypatch):
    monkeypatch.setattr(F, 'SPOT_KINDS', ('survivor',))   # the 21 Nov split, still there if switched on
    ids = F.FindingIds()
    a = ids.assign('survivor', 'x', 0, 0, 1.0, cell=(2, 1))
    assert a == ('survivor_cell2_1', 1), 'no spot: the room id, as before'
    assert ids.assign('survivor', 'y', 0, 0, 2.0, cell=(2, 1), spot=(2.5, 1.0))[0] == 'survivor_cell2_1', \
        'the first spot goes to the sighting without one'
    assert ids.assign('survivor', 'z', 0, 0, 3.0, cell=(2, 1), spot=(1.5, 1.0))[0] == 'survivor_cell2_1_2'
    assert ids.assign('survivor', 'z', 0, 0, 4.0, cell=(2, 1), spot=(1.6, 1.3)) == ('survivor_cell2_1_2', 2)
    assert ids.assign('survivor', 'w', 0, 0, 5.0, cell=(2, 1), spot=(2.0, 0.5))[0] == 'survivor_cell2_1_3'
    assert ids.assign('survivor', 'v', 0, 0, 6.0, cell=(2, 1))[0] == 'survivor_cell2_1', 'no spot: the first'
    assert ids.assign('survivor', 'u', 0, 0, 7.0, cell=(0, 1), spot=(1.5, 1.0))[0] == 'survivor_cell0_1', \
        'another room: its own ids'
    # rooms keep one 'room' finding whatever the spot
    assert ids.assign('room', 'market', 0, 0, 8.0, cell=(2, 1), spot=(9, 9))[0] == 'room_cell2_1'
    assert F.wall_spot(None, 0.5) is None and F.wall_spot(((1.0, 1.0, 0.0), (0.0, 1.0)), 0.5) is None, \
        'no view, or the room behind the camera: no spot'
    x, y = F.wall_spot(((1.0, 1.0, math.pi), (0.0, 1.0)), 321.4 / 639)
    assert abs(x + 0.51) < 1e-9 and abs(y - 1.0) < 1e-9, ('straight ahead: the far wall', x, y)


if __name__ == '__main__':
    n = 0
    for k, v in list(globals().items()):
        if k.startswith('test_') and callable(v):
            v()
            n += 1
    print(f'{n} tests passed')
