"""
curtain_core / curtain_model / survivor_live (curtain_detector) with a stand-in model.

No ultralytics, openvino or ROS needed (OpenCV and numpy only).
"""
import json
import math
import os
import types

import numpy as np
import pytest

cv2 = pytest.importorskip('cv2')

from lite3_tiles import curtain_core as cc  # noqa: E402,I100  (after the cv2 skip)

NAMES = {0: 'curtain', 1: 'qr code', 2: 'survivor'}


# ------------------------------------------------------------------ a stand-in YOLO model
class _T:
    def __init__(self, v):
        self.v = v

    def tolist(self):
        return list(self.v)


class FakeModel:
    """Answer each call with the next entry of `script`: lists of (cls, conf, x1, y1, x2, y2)."""

    names = NAMES

    def __init__(self, script=None):
        self.script = list(script or [])
        self.calls = 0

    def __call__(self, img, **kw):
        self.calls += 1
        dets = self.script.pop(0) if self.script else []
        r = types.SimpleNamespace()
        r.boxes = types.SimpleNamespace(xyxy=_T([d[2:6] for d in dets]),
                                        cls=_T([d[0] for d in dets]),
                                        conf=_T([d[1] for d in dets]))
        r.masks = types.SimpleNamespace(xy=[np.array([[d[2], d[3]], [d[4], d[3]], [d[4], d[5]],
                                                      [d[2], d[5]]], np.float32) for d in dets])
        r.plot = lambda: np.zeros((480, 640, 3), np.uint8)
        r.speed = {'preprocess': 1.0, 'inference': 10.0, 'postprocess': 2.0}
        return [r]


def make(script=None, **over):
    over.setdefault('save', os.path.join(os.path.expanduser('~'), 'curtain_cv_test_unused'))
    model = FakeModel(script)
    det = cc.Detector(cc.detector_args('fake_model', **over), model=model)
    model.script = list(script or [])            # the warm-up calls used nothing up
    return det


def executor_parse(message):
    """Parse exactly as tile_executor_node._curtain_check does (18 Nov)."""
    return [(math.radians(float(d['bearing_deg'])), float(d['confidence']))
            for d in json.loads(message).get('detections', [])]


IMG = np.zeros((480, 640, 3), np.uint8)


# ------------------------------------------------------------------ tests
def test_bearing_without_camera_info_is_a_number():
    det = make([[(0, 0.9, 0, 0, 160, 480)]], cam_pitch_deg=0.0)
    dets, _r, _ms = det.detect(IMG)
    assert len(dets) == 1 and not math.isnan(dets[0].bearing)
    fx = 320 / math.tan(math.radians(cc.DEFAULT_HFOV_DEG) / 2)
    assert math.isclose(dets[0].bearing, math.degrees(math.atan2(320 - 80, fx)), abs_tol=1e-6)
    assert dets[0].bearing > 0                                     # left of centre = +


def test_bearing_with_camera_info_scales_to_image_width():
    det = make([[(0, 0.9, 0, 0, 160, 480)]], cam_pitch_deg=0.0)
    det.set_intrinsics(640.0, 640.0, 1280)                       # info for 1280 wide, image 640
    dets, _r, _ms = det.detect(IMG)
    assert math.isclose(dets[0].bearing, math.degrees(math.atan2(320 - 80, 320)), abs_tol=1e-6)
    det.set_intrinsics(0.0, 0.0, 0)                               # an empty camera_info: ignored
    assert det.fx == 640.0


def test_answer_is_what_the_executor_parses():
    script = [[(0, 0.9, 400, 0, 560, 480), (1, 0.8, 10, 10, 60, 60)] for _ in range(3)]
    det = make(script)
    per_frame = [det.detect(IMG)[0] for _ in range(3)]
    out = cc.build_response(per_frame, 3, cc.detector_args('x'), {'total': 1.0}, False)
    msg = json.dumps(out)
    parsed = executor_parse(msg)
    assert len(parsed) == 1 and parsed[0][0] < 0 and math.isclose(parsed[0][1], 0.9)
    assert out['qr_code']['detected'] and not out['survivor']['detected']
    assert out['curtain'] == {'detected': True, 'count': 1}
    assert out['detections'][0]['range_m'] is None                # no depth given


def test_curtain_without_bearing_is_never_sent():
    a = cc.Det('curtain', 'curtain', 0.9, (0, 0, 1, 1))            # bearing nan
    out = cc.build_response([[a], [a]], 2, cc.detector_args('x'), {}, False)
    assert out['detections'] == [] and executor_parse(json.dumps(out)) == []


def test_one_frame_out_of_three_is_not_a_curtain():
    det = make([[(0, 0.9, 400, 0, 560, 480)], [], []])
    per_frame = [det.detect(IMG)[0] for _ in range(3)]
    out = cc.build_response(per_frame, 3, cc.detector_args('x'), {}, False)
    assert out['detections'] == []


def test_low_confidence_dropped_per_class():
    det = make([[(0, 0.5, 0, 0, 100, 100), (2, 0.5, 200, 0, 300, 100)]],
               class_conf=['curtain=0.6'])
    names = [d.name for d in det.detect(IMG)[0]]
    assert names == ['survivor']


def test_range_is_the_near_surface_from_the_body():
    """Curtain 2.0 m away over most of its mask, the wall 3.0 m behind showing through 30 %."""
    det = make([[(0, 0.9, 220, 100, 420, 400)]], cam_pitch_deg=0.0)   # centred box, level
    depth = np.full((480, 640), 5000, np.uint16)                 # mm
    depth[100:400, 220:420] = 2000
    depth[100:400, 360:420] = 3000                                # the wall through a gap
    dets = det.detect(IMG, cc.DepthFrame(depth, 0.001))[0]
    d = dets[0]
    assert math.isclose(d.depth, 2.0, abs_tol=1e-3)
    # lens 0.252 m ahead of the body; the 20th percentile of a flat face a bit off the centre
    assert 2.252 <= d.range_m <= 2.252 + 0.03


def test_qr_and_survivor_have_no_range():
    det = make([[(2, 0.9, 220, 100, 420, 400)]])
    depth = np.full((480, 640), 2000, np.uint16)
    d = det.detect(IMG, cc.DepthFrame(depth, 0.001))[0][0]
    assert d.kind == 'survivor' and math.isnan(d.range_m)


def test_depth_sync_by_stamp():
    ds = [cc.DepthFrame(None, 0.001, t) for t in (10.0, 10.1, 10.2)]
    assert cc.nearest_depth(ds, 10.12, 0.15).stamp == 10.1
    assert cc.nearest_depth(ds, 11.0, 0.15) is None
    assert cc.nearest_depth(ds, 0.0, 0.15).stamp == 10.2           # no stamp: newest


def test_exported_imgsz(tmp_path):
    (tmp_path / 'metadata.yaml').write_text('task: segment\nimgsz:\n- 480\n- 480\nnames:\n')
    assert cc.exported_imgsz(tmp_path) == 480
    assert cc.resolve_imgsz(tmp_path, 640) == 480                 # the export wins
    assert cc.exported_imgsz(tmp_path / 'nothing') is None


def test_curtain_model_plugin_contract():
    """lite3_tiles curtain_service: load() once, detect(model, RGB) -> curtain boxes only."""
    from lite3_tiles import curtain_model
    real = cc.Detector

    class _Det(real):
        def __init__(self, args, model=None):
            super().__init__(args, model=FakeModel())

    curtain_model.Detector = _Det
    os.environ['CURTAIN_MODEL'] = os.path.dirname(__file__)       # exists; the fake ignores it
    try:
        m = curtain_model.load()
        m.model.script = [[(0, 0.8, 0, 0, 160, 480), (1, 0.9, 300, 10, 340, 50)]]
        rgb = np.zeros((480, 640, 3), np.uint8)
        out = curtain_model.detect(m, rgb)
        assert out == [{'box': [0.0, 0.0, 160.0, 480.0], 'confidence': 0.8}]
        assert not m.read_qr_text
    finally:
        curtain_model.Detector = real
        os.environ.pop('CURTAIN_MODEL', None)


def test_survivor_live_parser():
    from lite3_tiles import survivor_live
    args, rest = survivor_live.make_parser().parse_known_args(
        ['m', '--frames', '2', '--votes', '1', '--cores', '0-3', '--ros-args', '-r', '__ns:=/x'])
    assert args.frames == 2 and args.votes == 1 and args.hfov_deg == cc.DEFAULT_HFOV_DEG
    assert args.save and rest == ['--ros-args', '-r', '__ns:=/x']
    assert cc.parse_cores('0-3,6') == {0, 1, 2, 3, 6}


def test_lost_frames_do_not_lower_the_vote():
    """3 frames asked, the bridge delivered 1 with a curtain: not confirmed (it was before)."""
    det = make([[(0, 0.9, 400, 0, 560, 480)]])
    out = cc.build_response([det.detect(IMG)[0]], 3, cc.detector_args('x'), {}, False)
    assert out['detections'] == [] and not out['curtain']['detected']
    one = cc.build_response([det.detect(IMG)[0]], 1, cc.detector_args('x'), {}, False)
    assert one['frames_asked'] == 1                                # asked for 1: 1 vote is fine


def test_depth_not_aligned_gives_no_range():
    """Raw depth of another size: no range, instead of a resized mask on the wrong pixels."""
    det = make([[(0, 0.9, 220, 100, 420, 400)]])
    depth = np.full((480, 848), 2000, np.uint16)                 # unregistered depth, 848 wide
    d = det.detect(IMG, cc.DepthFrame(depth, 0.001))[0][0]
    assert d.kind == 'curtain' and math.isnan(d.range_m) and math.isnan(d.depth)


def test_bearing_is_from_the_body_when_depth_gives_a_range():
    """Curtain left of centre at 1 m: the body sees it at a smaller angle than the lens."""
    script = [[(0, 0.9, 20, 100, 220, 400)] for _ in range(2)]
    det = make(script)
    depth = np.full((480, 640), 1000, np.uint16)
    pf = [det.detect(IMG, cc.DepthFrame(depth, 0.001))[0] for _ in range(2)]
    out = cc.build_response(pf, 2, cc.detector_args('x'), {}, True)
    d = out['detections'][0]
    assert d['bearing_deg'] == d['bearing_body_deg']
    assert 0 < d['bearing_deg'] < d['bearing_cam_deg']
    assert executor_parse(json.dumps(out))[0][0] == pytest.approx(math.radians(d['bearing_deg']))
    one = make([[(0, 0.9, 20, 100, 220, 400)]]).detect(IMG)[0]          # no depth
    nd = cc.build_response([one], 1, cc.detector_args('x'), {}, False)['detections'][0]
    assert nd['bearing_deg'] == nd['bearing_cam_deg'] and nd['bearing_body_deg'] is None


def test_range_with_the_camera_pitched_down():
    """HANDOFF: 20 deg nose-down. 2.0 m along the lens on the centre row = 1.88 m level."""
    det = make([[(0, 0.9, 300, 220, 340, 260)]])                 # small, on the centre row
    assert math.isclose(det.pitch, math.radians(20.0))
    depth = np.full((480, 640), 2000, np.uint16)
    d = det.detect(IMG, cc.DepthFrame(depth, 0.001))[0][0]
    want = 0.252 + 2.0 * math.cos(math.radians(20.0))             # 2.131, not 2.252
    assert math.isclose(d.range_m, want, abs_tol=0.02)
    assert math.isclose(d.depth, 2.0, abs_tol=1e-3)


def test_lower_rows_are_closer_with_the_camera_pitched_down():
    """Same depth further down the picture: the point is closer horizontally."""
    hi = make([[(0, 0.9, 300, 140, 340, 180)]])
    lo = make([[(0, 0.9, 300, 300, 340, 340)]])
    depth = cc.DepthFrame(np.full((480, 640), 2000, np.uint16), 0.001)
    r_hi = hi.detect(IMG, depth)[0][0].range_m
    r_lo = lo.detect(IMG, depth)[0][0].range_m
    assert r_lo < r_hi - 0.1


def test_camera_info_with_fy_cy_and_height():
    det = make([[(0, 0.9, 300, 220, 340, 260)]])
    det.set_intrinsics(461.6, 324.9, 640, 461.6, 243.3, 480)     # the drive1 bag's K
    assert det.has_intrinsics and det.fx == 461.6 and det.info_w == 640.0
    fx, cx, fy, cy = det._k(640, 480)
    assert (fx, cx, fy, cy) == (461.6, 324.9, 461.6, 243.3)
    assert det._k(1280, 960) == (923.2, 649.8, 923.2, 486.6)       # scaled with the image


def _relay_scene(det, box, near_mm=2000, far_mm=4000):
    """
    Return a depth relay frame (320 x 240, ~81 deg) of a curtain in front of a wall.

    Exactly the pixels that land inside the colour box (640 x 480, ~70 deg) see the curtain at
    near_mm, all others the wall behind at far_mm.
    """
    dfx, dcx, dfy, dcy = 188.0, 160.0, 188.0, 120.0
    fx, cx, fy, cy = det._k(640, 480)
    vv, uu = np.indices((240, 320), dtype=np.float64)
    uc = fx * (uu - dcx) / dfx + cx
    vc = fy * (vv - dcy) / dfy + cy
    x1, y1, x2, y2 = box
    inside = (uc >= x1) & (uc < x2) & (vc >= y1) & (vc < y2)
    arr = np.where(inside, near_mm, far_mm).astype(np.uint16)
    return cc.DepthFrame(arr, 0.001, 0.0, (dfx, dcx, dfy, dcy, 320.0, 240.0))


def test_relay_depth_with_its_own_field_of_view():
    """Match the relay's pixels to colour through both K: only the curtain's depth is used."""
    box = (420, 100, 600, 400)                                    # right of centre
    det = make([[(0, 0.9) + box]], cam_pitch_deg=0.0)
    det.set_intrinsics(461.6, 320.0, 640, 461.6, 240.0, 480)
    d = det.detect(IMG, _relay_scene(det, box))[0][0]
    assert math.isclose(d.depth, 2.0, abs_tol=1e-3)               # never the wall at 4 m
    x_mid = (510 - 320) * 2.0 / 461.6                              # the box's middle, 0.82 m right
    assert 2.25 <= d.range_m <= math.hypot(2.252, x_mid + 0.25)
    assert d.bearing_body < 0                                      # right of the body


def test_relay_depth_read_as_registered_would_be_wrong():
    """
    Check a narrow curtain near the edge.

    The old way (same pixels in both images, the depth only resized) reads the wall behind it;
    through both K it reads the curtain.
    """
    box = (560, 100, 620, 400)
    det = make([[(0, 0.9) + box] for _ in range(2)], cam_pitch_deg=0.0)
    det.set_intrinsics(461.6, 320.0, 640, 461.6, 240.0, 480)
    frame = _relay_scene(det, box)
    assert math.isclose(det.detect(IMG, frame)[0][0].depth, 2.0, abs_tol=1e-3)
    big = cv2.resize(frame.arr, (640, 480), interpolation=cv2.INTER_NEAREST)
    d = det.detect(IMG, cc.DepthFrame(big, 0.001))[0][0]           # no K: taken as registered
    assert d.depth > 3.5                                           # the wall at 4 m: wrong


def test_decode_depth_with_k_and_byte_order():
    arr = np.array([[1000, 2000], [3000, 4000]], np.uint16)
    stamp = types.SimpleNamespace(sec=5, nanosec=500_000_000)
    for big in (False, True):
        data = (arr.byteswap() if big else arr).tobytes()
        msg = types.SimpleNamespace(encoding='16UC1', data=data, height=2, width=2, step=4,
                                    is_bigendian=int(big),
                                    header=types.SimpleNamespace(stamp=stamp))
        d = cc.decode_depth(msg, (1.0, 1.0, 1.0, 1.0, 2.0, 2.0))
        assert d.arr.tolist() == arr.tolist() and d.stamp == 5.5 and d.k[4] == 2.0
    info = types.SimpleNamespace(k=[188.0, 0, 160.0, 0, 188.0, 120.0, 0, 0, 1], width=320,
                                 height=240)
    assert cc.depth_k(info) == (188.0, 160.0, 188.0, 120.0, 320.0, 240.0)
    info.k = [0.0] * 9
    assert cc.depth_k(info) is None


def test_depth_k_scales_to_the_frame_size():
    f = cc.DepthFrame(np.zeros((240, 320), np.uint16), 0.001, 0.0,
                      (370.4, 320.0, 370.4, 240.0, 640.0, 480.0))  # full-size K, half image
    assert f.k_for() == (185.2, 160.0, 185.2, 120.0)
