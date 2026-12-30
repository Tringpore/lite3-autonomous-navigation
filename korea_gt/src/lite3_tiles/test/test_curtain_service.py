"""curtain_service: the teammate's model behind /curtain_detector/check (17 Nov)."""

import json
import math
import os
import threading
import time

from lite3_tiles.curtain_service import (bearing_deg, decode_jpeg, load_model_file,
                                         to_detections)
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLE = os.path.join(HERE, '..', 'tools', 'curtain_model_example.py')

FAKE = """
def load():
    return {'calls': 0}


def detect(model, image_rgb):
    model['calls'] += 1
    h, w = image_rgb.shape[:2]
    assert image_rgb.ndim == 3 and image_rgb.shape[2] == 3
    return [{'box': [0, 0, w / 4, h], 'confidence': 0.9},      # left quarter
            {'box': [w / 2, 0, w / 2, h], 'confidence': 0.1}]   # dropped: low confidence
"""


def jpeg(w=640, h=480):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = 200
    try:
        import cv2
        return cv2.imencode('.jpg', img[:, :, ::-1])[1].tobytes()
    except ImportError:
        import io
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format='JPEG')
        return buf.getvalue()


def test_bearing_left_is_positive():
    assert bearing_deg(320.0, 600.0, 320.0) == 0.0
    assert bearing_deg(0.0, 320.0, 320.0) == pytest.approx(45.0)
    assert bearing_deg(640.0, 320.0, 320.0) == pytest.approx(-45.0)


def test_detections_from_boxes_and_tuples():
    d = to_detections([{'box': [0, 0, 160, 480], 'confidence': 0.8},
                       (480, 0, 640, 480, 0.7), {'box': [1, 2, 3], 'confidence': 1.0},
                       {'box': [300, 0, 340, 480], 'confidence': 0.2}],
                      640, 320.0, 320.0, min_conf=0.3)
    assert [x['confidence'] for x in d] == [0.8, 0.7]
    assert d[0]['bearing_deg'] == pytest.approx(math.degrees(math.atan2(240, 320)), abs=0.01)
    assert d[1]['bearing_deg'] < 0


def test_model_file_needs_load_and_detect(tmp_path):
    bad = tmp_path / 'bad.py'
    bad.write_text('def load():\n    return 1\n')
    with pytest.raises(ImportError):
        load_model_file(str(bad))
    good = tmp_path / 'good.py'
    good.write_text(FAKE)
    mod = load_model_file(str(good))
    m = mod.load()
    img = decode_jpeg(jpeg())
    assert img.shape == (480, 640, 3) and img[0, 0, 0] > 150     # RGB, red first
    assert len(mod.detect(m, img)) == 2 and m['calls'] == 1


def test_the_example_model_finds_a_paper_band():
    mod = load_model_file(EXAMPLE)
    img = np.full((480, 640, 3), 120, dtype=np.uint8)            # grey panels
    img[:, 400:560] = (200, 170, 130)                             # light-brown paper
    dets = mod.detect(mod.load(), img)
    assert len(dets) == 1 and 395 <= dets[0]['box'][0] <= 405
    assert mod.detect(mod.load(), np.full((480, 640, 3), 120, dtype=np.uint8)) == []


def test_service_end_to_end(tmp_path):
    """A fake camera publishes; one call answers with the bearing of the left-quarter box."""
    rclpy = pytest.importorskip('rclpy')
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.parameter import Parameter
    from sensor_msgs.msg import CameraInfo, CompressedImage
    from std_srvs.srv import Trigger
    from lite3_tiles.curtain_service import CurtainService

    model = tmp_path / 'model.py'
    model.write_text(FAKE)
    ctx = rclpy.Context()
    rclpy.init(context=ctx, domain_id=87)          # its own domain: no clash with other tests
    ex = MultiThreadedExecutor(num_threads=4, context=ctx)
    th, nodes = None, []
    try:
        svc = CurtainService(context=ctx, parameter_overrides=[
            Parameter('model_file', value=str(model)),
            Parameter('save_dir', value=str(tmp_path / 'saved'))])
        cam = rclpy.create_node('fake_camera', context=ctx)
        nodes += [svc, cam]
        img_pub = cam.create_publisher(CompressedImage, '/camera/color/image_raw/compressed', 10)
        info_pub = cam.create_publisher(CameraInfo, '/camera/color/camera_info', 10)
        data = jpeg()

        def tick():
            m = CompressedImage()
            m.format, m.data = 'jpeg', data
            img_pub.publish(m)
            info = CameraInfo()
            info.k = [320.0, 0.0, 320.0, 0.0, 320.0, 240.0, 0.0, 0.0, 1.0]
            info_pub.publish(info)
        cam.create_timer(0.1, tick)
        cli = cam.create_client(Trigger, '/curtain_detector/check')
        ex.add_node(svc)
        ex.add_node(cam)
        th = threading.Thread(target=ex.spin, daemon=True)
        th.start()
        assert cli.wait_for_service(timeout_sec=5.0)
        time.sleep(0.5)                                  # camera_info in
        fut = cli.call_async(Trigger.Request())
        t0 = time.monotonic()
        while not fut.done() and time.monotonic() - t0 < 5.0:
            time.sleep(0.05)
        res = fut.result()
        assert res is not None and res.success, res
        dets = json.loads(res.message)['detections']
        assert len(dets) == 1, dets
        assert dets[0]['bearing_deg'] == pytest.approx(math.degrees(math.atan2(240, 320)),
                                                       abs=0.1)
        assert (tmp_path / 'saved' / '001.jpg').exists()
    finally:
        # Every thread gone before the next test: test_flake8 forks its workers, and a fork
        # with this executor's threads alive hung the suite (17 Nov).
        ex.shutdown(timeout_sec=2.0)
        if th is not None:
            th.join(timeout=5.0)
        for n in nodes:
            n.destroy_node()
        rclpy.shutdown(context=ctx)
        assert th is None or not th.is_alive(), 'spin thread still running'


def test_no_model_answers_false():
    rclpy = pytest.importorskip('rclpy')
    from lite3_tiles.curtain_service import CurtainService
    ctx = rclpy.Context()
    rclpy.init(context=ctx, domain_id=88)
    try:
        svc = CurtainService(context=ctx)
        from std_srvs.srv import Trigger
        res = svc.on_check(Trigger.Request(), Trigger.Response())
        assert not res.success and 'no model_file' in res.message
        svc.destroy_node()
    finally:
        rclpy.shutdown(context=ctx)
