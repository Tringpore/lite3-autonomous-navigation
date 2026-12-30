r"""
curtain_service: /curtain_detector/check for tile_executor, calling the teammate's curtain model.

  ros2 run lite3_tiles curtain_service --ros-args \
      -p model_file:=/home/user/curtain/curtain_model.py

On each call (std_srvs/Trigger) it takes ONE colour frame from the RealSense, hands it to the
model, and answers with where each curtain is, as tile_executor expects (curtains.py):

  success = true, message = {"detections": [{"bearing_deg": b, "confidence": c}, ...]}

b = the horizontal angle of the box's middle from the camera axis, + to the left, from the
colour camera's intrinsics (fx, cx). success = false when there is no frame or no model, or
the model fails; tile_executor then leaves the walls unchecked (they stay walls).

The colour image is subscribed to only during a call (17 Nov: a 30 Hz colour stream through
the course bridge slowed /imu/data to 90-130 Hz and FAST-LIO lost track), so the bridge
carries a few frames per check, not a stream.

The model (docs/CURTAIN_MODEL.md, for the teammate) is a Python file with two functions:

  load()                     -> the model, once at start (weights, device)
  detect(model, image_rgb)   -> [{"box": [x1, y1, x2, y2], "confidence": c}, ...]
                                curtains only, pixels of image_rgb (H x W x 3, uint8, RGB)

Parameters: model_file ('' = no model: every call answers success = false), image_topic,
info_topic, frame_timeout_s (1.0), min_conf (0.3, detections below are dropped here;
tile_executor applies its own CurtainParams.min_conf too), hfov_deg (69.4, the D435 colour
camera, used only without camera_info), save_dir ('' = off: each frame and its answer saved
there, to check the model on the robot's own view).
"""

import importlib.util
import json
import math
import os
import threading
import time
from typing import List, Optional

import numpy as np
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage
from std_srvs.srv import Trigger


def load_model_file(path: str):
    """Import the teammate's model file; returns the module (with load() and detect())."""
    spec = importlib.util.spec_from_file_location('curtain_model', path)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot import {path}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for fn in ('load', 'detect'):
        if not callable(getattr(mod, fn, None)):
            raise ImportError(f'{path} has no {fn}() function')
    return mod


def decode_jpeg(data: bytes) -> np.ndarray:
    """Decode a compressed frame to RGB uint8 (H x W x 3): OpenCV if there, else PIL."""
    try:
        import cv2
        bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError('cv2 could not decode the frame')
        return bgr[:, :, ::-1].copy()
    except ImportError:
        import io
        from PIL import Image
        return np.asarray(Image.open(io.BytesIO(data)).convert('RGB'))


def bearing_deg(u: float, fx: float, cx: float) -> float:
    """Return the horizontal angle (deg, + left) of image column u from the camera axis."""
    return math.degrees(math.atan2(cx - u, fx))


def to_detections(raw, width: int, fx: float, cx: float, min_conf: float) -> List[dict]:
    """
    Turn the model's boxes into tile_executor's detections (bearing, confidence).

    Accepts {"box": [x1, y1, x2, y2], "confidence": c} dicts (the contract) and, leniently,
    (x1, y1, x2, y2, c) tuples. Boxes outside the image or below min_conf are dropped.
    """
    out = []
    for d in raw or []:
        if isinstance(d, dict):
            box, conf = d.get('box'), d.get('confidence', d.get('score'))
        else:
            box, conf = list(d)[:4], list(d)[4] if len(d) > 4 else None
        if box is None or conf is None or len(box) != 4:
            continue
        x1, _, x2, _ = (float(v) for v in box)
        conf = float(conf)
        u = 0.5 * (x1 + x2)
        if conf < min_conf or not -0.5 <= u <= width + 0.5:
            continue
        out.append({'bearing_deg': round(bearing_deg(u, fx, cx), 2),
                    'confidence': round(conf, 3),
                    'box': [round(float(v), 1) for v in box]})
    return out


class CurtainService(Node):
    def __init__(self, **kw):
        super().__init__('curtain_detector', **kw)
        p = self.declare_parameter
        self.model_file = str(p('model_file', '').value)
        self.image_topic = str(p('image_topic', '/camera/color/image_raw/compressed').value)
        self.info_topic = str(p('info_topic', '/camera/color/camera_info').value)
        self.frame_timeout = float(p('frame_timeout_s', 1.0).value)
        self.min_conf = float(p('min_conf', 0.3).value)
        self.hfov = math.radians(float(p('hfov_deg', 69.4).value))
        self.save_dir = os.path.expanduser(str(p('save_dir', '').value))
        self.model = self.mod = None
        self.model_error = 'no model_file given'
        if self.model_file:
            try:
                t0 = time.monotonic()
                self.mod = load_model_file(os.path.expanduser(self.model_file))
                self.model = self.mod.load()
                self.model_error = None
                self.get_logger().info(f'curtain model loaded from {self.model_file} '
                                       f'({time.monotonic() - t0:.1f} s)')
            except Exception as e:  # noqa: B902 - any failure of the teammate's code
                self.model_error = f'model failed to load: {e!r}'
                self.get_logger().error(self.model_error)
        else:
            self.get_logger().warn('no model_file: every check answers success = false '
                                   '(tile_executor keeps the walls)')
        self.fx = self.cx = None
        self.frame = None
        self.got = threading.Event()
        self.lock = threading.Lock()
        self.n = 0
        self.cb_sub = ReentrantCallbackGroup()
        self.create_subscription(CameraInfo, self.info_topic, self.on_info,
                                 qos_profile_sensor_data, callback_group=self.cb_sub)
        self.create_service(Trigger, '/curtain_detector/check', self.on_check,
                            callback_group=MutuallyExclusiveCallbackGroup())
        if self.save_dir:
            os.makedirs(self.save_dir, exist_ok=True)
        self.get_logger().info(f'/curtain_detector/check ready ({self.image_topic}, one frame '
                               'per call)')

    def on_info(self, msg: CameraInfo):
        if msg.k[0] > 0.0:
            self.fx, self.cx = float(msg.k[0]), float(msg.k[2])

    def on_image(self, msg: CompressedImage):
        with self.lock:
            if self.frame is None:
                self.frame = msg
                self.got.set()

    def grab(self) -> Optional[CompressedImage]:
        """Subscribe, wait for one fresh frame, unsubscribe (the bridge carries it only now)."""
        with self.lock:
            self.frame = None
            self.got.clear()
        sub = self.create_subscription(CompressedImage, self.image_topic, self.on_image,
                                       qos_profile_sensor_data, callback_group=self.cb_sub)
        try:
            self.got.wait(self.frame_timeout)
        finally:
            self.destroy_subscription(sub)
        with self.lock:
            return self.frame

    def on_check(self, request, response):
        t0 = time.monotonic()
        if self.model is None:
            response.success, response.message = False, self.model_error
            return response
        msg = self.grab()
        if msg is None:
            response.success = False
            response.message = f'no frame on {self.image_topic} within {self.frame_timeout} s'
            self.get_logger().warn(response.message)
            return response
        try:
            img = decode_jpeg(bytes(msg.data))
            h, w = img.shape[:2]
            fx = self.fx if self.fx else (w / 2.0) / math.tan(self.hfov / 2.0)
            cx = self.cx if self.cx is not None else w / 2.0
            raw = self.mod.detect(self.model, img)
            dets = to_detections(raw, w, fx, cx, self.min_conf)
        except Exception as e:  # noqa: B902 - any failure of the teammate's code
            response.success, response.message = False, f'model failed: {e!r}'
            self.get_logger().error(response.message)
            return response
        dt = time.monotonic() - t0
        response.success = True
        response.message = json.dumps({'detections': dets, 'ms': round(dt * 1000)})
        self.n += 1
        self.get_logger().info(f'check {self.n}: {len(dets)} curtain(s) '
                               f'{[d["bearing_deg"] for d in dets]} deg, {dt * 1000:.0f} ms')
        if self.save_dir:
            base = os.path.join(self.save_dir, f'{self.n:03d}')
            with open(base + '.jpg', 'wb') as f:
                f.write(bytes(msg.data))
            with open(base + '.json', 'w') as f:
                json.dump({'detections': dets, 'raw': str(raw)[:2000], 'ms': round(dt * 1000)},
                          f)
        return response


def main():
    rclpy.init()
    node = CurtainService()
    ex = MultiThreadedExecutor(num_threads=3)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
