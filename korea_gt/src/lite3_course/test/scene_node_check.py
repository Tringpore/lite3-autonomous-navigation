"""Run the real scene_node against a pretend camera and the pretend VLM server (ROS_DOMAIN_ID 99,
localhost only, never the real server or robot).

Usage: source ROS + ~/korea_gt/install/setup.bash, then python3 scene_node_check.py

Checks: a trigger is 'queued' at once, then answered with the parsed scene, the pose it was sent
with and a saved photo; a second trigger while the first query runs is queued and answered after it
(never two queries at once); the server down -> the breaker stops asking, and the photo is answered
once the server is back; a QR code is published once on /scene/qr; no camera -> 'no_image'.
"""
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer

os.environ['ROS_DOMAIN_ID'] = '99'

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from rclpy.node import Node  # noqa: E402
from sensor_msgs.msg import CompressedImage  # noqa: E402
from std_msgs.msg import String  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import vlm_check  # noqa: E402  (its pretend server)

failures = []


def expect(name, ok, detail=''):
    print(f'{"ok  " if ok else "FAIL"} {name}' + (f'   ({detail})' if detail else ''))
    if not ok:
        failures.append(name)


def qr_image(text):
    """A QR code of `text` as a grayscale image, or None. 23 Nov: Ubuntu 22.04's OpenCV 4.5.4 (robot-pc)
    has no cv2.QRCodeEncoder: then zxing-cpp's writer (its name differs between versions)."""
    try:
        return cv2.QRCodeEncoder.create().encode(text)
    except AttributeError:
        pass
    try:
        import zxingcpp
        fmt = zxingcpp.BarcodeFormat.QRCode
        if hasattr(zxingcpp, 'create_barcode'):          # zxing-cpp 2.3+
            im = np.asarray(zxingcpp.create_barcode(text, fmt).to_image(scale=1))
        else:                                             # zxing-cpp 2.0-2.2
            im = np.asarray(zxingcpp.write_barcode(fmt, text))   # (default quiet zone: readers need it)
        im = im.astype(np.uint8)
        return im[..., 0] if im.ndim == 3 else im
    except Exception:
        return None


def camera_frame(text):
    """(BGR frame with a QR code on a grey background, the text it holds). No way to draw a code here:
    a saved robot frame instead (test/data/qr/v6_colour_J.jpg, zxing-cpp reads 'J')."""
    qr = qr_image(text)
    if qr is None:
        img = cv2.imread(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'qr', 'v6_colour_J.jpg'))
        if img is not None:
            return img, 'J'
        raise SystemExit('no way to make a QR frame: no cv2.QRCodeEncoder, no zxing-cpp writer, no data/qr image')
    k = max(1, 300 // max(qr.shape))                      # (the code ~300 px wide, as before at 6x)
    qr = cv2.resize(qr, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
    img = np.full((480, 640), 200, np.uint8)
    h, w = min(qr.shape[0], 400), min(qr.shape[1], 560)
    img[60:60 + h, 60:60 + w] = qr[:h, :w]
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), text


class Probe(Node):
    def __init__(self):
        super().__init__('scene_probe')
        self.results, self.qrs = [], []
        self.cam = self.create_publisher(CompressedImage, '/camera/color/image_raw/compressed', 10)
        self.trig = self.create_publisher(String, '/scene/trigger', 10)
        self.create_subscription(String, '/scene/result', lambda m: self.results.append(json.loads(m.data)), 10)
        self.create_subscription(String, '/scene/qr', lambda m: self.qrs.append(json.loads(m.data)), 10)
        img, self.qr_text = camera_frame('clue: medical room')
        self.jpeg = cv2.imencode('.jpg', img)[1].tobytes()
        self.camera_on = True
        self.create_timer(1 / 15, self.publish_frame)

    def publish_frame(self):
        if self.camera_on:
            self.cam.publish(CompressedImage(format='jpeg', data=self.jpeg))


def spin_until(node, cond, secs):
    end = time.monotonic() + secs
    while time.monotonic() < end and not cond():
        rclpy.spin_once(node, timeout_sec=0.05)
    return cond()


def main():
    vlm_check.Fake.delay = 1.5
    srv = ThreadingHTTPServer(('127.0.0.1', 0), vlm_check.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    save = tempfile.mkdtemp(prefix='scene_')
    # (23 Nov: the Python running this test, as start_run.sh runs scene_node: `ros2 run` takes the system
    # Python, which on robot-pc has no zxing-cpp and an OpenCV without QUIRC, so no QR code was ever read)
    # ... and the lite3_course next to this test, first on the path: 23 Nov on robot-pc the shell's path found
    # an older copy (another workspace's) first, a scene_node from before 19 Nov with no zxing QR reader.
    pkg_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
    env = dict(os.environ, PYTHONPATH=pkg_root + os.pathsep + os.environ.get('PYTHONPATH', ''))
    which = subprocess.run([sys.executable, '-c', 'import lite3_course; print(lite3_course.__file__)'],
                           env=env, capture_output=True, text=True).stdout.strip()
    print(f'scene_node from {which or "?"} ({sys.executable})')
    proc = subprocess.Popen([sys.executable, '-c', 'from lite3_course.scene_node import main; main()', '--ros-args',
                             '-p', f'server:=http://127.0.0.1:{srv.server_port}', '-p', f'save_dir:={save}',
                             '-p', f'query_log:={save}/vlm_queries.jsonl',    # (not the real ~ log, 23 Nov)
                             '-p', 'breaker_n:=2', '-p', 'cooldowns:=[2.0]'],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
                            env=env)
    rclpy.init()
    n = Probe()
    try:
        ok = spin_until(n, lambda: n.count_subscribers('/scene/trigger') > 0, 15.0)
        expect('scene_node up', ok)
        spin_until(n, lambda: False, 1.0)          # a few frames in
        n.trig.publish(String(data=json.dumps({'reason': 'room_entered', 'pose': [1.0, 2.0, 0.5]})))
        spin_until(n, lambda: False, 0.3)
        n.trig.publish(String(data='second'))
        answered = lambda: [r for r in n.results if r.get('ok')]
        spin_until(n, lambda: len(answered()) >= 2, 10.0)
        queued = [r['reason'] for r in n.results if r.get('status') == 'queued']
        by = {r['reason']: r for r in answered()}
        r = by.get('room_entered', {})
        expect('both triggers queued at once', queued == ['room_entered', 'second'], queued)
        expect('answer with the parsed scene and the pose', r.get('scene', {}).get('room_type') == 'kitchen'
               and r.get('pose') == [1.0, 2.0, 0.5], r)
        expect('photo + answer saved', r.get('image') and os.path.exists(os.path.join(save, r['image']))
               and os.path.exists(os.path.join(save, r['image'][:-4] + '.json')), os.listdir(save))
        expect('second answered after the first, never two at once', 'second' in by
               and vlm_check.Fake.max_inflight == 1, vlm_check.Fake.max_inflight)

        n.results.clear()
        vlm_check.Fake.down, vlm_check.Fake.delay = True, 0.1
        n.trig.publish(String(data='while_down'))
        spin_until(n, lambda: False, 1.5)              # 2 failures -> breaker open for 2 s
        vlm_check.Fake.down = False
        spin_until(n, lambda: answered(), 8.0)
        expect('server down: not dropped, answered once it is back',
               [r['reason'] for r in answered()] == ['while_down']
               and not any(r.get('status') == 'dropped' for r in n.results), n.results)
        expect('QR published once', len(n.qrs) == 1 and n.qrs[0]['text'] == n.qr_text, n.qrs)
        n.camera_on = False
        spin_until(n, lambda: False, 1.0)
        n.results.clear()
        n.trig.publish(String(data='blind'))
        spin_until(n, lambda: n.results, 3.0)
        expect('stale camera -> no_image', n.results and n.results[0].get('status') == 'no_image', n.results)
    finally:
        os.killpg(proc.pid, signal.SIGINT)             # Ctrl-C to ros2 run and the node under it
        try:
            out = proc.communicate(timeout=10)[0]
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            out = proc.communicate()[0]
        n.destroy_node()
        rclpy.try_shutdown()
        srv.shutdown()
    if failures:
        print(out)
    print('\nALL PASSED' if not failures else '\nFAILED: ' + ', '.join(failures))
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
