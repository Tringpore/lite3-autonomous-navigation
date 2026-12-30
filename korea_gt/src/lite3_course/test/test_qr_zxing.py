"""QR reading: zxing-cpp first, OpenCV as before; the body camera's short grab per room photo (19 Nov). No ROS.

Run: python3 test/test_qr_zxing.py   (or pytest). The zxing-cpp tests are skipped without zxing-cpp.

data/qr/body_left_code.jpg: the room (0, 1)'s left partition code as the robot body's camera saw it
from the doorway (lab, 19 Nov); OpenCV locates it but never decodes it, zxing-cpp does.
data/qr/v6_colour_J.jpg: a colour-camera frame of V6's room look where zxing-cpp reads 'J', OpenCV not.
"""
import os
import sys
import tempfile
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lite3_course import qr  # noqa: E402
from lite3_course.body_camera import BodyCameraGrab  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), 'data', 'qr')


def synthetic(text='clue: medical room', size=640):
    code = cv2.resize(cv2.QRCodeEncoder.create().encode(text), None, fx=6, fy=6,
                      interpolation=cv2.INTER_NEAREST)
    img = np.full((480, size), 200, np.uint8)
    img[60:60 + code.shape[0], 300:300 + code.shape[1]] = code
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def test_zxing_reads_what_opencv_cannot():
    if qr.zxingcpp is None:
        print('skip: no zxing-cpp')
        return
    r = qr.QRReader()
    assert r.backend.startswith('zxing-cpp')
    got = dict(r.read(cv2.imread(os.path.join(DATA, 'body_left_code.jpg'))))
    assert 'My friend is in the market.' in got, got
    got = dict(r.read(cv2.imread(os.path.join(DATA, 'v6_colour_J.jpg'))))
    assert 'J' in got and 0.0 <= got['J'] <= 1.0, got
    # and OpenCV alone does not (why zxing-cpp)
    saved, qr.zxingcpp = qr.zxingcpp, None
    try:
        assert 'J' not in dict(qr.QRReader().read(cv2.imread(os.path.join(DATA, 'v6_colour_J.jpg'))))
    finally:
        qr.zxingcpp = saved


def test_opencv_fallback_without_zxing():
    saved, qr.zxingcpp = qr.zxingcpp, None
    try:
        r = qr.QRReader()
        assert r.backend == 'opencv'
        got = r.read(synthetic())
        assert [t for t, _ in got] == ['clue: medical room'], got
        x = got[0][1]
        assert 0.4 < x < 0.9, x                      # the code's centre, right of the middle
    finally:
        qr.zxingcpp = saved


def test_x_frac_agrees_between_the_readers():
    if qr.zxingcpp is None:
        return
    img = synthetic()
    zx = dict(qr.QRReader()._zxing(img))
    saved, qr.zxingcpp = qr.zxingcpp, None
    try:
        cv = dict(qr.QRReader().read(img))
    finally:
        qr.zxingcpp = saved
    assert abs(zx['clue: medical room'] - cv['clue: medical room']) < 0.02, (zx, cv)


def _video(path, frames, fps=10):
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), fps, (frames[0].shape[1], frames[0].shape[0]))
    for f in frames:
        w.write(f)
    w.release()


class FakeStream:
    """A stream that never ends (an RTSP camera): read() takes dt s; counts opens and releases."""
    opened = released = 0

    def __init__(self, frame, dt=0.05, ok=True, boom=False):
        self.frame, self.dt, self.ok, self.boom = frame, dt, ok, boom
        self.open = ok
        FakeStream.opened += ok

    def isOpened(self):
        return self.open

    def read(self):
        time.sleep(self.dt)
        if self.boom:
            raise RuntimeError('stream broke')
        return True, self.frame

    def release(self):
        if self.open:
            FakeStream.released += 1
        self.open = False


def _wait(cam, s=6.0):
    end = time.monotonic() + s
    while cam.busy() and time.monotonic() < end:
        time.sleep(0.02)
    return not cam.busy()


def test_grab_reads_saves_and_closes():
    """A real video file through the real opener: the code read, the last frame saved, closed."""
    tmp = tempfile.mkdtemp(prefix='bodycam_')
    path = os.path.join(tmp, 'stream.avi')
    _video(path, [synthetic('body code')] * 300)
    got, logs = [], []
    cam = BodyCameraGrab(path, qr.QRReader(), lambda t, x: got.append((t, x)), log=logs.append,
                         save_dir=tmp, read_s=0.5, max_s=2.0, every_s=0.1)
    t0 = time.monotonic()
    assert cam.grab('120000_body_centre')
    assert _wait(cam), logs
    assert time.monotonic() - t0 < 2.5, 'closed within max_s'
    assert got and got[0][0] == 'body code', (got, logs)
    assert not cam.is_open and os.path.exists(os.path.join(tmp, '120000_body_centre.jpg')), logs
    assert any('closed after' in m for m in logs), logs


def test_endless_stream_is_closed_within_max_s():
    FakeStream.opened = FakeStream.released = 0
    logs = []
    cam = BodyCameraGrab('rtsp://x', qr.QRReader(), lambda t, x: None, log=logs.append,
                         read_s=5.0, max_s=0.6, opener=lambda u: FakeStream(synthetic('x'), dt=0.05))
    t0 = time.monotonic()
    cam.grab('a')
    assert _wait(cam)
    assert time.monotonic() - t0 < 1.0, time.monotonic() - t0
    assert FakeStream.opened == 1 and FakeStream.released == 1 and not cam.is_open, logs


def test_a_broken_stream_or_reader_still_closes():
    FakeStream.opened = FakeStream.released = 0

    class Bad:
        def read(self, img):
            raise ValueError('bad frame')
    logs = []
    cam = BodyCameraGrab('rtsp://x', Bad(), lambda t, x: None, log=logs.append, read_s=0.3, max_s=1.0,
                         opener=lambda u: FakeStream(synthetic('x'), dt=0.02))
    cam.grab('a')
    assert _wait(cam)
    cam2 = BodyCameraGrab('rtsp://x', qr.QRReader(), lambda t, x: None, log=logs.append, read_s=0.3,
                          max_s=1.0, opener=lambda u: FakeStream(synthetic('x'), boom=True))
    cam2.grab('b')
    assert _wait(cam2)
    assert FakeStream.opened == 2 and FakeStream.released == 2, logs
    assert not cam.is_open and not cam2.is_open
    assert any('QR read failed' in m for m in logs) and any('stream broke' in m for m in logs), logs


def test_cannot_open_says_so_once_and_never_raises():
    logs = []
    cam = BodyCameraGrab('rtsp://x', qr.QRReader(), lambda t, x: None, log=logs.append,
                         opener=lambda u: FakeStream(None, ok=False))
    for _ in range(3):
        cam.grab('a')
        assert _wait(cam)
    assert cam.failed == 3 and sum('cannot open' in m for m in logs) == 1, logs
    cam_none = BodyCameraGrab('/nonexistent/stream.avi', qr.QRReader(), lambda t, x: None, log=logs.append,
                              max_s=1.0, open_timeout_s=0.5)
    cam_none.grab('b')
    assert _wait(cam_none) and cam_none.failed == 1 and not cam_none.is_open


def test_one_grab_at_a_time_and_stop_closes():
    FakeStream.opened = FakeStream.released = 0
    logs = []
    cam = BodyCameraGrab('rtsp://x', qr.QRReader(), lambda t, x: None, log=logs.append, read_s=5.0,
                         max_s=5.0, opener=lambda u: FakeStream(synthetic('x'), dt=0.05))
    assert cam.grab('a')
    time.sleep(0.2)
    assert cam.is_open
    assert not cam.grab('b') and cam.skipped == 1, logs
    t0 = time.monotonic()
    cam.stop()                                       # shutdown: the open stream is closed now
    assert time.monotonic() - t0 < 1.0 and not cam.busy() and not cam.is_open
    assert FakeStream.released == 1
    assert not cam.grab('c'), 'no grabs after stop'


def test_more_reads_in_the_same_window_and_a_last_try_v52():
    """21 Nov V52: every 0.1 s, not 0.3 s, in the same window; the last frame read once more."""
    class Count:
        def __init__(self):
            self.n = 0

        def read(self, img):
            self.n += 1
            return []
    r = Count()
    logs = []
    cam = BodyCameraGrab('rtsp://x', r, lambda t, x: None, log=logs.append, read_s=1.0, max_s=2.3,
                         opener=lambda u: FakeStream(synthetic('x'), dt=0.03))
    assert cam.every_s == 0.1
    t0 = time.monotonic()
    cam.grab('a')
    assert _wait(cam)
    assert time.monotonic() - t0 < 2.5                      # the window is no longer
    assert r.n >= 9, (r.n, logs)                            # ~10 tries, was ~3


if __name__ == '__main__':
    n = 0
    for k, v in list(globals().items()):
        if k.startswith('test_') and callable(v):
            v()
            n += 1
    print(f'{n} tests passed ({"with" if qr.zxingcpp else "without"} zxing-cpp)')
