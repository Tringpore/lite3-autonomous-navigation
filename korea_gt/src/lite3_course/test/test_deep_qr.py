"""The deep QR read of saved photos (deep_qr.py, 21 Nov). No ROS."""
import os
import time

import cv2
import numpy as np

from lite3_course import deep_qr

HERE = os.path.dirname(os.path.abspath(__file__))


def test_v54_right_view_reads_j_that_the_live_read_missed():
    """V54's body camera frame at the right view: 'J', never read live (zxing-cpp only)."""
    if deep_qr.zxingcpp is None:
        print('skip: no zxing-cpp')
        return
    img = cv2.imread(os.path.join(HERE, 'data', 'qr', 'v54_body_right_J.jpg'))
    texts, tries, dt = deep_qr.deep_read(img, known={'My friend is in the market.'})
    assert texts == ['J'], (texts, tries)
    assert dt < 8.0


def test_gives_up_on_budget_tries_and_stop():
    calls = []

    def fake(im):
        calls.append(im.shape)
        return []
    saved, deep_qr.decode = deep_qr.decode, fake
    try:
        img = np.full((480, 640), 200, np.uint8)
        texts, tries, _ = deep_qr.deep_read(img, max_tries=7)
        assert texts == [] and tries == 7 and len(calls) == 7
        texts, tries, _ = deep_qr.deep_read(img, stop=lambda: True)
        assert tries == 0
        t = [0.0]

        def clock():
            t[0] += 1.0
            return t[0]
        texts, tries, _ = deep_qr.deep_read(img, budget_s=3.5, clock=clock)
        assert tries <= 3, tries
    finally:
        deep_qr.decode = saved


def test_a_known_code_does_not_stop_it_a_new_one_does():
    seq = [['A'], ['A'], ['B'], ['C']]

    def fake(im):
        return seq.pop(0) if seq else []
    saved, deep_qr.decode = deep_qr.decode, fake
    try:
        texts, tries, _ = deep_qr.deep_read(np.zeros((100, 100), np.uint8), known={'A'})
        assert texts == ['B'] and tries == 3, (texts, tries)
    finally:
        deep_qr.decode = saved


def test_background_reader_reports_with_the_room_and_never_twice():
    got, logs = [], []
    saved_z, saved_d = deep_qr.zxingcpp, deep_qr.decode
    deep_qr.zxingcpp = object()                       # (enabled without the library)
    deep_qr.decode = lambda im: ['J']
    try:
        d = deep_qr.DeepQR(lambda text, room: got.append((text, room)), log=logs.append,
                           imread=lambda p: np.zeros((50, 50), np.uint8))
        assert d.add({'room': [0, 1], 'view': 'right'}, ['a.jpg', 'b.jpg'], known=set())
        end = time.monotonic() + 5
        while (d.thread.is_alive() or not got) and time.monotonic() < end:
            time.sleep(0.02)
        assert got == [('J', {'room': [0, 1], 'view': 'right'})], (got, logs)
        assert any('nothing after' in m for m in logs), logs     # b.jpg: 'J' is known now
        d.stop()
        assert not d.add({}, ['c.jpg'])
    finally:
        deep_qr.zxingcpp, deep_qr.decode = saved_z, saved_d


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
    print('deep QR tests passed')
