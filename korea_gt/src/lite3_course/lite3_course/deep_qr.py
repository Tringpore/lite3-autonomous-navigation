"""A deeper QR read of saved room photos, in the background, while the robot goes on (21 Nov).

V52-V54: the VLM saw a second QR code in the room's right-hand photo ('qr_code_visible') but the
live readers never decoded it (the body camera's stream opened late there; the colour camera's
frames are read every qr_every-th, whole). This reads the saved photos (the colour camera's and
the body camera's last frame) harder: the whole image enlarged, each code OpenCV finds straightened
(22 Nov: a code seen at a steep angle), then overlapping pieces enlarged
2-4x, each also contrast-boosted (CLAHE), sharpened and as black and white at a few thresholds,
cheapest first. It gives up on a photo at the first code not read in that room before, after the
last try, or after budget_s; on a room after room_budget_s; and at stop(). One room at a time, in
its own thread at low CPU priority (os.nice): no camera is opened, nothing goes over the course
bridge, the robot never waits for it. zxing-cpp only (OpenCV has no QR decoder on the robot).
No ROS.
"""
import os
import queue
import threading
import time

try:
    import zxingcpp
except ImportError:                       # not installed: the deep read is off (said once)
    zxingcpp = None


def variants(gray):
    """Yield (name, image) to try, cheapest first: whole, then pieces, each plain then filtered."""
    import cv2
    h, w = gray.shape[:2]
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

    def filtered(name, im):
        yield name, im
        yield name + '+clahe', clahe.apply(im)
        blur = cv2.GaussianBlur(im, (0, 0), 1.0)
        yield name + '+sharp', cv2.addWeighted(im, 1.8, blur, -0.8, 0)
        for thr in (None, 100, 150):
            if thr is None:
                _, bw = cv2.threshold(im, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                yield name + '+otsu', bw
            else:
                _, bw = cv2.threshold(im, thr, 255, cv2.THRESH_BINARY)
                yield name + f'+bw{thr}', bw

    yield 'whole', gray
    yield from filtered('whole x2', cv2.resize(gray, None, fx=2, fy=2,
                                               interpolation=cv2.INTER_CUBIC))
    yield from straightened(gray)
    # overlapping pieces: halves of the image (each 60 % wide / tall), then thirds
    for n, scale in ((2, 2.0), (3, 3.0), (4, 4.0)):
        pw, ph = int(w * 1.2 / n), int(h * 1.2 / n)
        xs = [int(k * (w - pw) / max(n - 1, 1)) for k in range(n)]
        ys = [int(k * (h - ph) / max(n - 1, 1)) for k in range(n)]
        for y0 in ys:
            for x0 in xs:
                piece = gray[y0:y0 + ph, x0:x0 + pw]
                big = cv2.resize(piece, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                yield from filtered(f'{n}x{n} piece ({x0},{y0}) x{scale:g}', big)


def straightened(gray, nudges=4, module_px=12):
    """Yield (name, image): each QR code OpenCV can find, warped back to a flat square (22 Nov).
    A code on a side wall seen at a steep angle looks squashed, and no enlarging reads it: the 21 Nov
    right-wall 'J' (body and colour camera) was read by none of the variants here, and by this at once.
    OpenCV's detector still finds the corners on the robot (only its decoder needs QUIRC). The corners
    are a pixel or two off and their order is not reliable, so each code is tried in its 4 rotations at
    3 sizes (versions 2, 1, 3), then with the corners nudged a little (fixed seed: the same each time)."""
    import cv2
    import numpy as np
    det = cv2.QRCodeDetector()
    quads = []
    for scale in (1, 2):
        g = gray if scale == 1 else cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        try:
            ok, pts = det.detectMulti(g)
        except cv2.error:
            continue
        if ok and pts is not None:
            quads += [q / scale for q in np.asarray(pts, np.float32)]
    rng = np.random.default_rng(0)
    for k, quad in enumerate(quads):
        for nudge in range(nudges + 1):
            q0 = quad if nudge == 0 else quad + rng.uniform(-2.0, 2.0, quad.shape).astype(np.float32)
            for rot in range(4):
                q = np.roll(q0, -rot, axis=0)
                for n in (25, 21, 29):
                    size, o = (n + 8) * module_px, 4 * module_px
                    dst = np.array([(o, o), (o + n * module_px, o), (o + n * module_px, o + n * module_px),
                                    (o, o + n * module_px)], np.float32)
                    h = cv2.getPerspectiveTransform(q, dst)
                    flat = cv2.warpPerspective(gray, h, (size, size), flags=cv2.INTER_CUBIC, borderValue=255)
                    yield f'straightened code {k} nudge {nudge} rot {rot} v{(n - 17) // 4}', flat


def decode(im):
    """Return the texts zxing-cpp reads in a grayscale image (QR codes only)."""
    fmt = getattr(zxingcpp.BarcodeFormat, 'QRCode', None)
    res = zxingcpp.read_barcodes(im, formats=fmt) if fmt is not None else zxingcpp.read_barcodes(im)
    return [r.text for r in res if r.text]


def deep_read(img, known=(), budget_s=8.0, max_tries=400, stop=None, clock=time.monotonic):
    """
    Read a BGR / grayscale image hard; return (new texts, tries, seconds).

    Stops at the first text not in `known`, after max_tries variants, after budget_s, or when
    stop() is true.
    """
    import cv2
    t0 = clock()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    tries = 0
    for _, im in variants(gray):
        if tries >= max_tries or clock() - t0 > budget_s or (stop is not None and stop()):
            break
        tries += 1
        new = [t for t in decode(im) if t not in known]
        if new:
            return sorted(set(new)), tries, clock() - t0
    return [], tries, clock() - t0


class DeepQR:
    """One room's photos at a time, in a background thread (see the top)."""

    def __init__(self, on_code, log=print, budget_s=8.0, room_budget_s=20.0, max_tries=400,
                 nice=10, imread=None):
        self.on_code, self.log = on_code, log
        self.budget_s, self.room_budget_s, self.max_tries = budget_s, room_budget_s, max_tries
        self.nice = nice
        self.imread = imread
        self.jobs = queue.Queue()
        self.stopping = False
        self.done = []                         # (name, texts, tries, seconds) per photo read
        self.thread = None
        if zxingcpp is None:
            self.log('deep QR read: no zxing-cpp, off')

    @property
    def enabled(self):
        return zxingcpp is not None

    def add(self, room, paths, known=()):
        """Queue a room's saved photos (read in order) for a deep read; known: codes read."""
        if not self.enabled or self.stopping or not paths:
            return False
        self.jobs.put((room, list(paths), set(known)))
        if self.thread is None or not self.thread.is_alive():
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()
        return True

    def stop(self, wait_s=1.0):
        self.stopping = True
        t = self.thread
        if t is not None and t.is_alive():
            t.join(wait_s)

    def _read_image(self, path):
        if self.imread is not None:
            return self.imread(path)
        import cv2
        return cv2.imread(path)

    def _run(self):
        try:
            os.nice(self.nice)                 # (the thread's own priority on Linux)
        except (OSError, AttributeError):
            pass
        while not self.stopping:
            try:
                room, paths, known = self.jobs.get(timeout=0.5)
            except queue.Empty:
                return
            t_room = time.monotonic()
            for path in paths:
                left = self.room_budget_s - (time.monotonic() - t_room)
                if self.stopping or left <= 0:
                    if left <= 0:
                        self.log(f'deep QR read, room {room}: {self.room_budget_s:.0f} s used, '
                                 'the rest given up')
                    break
                name = os.path.splitext(os.path.basename(path))[0]
                try:
                    img = self._read_image(path)
                    if img is None:
                        continue
                    texts, tries, dt = deep_read(img, known, min(self.budget_s, left),
                                                 self.max_tries, lambda: self.stopping)
                except Exception as e:         # a bad file never stops the reads or the node
                    self.log(f'deep QR read {name}: {e}')
                    continue
                self.done.append((name, texts, tries, dt))
                if texts:
                    self.log(f'deep QR read {name}: {texts} after {tries} tries ({dt:.1f} s)')
                    for text in texts:
                        known.add(text)
                        self.on_code(text, room)
                else:
                    self.log(f'deep QR read {name}: nothing after {tries} tries ({dt:.1f} s): '
                             'given up')
