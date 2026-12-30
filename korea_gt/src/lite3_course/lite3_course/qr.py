"""QR codes, decoded locally with OpenCV (no server).

Measured on our printed codes (6 cm and 9 cm), 12 Nov 2026: the plain decoder read 0 of 258 frames,
enlarging the frame 2x first read 35. OpenCV needs the code at least ~37 px wide in the image, so the
reading range is about 12.5 x the code's width in metres (6 cm: 0.75 m, 9 cm: 1.1 m): the robot has to
walk up to a code and hold still. deep=True also tries 3x with contrast and four enlarged tiles (44
frames in all) but costs several times more CPU per frame.

19 Nov: zxing-cpp first (`pip install zxing-cpp`; OpenCV as before if it is missing or reads nothing).
V6 bag, 451 colour frames of a room look: OpenCV read the room's code 'J' in 7, zxing-cpp (grayscale,
2x) in 71; on the robot body camera's 1280x720 frame it read the left partition's code that OpenCV
located but never decoded (OpenCV 4.6 and 4.11, straightened or not). ~5 ms a frame at 2x.
"""
import cv2

try:
    import zxingcpp
except ImportError:                       # not installed: OpenCV only
    zxingcpp = None


class QRReader:
    def __init__(self, deep=False, zx_scale=2.0):
        self.det = cv2.QRCodeDetector()
        self.deep = deep
        self.clahe = cv2.createCLAHE(3.0, (8, 8))
        self.zx_scale = zx_scale
        self.backend = 'zxing-cpp + opencv' if zxingcpp is not None else 'opencv'

    def _zxing(self, img):
        """zxing-cpp on the grayscale image enlarged zx_scale x (then as it is): [(text, x_frac)]."""
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        w = g.shape[1]
        fmt = getattr(zxingcpp.BarcodeFormat, 'QRCode', None)
        out = {}
        for scale in (self.zx_scale, 1.0):
            im = g if scale == 1.0 else cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            try:
                res = zxingcpp.read_barcodes(im, formats=fmt) if fmt is not None else zxingcpp.read_barcodes(im)
            except Exception:                       # a bad frame never stops the node
                continue
            for r in res:
                if not getattr(r, 'valid', True) or not r.text:
                    continue
                p = r.position
                xs = [p.top_left.x, p.top_right.x, p.bottom_right.x, p.bottom_left.x]
                out.setdefault(r.text, min(1.0, max(0.0, sum(xs) / 4.0 / scale / w)))
            if out:
                break
        return list(out.items())

    def _decode(self, img):
        """One image -> [(text, x centre in pixels of THIS image)]. Multi first, then the single
        decoder (it reads codes Multi misses: small or near the image edge)."""
        try:
            ok, texts, pts, _ = self.det.detectAndDecodeMulti(img)
            found = [(t, float(p[:, 0].mean())) for t, p in zip(texts, pts) if t] if ok and pts is not None else []
            if not found:
                t, p, _ = self.det.detectAndDecode(img)
                if t and p is not None:
                    found = [(t, float(p.reshape(-1, 2)[:, 0].mean()))]
            return found
        except cv2.error:
            return []

    def _variants(self, g):
        """Bigger copies of the grey image: (scale, x offset in the original, image, is_tile)."""
        yield 2, 0, cv2.resize(g, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), False
        if not self.deep:
            return
        cl = self.clahe.apply(g)
        yield 3, 0, cv2.resize(cl, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC), False
        h, w = g.shape
        for y0 in (0, h // 2):
            for x0 in (0, w // 2):
                tile = cl[y0:y0 + h // 2 + 40, x0:x0 + w // 2 + 40]
                yield 3, x0, cv2.resize(tile, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC), True

    def read(self, img):
        """BGR image -> list of (text, x_frac) for every decoded code (x_frac = centre, 0 left .. 1 right).
        The plain image is tried first (fast); if nothing is read, an enlarged copy is (see the top)."""
        if zxingcpp is not None:
            got = self._zxing(img)
            if got:
                return got
        w = img.shape[1]
        found = self._decode(img)
        if found:
            return [(t, x / w) for t, x in found]
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        out = {}
        for scale, x0, src, is_tile in self._variants(g):
            for t, x in self._decode(src):
                out.setdefault(t, (x0 + x / scale) / w)
            if out and not is_tile:
                break
        return list(out.items())
