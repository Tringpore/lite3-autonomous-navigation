"""
Curtain / QR code / survivor detector core: the model, geometry, depth and the service answer.

No ROS in here. Used by:
  - survivor_live.py   the /curtain_detector/check service (`ros2 run lite3_tiles
                       curtain_detector`), the stream harness and offline mode;
  - curtain_model.py   the load() / detect() plug-in for curtain_service
                       (docs/CURTAIN_MODEL.md).

The answer contract the tile executor parses (tile_executor_node._curtain_check):
  {"detections": [{"bearing_deg": b, "confidence": c}, ...]}   b in degrees, + = left
Every entry in "detections" must have a numeric bearing_deg and confidence, or the executor
throws the WHOLE answer away. Extra keys are ignored by it.
"""
import argparse
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import time

import cv2
import numpy as np

QR_WORDS = ('qr',)                       # class names containing one of these = QR code
CURTAIN_WORDS = ('curtain',)             # ... = curtain (the only class that gets a distance)
SURVIVOR_WORDS = ('survivor', 'person')  # ... = survivor
DEPTH_MIN, DEPTH_MAX = 0.15, 8.0         # metres; readings outside this count as invalid
# Orbbec Gemini 335 colour stream at 640 x 480: fx 461.6 in the drive1 bag's camera_info = 69.5
# deg. Used only until camera_info arrives.
DEFAULT_HFOV_DEG = 69.5
# HANDOFF.md, "Depth camera mount": base_link -> camera_link [0.252, -0.001, 0.074] m, 20 deg
# nose-down (measured 26 Oct).
CAM_XYZ = (0.252, -0.001, 0.074)
CAM_PITCH_DEG = 20.0
NEAR_BAND_M = 0.15                       # depth pixels this close to the range: the near surface
MIN_DEPTH_POINTS = 30                    # fewer depth points on the object: no range (relay is
#                                          320 x 240: a curtain 1 m away still has thousands)


# ============================================================ arguments shared by every mode
def add_detector_args(ap):
    """Add the model / cpu / distance options (every mode uses them)."""
    g = ap.add_argument_group('model')
    g.add_argument('--imgsz', type=int, default=0,
                   help='0 = the size the folder was exported at (read from metadata.yaml)')
    g.add_argument('--conf', type=float, default=0.45, help='score threshold for every class')
    g.add_argument('--class-conf', nargs='*', metavar='NAME=VALUE',
                   help='per-class threshold, e.g. --class-conf survivor=0.6 "qr code=0.3"')
    g.add_argument('--no-qr-read', action='store_true',
                   help='detect QR codes but do not decode their text')
    g.add_argument('--qr-scan-all', action='store_true',
                   help='STREAM/OFFLINE: also scan the whole frame for a QR code when the '
                        'model finds none')
    g.add_argument('--hfov-deg', type=float, default=DEFAULT_HFOV_DEG,
                   help='horizontal field of view used for bearings until camera_info arrives')

    g = ap.add_argument_group('cpu (do not starve the robot stack)')
    g.add_argument('--cores', default='',
                   help='pin to these cores, e.g. 0-3 (Linux; same effect as taskset)')
    g.add_argument('--nice', type=int, default=0, help='lower the priority, e.g. 10')

    g = ap.add_argument_group('distance')
    g.add_argument('--depth-pct', type=float, default=20,
                   help='percentile of the curtain depth pixels used as its distance '
                        '(50 = median)')
    g.add_argument('--cam-xyz', type=float, nargs=3, default=CAM_XYZ,
                   metavar=('X', 'Y', 'Z'),
                   help='camera position in the body frame (base_link), m (HANDOFF.md)')
    g.add_argument('--cam-pitch-deg', type=float, default=CAM_PITCH_DEG,
                   help='camera pitch, + = nose-down, deg (HANDOFF.md: 20)')
    g.add_argument('--depth-to-color-xyz', type=float, nargs=3, default=(0.0, 0.0, 0.0),
                   metavar=('X', 'Y', 'Z'),
                   help='depth optical frame origin in the colour optical frame, m (x right, '
                        'y down, z ahead; /tf_static camera_color_optical_frame -> '
                        'camera_depth_optical_frame). 0 = ignore the few-cm baseline')
    g.add_argument('--votes', type=int, default=2,
                   help='an object must appear in this many pictures')
    g.add_argument('--cluster-deg', type=float, default=6.0,
                   help='bearings closer than this are one object')
    g.add_argument('--save', default='~/survivor_test',
                   help='folder for annotated pictures + qr_codes.txt')
    return ap


def detector_args(model, **over):
    """
    Return an args namespace with the defaults of add_detector_args.

    For code that has no command line, e.g. curtain_model.py. Keyword names use underscores:
    detector_args(m, conf=0.5).
    """
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('model')
    add_detector_args(ap)
    args = ap.parse_args([str(model)])
    for k, v in over.items():
        if not hasattr(args, k):
            raise TypeError(f'unknown detector option {k!r}')
        setattr(args, k, v)
    return args


# ============================================================ helpers (no ROS, no model)
def parse_class_conf(items):
    """Parse ['survivor=0.6', 'qr code=0.3'] -> {'survivor': 0.6, 'qr code': 0.3}."""
    out = {}
    for item in items or []:
        name, _, val = item.rpartition('=')
        out[name.strip().lower()] = float(val)
    return out


def parse_cores(spec):
    """Parse '0-3,6' -> {0, 1, 2, 3, 6}."""
    out = set()
    for part in spec.split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            a, b = part.split('-')
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def apply_cpu_limits(args):
    """
    Pin to some cores and lower the priority, BEFORE the model is loaded.

    OpenVINO sizes its thread pool from the allowed cores. Linux only; harmless elsewhere.
    """
    if args.cores:
        if hasattr(os, 'sched_setaffinity'):
            os.sched_setaffinity(0, parse_cores(args.cores))
            print(f'[cpu] pinned to cores {sorted(parse_cores(args.cores))}')
        else:
            print('[cpu] --cores ignored (not Linux; use taskset there)')
    if args.nice and hasattr(os, 'nice'):
        try:
            os.nice(args.nice)
            print(f'[cpu] nice +{args.nice}')
        except OSError as e:
            print(f'[cpu] could not renice: {e}')
    cv2.setNumThreads(2)                  # OpenCV's own pool: keep it small


def exported_imgsz(path):
    """Return the imgsz an exported model folder was made for (metadata.yaml), or None."""
    meta = path / 'metadata.yaml' if path.is_dir() else None
    if meta is None or not meta.exists():
        return None
    text = meta.read_text(encoding='utf-8')
    try:
        import yaml
        sz = (yaml.safe_load(text) or {}).get('imgsz')
        if sz:
            return int(sz[0] if isinstance(sz, (list, tuple)) else sz)
    except ImportError:                    # no PyYAML: 'imgsz:\n- 640' or 'imgsz: 640'
        m = re.search(r'^imgsz:\s*(?:\n\s*-\s*)?\[?\s*(\d+)', text, re.M)
        if m:
            return int(m.group(1))
    except Exception:
        pass
    return None


def resolve_imgsz(path, requested):
    """Return the image size: the one baked into an export (metadata.yaml) beats --imgsz."""
    exported = exported_imgsz(path)
    if requested and exported and requested != exported:
        print(f'[model] --imgsz {requested} ignored: this export is {exported} px')
    return exported or requested or 640


def nan_to_none(x, nd=2):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), nd)


def median(vals):
    vals = [v for v in vals if v is not None and not math.isnan(v)]
    return float(np.median(vals)) if vals else float('nan')


@dataclass
class DepthFrame:
    arr: np.ndarray        # 2-D depth image
    scale: float           # metres per unit (0.001 for 16UC1 mm, 1.0 for 32FC1)
    stamp: float = 0.0     # header stamp in seconds (0 = unknown)
    # The depth camera's own K as (fx, cx, fy, cy, width, height) from its camera_info. None =
    # registered to colour (same pixels as the colour image; offline PNGs, depth_registration).
    k: tuple = None

    def k_for(self):
        """Return fx, cx, fy, cy for this frame's own size (camera_info scaled to it)."""
        fx, cx, fy, cy, w0, h0 = self.k
        sx, sy = self.arr.shape[1] / w0, self.arr.shape[0] / h0
        return fx * sx, cx * sx, fy * sy, cy * sy


def depth_k(msg):
    """Return a DepthFrame.k tuple from a sensor_msgs/CameraInfo, or None if it is empty."""
    if not msg.k[0] or msg.k[0] <= 0 or not msg.width or not msg.height:
        return None
    return (float(msg.k[0]), float(msg.k[2]), float(msg.k[4]), float(msg.k[5]),
            float(msg.width), float(msg.height))


def decode_depth(msg, k=None):
    """Decode a sensor_msgs/Image (16UC1 or 32FC1) to a DepthFrame, or None (other encoding)."""
    if msg.encoding == '16UC1':
        dtype, scale = np.uint16, 0.001
    elif msg.encoding == '32FC1':
        dtype, scale = np.float32, 1.0
    else:
        return None
    arr = np.frombuffer(msg.data, dtype)
    if bool(msg.is_bigendian) == np.little_endian:      # bytes in the other order than ours
        arr = arr.byteswap()
    arr = arr.reshape(msg.height, msg.step // arr.itemsize)[:, :msg.width]
    return DepthFrame(arr, scale, msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, k)


def nearest_depth(depths, stamp, slop):
    """
    Return the depth frame closest in time to a colour frame, or None if none within slop s.

    With no usable stamps (0) the newest depth frame is used.
    """
    if not depths:
        return None
    if stamp <= 0:
        return depths[-1]
    best = min(depths, key=lambda d: abs(d.stamp - stamp) if d.stamp > 0 else 1e9)
    if best.stamp <= 0:
        return depths[-1]
    return best if abs(best.stamp - stamp) <= slop else None


@dataclass
class Det:
    name: str
    kind: str                       # 'curtain' | 'qr' | 'survivor' | 'other'
    score: float
    box: tuple
    bearing: float = float('nan')          # camera bearing of the middle, + = left
    bearing_min: float = float('nan')      # right edge
    bearing_max: float = float('nan')      # left edge
    depth: float = float('nan')            # m along the camera axis (curtain only)
    range_m: float = float('nan')          # m from the body centre, horizontal (curtain only)
    bearing_body: float = float('nan')     # bearing seen from the body centre (curtain only)
    qr_text: str = ''


# ============================================================ aggregation over several frames
def aggregate(per_frame, votes, cluster_deg=6.0):
    """
    Merge the detections of several pictures into objects.

    per_frame: list (one per picture) of lists of Det. Detections of the same kind whose
    bearings are within cluster_deg are one object; it counts if seen in >= votes pictures.
    Returns a list of dicts with medians over the pictures it was seen in.
    """
    items = [(i, d) for i, ds in enumerate(per_frame) for d in ds]
    out = []
    for kind in sorted({d.kind for _, d in items}):
        ks = sorted((x for x in items if x[1].kind == kind),
                    key=lambda x: 0.0 if math.isnan(x[1].bearing) else x[1].bearing)
        clusters = []
        for i, d in ks:
            b = 0.0 if math.isnan(d.bearing) else d.bearing
            if clusters and abs(b - median([c[1].bearing if not math.isnan(c[1].bearing) else 0.0
                                            for c in clusters[-1]])) <= cluster_deg:
                clusters[-1].append((i, d))
            else:
                clusters.append([(i, d)])
        for c in clusters:
            frames_seen = {i for i, _ in c}
            if len(frames_seen) < votes:
                continue
            ds = [d for _, d in c]
            out.append({
                'kind': kind, 'name': ds[0].name, 'votes': len(frames_seen),
                'confidence': median([d.score for d in ds]),
                'bearing': median([d.bearing for d in ds]),
                'bearing_min': median([d.bearing_min for d in ds]),
                'bearing_max': median([d.bearing_max for d in ds]),
                'depth': median([d.depth for d in ds]),
                'range': median([d.range_m for d in ds]),
                'bearing_body': median([d.bearing_body for d in ds]),
                'qr_texts': sorted({d.qr_text for d in ds if d.qr_text}),
            })
    return out


def build_response(per_frame, n_asked, args, timing, depth_ok, extra=None):
    """Return the JSON answer of the service (also printed by --json offline)."""
    n_got = len(per_frame)
    # Votes out of the frames ASKED for: with frames lost on the bridge, fewer pictures must not
    # lower the bar (one frame alone would confirm a false curtain). n_got < votes: nothing.
    votes = max(1, min(args.votes, n_asked))
    objs = aggregate(per_frame, votes, args.cluster_deg)
    # A curtain without a bearing would make the executor drop the whole answer: never send one.
    curtains = sorted((o for o in objs if o['kind'] == 'curtain' and not math.isnan(o['bearing'])),
                      key=lambda o: -o['confidence'])
    qrs = [o for o in objs if o['kind'] == 'qr']
    survs = [o for o in objs if o['kind'] == 'survivor']
    others = {}
    for o in objs:
        if o['kind'] == 'other':
            others[o['name']] = others.get(o['name'], 0) + 1
    out = {
        'ok': True, 'frames': n_got, 'frames_asked': n_asked, 'depth': bool(depth_ok),
        # bearing_deg: seen from the BODY centre when depth gave a range (the executor casts its
        # ray from the /odom pose, and the lens is 0.252 m ahead of it: 1 m away at 20 deg the
        # two differ by ~4 deg), else from the camera. bearing_cam_deg: always the camera's.
        'detections': [{
            'bearing_deg': nan_to_none(o['bearing'] if math.isnan(o['bearing_body'])
                                       else o['bearing_body']),
            'bearing_cam_deg': nan_to_none(o['bearing']),
            'confidence': nan_to_none(o['confidence'], 3),
            'bearing_min_deg': nan_to_none(o['bearing_min']),
            'bearing_max_deg': nan_to_none(o['bearing_max']),
            'range_m': nan_to_none(o['range']),
            'depth_m': nan_to_none(o['depth']),
            'bearing_body_deg': nan_to_none(o['bearing_body']),
            'votes': o['votes']} for o in curtains],
        'curtain': {'detected': bool(curtains), 'count': len(curtains)},
        'qr_code': {'detected': bool(qrs), 'count': len(qrs),
                    'texts': sorted({t for o in qrs for t in o['qr_texts']})},
        'survivor': {'detected': bool(survs), 'count': len(survs)},
        'timing_ms': {k: round(v) for k, v in timing.items()},
    }
    if others:
        out['other'] = others
    if extra:
        out.update(extra)
    return out


# ============================================================ the model
class Detector:
    """
    The model + geometry + QR reader. No ROS in here, so it also runs offline.

    model: an already-loaded model (tests pass a stand-in); None = load args.model with
    Ultralytics. Images are BGR (OpenCV order) everywhere in this class.
    """

    def __init__(self, args, model=None):
        path = Path(args.model).expanduser()
        self.imgsz = resolve_imgsz(path, args.imgsz)
        if model is None:
            from ultralytics import YOLO
            model = YOLO(str(path), task='segment')
        self.model = model
        self.names = {int(k): str(v) for k, v in self.model.names.items()}
        self.conf = args.conf
        self.class_conf = parse_class_conf(args.class_conf)
        self.low_conf = min([self.conf, *self.class_conf.values()])
        self.kind_of = {i: self.kind(n) for i, n in self.names.items()}
        self.qr_ids = {i for i, k in self.kind_of.items() if k == 'qr'}
        self.read_qr_text = not args.no_qr_read
        self.qr_scan_all = getattr(args, 'qr_scan_all', False)
        self.depth_pct = args.depth_pct
        self.hfov = math.radians(getattr(args, 'hfov_deg', DEFAULT_HFOV_DEG))
        self.cam_x, self.cam_y, self.cam_z = args.cam_xyz       # camera in the body frame, m
        self.pitch = math.radians(getattr(args, 'cam_pitch_deg', CAM_PITCH_DEG))
        self.depth_to_color = tuple(getattr(args, 'depth_to_color_xyz', (0.0, 0.0, 0.0)))
        self._grid = None                                          # depth pixel indices (cache)
        self.qr = cv2.QRCodeDetector()
        # (fx, cx, width, fy, cy, height) from camera_info, set in ONE assignment: the service
        # thread reads it while camera_info arrives on another thread.
        self.intr = None
        self.warned_size = False
        self.save = Path(getattr(args, 'save', '~/survivor_test')).expanduser()
        self.qr_log = self.save / 'qr_codes.txt'
        self.qr_seen = set()
        self.n = 0
        t0 = time.perf_counter()
        for _ in range(2):                                         # warm-up (first call is slow)
            self.model(np.zeros((480, 640, 3), np.uint8), imgsz=self.imgsz, verbose=False)
        self.warmup_ms = (time.perf_counter() - t0) * 1000.0
        print(f'[model] {path.name}: classes {self.names}, imgsz {self.imgsz}, '
              f'warm-up {self.warmup_ms:.0f} ms')

    @staticmethod
    def kind(name):
        n = name.lower()
        if any(w in n for w in CURTAIN_WORDS):
            return 'curtain'
        if any(w in n for w in QR_WORDS):
            return 'qr'
        if any(w in n for w in SURVIVOR_WORDS):
            return 'survivor'
        return 'other'

    # ---------- geometry ----------
    def set_intrinsics(self, fx, cx, width, fy=None, cy=None, height=None):
        """Take the colour camera_info's K (fx, cx, fy, cy) for a width x height image."""
        if not (fx and fx > 0 and width and width > 0):
            return
        fy = float(fy) if fy and fy > 0 else float(fx)
        h = float(height) if height and height > 0 else None
        self.intr = (float(fx), float(cx), float(width), fy,
                     float(cy) if cy is not None and h else None, h)

    @property
    def has_intrinsics(self):
        return self.intr is not None

    @property
    def fx(self):
        return self.intr[0] if self.intr is not None else None

    @property
    def info_w(self):
        return self.intr[2] if self.intr is not None else None

    def _k(self, width, height):
        """Return fx, cx, fy, cy for a width x height image: camera_info, else the FOV."""
        intr = self.intr
        if intr is None:
            f = (width / 2.0) / math.tan(self.hfov / 2.0)
            return f, width / 2.0, f, height / 2.0
        fx, cx, w0, fy, cy, h0 = intr
        sx = width / w0
        sy = height / h0 if h0 else sx
        return fx * sx, cx * sx, fy * sy, (cy * sy if cy is not None else height / 2.0)

    def bearing(self, u, width):
        """
        Return the horizontal angle of image column u on the centre row: deg, + = left.

        The camera is pitched nose-down, so the ray through (u, cy) points cos(pitch) forward
        for every (u - cx) / fx sideways.
        """
        fx, cx = self._k(width, width)[:2]
        return math.degrees(math.atan2((cx - u) / fx, math.cos(self.pitch)))

    def depth_of(self, poly, xyxy, img_w, img_h, depth):
        """
        Return (depth m, range m, body bearing deg) of the object's near surface, or NaNs.

        The depth image need not match the colour image: with its own K (DepthFrame.k, from the
        depth camera_info) every valid depth pixel is turned into a 3-D point, moved by
        depth_color_xyz into the colour camera, projected into the colour image, and kept if it
        lands inside the object's outline. (The Gemini 335's raw depth and the depth relay are
        ~81 deg wide against the colour's ~70 deg: the same pixel is not the same direction.)
        Without a K the depth must be registered to colour, pixel for pixel, same size.

        The kept points go into the body frame (camera at cam_xyz, pitched nose-down by
        cam_pitch_deg). Range = a low percentile (depth_pct) of their horizontal distances from
        the body centre: a thin curtain can show the wall behind it, and the nearest surface is
        the curtain. Bearing = the direction of the points within NEAR_BAND_M of that range.
        Depth m = the same percentile of their depths along the colour lens axis.
        """
        nan3 = (float('nan'),) * 3
        if depth is None:
            return nan3
        d = depth.arr
        mask = np.zeros((img_h, img_w), np.uint8)
        if poly is not None and len(poly) >= 3:
            cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
        else:
            x1, y1, x2, y2 = (int(v) for v in xyxy)
            mask[max(0, y1):y2, max(0, x1):x2] = 1
        mask = cv2.erode(mask, np.ones((7, 7), np.uint8))          # stay off the edges
        dh, dw = d.shape[:2]
        fx, cx, fy, cy = self._k(img_w, img_h)
        if depth.k is None:
            if (dh, dw) != (img_h, img_w):
                # No depth K and another size: the pixels can't be matched (a resized mask
                # would sample the wrong pixels and give a wrong range, silently).
                if not self.warned_size:
                    print(f'[depth] depth is {dw}x{dh}, colour {img_w}x{img_h} and no depth '
                          f'camera_info: no range')
                    self.warned_size = True
                return nan3
            vs, us = np.nonzero(mask)
            z = d[vs, us].astype(np.float32) * depth.scale
            ok = (z > DEPTH_MIN) & (z < DEPTH_MAX)
            z, us, vs = z[ok], us[ok].astype(np.float32), vs[ok].astype(np.float32)
            x_right = (us - cx) * z / fx                 # colour optical frame: x right, y down
            y_down = (vs - cy) * z / fy
        else:
            dfx, dcx, dfy, dcy = depth.k_for()
            if self._grid is None or self._grid[0].shape != (dh, dw):
                self._grid = np.indices((dh, dw), dtype=np.float32)
            vv, uu = self._grid
            zd = d.astype(np.float32) * depth.scale
            ok = (zd > DEPTH_MIN) & (zd < DEPTH_MAX)
            zd, uu, vv = zd[ok], uu[ok], vv[ok]
            tx, ty, tz = self.depth_to_color
            x_right = (uu - dcx) * zd / dfx + tx         # into the colour camera's optical frame
            y_down = (vv - dcy) * zd / dfy + ty
            z = zd + tz
            front = z > DEPTH_MIN
            uc = np.full(z.shape, -1, np.int64)
            vc = np.full(z.shape, -1, np.int64)
            uc[front] = np.round(fx * x_right[front] / z[front] + cx).astype(np.int64)
            vc[front] = np.round(fy * y_down[front] / z[front] + cy).astype(np.int64)
            inside = front & (uc >= 0) & (uc < img_w) & (vc >= 0) & (vc < img_h)
            inside[inside] = mask[vc[inside], uc[inside]].astype(bool)
            z, x_right, y_down = z[inside], x_right[inside], y_down[inside]
        if z.size < MIN_DEPTH_POINTS:
            return nan3
        c, s = math.cos(self.pitch), math.sin(self.pitch)
        fwd = self.cam_x + z * c - y_down * s            # body frame: x forward, y left
        left = self.cam_y - x_right
        rng = np.hypot(fwd, left)
        r = float(np.percentile(rng, self.depth_pct))
        near = rng <= r + NEAR_BAND_M
        b = math.degrees(math.atan2(float(np.median(left[near])), float(np.median(fwd[near]))))
        return float(np.percentile(z, self.depth_pct)), r, b

    # ---------- QR reading ----------
    def read_qr(self, img, box=None):
        """Decode a QR code inside box (x1,y1,x2,y2) or the whole image; returns text or ''."""
        h, w = img.shape[:2]
        if box is None:
            crop = img
        else:
            x1, y1, x2, y2 = box
            pad = 0.15 * max(x2 - x1, y2 - y1)              # QR needs its white border
            x1, y1 = int(max(0, x1 - pad)), int(max(0, y1 - pad))
            x2, y2 = int(min(w, x2 + pad)), int(min(h, y2 + pad))
            crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            return ''
        side = min(crop.shape[:2])
        if side < 300:                                       # small QR: blow it up first
            f = 300.0 / max(side, 1)
            crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        for attempt in (gray, otsu):
            try:
                text, _pts, _ = self.qr.detectAndDecode(attempt)
            except cv2.error:
                continue
            if text:
                return text
        return ''

    def note_qr(self, text, bearing_deg):
        """Log each new QR text once to qr_codes.txt (stream / offline modes)."""
        if text in self.qr_seen:
            return False
        self.qr_seen.add(text)
        self.save.mkdir(parents=True, exist_ok=True)
        with open(self.qr_log, 'a', encoding='utf-8') as f:
            f.write(f'{time.strftime("%H:%M:%S")}\tframe {self.n:05d}\t'
                    f'{bearing_deg:+.1f} deg\t{text}\n')
        return True

    # ---------- one picture ----------
    def detect(self, img, depth=None):
        """Run the model once on a BGR picture; returns (Det list, ultralytics result, ms)."""
        t0 = time.perf_counter()
        r = self.model(img, imgsz=self.imgsz, conf=self.low_conf, verbose=False)[0]
        ms_model = (time.perf_counter() - t0) * 1000.0
        height, width = img.shape[:2]
        boxes = r.boxes
        polys = r.masks.xy if r.masks is not None else [None] * len(boxes)
        dets = []
        for poly, xyxy, c, score in zip(polys, boxes.xyxy.tolist(), boxes.cls.tolist(),
                                        boxes.conf.tolist()):
            cid = int(c)
            name = self.names.get(cid, str(cid))
            if score < self.class_conf.get(name.lower(), self.conf):
                continue
            kind = self.kind_of.get(cid, 'other')
            if poly is not None and len(poly) >= 3:          # left / right of the outline
                u_l, u_r = float(poly[:, 0].min()), float(poly[:, 0].max())
            else:
                u_l, u_r = float(xyxy[0]), float(xyxy[2])
            u_mid = (u_l + u_r) / 2.0
            d = Det(name=name, kind=kind, score=float(score), box=tuple(xyxy),
                    bearing=self.bearing(u_mid, width),
                    bearing_min=self.bearing(u_r, width), bearing_max=self.bearing(u_l, width))
            if kind == 'curtain':                            # only the curtain gets a distance
                d.depth, d.range_m, d.bearing_body = self.depth_of(poly, xyxy, width, height,
                                                                   depth)
            elif kind == 'qr' and self.read_qr_text:
                d.qr_text = self.read_qr(img, xyxy)
            dets.append(d)
        return dets, r, ms_model

    def process(self, img, depth=None):
        """Detect for the stream / offline modes; returns (log, picture, kinds, new QR texts)."""
        t0 = time.perf_counter()
        dets, r, ms_model = self.detect(img, depth)
        found, kinds, new_qr = [], [], []
        for d in dets:
            if d.kind == 'curtain':
                dtxt = f'{d.range_m:.2f} m' if not math.isnan(d.range_m) else 'no depth'
                found.append(f'{d.name} {d.bearing:+.1f} deg {dtxt} conf {d.score:.2f}')
            else:
                line = f'{d.name} detected conf {d.score:.2f}'
                if d.kind == 'qr':
                    line += f' "{d.qr_text}"' if d.qr_text else ' (unreadable)'
                    if d.qr_text and self.note_qr(d.qr_text, d.bearing):
                        new_qr.append(d.qr_text)
                found.append(line)
            kinds.append(d.name)
        if self.qr_scan_all and not any(d.kind == 'qr' for d in dets):
            text = self.read_qr(img)          # the model missed it: scan the whole frame
            if text:
                found.append(f'qr (scan only, model missed it) "{text}"')
                kinds.append('qr-scan')
                if self.note_qr(text, float('nan')):
                    new_qr.append(text)
        ms_total = (time.perf_counter() - t0) * 1000.0
        log = f'{ms_model:4.0f}/{ms_total:4.0f} ms | ' + ('; '.join(found) if found else 'nothing')
        return log, self.annotate(r, dets), kinds, new_qr

    def annotate(self, r, dets):
        vis = r.plot()
        for d in dets:
            x1, y1, x2, y2 = (int(v) for v in d.box)
            text = d.qr_text[:40] if d.kind == 'qr' and d.qr_text else ''
            if d.kind == 'curtain' and not math.isnan(d.range_m):
                text = f'{d.range_m:.2f} m'
            if text:
                y = int(min(vis.shape[0] - 8, y2 + 22))
                for colour, thick in (((0, 0, 0), 4), ((255, 255, 255), 1)):
                    cv2.putText(vis, text, (x1, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour,
                                thick, cv2.LINE_AA)
        return vis

    def save_vis(self, vis, kinds):
        self.save.mkdir(parents=True, exist_ok=True)
        if kinds:
            tag = '+'.join(sorted({k.replace(' ', '-') for k in kinds}))
            fname = f'hit_{tag}_{self.n:05d}.jpg'
        else:
            fname = f'none_{self.n:05d}.jpg'
        cv2.imwrite(str(self.save / fname), vis)
        self.n += 1
