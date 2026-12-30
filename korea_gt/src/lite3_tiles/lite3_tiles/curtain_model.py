r"""
The YOLO11-seg curtain model as a curtain_service plug-in (docs/CURTAIN_MODEL.md).

  CURTAIN_MODEL=~/models/v3/int8_480 ros2 run lite3_tiles curtain_service --ros-args \
      -p model_file:=$HOME/korea_gt/src/lite3_tiles/lite3_tiles/curtain_model.py

(the path of this file: the source tree, or the installed copy). That service takes ONE colour
frame per call and has no depth: the bearing only. The richer service (3 frames, votes, range
from depth) is `ros2 run lite3_tiles curtain_detector <model>`. Both offer
/curtain_detector/check: run one, never both.

Which model: the CURTAIN_MODEL environment variable (a folder such as ~/models/v3/int8_480, or a
.pt), else `model/` next to this file. CURTAIN_CONF overrides the score threshold (0.45).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
try:
    from lite3_tiles.curtain_core import Detector, detector_args
except ImportError:             # loaded by file path with the package not on sys.path
    sys.path.insert(0, os.path.dirname(HERE))
    from lite3_tiles.curtain_core import Detector, detector_args


def load():
    """Load the model once (and warm it up); returns the Detector."""
    path = os.path.expanduser(os.environ.get('CURTAIN_MODEL', os.path.join(HERE, 'model')))
    if not os.path.exists(path):
        raise FileNotFoundError(f'no model at {path} (set CURTAIN_MODEL)')
    over = {'no_qr_read': True}                       # curtains only here: skip QR decoding
    if os.environ.get('CURTAIN_CONF'):
        over['conf'] = float(os.environ['CURTAIN_CONF'])
    return Detector(detector_args(path, **over))


def detect(model, image_rgb):
    """Return [{"box": [x1, y1, x2, y2], "confidence": c}] for each curtain in an RGB picture."""
    bgr = image_rgb[:, :, ::-1].copy()                # the detector works in OpenCV's BGR
    dets, _r, _ms = model.detect(bgr)
    return [{'box': [float(v) for v in d.box], 'confidence': float(d.score)}
            for d in dets if d.kind == 'curtain']
