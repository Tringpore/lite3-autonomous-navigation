r"""
An example curtain model file for curtain_service (the contract in docs/CURTAIN_MODEL.md).

Not a real detector: it calls any light-brown column band a curtain (the lab's paper curtain
against grey panels), only so the service can be tried end to end on the robot before the
teammate's model is in. Wooden walls are brown too: do not rely on it.

  ros2 run lite3_tiles curtain_service --ros-args \
      -p model_file:=$HOME/ws_tiles/src/lite3_tiles/tools/curtain_model_example.py
"""

import numpy as np


def load():
    """Load the model once (weights, device). Here: nothing to load."""
    return {'min_share': 0.35}


def detect(model, image_rgb):
    """Return [{"box": [x1, y1, x2, y2], "confidence": c}] for each curtain, pixels."""
    img = image_rgb.astype(np.float32)
    r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    tan = (r > 140) & (r > g + 8) & (g > b + 12)              # light brown paper
    h, w = tan.shape
    cols = tan[h // 4: 3 * h // 4].mean(axis=0) > model['min_share']
    out, start = [], None
    for x in range(w + 1):
        on = x < w and cols[x]
        if on and start is None:
            start = x
        elif not on and start is not None:
            if x - start >= w // 10:
                out.append({'box': [start, h // 4, x - 1, 3 * h // 4],
                            'confidence': float(min(0.9, 0.5 + (x - start) / w))})
            start = None
    return out
