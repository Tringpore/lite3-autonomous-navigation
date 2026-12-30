# Curtain model: what the robot needs from you

The robot's lidar sees a hanging curtain as a solid wall. So without help it can't go through a
curtain, and a tile behind one looks like a dead-end "room". The robot side is already built: when
it stands near a wall it hasn't checked, it asks **one** question, "is any of this a curtain?", and
a small service on the robot answers by calling **your model** on one camera frame.

You only write a plain Python file with two functions. No ROS is needed in it.

## 1. The file

One Python file, for example `curtain_model.py`, with:

```python
def load():
    """Called once when the service starts. Load weights, pick the device, warm up."""
    return model            # anything; it is passed back to detect()

def detect(model, image_rgb):
    """
    image_rgb: numpy uint8 array, H x W x 3, RGB order (not BGR), one colour frame.
    Return one dict per CURTAIN in the image (no other classes):
        [{"box": [x1, y1, x2, y2], "confidence": c}, ...]
    box: pixels of image_rgb (x to the right, y down), x1 < x2.
    confidence: 0..1.
    Return [] when there is no curtain.
    """
```

A worked example of the format (not a real detector) is in
[`tools/curtain_model_example.py`](../korea_gt/src/lite3_tiles/tools/curtain_model_example.py).

What the robot does with your answer:

- It takes the **horizontal middle of each box**, `(x1 + x2) / 2`, turns it into an angle from
  the camera's axis, and marks the wall at that angle as a curtain.
- Only the horizontal position matters. The box height and y don't need to be precise.
- Boxes with confidence **below 0.5 are ignored**.

## 2. The input you'll get

- **One frame** from the robot's RealSense colour camera, `/camera/color/image_raw/compressed`,
  decoded to RGB. In our runs that was **640 x 480**. Read the size from the array; don't assume it.
- The robot is **standing still** on a flat tile, facing roughly towards the wall it asks about.
  That wall is 0.3 to 2.5 m away and within about 35 degrees of the image centre.
- The camera is at about 0.3 m height on a quadruped, so it looks up at the walls.
- The curtain may fill most of the frame (close up) or only part of it, and may be cut off at
  the image edge.
- **The tiles on both sides of a curtain are always flat floor.** The robot only asks about walls
  between flat tiles, so you won't see the wooden modules (ladder, blocks, slope, stairs) right
  behind a curtain. They may still be elsewhere in the picture.
- Example frames from our lab:
  - `scene_F3`, `scene_F5`: room photos of the grey panels and the wooden walls, with no curtain;
  - a recording facing the lab's brown-paper curtain is still to be taken. We'll send frames
    from it.

  Ask for these if you want them as images.

## 3. What matters most

1. **No false curtains.** If you call a real wall a curtain, the robot walks into it slowly. That
   counts as a collision, −10 in booklet v5.1. Only report a curtain when you are sure.
2. **Missing a curtain is less bad.** The robot keeps it as a wall and explores elsewhere. It may
   miss the area behind the curtain.
3. **Look-alikes to reject:**
   - the wooden (OSB) walls, which are brown too;
   - the grey panels;
   - the aluminium frame;
   - people standing outside the arena;
   - the poster and QR sheets taped to the walls.
4. **Speed:** under about **1 s per call** on the robot's computer, which has no GPU we know of, so
   plan for CPU. The robot stands still while it waits. `load()` may take longer; it runs once at
   start.

## 4. The robot's computer

- `robot` (robot-pc): Ubuntu 22.04, **Python 3.10**, ROS 2 Humble.
- **OpenCV 4.5.4** and **Pillow 9.0.1** are installed.
- Tell us any other packages and versions you need, such as `torch` or `onnxruntime`, and the
  install command. We'll install them in our user account on robot-pc. We never touch the course
  team's System Computer.
- Keep the weights next to the `.py` file and load them by a path relative to it:
  `os.path.dirname(__file__)`.
- Don't open the camera or subscribe to ROS yourself. The service gives you the frame. A
  continuous camera stream slows the robot's IMU through the course bridge, and the robot then
  loses its position.

## 5. How to try it

On your own machine, with any JPEG:

```bash
python3 -c "
import importlib.util, numpy as np
from PIL import Image
s = importlib.util.spec_from_file_location('m', 'curtain_model.py'); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
model = m.load()
print(m.detect(model, np.asarray(Image.open('frame.jpg').convert('RGB'))))
"
```

On the robot (we'll do this with you), first in one terminal:

```bash
ros2 run lite3_tiles curtain_service --ros-args -p model_file:=$HOME/curtain/curtain_model.py -p save_dir:=$HOME/curtain_checks
```

Then, in another terminal, one check:

```bash
ros2 service call /curtain_detector/check std_srvs/srv/Trigger
```

The answer looks like `{"detections": [{"bearing_deg": 12.3, "confidence": 0.82, "box": [...]}], "ms": 640}`.
With `save_dir` set, every frame the robot checked and its answer are saved there, so we can look
at its mistakes together.

## 6. Checklist to hand over

- [ ] `curtain_model.py` with `load()` and `detect(model, image_rgb)` as above, curtains only.
- [ ] The weights file(s), loaded relative to the `.py` file.
- [ ] The list of pip packages with versions, tested on Python 3.10.
- [ ] Time per `detect()` on a CPU (your laptop is fine as a first guess).
- [ ] Results on our frames: which curtains it found, and **any false curtains** on the walls.
- [ ] The confidence you'd trust, if it's not 0.5.
