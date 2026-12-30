#!/usr/bin/env python3
"""
Save the scene photos: colour JPEG and depth image at every /scene/trigger.

On each trigger, the colour frame and the depth image (16UC1, mm) the camera sees while the
robot holds still, and the trigger itself, go into one folder:

  python3 scene_snap.py --out ~/scene_<run>

Files: NNN_<reason>[_<view>]_<i>_<j>.jpg (the colour frame as the camera sent it, no OpenCV),
NNN_..._depth.npy (numpy uint16, H x W, mm; np.load), and index.jsonl (one line per photo:
the trigger JSON, the image stamps, the file names). The frames taken are the latest ones
--delay s after the trigger (the robot holds still for ~1 s).
Moves nothing; any number can run beside the scene node or fake_teammates.py --scene.
"""

import argparse
import json
import os
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String


def stamp(msg) -> float:
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


class SceneSnap(Node):
    def __init__(self, a):
        super().__init__('scene_snap')
        self.a = a
        os.makedirs(a.out, exist_ok=True)
        self.n = 0
        self.color = None
        self.depth = None
        self.pending = []                      # (due wall time, trigger dict, trigger stamp)
        self.create_subscription(CompressedImage, a.color, self.on_color, qos_profile_sensor_data)
        self.create_subscription(Image, a.depth, self.on_depth, qos_profile_sensor_data)
        self.create_subscription(String, '/scene/trigger', self.on_trigger, 10)
        self.create_timer(0.05, self.tick)
        self.get_logger().info(f'scene_snap: saving to {a.out} ({a.color}, {a.depth})')

    def on_color(self, msg):
        self.color = msg

    def on_depth(self, msg):
        self.depth = msg

    def on_trigger(self, msg):
        try:
            d = json.loads(msg.data)
        except ValueError:
            d = {'raw': msg.data}
        now = self.get_clock().now().nanoseconds * 1e-9
        self.pending.append((time.monotonic() + self.a.delay, d, now))

    def tick(self):
        while self.pending and time.monotonic() >= self.pending[0][0]:
            _, d, t_trig = self.pending.pop(0)
            self.save(d, t_trig)

    def save(self, d, t_trig):
        self.n += 1
        tile = d.get('room') or d.get('tile') or []
        name = f'{self.n:03d}_{d.get("reason", "photo")}'
        if d.get('view'):
            name += f'_{d["view"]}'
        if len(tile) == 2:
            name += f'_{tile[0]}_{tile[1]}'
        rec = {'n': self.n, 'trigger': d, 'trigger_t': round(t_trig, 3)}
        if self.color is not None:
            path = os.path.join(self.a.out, name + '.jpg')
            with open(path, 'wb') as f:
                f.write(bytes(self.color.data))
            rec['color'], rec['color_t'] = os.path.basename(path), round(stamp(self.color), 3)
        if self.depth is not None and self.depth.encoding in ('16UC1', 'mono16'):
            m = self.depth
            arr = np.frombuffer(bytes(m.data), dtype=np.uint16).reshape(m.height, m.step // 2)
            path = os.path.join(self.a.out, name + '_depth.npy')
            np.save(path, arr[:, :m.width])
            rec['depth'], rec['depth_t'] = os.path.basename(path), round(stamp(m), 3)
        with open(os.path.join(self.a.out, 'index.jsonl'), 'a') as f:
            f.write(json.dumps(rec) + '\n')
        self.get_logger().info(f'photo {self.n}: {name} '
                               f'(colour {"yes" if "color" in rec else "NO"}, '
                               f'depth {"yes" if "depth" in rec else "NO"})')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--out', default=os.path.expanduser('~/scene_photos'))
    ap.add_argument('--color', default='/camera/color/image_raw/compressed')
    ap.add_argument('--depth', default='/camera/depth_relay/image_raw')
    ap.add_argument('--delay', type=float, default=0.4, help='s after the trigger')
    a = ap.parse_args()
    a.out = os.path.expanduser(a.out)
    rclpy.init()
    node = SceneSnap(a)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
