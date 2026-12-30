"""YOLO person detector: a cheap, fast trigger for the scene query, and a second opinion on survivors.

  ros2 run lite3_course people_detector --ros-args -p model:=yolov8n.pt

  in   image_topic (default /camera/color/image_raw/compressed)
  out  /scene/people   std_msgs/String JSON {"stamp", "people": [{"x_frac", "conf", "box": [x1,y1,x2,y2]}]}
                       only when at least one person is seen (confidence >= conf)
  out  /scene/trigger  std_msgs/String JSON {"reason": "person"} when people_gate says so, so scene_node
                       photographs and asks the VLM. The mission tree still decides what the robot does.

Runs in its own thread at `rate_hz` on the newest frame only (never a backlog) with `threads` CPU threads,
so it cannot starve FAST-LIO / Nav2. Looks only; never publishes velocity.
COCO "person" only: it finds standing and seated people up close, and misses lying figures and far ones
(see the CV progress doc), so it never replaces the VLM.
"""
import json
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

from lite3_course.people_gate import PersonGate


class PeopleDetector(Node):
    def __init__(self):
        super().__init__('people_detector')
        p = lambda n, d: self.declare_parameter(n, d).value
        self.rate_hz = p('rate_hz', 2.0)
        self.conf = p('conf', 0.35)
        self.imgsz = p('imgsz', 640)
        self.trigger = p('trigger', True)
        self.gate = PersonGate(conf=self.conf, min_hits=p('min_hits', 2), window_s=p('window_s', 2.0),
                               cooldown_s=p('cooldown_s', 8.0))
        from ultralytics import YOLO          # imported here so a missing install gives a clear message
        import torch
        torch.set_num_threads(int(p('threads', 2)))
        self.model = YOLO(p('model', 'yolov8n.pt'))
        self.model.predict(np.zeros((480, 640, 3), np.uint8), imgsz=self.imgsz, verbose=False)   # warm-up
        self.frame, self.frame_t = None, 0.0
        self.pub_people = self.create_publisher(String, '/scene/people', 10)
        self.pub_trigger = self.create_publisher(String, '/scene/trigger', 10)
        self.create_subscription(CompressedImage, p('image_topic', '/camera/color/image_raw/compressed'),
                                 self.on_image, qos_profile_sensor_data)
        self.running = True
        threading.Thread(target=self.worker, daemon=True).start()
        self.get_logger().info(f'people_detector ready: {self.rate_hz} Hz, conf {self.conf}, trigger {self.trigger}')

    def on_image(self, msg):
        img = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            self.frame, self.frame_t = img, time.monotonic()

    def worker(self):
        period = 1.0 / max(self.rate_hz, 0.1)
        last_img_t = 0.0
        while self.running and rclpy.ok():
            t0 = time.monotonic()
            img, img_t = self.frame, self.frame_t
            if img is not None and img_t != last_img_t:
                last_img_t = img_t
                try:
                    self.detect(img)
                except Exception as e:                      # never crash the node on one bad frame
                    self.get_logger().warn(f'detect failed: {e}', throttle_duration_sec=5.0)
            time.sleep(max(0.01, period - (time.monotonic() - t0)))

    def detect(self, img):
        h, w = img.shape[:2]
        r = self.model.predict(img, imgsz=self.imgsz, conf=self.conf, classes=[0], verbose=False)[0]
        people = []
        for b in r.boxes:
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
            people.append({'x_frac': round((x1 + x2) / 2 / w, 3), 'conf': round(float(b.conf[0]), 3),
                           'box': [round(x1), round(y1), round(x2), round(y2)]})
        if not people:
            self.gate.update(time.monotonic(), [])
            return
        self.pub_people.publish(String(data=json.dumps({'stamp': time.time(), 'people': people})))
        if self.trigger and self.gate.update(time.monotonic(), [(q['conf'], q['x_frac']) for q in people]):
            self.get_logger().info(f'person seen ({len(people)}), asking the scene node')
            self.pub_trigger.publish(String(data=json.dumps({'reason': 'person'})))


def main():
    rclpy.init()
    node = PeopleDetector()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.running = False
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
