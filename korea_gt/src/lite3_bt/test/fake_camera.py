"""A pretend colour camera for the simulated runs: /camera/color/image_raw/compressed (JPEG) and
/camera/color/camera_info at --hz, 640 x 480, the robot's intrinsics (tiles_F3). Moves nothing.

  python3 fake_camera.py [--hz 10]
"""
import argparse

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage


class FakeCamera(Node):
    def __init__(self, hz):
        super().__init__('fake_camera')
        self.img = self.create_publisher(CompressedImage, '/camera/color/image_raw/compressed',
                                         qos_profile_sensor_data)
        self.info = self.create_publisher(CameraInfo, '/camera/color/camera_info', qos_profile_sensor_data)
        rng = np.random.default_rng(0)
        frame = rng.integers(60, 200, (480, 640, 3), dtype=np.uint8)
        self.jpeg = cv2.imencode('.jpg', frame)[1].tobytes()
        self.create_timer(1.0 / hz, self.tick)

    def tick(self):
        stamp = self.get_clock().now().to_msg()
        m = CompressedImage(format='jpeg', data=self.jpeg)
        m.header.stamp, m.header.frame_id = stamp, 'camera_color_optical_frame'
        self.img.publish(m)
        ci = CameraInfo(width=640, height=480)
        ci.header = m.header
        ci.k = [459.4, 0.0, 321.4, 0.0, 459.4, 240.0, 0.0, 0.0, 1.0]
        self.info.publish(ci)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hz', type=float, default=10.0)
    a = ap.parse_args()
    rclpy.init()
    n = FakeCamera(a.hz)
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
