"""Republish a CompressedImage topic as a plain sensor_msgs/Image (bgr8), for RViz on a laptop without
compressed_image_transport. Used by replay_bag.sh.

  python3 decompress_image.py [in_topic] [out_topic]
  defaults: /camera/color/image_raw/compressed -> /camera/color/image_replay
"""
import sys

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image


class Decompress(Node):
    def __init__(self, src, dst):
        super().__init__('decompress_image')
        self.pub = self.create_publisher(Image, dst, 5)
        self.create_subscription(CompressedImage, src, self.on_image, qos_profile_sensor_data)

    def on_image(self, msg):
        img = cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return
        out = Image(header=msg.header, height=img.shape[0], width=img.shape[1], encoding='bgr8',
                    is_bigendian=0, step=img.shape[1] * 3)
        out.data = img.tobytes()
        self.pub.publish(out)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    src = args[0] if len(args) > 0 else '/camera/color/image_raw/compressed'
    dst = args[1] if len(args) > 1 else '/camera/color/image_replay'
    rclpy.init()
    node = Decompress(src, dst)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
