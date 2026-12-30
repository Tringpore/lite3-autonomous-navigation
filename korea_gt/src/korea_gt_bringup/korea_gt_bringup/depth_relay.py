"""Depth image relay around the course bridge (robot-pc).

The course bridge (domain 63 -> 6) slows down when it carries the depth image (~18 MB/s): every
bridged topic, the IMU included, then drops to the same rate (29 Oct: 23-27 Hz; 3 Nov: 17-79 Hz,
200 Hz again as soon as our stack stops). This node reads the depth image and camera info
**straight from the robot's domain 63**, keeps `rate` frames a second (10 Hz is plenty for the
map), and republishes them in our domain (ROS_DOMAIN_ID, 6) under new names. Nothing in domain 6
then subscribes to /camera/depth/image_raw, so the course bridge stops carrying it.

**It only reads in domain 63:** that side has subscriptions only, no /rosout and no parameter
services. The one thing every ROS node has regardless is a /parameter_events publisher, which only
sends when one of the node's parameters changes (never, here), so nothing is sent to the robot.

  ros2 run korea_gt_bringup depth_relay                        # 63 -> 6, 10 Hz
  ros2 run korea_gt_bringup depth_relay --rate 15 --src-domain 63
  ros2 launch korea_gt_bringup stack.launch.py depth_relay:=true   # relay + mapper reading it

Out: /camera/depth_relay/image_raw, /camera/depth_relay/camera_info (sensor-data QoS, like the
camera), **half size** by default (every 2nd pixel each way, camera info scaled to match): a
640 x 480 depth image is 614 KB, more than Fast DDS's default 512 KB shared-memory chunk, so it
goes over UDP in fragments and best-effort drops some (laptop test: 10 Hz out, 4-10 Hz arriving);
320 x 240 is 154 KB. The mapper used every 3rd pixel anyway; with the relay it uses every pixel
of the half-size image (stack.launch.py sets depth_stride 1). It prints the rates every 5 s.
"""
import argparse
import sys
import threading
import time

import numpy as np
import rclpy
from rclpy.context import Context
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image


class Relay:
    def __init__(self, a):
        self.min_dt = 1.0 / a.rate if a.rate > 0 else 0.0
        self.half = not a.full_size
        self.said_encoding = False
        self.info = None
        self.next_due = 0.0
        self.n_in = self.n_out = 0
        self.lock = threading.Lock()

        self.ctx_in = Context()
        rclpy.init(context=self.ctx_in, domain_id=a.src_domain, args=[])
        self.node_in = Node('depth_relay_reader', context=self.ctx_in, use_global_arguments=False,
                            enable_rosout=False, start_parameter_services=False)
        self.node_in.create_subscription(Image, a.image_in, self.on_image, qos_profile_sensor_data)
        self.node_in.create_subscription(CameraInfo, a.info_in, self.on_info, qos_profile_sensor_data)

        rclpy.init()                                        # our domain (ROS_DOMAIN_ID)
        self.node_out = Node('depth_relay')
        self.pub_img = self.node_out.create_publisher(Image, a.image_out, qos_profile_sensor_data)
        self.pub_info = self.node_out.create_publisher(CameraInfo, a.info_out, qos_profile_sensor_data)
        self.node_out.create_timer(5.0, self.report)
        self.t_report = time.monotonic()
        self.node_out.get_logger().info(
            f'reading {a.image_in} in domain {a.src_domain} (read only), publishing {a.image_out} at '
            f'<= {a.rate:g} Hz in this domain' + (', half size' if self.half else ''))

    def on_info(self, msg):
        self.info = msg

    def on_image(self, msg):
        now = time.monotonic()
        with self.lock:
            self.n_in += 1
            if now < self.next_due:
                return
            self.next_due = max(self.next_due + self.min_dt, now - self.min_dt)   # average = rate
            self.n_out += 1
        half = self.half and msg.encoding in ('16UC1', 'mono16')
        if self.half and not half and not self.said_encoding:
            self.said_encoding = True
            self.node_out.get_logger().warn(f'encoding {msg.encoding}: passing on at full size')
        self.pub_img.publish(halve(msg) if half else msg)
        if self.info is not None:
            info = halve_info(self.info) if half else self.info
            info.header.stamp = msg.header.stamp
            self.pub_info.publish(info)

    def report(self):
        now = time.monotonic()
        dt, self.t_report = now - self.t_report, now
        with self.lock:
            n_in, n_out, self.n_in, self.n_out = self.n_in, self.n_out, 0, 0
        msg = f'in {n_in / dt:.1f} Hz, out {n_out / dt:.1f} Hz' + ('' if self.info else ', no camera_info yet')
        if n_in == 0:
            self.node_out.get_logger().warn(msg + ': nothing from the camera in the source domain')
        else:
            self.node_out.get_logger().info(msg)

    def spin(self):
        ex_in = SingleThreadedExecutor(context=self.ctx_in)
        ex_in.add_node(self.node_in)
        th = threading.Thread(target=self._spin_in, args=(ex_in,), daemon=True)
        th.start()
        try:
            rclpy.spin(self.node_out)
        except (KeyboardInterrupt, ExternalShutdownException):
            pass
        finally:
            ex_in.shutdown(timeout_sec=1.0)
            th.join(timeout=2.0)
            self.node_out.destroy_node()
            self.node_in.destroy_node()
            rclpy.try_shutdown()
            rclpy.try_shutdown(context=self.ctx_in)

    @staticmethod
    def _spin_in(ex):
        try:
            ex.spin()
        except Exception:                                    # context shut down on exit
            pass


def halve(msg):
    """16-bit depth image -> every 2nd pixel each way (same header, encoding)."""
    a = np.frombuffer(bytes(msg.data), dtype=np.uint16).reshape(msg.height, msg.step // 2)[:, :msg.width]
    b = np.ascontiguousarray(a[::2, ::2])
    out = Image(header=msg.header, height=b.shape[0], width=b.shape[1], encoding=msg.encoding,
                is_bigendian=msg.is_bigendian, step=b.shape[1] * 2)
    out.data = b.tobytes()
    return out


def halve_info(info):
    """Camera info for the half-size image: pixel (u, v) there is (2u, 2v) in the full one, so the
    focal lengths and the centre halve (all the mapper uses is fx, fy, cx, cy)."""
    out = CameraInfo(header=info.header, height=info.height // 2, width=info.width // 2,
                     distortion_model=info.distortion_model, d=list(info.d), r=list(info.r))
    k = list(info.k)
    k[0], k[2], k[4], k[5] = k[0] / 2, k[2] / 2, k[4] / 2, k[5] / 2
    out.k = k
    p = list(info.p)
    p[0], p[2], p[3], p[5], p[6] = p[0] / 2, p[2] / 2, p[3] / 2, p[5] / 2, p[6] / 2
    out.p = p
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src-domain', type=int, default=63, help="the robot's domain (read only)")
    ap.add_argument('--rate', type=float, default=10.0, help='frames a second to pass on (0 = all)')
    ap.add_argument('--full-size', action='store_true', help='pass the image on at full size (see above)')
    ap.add_argument('--image-in', default='/camera/depth/image_raw')
    ap.add_argument('--info-in', default='/camera/depth/camera_info')
    ap.add_argument('--image-out', default='/camera/depth_relay/image_raw')
    ap.add_argument('--info-out', default='/camera/depth_relay/camera_info')
    a = ap.parse_args([x for x in sys.argv[1:] if not x.startswith('--ros-args')]
                      if '--ros-args' not in sys.argv else sys.argv[1:sys.argv.index('--ros-args')])
    Relay(a).spin()


if __name__ == '__main__':
    main()
