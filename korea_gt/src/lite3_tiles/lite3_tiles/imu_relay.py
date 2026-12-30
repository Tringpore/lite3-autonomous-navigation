"""
IMU relay around the course bridge (robot-pc), as korea_gt_bringup's depth_relay for depth.

23 Nov (the lab): the System Computer published /livox/imu and /imu/data at 200 Hz in its
domain 63 while the course's domain bridge delivered them to our domain 6 at 15-150 Hz under
our stack's load (and 200 Hz again once the stack stopped). FAST-LIO, the tile executor, the
terrain node, the climb server and the behaviour tree then ran on a starved IMU. This node reads
the IMUs **straight from domain 63** (subscriptions only: no /rosout, no parameter services) and
republishes them unchanged (same header stamps) in our domain under new names, so nothing in
domain 6 reads the bridged copies and the bridge stops carrying them:

  /livox/imu -> /livox/imu_full      (the lidar's IMU: FAST-LIO)
  /imu/data  -> /imu/data_full       (the body IMU: executor, terrain node, climb, BT, preflight)

tiles.launch.py starts it (imu_relay:=true, the default) and remaps the readers' /livox/imu and
/imu/data to the relayed names. It prints the rates every 5 s.

  ros2 run lite3_tiles imu_relay
  ros2 run lite3_tiles imu_relay --src-domain 63 --pairs /imu/data:/imu/data_full
"""
import argparse
import sys
import threading
import time

import rclpy
from rclpy.context import Context
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import (HistoryPolicy, qos_profile_sensor_data, QoSProfile, ReliabilityPolicy)
from sensor_msgs.msg import Imu

DEFAULT_PAIRS = '/livox/imu:/livox/imu_full,/imu/data:/imu/data_full'

# Reliable out (FAST-LIO subscribes with the default, reliable QoS; a reliable publisher also
# serves best-effort subscribers), keep-last so a slow reader never blocks the relay.
OUT_QOS = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=200,
                     reliability=ReliabilityPolicy.RELIABLE)


def parse_pairs(text: str):
    """'/a:/b,/c:/d' -> [('/a', '/b'), ('/c', '/d')]; a name never relayed onto itself."""
    out = []
    for item in (s.strip() for s in text.split(',') if s.strip()):
        src, sep, dst = item.partition(':')
        if not sep or not src or not dst or src == dst:
            raise ValueError(f'bad pair {item!r}: want /source:/destination')
        out.append((src, dst))
    if not out:
        raise ValueError('no pairs')
    return out


class Counter:
    """Messages per topic since the last report (thread-safe)."""

    def __init__(self, names):
        self.lock = threading.Lock()
        self.n = {k: 0 for k in names}

    def hit(self, name):
        with self.lock:
            self.n[name] += 1

    def take(self):
        with self.lock:
            out, self.n = self.n, {k: 0 for k in self.n}
        return out


class Relay:
    def __init__(self, a):
        self.pairs = parse_pairs(a.pairs)
        self.count = Counter([s for s, _ in self.pairs])

        self.ctx_in = Context()
        rclpy.init(context=self.ctx_in, domain_id=a.src_domain, args=[])
        self.node_in = Node('imu_relay_reader', context=self.ctx_in, use_global_arguments=False,
                            enable_rosout=False, start_parameter_services=False)

        rclpy.init(args=a.ros_args)                         # our domain (ROS_DOMAIN_ID)
        self.node_out = Node('imu_relay')
        self.pubs = {}
        for src, dst in self.pairs:
            pub = self.node_out.create_publisher(Imu, dst, OUT_QOS)
            self.pubs[src] = pub
            self.node_in.create_subscription(
                Imu, src, lambda msg, s=src, p=pub: self._on_imu(s, p, msg),
                qos_profile_sensor_data)
        self.node_out.create_timer(5.0, self.report)
        self.t_report = time.monotonic()
        self.node_out.get_logger().info(
            f'reading {", ".join(s for s, _ in self.pairs)} in domain {a.src_domain} (read only),'
            f' publishing {", ".join(d for _, d in self.pairs)} in this domain')

    def _on_imu(self, src, pub, msg):
        self.count.hit(src)
        pub.publish(msg)

    def report(self):
        now = time.monotonic()
        dt, self.t_report = now - self.t_report, now
        n = self.count.take()
        line = ', '.join(f'{s} {n[s] / dt:.0f} Hz' for s, _ in self.pairs)
        if any(v == 0 for v in n.values()):
            self.node_out.get_logger().warn(line + ': nothing on a topic in the source domain')
        else:
            self.node_out.get_logger().info(line)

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


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ros_args = []
    if '--ros-args' in argv:                                # (from a launch file's Node)
        i = argv.index('--ros-args')
        argv, ros_args = argv[:i], argv[i:]
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--src-domain', type=int, default=63, help='the robot domain (read only)')
    ap.add_argument('--pairs', default=DEFAULT_PAIRS, help='/source:/destination,...')
    a = ap.parse_args(argv)
    a.ros_args = ros_args
    Relay(a).spin()


if __name__ == '__main__':
    main()
