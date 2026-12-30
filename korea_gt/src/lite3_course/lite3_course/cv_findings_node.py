"""CV -> /findings. Listens to the teammate's scene_node (/scene/result, /scene/qr), places each
thing on the map with depth + TF, and publishes lite3_interfaces/msg/Finding on /findings.

  ros2 run lite3_course cv_findings [--ros-args -p run:=V53]

  in   /scene/result  std_msgs/String JSON   (scene_node: VLM answers, possibly seconds after the photo)
  in   /scene/qr      std_msgs/String JSON   (scene_node: {"text", "x_frac", "stamp"})
  in   depth_topic    sensor_msgs/Image 16UC1 mm   (default /camera/depth_relay/image_raw, NOT the raw depth;
                                                    read only around photos, see below)
  in   /scene/trigger std_msgs/String   (only to know when a photo comes: depth on demand)
  in   info_topic     sensor_msgs/CameraInfo       (default /camera/depth_relay/camera_info)
  in   color_info_topic  sensor_msgs/CameraInfo    (default /camera/color/camera_info: the VLM's x_frac
                                                    is in the colour image, wider apart than the depth's;
                                                    19 Nov: also each item's bearing, is it in the room)
  in   TF             map <- the depth image's frame (from FAST-LIO + slam_toolbox)
  out  /findings      lite3_interfaces/msg/Finding (reliable, depth 50)
  out  /findings/markers  visualization_msgs/MarkerArray, 1 Hz: every finding so far, for RViz
                      (finding_markers.py: rooms as squares, survivors red, hazards orange, objects
                      green, QR codes blue; Fixed Frame map or odom)
  out  ~/findings_<run>.csv   every finding so far (the most confident per id), rewritten on each one
                      (run_files; 21 Nov V52: the stop ended the tree before bt_runner wrote its CSV)

run (start_run.sh: the run name): the photos are in ~/scene_log_<run>, the CSV is ~/findings_<run>.csv;
without one ~/scene_log and ~/findings_cvf_<date>_<time>.csv (photo_dir / findings_csv override).

Depth on demand (21 Nov, depth_on_demand, default true): the depth image is subscribed at each
/scene/trigger and released depth_window_s (5) after the last, as scene_node's colour camera. A photo
is taken 0.7-2.2 s after its trigger, so its depth frame is in the ring; the ring (buffer_s x depth_hz
frames) then holds the frames of the last photos, not only the last 30 s, for answers that come late.
Fewer large messages taken also means fewer chances of the take_message error (V50, V46). Items of a
room photo are placed at the room's centre and need no depth at all. depth_on_demand:=false: all the
time, as before.
The spin is guarded (spin_guard, 21 Nov V50): a message that does not deserialise is logged, not fatal.

Late answers: the last `buffer_s` seconds of depth frames are kept; a result is placed with the depth frame
closest to its photo_stamp and the TF at that frame's stamp. If depth or TF is missing the finding is still
published, as "seen from the robot's pose" (position_known False), so it is never lost.
Run on ROS: laptop (vision_faults_check.py, vision_bag_check.py) and on robot-pc standing still with a
hand room trigger (20 Nov, docs/LAB_vision.md stage 2). Not yet in a run.
Looks only; never publishes velocity or /simple_cmd.
"""
import json
import math
import signal
import time

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from builtin_interfaces.msg import Time as TimeMsg
from lite3_interfaces.msg import Finding
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from lite3_course import finding_markers, findings, localise, run_files
from lite3_course.spin_guard import spin_guarded
from lite3_course.geometry import quat_to_R


class CvFindings(Node):
    def __init__(self):
        super().__init__('cv_findings')
        p = lambda n, d: self.declare_parameter(n, d).value
        self.map_frame = p('map_frame', 'map')
        self.base_frame = p('base_frame', 'base_link')
        self.max_dt = p('max_dt', 0.7)
        # 21 Nov V50 / V52: the run's own files (run_files), so a fetch of the last run never
        # deletes this one's
        self.run = run_files.run_name(p('run', ''))
        self.photo_dir = run_files.scene_dir(self.run, p('photo_dir', ''))
        self.csv = run_files.FindingsCsv(run_files.findings_csv(self.run, p('findings_csv', '')))
        self.ring = localise.DepthRing(p('buffer_s', 30.0), p('depth_hz', 10.0))
        self.ids = findings.FindingIds(p('merge_radius', 0.8), 1)
        # a room whose centre photo brings no answer is named from its side views (22 Nov); 23 Nov: also
        # with no answer after centre_wait_s, not only once scene_node drops it (5-9 minutes later)
        self.centre_fallback = findings.CentreFallback(self.ids, wait_s=float(p('centre_wait_s', 25.0)))
        self.K = None
        self.depth_w = None
        self.K_colour, self.colour_w = None, None
        self.tf_buffer = Buffer(cache_time=Duration(seconds=60.0))      # late VLM answers need old TF
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.pub = self.create_publisher(Finding, '/findings', QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
        self.depth_topic = p('depth_topic', '/camera/depth_relay/image_raw')
        self.depth_sub = None
        self.depth_on_demand = bool(p('depth_on_demand', True))
        self.depth_window = localise.Window(p('depth_window_s', 5.0))
        if self.depth_on_demand:
            self.create_subscription(String, '/scene/trigger', self.on_trigger, 10)
            self.create_timer(0.5, self.release_depth)
        else:
            self.open_depth()
        self.create_subscription(CameraInfo, p('info_topic', '/camera/depth_relay/camera_info'), self.on_info, qos_profile_sensor_data)
        # The colour intrinsics never change: read once, then the subscription is dropped (20 Nov:
        # nothing reads the colour camera's topics through the course bridge more than it must)
        self.colour_info_sub = self.create_subscription(
            CameraInfo, p('color_info_topic', '/camera/color/camera_info'), self.on_colour_info,
            qos_profile_sensor_data)
        self.create_subscription(String, '/scene/result', self.on_result, 10)
        self.create_subscription(String, '/scene/qr', self.on_qr, 10)
        self.shown = {}                       # id -> the most confident finding, for the markers
        self.marker_pub = self.create_publisher(MarkerArray, '/findings/markers', 10)
        self.create_timer(1.0, self.publish_markers)
        self.create_timer(1.0, self.check_rooms)
        self.get_logger().info('cv_findings ready: /scene/result + /scene/qr -> /findings, /findings/markers, '
                               f'{self.csv.path}; photos in {self.photo_dir}; depth '
                               + (f'only around photos ({self.depth_window.window_s:.1f} s after a trigger)'
                                  if self.depth_on_demand else 'all the time'))

    # --- inputs ---------------------------------------------------------------------------------
    def open_depth(self):
        if self.depth_sub is None:
            self.depth_sub = self.create_subscription(Image, self.depth_topic, self.on_depth,
                                                      qos_profile_sensor_data)

    def on_trigger(self, msg):
        """A photo is coming: the depth image on until depth_window_s after the last trigger."""
        self.depth_window.touch(time.monotonic())
        self.open_depth()

    def release_depth(self):
        if self.depth_sub is not None and not self.depth_window.wanted(time.monotonic()):
            self.destroy_subscription(self.depth_sub)
            self.depth_sub = None

    def on_info(self, msg):
        k = msg.k
        self.K = [[k[0], k[1], k[2]], [k[3], k[4], k[5]], [k[6], k[7], k[8]]]
        self.depth_w = int(msg.width)

    def on_colour_info(self, msg):
        k = msg.k
        self.K_colour = [[k[0], k[1], k[2]], [k[3], k[4], k[5]], [k[6], k[7], k[8]]]
        self.colour_w = int(msg.width)
        if self.colour_info_sub is not None and self.K_colour[0][0] > 0:
            self.destroy_subscription(self.colour_info_sub)
            self.colour_info_sub = None
            self.get_logger().info(f'colour camera intrinsics read (fx {k[0]:.1f}, {msg.width} px '
                                   'wide): no more /camera/color/camera_info')

    def on_depth(self, msg):
        if msg.encoding not in ('16UC1', 'mono16'):
            self.get_logger().warn(f'depth encoding {msg.encoding}, expected 16UC1', throttle_duration_sec=10.0)
            return
        a = np.frombuffer(msg.data, dtype='>u2' if msg.is_bigendian else '<u2').reshape(msg.height, msg.width)
        self.ring.add(time.time(), msg.header.stamp, msg.header.frame_id, a)

    # --- placing --------------------------------------------------------------------------------
    def locate(self, x_frac, wall_t):
        """Located (map frame) for something at x_frac in the photo taken at wall_t, or None."""
        if x_frac is None or self.K is None:
            return None
        f = self.ring.nearest(wall_t, self.max_dt)
        if f is None:
            return None
        _, stamp, frame_id, depth = f
        try:
            tf = self.tf_buffer.lookup_transform(self.map_frame, frame_id, Time.from_msg(stamp),
                                                 timeout=Duration(seconds=0.2))
        except TransformException as e:
            self.get_logger().warn(f'no TF {self.map_frame} <- {frame_id}: {e}', throttle_duration_sec=5.0)
            return None
        q, t = tf.transform.rotation, tf.transform.translation
        xf = float(x_frac)
        if self.K_colour is not None and self.colour_w and self.K[0][0] > 0:
            xf = localise.colour_to_depth_frac(xf, self.K_colour, self.colour_w, self.K,
                                               self.depth_w or depth.shape[1])
        return localise.locate_xfrac(depth, xf, self.K, quat_to_R(q.x, q.y, q.z, q.w), [t.x, t.y, t.z])

    def robot_xy(self):
        try:
            t = self.tf_buffer.lookup_transform(self.map_frame, self.base_frame, Time()).transform.translation
            return (t.x, t.y)
        except TransformException:
            return None

    # --- outputs --------------------------------------------------------------------------------
    def publish(self, d):
        m = Finding()
        sec = int(math.floor(d['stamp']))
        m.header.stamp = TimeMsg(sec=sec, nanosec=int((d['stamp'] - sec) * 1e9))
        m.header.frame_id = self.map_frame
        m.id, m.kind, m.label = d['id'], d['kind'], d['label']
        m.position.x, m.position.y, m.position.z = d['x'], d['y'], 0.0
        m.position_known, m.position_sigma, m.confidence = d['position_known'], d['position_sigma'], d['confidence']
        m.evidence, m.photo, m.source = d['evidence'], d['photo'], d['source']
        self.pub.publish(m)
        old = self.shown.get(d['id'])
        if old is None or (d['confidence'], d['stamp']) >= (old['confidence'], old['stamp']):
            self.shown[d['id']] = d
        self.get_logger().info(f"{d['id']} {d['kind']} {d['label']!r} at ({d['x']:.2f}, {d['y']:.2f}) "
                               f"known={d['position_known']} conf={d['confidence']:.2f}")
        try:
            self.csv.add(d)                  # on disk before the next finding (a stop loses nothing)
        except OSError as e:
            self.get_logger().error(f'findings CSV {self.csv.path}: {e}', throttle_duration_sec=10.0)

    def publish_markers(self):
        """Every finding so far as RViz markers (all replaced each time)."""
        arr = MarkerArray()
        clear = Marker()
        clear.header.frame_id, clear.action = self.map_frame, Marker.DELETEALL
        arr.markers.append(clear)
        shapes = {'sphere': Marker.SPHERE, 'cube': Marker.CUBE, 'text': Marker.TEXT_VIEW_FACING}
        for k, s in enumerate(finding_markers.layout(list(self.shown.values()))):
            m = Marker()
            m.header.frame_id = self.map_frame          # stamp 0: the latest transform
            m.ns, m.id, m.type, m.action = s['ns'], k, shapes[s['shape']], Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = s['x'], s['y'], s['z']
            m.pose.orientation.w = 1.0
            m.scale.x, m.scale.y, m.scale.z = (float(v) for v in s['scale'])
            m.color.r, m.color.g, m.color.b, m.color.a = (float(v) for v in s['rgba'])
            m.text = s['text']
            arr.markers.append(m)
        self.marker_pub.publish(arr)

    def on_result(self, msg):
        try:
            res = json.loads(msg.data)
        except ValueError:
            return
        if not isinstance(res, dict) or res.get('status') == 'queued':
            return
        # 19 Nov V2: the colour intrinsics give each item's bearing, to tell what a room photo sees in the
        # room from what it sees past it (findings.seen_in_room; the robot's values until camera_info)
        out = findings.from_scene_result(res, self.locate, self.ids, self.robot_xy(), self.photo_dir,
                                         K_colour=self.K_colour, colour_w=self.colour_w)
        if res.get('ok') and not out:
            self.get_logger().info('scene result received, no findings from it (nothing reportable, or no pose yet)',
                                   throttle_duration_sec=5.0)
        for d in out:
            self.publish(d)
        room = self.centre_fallback.add(res, self.photo_dir)
        if room is not None:
            self.side_named(room)

    def check_rooms(self):
        """Rooms whose centre photo has had no answer for centre_wait_s: named from their side views."""
        for room in self.centre_fallback.tick():
            self.side_named(room)

    def side_named(self, room):
        self.get_logger().warn(f"{room['id']}: named {room['label']!r} from the side views "
                               f"({room['evidence'].split('(', 1)[-1].rstrip(')')}); a centre answer later wins")
        self.publish(room)

    def on_qr(self, msg):
        try:
            q = json.loads(msg.data)
        except ValueError:
            return
        if not isinstance(q, dict) or not q.get('text'):
            return
        d = findings.from_qr(q, self.locate, self.ids, self.robot_xy())
        if d:
            self.publish(d)
        else:
            self.get_logger().warn(f"QR {q.get('text')!r} received but not published: no depth and no robot pose "
                                   "(are FAST-LIO + slam_toolbox running, so map -> base_link exists?)",
                                   throttle_duration_sec=5.0)


def main():
    rclpy.init()
    node = CvFindings()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        # 21 Nov V50: rclpy.spin died on a take_message RuntimeError; one bad message, no findings after
        spin_guarded(lambda: executor.spin_once(timeout_sec=0.5), rclpy.ok, node.get_logger().error,
                     passthrough=(ExternalShutdownException,), name='cv_findings')
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)    # Ctrl-C comes twice from launch
        try:
            node.destroy_node()             # (Ctrl-C from launch: the context may be gone already)
        except BaseException:          # (a second Ctrl-C lands here as KeyboardInterrupt)
            pass
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
