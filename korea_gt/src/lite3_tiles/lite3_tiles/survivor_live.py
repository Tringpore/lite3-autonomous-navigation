"""
Curtain / QR code / survivor detector for the Lite3 (3-class YOLO11-seg model).

Three ways to run it:

1. SERVICE (default, what the tiles use). Nothing runs between calls. On each call to
   /curtain_detector/check (std_srvs/Trigger) it subscribes to the colour + depth topics, keeps
   `--frames` pictures taken AFTER the call, unsubscribes again (the course bridge stays light),
   runs the model on each, takes the median over the frames and answers with JSON in
   response.message:

     {"ok": true, "frames": 3, "depth": true,
      "detections": [{"bearing_deg": 2.8, "bearing_cam_deg": 3.2, "confidence": 0.91,
                      "bearing_min_deg": -8.1, "bearing_max_deg": 14.0, "range_m": 2.09,
                      "depth_m": 1.84, "bearing_body_deg": 2.8, "votes": 3}],
                                                     <- curtains only (the executor's contract)
      "curtain":  {"detected": true,  "count": 1},
      "qr_code":  {"detected": true,  "count": 1, "texts": ["..."]},
      "survivor": {"detected": false, "count": 0},
      "timing_ms": {"grab": 410, "infer": 96, "total": 520}}

   Curtain  = bearing (+ = left), from the BODY centre when depth gave a range, else from the
   camera (bearing_cam_deg is always the camera's); range_m from the body, depth_m from the lens.
   Depth: the depth relay (start stack.launch.py or tiles.launch.py first), matched to colour
   through both camera_infos; see --depth-topic.
   QR/survivor = detected / not detected (the QR text is read when the code is found).

2. STREAM (--stream): the bench harness for hand-driven runs. Every 1/hz s it checks the newest
   frame, prints the results, publishes the annotated picture on /survivor_test/image/compressed
   and saves every picture under --save. Do NOT run it together with the service node.

3. OFFLINE (--images FOLDER): pictures from disk, no ROS. Optional --depth-images (16-bit PNG, mm,
   same file names), --json (print the service answer for each picture) and --bench (median / p95
   timing per picture, for the int8 vs fp32 and 480 vs 640 comparison).

Never publishes /cmd_vel or anything that moves the robot.

The model, geometry and the JSON answer live in curtain_core.py (no ROS). `curtain_service`
in this package offers the SAME service name (one frame, no depth, through curtain_model.py):
run one or the other, never both.

usage (on robot-pc, ROS and the workspace sourced; ultralytics + openvino importable):
  ros2 run lite3_tiles curtain_detector ~/models/v3/int8_480 --cores 0-3 --nice 10
  ros2 service call /curtain_detector/check std_srvs/srv/Trigger
  ros2 run lite3_tiles curtain_detector ~/models/v3/int8_480 --stream --hz 2   (hand-driven test)

on the laptop (no ROS; run from korea_gt/src/lite3_tiles):
  python -m lite3_tiles.survivor_live models/v3/int8_480 --images heldout_out/images --bench \
      --save runs/live_check
"""
import argparse
from collections import deque
import json
from pathlib import Path
import threading
import time

import cv2
import numpy as np

from .curtain_core import (add_detector_args, apply_cpu_limits, build_response, decode_depth,
                           depth_k, DepthFrame, Detector, nearest_depth)


# ============================================================ ROS: SERVICE mode
def run_service(args):
    import rclpy
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, CompressedImage, Image, Imu
    from std_srvs.srv import Trigger

    class Grab:
        """Pictures collected during one call."""

        def __init__(self, n, gap, t_call, want_depth):
            self.n, self.gap, self.t_call, self.want_depth = n, gap, t_call, want_depth
            self.color = []                         # newest-arrival colour messages
            self.depth = deque(maxlen=40)           # depth messages received since the call
            self.last_t = -1e9
            self.lock = threading.Lock()
            self.color_done = threading.Event()     # all colour frames in
            self.done = threading.Event()           # ... and a depth frame after the last one

        def check_done(self):
            if len(self.color) < self.n:
                return
            self.color_done.set()
            if not self.want_depth:
                self.done.set()
                return
            last = self.color[-1].header.stamp
            t_last = last.sec + last.nanosec * 1e-9
            # A depth frame at or after the last colour frame: every colour frame now has its
            # nearest depth frame in the buffer.
            if any(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9 >= t_last - 1e-3
                   for m in self.depth):
                self.done.set()

    class CurtainDetector(Node):

        def __init__(self):
            super().__init__('curtain_detector')
            self.det = Detector(args)
            self.srv_group = ReentrantCallbackGroup()
            self.sub_group = ReentrantCallbackGroup()   # separate from the service, so frames
            self.busy = threading.Lock()                # keep arriving while the service waits
            self.grab = None
            self.subs = []
            self.info_sub = None
            self.depth_k = None                         # the depth camera's K (its camera_info)
            self.dinfo_sub = None
            self.imu_t = deque(maxlen=1000)
            self.create_service(Trigger, args.service, self.on_check,
                                callback_group=self.srv_group)
            self.create_timer(1.0, self.tidy, callback_group=self.sub_group)
            self.open_info()
            if args.persistent:
                self.open_subs()
            if args.imu_guard:
                self.create_subscription(Imu, args.imu_topic, self.on_imu, qos_profile_sensor_data,
                                         callback_group=self.sub_group)
            self.get_logger().info(
                f'ready: call {args.service}; frames {args.frames}, votes {args.votes}, '
                f'max wait {args.max_wait} s, {"persistent" if args.persistent else "on-demand"} '
                f'subscriptions, imu guard {"on" if args.imu_guard else "off"}')

        # ---- subscriptions (opened only for the length of a call, unless --persistent) ----
        def open_info(self):
            # Sensor-data QoS (best effort): it matches best-effort publishers such as the depth
            # relay as well as reliable ones; a reliable subscriber would get nothing from them.
            if self.det.fx is None and self.info_sub is None:
                self.info_sub = self.create_subscription(
                    CameraInfo, args.info_topic, self.on_info, qos_profile_sensor_data,
                    callback_group=self.sub_group)
            if not args.no_depth and self.depth_k is None and self.dinfo_sub is None:
                self.dinfo_sub = self.create_subscription(
                    CameraInfo, args.depth_info_topic, self.on_dinfo, qos_profile_sensor_data,
                    callback_group=self.sub_group)

        def on_info(self, msg):
            self.det.set_intrinsics(msg.k[0], msg.k[2], msg.width, msg.k[4], msg.k[5],
                                    msg.height)

        def on_dinfo(self, msg):
            k = depth_k(msg)
            if k is not None:
                self.depth_k = k

        def tidy(self):                      # camera_info is constant: drop it once read
            if self.det.fx is not None and self.info_sub is not None:
                self.destroy_subscription(self.info_sub)
                self.info_sub = None
                self.get_logger().info(
                    f'camera_info received (fx {self.det.fx:.1f}, width {self.det.info_w:.0f}); '
                    f'subscription closed')
            if self.depth_k is not None and self.dinfo_sub is not None:
                self.destroy_subscription(self.dinfo_sub)
                self.dinfo_sub = None
                fx, _cx, _fy, _cy, w, h = self.depth_k
                self.get_logger().info(f'depth camera_info received ({w:.0f}x{h:.0f}, fx '
                                       f'{fx:.1f}); subscription closed')

        def open_subs(self):
            if self.subs:
                return
            self.subs.append(self.create_subscription(
                CompressedImage, args.image_topic, self.on_color, qos_profile_sensor_data,
                callback_group=self.sub_group))
            if not args.no_depth:
                self.subs.append(self.create_subscription(
                    Image, args.depth_topic, self.on_depth, qos_profile_sensor_data,
                    callback_group=self.sub_group))

        def close_subs(self):
            if args.persistent:
                return
            for s in self.subs:
                self.destroy_subscription(s)
            self.subs = []

        def on_color(self, msg):
            g = self.grab
            if g is None:
                return
            now = time.monotonic()
            with g.lock:
                if len(g.color) >= g.n or now - g.last_t < g.gap:
                    return
                g.color.append(msg)
                g.last_t = now
                g.check_done()

        def on_depth(self, msg):
            g = self.grab
            if g is None:
                return
            with g.lock:
                g.depth.append(msg)
                g.check_done()

        def on_imu(self, _msg):
            self.imu_t.append(time.monotonic())

        def imu_hz(self):
            now = time.monotonic()
            return sum(1 for t in self.imu_t if now - t <= 1.0)

        # ---- the service ----
        def on_check(self, _req, res):
            if not self.busy.acquire(blocking=False):
                res.success = False
                res.message = json.dumps({'ok': False,
                                          'error': 'busy: a check is already running'})
                return res
            try:
                res.message = json.dumps(self.check())
                res.success = json.loads(res.message).get('ok', False)
            except Exception as e:                      # never crash the node on one bad call
                self.get_logger().error(f'check failed: {e!r}')
                res.success = False
                res.message = json.dumps({'ok': False, 'error': repr(e)})
            finally:
                self.busy.release()
            return res

        def check(self):
            t_start = time.perf_counter()
            extra = {}
            n = args.frames
            if args.imu_guard:
                hz = self.imu_hz()
                extra['imu_hz'] = hz
                if hz < args.imu_min_hz:
                    n = min(n, args.frames_low)
                    self.get_logger().warn(f'IMU only {hz} Hz: using {n} frames')
            g = Grab(n, args.frame_gap, time.monotonic(), not args.no_depth)
            self.grab = g
            self.open_info()
            self.open_subs()
            # Colour within max_wait; depth gets at most sync_slop more after that, so a dead
            # depth topic costs 0.15 s per call, not the whole max_wait.
            g.color_done.wait(args.max_wait)
            if not g.done.is_set():
                g.done.wait(args.sync_slop)
            self.grab = None
            self.close_subs()
            t_grab = (time.perf_counter() - t_start) * 1000.0
            if not g.color:
                return {'ok': False, 'error': 'no camera frame',
                        'timing_ms': {'grab': round(t_grab)}}

            # Without the depth camera's K its pixels can't be matched to colour: no range.
            k = self.depth_k
            depths = [] if k is None else [
                d for d in (decode_depth(m, k) for m in g.depth) if d is not None]
            per_frame, plots = [], []
            for msg in g.color:
                img = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
                depth = nearest_depth(depths, stamp, args.sync_slop)
                dets, r, _ms = self.det.detect(img, depth)
                per_frame.append(dets)
                if args.debug_save:
                    plots.append(self.det.annotate(r, dets))
            if not per_frame:
                return {'ok': False, 'error': 'could not decode the camera frames'}
            if not args.no_depth and k is None:
                extra['depth_error'] = f'no depth camera_info on {args.depth_info_topic} yet'
            elif not args.no_depth and not depths:
                extra['depth_error'] = (f'no depth frame on {args.depth_topic}' if not g.depth
                                        else 'depth encoding not 16UC1 / 32FC1')
            if not self.det.has_intrinsics:
                extra['warning'] = (f'no camera_info yet: bearings from a {args.hfov_deg} deg '
                                    'field of view')
            t_total = (time.perf_counter() - t_start) * 1000.0
            out = build_response(per_frame, n, args,
                                 {'grab': t_grab, 'infer': t_total - t_grab, 'total': t_total},
                                 depth_ok=bool(depths), extra=extra)
            for vis in plots:
                self.det.save_vis(vis, ['x'] if out['curtain']['detected'] else [])
            c = out['detections']
            self.get_logger().info(
                f'{out["frames"]} frames, {t_total:.0f} ms | curtain '
                + (', '.join(f'{d["bearing_deg"]} deg {d["range_m"]} m ({d["confidence"]})'
                             for d in c) if c else 'no')
                + f' | qr {out["qr_code"]["detected"]} | survivor {out["survivor"]["detected"]}')
            return out

    rclpy.init(args=['survivor_live'] + args.ros_args)
    node = CurtainDetector()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    # 22 Nov F25: the executor died on an on-demand subscription destroyed while it waited
    # ('cannot use Destroyable ...' InvalidHandle in spin_once): no curtain checks for the rest
    # of the run. Spin once at a time and carry on past such an error.
    try:
        while rclpy.ok():
            try:
                ex.spin_once(timeout_sec=0.5)
            except KeyboardInterrupt:
                raise
            except Exception as e:      # noqa: B902 (any executor error: log, carry on)
                node.get_logger().warn(f'executor error, carrying on: {type(e).__name__}: {e}',
                                       throttle_duration_sec=2.0)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


# ============================================================ ROS: STREAM mode (bench harness)
def run_stream(args):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, CompressedImage, Image

    class SurvivorLive(Node):

        def __init__(self):
            super().__init__('survivor_live')
            self.det = Detector(args)
            self.latest = None
            self.depths = deque(maxlen=8)
            self.depth_k = None
            self.create_subscription(CameraInfo, args.info_topic, self.on_info,
                                     qos_profile_sensor_data)
            if not args.no_depth:          # the relay by default: never the raw depth (bridge)
                self.create_subscription(CameraInfo, args.depth_info_topic, self.on_dinfo,
                                         qos_profile_sensor_data)
                self.create_subscription(Image, args.depth_topic, self.on_depth,
                                         qos_profile_sensor_data)
            self.create_subscription(CompressedImage, args.image_topic, self.on_image,
                                     qos_profile_sensor_data)
            self.pub = self.create_publisher(CompressedImage, '/survivor_test/image/compressed', 1)
            self.create_timer(1.0 / args.hz, self.tick)
            self.get_logger().info(f'STREAM mode (hand-driven test), classes {self.det.names}')

        def on_info(self, msg):
            self.det.set_intrinsics(msg.k[0], msg.k[2], msg.width, msg.k[4], msg.k[5],
                                    msg.height)

        def on_dinfo(self, msg):
            self.depth_k = depth_k(msg) or self.depth_k

        def on_depth(self, msg):
            if self.depth_k is None:       # can't match its pixels to colour yet
                return
            d = decode_depth(msg, self.depth_k)
            if d is None:
                self.get_logger().warn(f'unsupported depth encoding {msg.encoding}', once=True)
                return
            self.depths.append(d)

        def on_image(self, msg):
            self.latest = msg                 # keep only the newest; decode in tick()

        def tick(self):
            msg, self.latest = self.latest, None
            if msg is None:
                return
            img = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                return
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            depth = nearest_depth(list(self.depths), stamp, args.sync_slop)
            log, vis, kinds, new_qr = self.det.process(img, depth)
            self.get_logger().info(log)
            for text in new_qr:
                self.get_logger().info(f'*** NEW QR CODE: {text}')
            ok, buf = cv2.imencode('.jpg', vis, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                out = CompressedImage()
                out.header = msg.header
                out.format = 'jpeg'
                out.data = buf.tobytes()
                self.pub.publish(out)
            self.det.save_vis(vis, kinds)

    rclpy.init(args=['survivor_live'] + args.ros_args)
    node = SurvivorLive()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        d = node.det
        node.get_logger().info(f'{d.n} pictures saved in {d.save}; '
                               f'{len(d.qr_seen)} different QR codes read (see {d.qr_log.name})')
        node.destroy_node()
        rclpy.try_shutdown()


# ============================================================ OFFLINE mode (laptop, no ROS)
def run_offline(args):
    det = Detector(args)
    if args.fx:                               # optional: pretend camera_info for bearings
        det.set_intrinsics(args.fx, args.fx_width / 2.0, args.fx_width)
    folder = Path(args.images).expanduser()
    files = sorted(p for p in folder.iterdir()
                   if p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp'))
    dfolder = Path(args.depth_images).expanduser() if args.depth_images else None
    print(f'classes {det.names}; {len(files)} pictures')
    speeds = []
    for k, p in enumerate(files):
        img = cv2.imread(str(p))
        if img is None:
            continue
        depth = None
        if dfolder is not None:               # 16-bit PNG in millimetres, same file stem
            dp = next((q for q in dfolder.glob(p.stem + '.*')), None)
            if dp is not None:
                arr = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED)
                if arr is not None and arr.ndim == 2:
                    depth = DepthFrame(arr, 0.001)
        t0 = time.perf_counter()
        if args.bench:
            dets, r, ms_model = det.detect(img, depth)
            if k >= args.bench_skip:
                speeds.append({**r.speed, 'total': (time.perf_counter() - t0) * 1000.0})
            vis, kinds, new_qr = None, [d.name for d in dets], []
            found = '; '.join(f'{d.name} {d.score:.2f}' for d in dets)
            log = f'{ms_model:4.0f} ms | ' + (found or 'nothing')
        else:
            log, vis, kinds, new_qr = det.process(img, depth)
        print(f'{p.name}: {log}')
        if args.json:
            if args.bench:
                pass
            else:
                dets, _r, _m = det.detect(img, depth)
                ans = build_response([dets], 1, args, {'total': 0}, depth is not None)
                print('   ' + json.dumps(ans))
        for text in new_qr:
            print(f'   *** NEW QR CODE: {text}')
        if vis is not None:
            det.save_vis(vis, kinds)
    if args.bench and speeds:
        print(f'\nBENCH {Path(args.model).name} imgsz {det.imgsz}, {len(speeds)} pictures '
              f'(first {args.bench_skip} skipped), ms per picture:')
        for key in ('preprocess', 'inference', 'postprocess', 'total'):
            v = np.array([s[key] for s in speeds])
            print(f'  {key:12s} median {np.median(v):6.1f}   '
                  f'p95 {np.percentile(v, 95):6.1f}   max {v.max():6.1f}')
    print(f'{det.n} pictures saved in {det.save}; {len(det.qr_seen)} different QR codes read')


# ============================================================ main
def make_parser():
    ap = argparse.ArgumentParser(prog='curtain_detector', description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('model',
                    help='exported model folder (e.g. ~/models/v3/int8_480) or a .pt file')

    g = ap.add_argument_group('mode (default = service)')
    g.add_argument('--stream', action='store_true',
                   help='bench harness: check the newest frame every 1/hz s, save + publish '
                        'pictures')
    g.add_argument('--images', help='OFFLINE: run on a folder of pictures instead of ROS')

    add_detector_args(ap)        # model, cpu, distance, votes, --save (curtain_core.py)

    g = ap.add_argument_group('sync')
    g.add_argument('--no-depth', action='store_true',
                   help='SERVICE / STREAM: do not subscribe to depth (no range)')
    g.add_argument('--sync-slop', type=float, default=0.15,
                   help='max seconds between a colour frame and its depth frame (SERVICE: also '
                        'the longest wait for depth once the colour frames are in)')

    g = ap.add_argument_group('service')
    g.add_argument('--service', default='/curtain_detector/check')
    g.add_argument('--frames', type=int, default=3, help='pictures taken after each call')
    g.add_argument('--frames-low', type=int, default=2, help='pictures when the IMU guard trips')
    g.add_argument('--frame-gap', type=float, default=0.1,
                   help='min seconds between kept pictures')
    g.add_argument('--max-wait', type=float, default=2.0,
                   help='give up waiting for pictures after this many s')
    g.add_argument('--persistent', action='store_true',
                   help='keep the image subscriptions open (debug; costs bridge bandwidth)')
    g.add_argument('--imu-guard', action='store_true',
                   help='use --frames-low when the IMU rate is below --imu-min-hz at the '
                        'moment of the call')
    g.add_argument('--imu-topic', default='/imu/data')
    g.add_argument('--imu-min-hz', type=float, default=120.0)
    g.add_argument('--debug-save', action='store_true',
                   help='SERVICE: also save the annotated pictures to --save')

    g = ap.add_argument_group('topics')
    g.add_argument('--image-topic', default='/camera/color/image_raw/compressed')
    g.add_argument('--info-topic', default='/camera/color/camera_info')
    # The depth relay (korea_gt_bringup depth_relay, started by stack.launch.py / tiles.launch.py:
    # 320 x 240, 10 Hz, read straight from domain 63). Never /camera/depth/image_raw in domain 6:
    # the course bridge then carries ~18 MB/s and the IMU fell to 17-79 Hz (HANDOFF, 3 Nov;
    # TEAM_INTERFACES 3.3). The depth is not registered to colour (~81 vs ~70 deg wide): its
    # pixels are matched to colour through both camera_infos (curtain_core.Detector.depth_of).
    g.add_argument('--depth-topic', default='/camera/depth_relay/image_raw')
    g.add_argument('--depth-info-topic', default='/camera/depth_relay/camera_info')

    g = ap.add_argument_group('stream / offline')
    g.add_argument('--hz', type=float, default=2.0, help='STREAM: frames checked per second')
    g.add_argument('--depth-images',
                   help='OFFLINE: folder of 16-bit PNG depth (mm), same names as --images')
    g.add_argument('--json', action='store_true',
                   help='OFFLINE: print the service answer for each picture')
    g.add_argument('--bench', action='store_true',
                   help='OFFLINE: print median / p95 timing, save nothing')
    g.add_argument('--bench-skip', type=int, default=5, help='warm-up pictures ignored by --bench')
    g.add_argument('--fx', type=float, help='OFFLINE: focal length in pixels, for bearings')
    g.add_argument('--fx-width', type=float, default=640,
                   help='OFFLINE: image width that --fx is for')
    return ap


def main(argv=None):
    # leftover --ros-args are for rclpy
    args, args.ros_args = make_parser().parse_known_args(argv)

    apply_cpu_limits(args)
    if args.images:
        run_offline(args)
    elif args.stream:
        run_stream(args)
    else:
        run_service(args)


if __name__ == '__main__':
    main()
