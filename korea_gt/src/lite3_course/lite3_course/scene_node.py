"""Scene node: asks the course VLM server about the camera image when told to, and reads QR codes.

  ros2 run lite3_course scene_node --ros-args -p mission:="<task text from the day>" [-p run:=V53]

Photos + answers go to ~/scene_log_<run> (21 Nov V50: the last run's fetch deleted the shared
~/scene_log as this run started; run_files), ~/scene_log without a run name, or save_dir.

Topics:
  in   image_topic (default /camera/color/image_raw/compressed)
  in   /scene/trigger  std_msgs/String: why ("room_entered"), or JSON {"reason", "pose": [x, y, yaw]}
                       with the robot's pose when the photo is taken (echoed back with the answer);
                       tile_executor's room photos also carry room, room_xy, room_pos, tile, view, frame
                       (echoed back as "trigger")
  out  /scene/result   std_msgs/String JSON, one per trigger, possibly much later:
         {"reason", "status": "queued"} once the photo is taken, then
         {"reason", "ok": true, "scene" (prompts.check), "pose", "trigger", "photo_stamp", "late_s",
          "image", ...}
         or {"reason", "ok": false, "status": "dropped" | "no_image", "error"}
  out  /scene/qr       std_msgs/String JSON {"text", "x_frac", "stamp", "source"} once per new code, plus
                       "trigger" (the room) when it is read within qr_room_s of a room photo
  in   body_camera_url (default rtsp://192.0.2.120:8554/test; none : off): the robot body's camera, one
                       short grab per room photo for QR codes, then closed (body_camera.py; source
                       "body_camera", no x_frac; its last frame saved as <save_dir>/<HHMMSS>_body_<view>.jpg)

QR codes: zxing-cpp if installed (qr.py; far better than OpenCV on our codes, 19 Nov), else OpenCV.

The photo is the newest camera frame capture_delay s (0.7) after the trigger: the room photo trigger
comes as the robot's 1 s hold starts, right after its turn (19 Nov: 0.25 s was too soon for the robot
to settle).

The colour camera is read only around photos (camera_on_demand, 20 Nov: a reader all the time
loads the course bridge and starves the robot's IMU): subscribed at a trigger, released
camera_window_s (2.5) after the last; QR codes are read on its frames then (every qr_every-th).
camera_on_demand:=false reads it all the time, as before. Frames are kept as the camera's JPEG and
decoded only for the QR reader (every qr_every-th during a room look, every qr_idle_every-th
otherwise) and for a photo. Without OpenCV (19 Nov: the robot's container is unchecked) the node still runs: the
camera's JPEG goes to the VLM as it is (640 x 480 fits 1024 x 768) and no QR codes are read.

The robot doesn't need to wait for the answer: the photo is taken at the trigger and queued
(lite3_course.scene_queue: newest first, one query at a time, Retry-After respected, a circuit
breaker that stops asking for 30 / 60 / 120 s when the server is down, keeping the photos and
sending them once it answers again). Every photo + answer is saved to save_dir (report evidence).
"""
import json
import os
import signal
import threading
import time

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

from lite3_course import prompts, run_files
from lite3_course.scene_queue import BUSY, DOWN, OK, RETRY, Config as QueueConfig, Job, SceneQueue, usable
from lite3_course.spin_guard import spin_guarded
from lite3_course.vlm import DEFAULT_ENDPOINT, DEFAULT_GROUP, DEFAULT_SERVER, Busy, VLMClient, to_jpeg

try:
    import cv2
except ImportError:                       # see the top: photos as the camera sent them, no QR
    cv2 = None
if cv2 is not None:
    # 23 Nov (F32-F34, the IMU starved at room photos and after them): OpenCV's own worker pool
    # is one thread per core, at full priority (the deep QR thread's os.nice is that thread's
    # alone): its resizes, warps and QR detection took every core from the course bridge.
    # One thread: the photos' work waits, the IMU does not.
    cv2.setNumThreads(1)


class SceneNode(Node):
    def __init__(self):
        super().__init__('scene_node')
        p = lambda n, d: self.declare_parameter(n, d).value
        self.image_topic = p('image_topic', '/camera/color/image_raw/compressed')
        self.client = VLMClient(p('server', DEFAULT_SERVER), p('group', DEFAULT_GROUP),
                                p('endpoint', DEFAULT_ENDPOINT), timeout=p('timeout', 15.0))
        self.queue = SceneQueue(QueueConfig(breaker_n=p('breaker_n', 3),
                                            cooldowns=tuple(p('cooldowns', [30.0, 60.0, 120.0])),
                                            max_tries=p('max_tries', 5), max_queue=p('max_queue', 20),
                                            retry_s=float(p('retry_s', 2.0))))
        self.mission = p('mission', '')
        self.max_age = p('max_image_age', 0.5)
        self.capture_delay = float(p('capture_delay', 0.7))
        # 20 Nov: the colour camera only around photos (camera_on_demand, default on). Every reader
        # of /camera/color/image_raw/compressed makes the course bridge carry the 30 Hz stream, and
        # with it (and the run bag's) the robot's IMU fell from ~200 to 6-60 Hz and FAST-LIO got
        # lost in most runs since 17 Nov (V5-V12, ARC2*); the light-bag runs kept 190-200 Hz.
        # Subscribed at a trigger, released camera_window_s after the last one; the photo waits up
        # to frame_wait_s past capture_delay for a frame (the bridge links the topic on demand).
        self.on_demand = bool(p('camera_on_demand', True))
        self.frame_wait_s = float(p('frame_wait_s', 1.5))
        # never shorter than the photo's own wait (capture_delay + frame_wait_s, a launch argument
        # each): released before the photo is taken, it would be 'no_image' (20 Nov review)
        self.camera_window_s = max(float(p('camera_window_s', 2.5)),
                                   self.capture_delay + self.frame_wait_s + 0.3)
        self.cam_sub, self.cam_until = None, 0.0
        # tiles_F3 replay: a code read 8 s into a room's photos (between the left and right views,
        # which are 7-10 s apart): the whole look, not just one view
        self.qr_room_s = float(p('qr_room_s', 12.0))
        self.last_room = None                # (monotonic t, trigger fields) of the last room photo
        self.n_photos = 0
        # QR codes are only in rooms (19 Nov: reading every 3rd frame at 30 Hz took 90 % of a core
        # on the laptop, tiles_F2 replay): every qr_every-th frame within qr_room_s of a room photo,
        # every qr_idle_every-th frame otherwise (30: once a second).
        self.qr_every = p('qr_every', 3)
        self.qr_idle_every = p('qr_idle_every', 30)
        run = p('run', '')
        self.save_dir = run_files.scene_dir(run, p('save_dir', ''))
        os.makedirs(self.save_dir, exist_ok=True)
        # 23 Nov: every trigger, photo and VLM query attempt with its outcome, one JSON line each
        # (python3 -m lite3_course.run_log <RUN> reads it with the task reports)
        self.qlog = run_files.JsonlLog(run_files.vlm_log(run, p('query_log', '')))
        self.frame, self.frame_t, self.n = None, None, 0
        if cv2 is not None:
            from lite3_course.qr import QRReader
            self.qr = QRReader()
            self.get_logger().info(f'QR codes: {self.qr.backend}')
        else:
            self.qr = None
            self.get_logger().warn('no OpenCV (python3-opencv): photos go to the VLM as the camera '
                                   'sent them, and NO QR codes are read')
        self.qr_seen = set()
        self.qr_lock = threading.Lock()      # (the colour camera's callback and the body camera thread)
        # 19 Nov: QR codes also from the robot body's camera, one short grab per room photo
        # (body_camera.py: open, ~1 s of frames, the last saved beside the photos, closed within
        # body_max_s; V9: a stream left open slowed the robot's IMU to 6-12 Hz and FAST-LIO got lost).
        # '' / 'none' / 'off': off (ros2 launch takes no empty argument)
        self.body_url = str(p('body_camera_url', 'rtsp://192.0.2.120:8554/test')).strip()
        self.body = None
        if self.qr is not None and self.body_url.lower() not in ('', 'none', 'off'):
            from lite3_course.body_camera import BodyCameraGrab
            self.body = BodyCameraGrab(self.body_url, self.qr,
                                       lambda text, x: self.publish_qr(text, None, 'body_camera'),
                                       log=self.get_logger().info, save_dir=self.save_dir,
                                       read_s=float(p('body_read_s', 1.0)),
                                       max_s=float(p('body_max_s', 3.0)),
                                       open_timeout_s=float(p('body_open_timeout_s', 2.5)),
                                       every_s=float(p('body_qr_every_s', 0.1)))
            self.get_logger().info(f'body camera {self.body_url}: one grab per room photo, closed '
                                   f'within {self.body.max_s:.1f} s (the robot holds room_photo_s)')
        # 21 Nov: a deeper QR read of a view's saved images when the VLM saw a code that was not
        # read (deep_qr.py; deep_qr:=false off)
        self.deep = None
        if self.qr is not None and bool(p('deep_qr', True)):
            from lite3_course.deep_qr import DeepQR
            self.deep = DeepQR(lambda text, trig: self.publish_qr(text, None, 'deep_read', trig),
                               log=self.get_logger().info,
                               budget_s=float(p('deep_qr_photo_s', 8.0)),
                               room_budget_s=float(p('deep_qr_room_s', 20.0)))
            if not self.deep.enabled:
                self.deep = None
        self.lock = threading.Lock()         # guards self.queue (trigger callback vs worker thread)
        self.shown = 0
        self.result_pub = self.create_publisher(String, '/scene/result', 10)
        self.qr_pub = self.create_publisher(String, '/scene/qr', 10)
        if not self.on_demand:
            self.cam_sub = self.create_subscription(CompressedImage, self.image_topic, self.on_image,
                                                    qos_profile_sensor_data)
        else:
            self.create_timer(0.2, self.release_camera)
            self.get_logger().info(f'colour camera: only around photos (on a trigger, released '
                                   f'{self.camera_window_s:.1f} s after the last)')
        self.create_subscription(String, '/scene/trigger', self.on_trigger, 10)
        self.get_logger().info(f'VLM server {self.client.server}: {self.client.health()}; '
                               f'photos in {self.save_dir}; queries logged to {self.qlog.path}')
        self.qlog.write('start', server=self.client.server, mission=self.mission, save_dir=self.save_dir)
        self.running = True
        threading.Thread(target=self.worker, daemon=True).start()

    def open_camera(self):
        """A trigger: the colour camera on (on demand) until camera_window_s after the last one."""
        if not self.on_demand:
            return
        self.cam_until = time.monotonic() + self.camera_window_s
        if self.cam_sub is None:
            self.cam_sub = self.create_subscription(CompressedImage, self.image_topic, self.on_image,
                                                    qos_profile_sensor_data)

    def release_camera(self):
        """Timer: no reader of the colour camera outside the photo windows (the course bridge)."""
        if self.cam_sub is not None and time.monotonic() > self.cam_until:
            self.destroy_subscription(self.cam_sub)
            self.cam_sub = None

    def on_image(self, msg):
        self.frame, self.frame_t = bytes(msg.data), time.monotonic()      # the camera's JPEG
        self.n += 1
        room = self.last_room
        looking = room is not None and time.monotonic() - room[0] <= self.qr_room_s
        every = self.qr_every if looking else self.qr_idle_every
        if self.qr is None or not every or self.n % every:
            return
        img = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            self.read_qr(img)

    def read_qr(self, img):
        """Publish each new QR code in the frame once (with the room, during a room look)."""
        for text, x in self.qr.read(img):
            self.publish_qr(text, x, 'qr_reader')

    def publish_qr(self, text, x, source, trigger=None):
        """A code, once: /scene/qr, with the room during a room look. x: x_frac in the COLOUR image
        (None from the body camera: its view is not the colour camera's, so no depth placement)."""
        with self.qr_lock:
            if text in self.qr_seen:
                return
            self.qr_seen.add(text)
        q = {'text': text, 'x_frac': x, 'stamp': time.time(), 'source': source}
        room = self.last_room
        if trigger is not None:
            q['trigger'] = trigger                # (the deep read: the photo's own room)
        elif room is not None and time.monotonic() - room[0] <= self.qr_room_s:
            q['trigger'] = room[1]                # read during a room's photos: in that room
        where = f'at x_frac {x:.2f}' if x is not None else 'in the body camera'
        self.get_logger().info(f'QR: {text!r} {where}'
                               + (f', room {q["trigger"].get("room")}' if 'trigger' in q else ''))
        self.qr_pub.publish(String(data=json.dumps(q)))

    def publish(self, d):
        self.result_pub.publish(String(data=json.dumps(d)))
        self.log_result(d)

    def log_result(self, d):
        """One /scene/result in the query log (and in the node's log when nothing else says it)."""
        tr = d.get('trigger') or {}
        where = {'reason': d.get('reason'), 'room': tr.get('room'), 'view': tr.get('view'),
                 'image': d.get('image')}
        status = d.get('status')
        if status == 'queued':
            self.qlog.write('photo', queued=d.get('queued'), breaker=d.get('breaker'), **where)
        elif d.get('ok'):
            sc = d.get('scene') or {}
            self.qlog.write('answered', room_type=sc.get('room_type'), confidence=sc.get('confidence'),
                            survivors=len(sc.get('survivors') or []), hazard=(sc.get('hazard') or {}).get('type'),
                            objects=sorted({o.get('label') for o in sc.get('objects') or []
                                            if isinstance(o, dict) and o.get('label')}),
                            qr_code_visible=sc.get('qr_code_visible'), seconds=d.get('seconds'),
                            late_s=d.get('late_s'), **where)
        else:
            self.qlog.write(status or 'failed', error=d.get('error'), **where)
            if status == 'no_image':        # (23 Nov: was silent, only on /scene/result)
                self.get_logger().warn(f'no photo for the trigger {where["reason"]} {tr.get("room") or ""} '
                                       f'{tr.get("view") or ""}: no camera frame ({d.get("error") or "none recent"})')

    def on_trigger(self, msg):
        try:
            d = json.loads(msg.data)
            d = d if isinstance(d, dict) else {'reason': str(d)}
        except ValueError:
            d = {'reason': msg.data}
        reason, pose = d.get('reason') or 'manual', d.get('pose')
        extra = {k: v for k, v in d.items() if k not in ('reason', 'pose')}
        # (23 Nov: a trigger arriving used to log nothing)
        self.get_logger().info(f'trigger: {reason}' + (f' room {extra.get("room")} {extra.get("view") or ""}'
                                                         if extra.get('room') is not None else ''))
        self.qlog.write('trigger', reason=reason, room=extra.get('room'), view=extra.get('view'),
                        tile=extra.get('tile'), pose=pose)
        self.open_camera()
        if extra.get('room') is not None:
            self.last_room = (time.monotonic(), extra)
            if self.body is not None:             # one short grab while the robot holds still
                view = ''.join(c for c in str(extra.get('view') or 'photo') if c.isalnum() or c in '_-')
                self.body.grab(f'{time.strftime("%H%M%S")}_body_{view or "photo"}')
        t_trig = time.monotonic()
        if self.capture_delay > 0:
            t = threading.Timer(self.capture_delay, self.capture, (reason, pose, extra, t_trig))
            t.daemon = True                       # (Ctrl-C must not wait for it)
            t.start()
        else:
            self.capture(reason, pose, extra, t_trig)

    def capture(self, reason, pose, extra, t_trig):
        """Take the photo for a trigger: the newest frame, if it came after the trigger's delay."""
        frame, frame_t = self.frame, self.frame_t
        now = time.monotonic()
        fresh = frame is not None and now - frame_t <= self.max_age and \
            (not self.on_demand or frame_t >= t_trig + self.capture_delay)
        if not fresh and self.on_demand and now < t_trig + self.capture_delay + self.frame_wait_s:
            t = threading.Timer(0.05, self.capture, (reason, pose, extra, t_trig))
            t.daemon = True                       # the camera just subscribed: its first frames
            t.start()
            return
        if not fresh:
            self.publish({'reason': reason, 'ok': False, 'status': 'no_image', 'pose': pose, 'trigger': extra})
            return
        stamp = time.time()
        self.n_photos += 1                    # (two photos in one second must not share a file)
        name = time.strftime('%H%M%S', time.localtime(stamp)) + f'_{self.n_photos:03d}_{reason}'
        if extra.get('view'):
            name += f'_{extra["view"]}'
        if cv2 is not None:
            img = cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                self.publish({'reason': reason, 'ok': False, 'status': 'no_image', 'pose': pose,
                              'trigger': extra, 'error': 'the camera frame does not decode'})
                return
            jpeg = to_jpeg(img)                   # (resized to fit 1024 x 768 if it must)
        else:
            jpeg = frame
        # 21 Nov V50: the last run's fetch deleted ~/scene_log while this one started; every save
        # failed and the photo thread died. Made again if it is gone.
        os.makedirs(self.save_dir, exist_ok=True)
        with open(os.path.join(self.save_dir, name + '.jpg'), 'wb') as f:
            f.write(jpeg)
        if self.qr is not None and cv2 is not None:
            # 21 Nov V52: the live frames are read every qr_every-th; the photo itself once more
            # (zxing, enlarged too), in its own thread (CPU only, no stream kept open)
            t = threading.Thread(target=self.read_qr, args=(img,), daemon=True)
            t.start()
        with self.lock:
            self.queue.add(Job(t=stamp, reason=reason, jpeg=jpeg, pose=pose, name=name, trigger=extra),
                           time.monotonic())
            n, state = len(self.queue.jobs), self.queue.state
        self.publish({'reason': reason, 'status': 'queued', 'pose': pose, 'trigger': extra,
                      'image': name + '.jpg', 'queued': n, 'breaker': state})

    def worker(self):
        # 22 Nov (audit 3, booklet v6.2 rule 17): one reply that broke the loop used to end this thread,
        # and every later photo was queued and never answered. Any error now only costs that one try.
        while self.running and rclpy.ok():
            try:
                self.work_once()
            except Exception as e:
                self.get_logger().error(f'worker: {type(e).__name__}: {e} (carrying on)')
                time.sleep(0.5)

    def work_once(self):
        """Send the next job, if any, and act on its answer."""
        with self.lock:
            job = self.queue.next_job(time.monotonic())
        if job is None:
            self.flush_events()
            time.sleep(0.1)
            return
        t_send = time.monotonic()
        try:
            r = usable(self.client.ask(job.jpeg, prompts.scene_prompt(self.mission)))
        except Busy:
            r = {'ok': False, 'status': 'busy', 'error': 'busy'}
        except Exception as e:                       # the client itself failed: like the server down
            r = {'ok': False, 'error': f'{type(e).__name__}: {e}'}
        with self.lock:
            n_dropped = len(self.queue.dropped)
            out = self.queue.done(job, r, time.monotonic())
            dropped = self.queue.dropped[n_dropped:]
        tr = job.trigger or {}
        self.qlog.write('query', image=job.name + '.jpg', reason=job.reason, room=tr.get('room'),
                        view=tr.get('view'), attempt=job.tries, outcome=out,
                        wall_s=round(time.monotonic() - t_send, 2), seconds=r.get('seconds'),
                        http=r.get('http'), error=None if out == OK else r.get('error'))
        self.flush_events()
        if out == OK:
            try:
                self.answered(job, r)
            except Exception as e:                   # the answer broke our own handling: send it again
                self.get_logger().error(f'{job.name}: answer not usable ({type(e).__name__}: {e}), trying again')
                with self.lock:
                    n_dropped = len(self.queue.dropped)
                    self.queue.done(job, {'ok': False, 'unreadable': True, 'error': f'answer not usable: {e}'},
                                    time.monotonic())
                    dropped += self.queue.dropped[n_dropped:]
        elif out in (DOWN, BUSY, RETRY):
            self.get_logger().warn(f'{job.name}: {out} ({r.get("error")}), try {job.tries}')
        for j, why in dropped:
            self.publish({'reason': j.reason, 'ok': False, 'status': 'dropped', 'error': str(why),
                          'pose': j.pose, 'trigger': j.trigger or {}, 'image': j.name + '.jpg'})
            self.get_logger().warn(f'{j.name}: dropped: {why}')

    def flush_events(self):
        with self.lock:
            new = self.queue.events[self.shown:]
            self.shown = len(self.queue.events)
        for _, text in new:
            self.get_logger().warn(text)

    def deep_read_job(self, job, sc):
        """
        The VLM saw a QR code in the photo: read that view's saved images hard (deep_qr.py).

        21 Nov V52-V54: the room's second code was in the right-hand photo, never decoded live.
        The colour photo and the body camera's saved frames of the same view, in the background;
        a code found is published with the photo's own room (the robot is gone by then).
        """
        if self.deep is None or not sc.get('qr_code_visible'):
            return
        view = str((job.trigger or {}).get('view') or '')
        paths = [os.path.join(self.save_dir, job.name + '.jpg')]
        if self.body is not None and view:
            tag = f'_body_{view}'
            paths += [p for p in self.body.saved[-12:]
                      if tag in os.path.basename(p)][-4:]
        with self.qr_lock:
            known = set(self.qr_seen)
        trig = job.trigger or {}
        self.deep.add(trig, paths, known)

    def answered(self, job, r):
        out = {'reason': job.reason, 'ok': True, 'scene': prompts.check(r.get('data')), 'raw': r.get('result'),
               'pose': job.pose, 'trigger': job.trigger or {}, 'photo_stamp': job.t, 'late_s': round(time.time() - job.t, 2),
               'seconds': round(r.get('seconds', 0.0), 2), 'image': job.name + '.jpg'}
        with open(os.path.join(self.save_dir, job.name + '.json'), 'w') as f:
            json.dump(out, f, indent=1)
        sc = out['scene']
        self.deep_read_job(job, sc)
        self.get_logger().info(f'{job.name}: {sc["room_type"]} ({sc["confidence"]:.2f}), '
                               f'{len(sc["survivors"])} survivor(s), {out["seconds"]} s, {out["late_s"]} s after the photo')
        self.publish(out)


def main():
    rclpy.init()
    node = SceneNode()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        # 21 Nov V50: one message that does not deserialise ended cv_findings' rclpy.spin; not here
        spin_guarded(lambda: executor.spin_once(timeout_sec=0.5), rclpy.ok, node.get_logger().error,
                     passthrough=(ExternalShutdownException,), name='scene_node')
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError:
        # Ctrl-C while a message is being taken: the context is shut down under the take
        # ("Unable to convert call argument to Python object"). A stop, not a fault.
        if rclpy.ok():
            raise
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)    # Ctrl-C comes twice from launch
        node.running = False
        if node.body is not None:
            node.body.stop()
        if getattr(node, 'deep', None) is not None:
            node.deep.stop()
        try:
            node.destroy_node()             # (Ctrl-C from launch: the context may be gone already)
        except BaseException:          # (a second Ctrl-C lands here as KeyboardInterrupt)
            pass
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
