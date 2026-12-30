"""QR codes from the robot body's own camera (RTSP, 1280 x 720): one short grab per room photo. No ROS.

19 Nov (V6 and a lab photo from the doorway of the room (0, 1)): the depth camera's colour image (640 x
480, ~70 deg) saw the room's left partition's code nearly edge-on and cut off at the image edge; the
body camera (rtsp://192.0.2.120:8554/test, wider, lower, looking up a little) saw both of the room's
codes far more face-on, and zxing-cpp read the one nothing else could from it.

19 Nov, V9: the first version kept the stream open for the whole room look (12 s after each photo,
~35 s in all, through the turns between the photos). The robot's IMU fell from ~170 Hz to 6-12 Hz the
moment the stream opened (the lidar and /odom slowed too), FAST-LIO lost its position during the next
turn, and the run ended on the doorway tile. So now: grab(name) at a room photo opens the stream,
reads frames for read_s (a QR read every every_s), saves the last frame as <save_dir>/<name>.jpg and
CLOSES the stream, all within max_s of the call: the robot holds still for the photo meanwhile
(tile_executor room_photo_s, start_run.sh sets it to cover max_s). The stream is open only inside
grab's own thread and is released in a finally, also on an error or stop(). One grab at a time: a
photo that comes while one is still running is skipped (said in the log). A stream that cannot be
opened is said once in the log (then counted); it never stops the caller. Needs OpenCV with FFMPEG
(the robot's system OpenCV 4.5.4 has it).
"""
import os
import threading
import time


def open_stream(url, open_timeout_s, read_timeout_s):
    """cv2.VideoCapture with the open and read timeouts where this OpenCV takes them (4.5.2+);
    else the FFMPEG RTSP socket timeout from the environment (ffmpeg 4.x 'stimeout', microseconds)."""
    import cv2
    os.environ.setdefault('OPENCV_FFMPEG_CAPTURE_OPTIONS', f'stimeout;{int(open_timeout_s * 1e6)}')
    o, r = getattr(cv2, 'CAP_PROP_OPEN_TIMEOUT_MSEC', None), getattr(cv2, 'CAP_PROP_READ_TIMEOUT_MSEC', None)
    if o is not None and r is not None:
        try:
            return cv2.VideoCapture(url, cv2.CAP_FFMPEG,
                                    [o, int(open_timeout_s * 1000), r, int(read_timeout_s * 1000)])
        except (TypeError, cv2.error):
            pass
    return cv2.VideoCapture(url, cv2.CAP_FFMPEG)


class BodyCameraGrab:
    # 21 Nov V52 / V53: the stream gave up at the 1.8 s open timeout at one photo in three (0
    # frames: V52 centre, V53 right, where the room's second code was in view); a normal open
    # gives ~40 frames in ~1 s. Open up to 2.5 s, closed 3.0 s after the call at the latest (the
    # robot holds room_photo_s 3.0; V53, ~2.3 s per photo: the IMU held 200 Hz).
    def __init__(self, url, reader, on_code, log=print, save_dir=None, read_s=1.0, max_s=3.0,
                 open_timeout_s=2.5, every_s=0.1, opener=None, writer=None, clock=time.monotonic,
                 keep_frames=3):
        self.url, self.reader, self.on_code, self.log = url, reader, on_code, log
        self.save_dir = save_dir
        self.read_s, self.max_s, self.open_timeout_s, self.every_s = read_s, max_s, open_timeout_s, every_s
        self.opener = opener or (lambda u: open_stream(u, self.open_timeout_s, 0.5))
        self.writer = writer
        self.clock = clock
        self.thread = None
        self.stopping = False
        self.is_open = False             # True only while a stream is open (tests, the log)
        self.grabs = self.skipped = self.failed = 0
        self.frames = self.reads = 0
        self.saved = []
        # 21 Nov: a few earlier read frames saved too (<name>_k.jpg), for the deep QR read
        # (deep_qr.py: V54's right view, 'J' read in the body camera's saved frame only)
        self.keep_frames = keep_frames
        self._lock = threading.Lock()

    def grab(self, name='body'):
        """A room photo: one short grab in the background. False if one is still running (skipped)."""
        with self._lock:
            if self.stopping:
                return False
            if self.thread is not None and self.thread.is_alive():
                self.skipped += 1
                self.log(f'body camera: still busy with the last grab, {name} skipped')
                return False
            self.grabs += 1
            self.thread = threading.Thread(target=self._run, args=(name,), daemon=True)
            self.thread.start()
            return True

    def busy(self):
        t = self.thread
        return t is not None and t.is_alive()

    def stop(self, wait_s=None):
        """No more grabs; wait for a running one to close its stream (at most max_s + 1 s)."""
        with self._lock:
            self.stopping = True
            t = self.thread
        if t is not None and t.is_alive():
            t.join(self.max_s + 1.0 if wait_s is None else wait_s)

    def _save(self, name, frame):
        if not self.save_dir:
            return
        path = os.path.join(self.save_dir, f'{name}.jpg')
        try:
            os.makedirs(self.save_dir, exist_ok=True)      # (21 Nov V50: deleted by a fetch)
            if self.writer is not None:
                self.writer(path, frame)
            else:
                import cv2
                cv2.imwrite(path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            self.saved.append(path)
        except Exception as e:             # a full disk never stops the grab or the node
            self.log(f'body camera: could not save {path}: {e}')

    def _run(self, name):
        t0 = self.clock()
        cap, frames, reads, codes, last, opened = None, 0, 0, [], None, False
        kept = []
        try:
            cap = self.opener(self.url)
            if cap is None or not cap.isOpened():
                self.failed += 1
                if self.failed == 1:
                    self.log(f'body camera {self.url}: cannot open (QR codes from the colour camera '
                             f'only; tried again at the next room photo)')
                return
            self.is_open = opened = True
            t_open, last_qr, bad, last_read = self.clock(), None, 0, False
            while (not self.stopping and self.clock() - t_open < self.read_s
                   and self.clock() - t0 < self.max_s):
                ok, frame = cap.read()
                if not ok or frame is None:
                    bad += 1
                    if bad > 10:
                        break
                    continue
                frames += 1
                last, last_read = frame, False
                now = self.clock()
                # 21 Nov V52: a read every 0.3 s gave 2-3 tries per photo (the room's second code
                # never read); every 0.1 s in the same short window (the stream stays open no
                # longer: V9, an open stream slowed the IMU to 6-12 Hz).
                if last_qr is None or now - last_qr >= self.every_s:
                    last_qr = now
                    reads += 1
                    last_read = True
                    kept.append(frame)
                    if len(kept) > self.keep_frames + 1:
                        kept.pop(0)
                    try:
                        found = self.reader.read(frame)
                    except Exception as e:     # one bad frame never stops the grab
                        found = []
                        self.log(f'body camera QR read failed: {e}')
                    for text, x in found:
                        codes.append(text)
                        self.on_code(text, x)
        except Exception as e:
            self.log(f'body camera {name}: {e}')
        finally:
            if cap is not None:
                cap.release()
            self.is_open = False
            self.frames += frames
            self.reads += reads
        if last is not None and not last_read and not self.stopping:
            # the stream closed: one more try on the last frame (CPU only)
            try:
                for text, x in self.reader.read(last):
                    codes.append(text)
                    self.on_code(text, x)
                reads += 1
                self.reads += 1
            except Exception as e:
                self.log(f'body camera QR read failed: {e}')
        if last is not None:
            self._save(name, last)
            for k, fr in enumerate([f for f in kept if f is not last][-self.keep_frames:], 1):
                self._save(f'{name}_{k}', fr)
        if opened:
            self.log(f'body camera {name}: {frames} frame(s), {reads} QR read(s), '
                     f'codes {sorted(set(codes)) or "none"}, closed after {self.clock() - t0:.1f} s')
