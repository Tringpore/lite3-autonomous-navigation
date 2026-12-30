"""scene_node + cv_findings (20 Nov): the colour camera read only around a photo; camera_info read once.

source ROS + the workspace, then python3 camera_on_demand_check.py   (ROS_DOMAIN_ID 87, localhost only)
"""
import json, os, signal, subprocess, sys, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
os.environ['ROS_DOMAIN_ID'] = '87'
import cv2, numpy as np, rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, CameraInfo
from std_msgs.msg import String
class VLM(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, d):
        b = json.dumps(d).encode(); self.send_response(200); self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self): self._send({'status': 'ok'})
    def do_POST(self):
        self.rfile.read(int(self.headers.get('Content-Length', 0)))
        self._send({'success': True, 'result': json.dumps({'room_type': 'market', 'confidence': 0.9, 'survivors': [], 'objects': [], 'hazard': None})})
tmp = tempfile.mkdtemp(prefix='ondemand_')
vlm = ThreadingHTTPServer(('127.0.0.1', 0), VLM); threading.Thread(target=vlm.serve_forever, daemon=True).start()
log = os.path.join(tmp, 'launch.log')
launch = subprocess.Popen(['ros2', 'launch', 'lite3_course', 'vision.launch.py', f'server:=http://127.0.0.1:{vlm.server_port}',
                           'body_camera_url:=none', f'save_dir:={tmp}/scene_log'], stdout=open(log, 'w'),
                          stderr=subprocess.STDOUT, env=dict(os.environ, HOME=tmp), start_new_session=True)
rclpy.init(); n = Node('od_probe'); res = []
cam = n.create_publisher(CompressedImage, '/camera/color/image_raw/compressed', 10)
info = n.create_publisher(CameraInfo, '/camera/color/camera_info', 10)
trig = n.create_publisher(String, '/scene/trigger', 10)
n.create_subscription(String, '/scene/result', lambda m: res.append(json.loads(m.data)), 10)
img = np.full((480, 640, 3), 128, np.uint8)
code = cv2.resize(cv2.QRCodeEncoder.create().encode('room code'), None, fx=5, fy=5, interpolation=cv2.INTER_NEAREST)
img[50:50 + code.shape[0], 200:200 + code.shape[1]] = cv2.cvtColor(code, cv2.COLOR_GRAY2BGR)
jpeg = cv2.imencode('.jpg', img)[1].tobytes()
ci = CameraInfo(width=640, height=480); ci.k = [600.0, 0.0, 320.0, 0.0, 600.0, 240.0, 0.0, 0.0, 1.0]
def tick():
    cam.publish(CompressedImage(format='jpeg', data=jpeg)); info.publish(ci)
n.create_timer(1 / 30, tick)
def spin(s, cond=lambda: False):
    end = time.monotonic() + s
    while time.monotonic() < end and not cond(): rclpy.spin_once(n, timeout_sec=0.02)
    return cond()
fails = []
def expect(name, ok, d=''):
    print(('ok   ' if ok else 'FAIL ') + name + (f'  ({d})' if d and not ok else '')); ok or fails.append(name)
expect('nodes up', spin(20, lambda: n.count_subscribers('/scene/trigger') > 0))
spin(3.0)
expect('no reader of the colour camera before a photo', n.count_subscribers('/camera/color/image_raw/compressed') == 0, n.count_subscribers('/camera/color/image_raw/compressed'))
expect('camera_info read once, then dropped', n.count_subscribers('/camera/color/camera_info') == 0, n.count_subscribers('/camera/color/camera_info'))
trig.publish(String(data=json.dumps({'reason': 'room_entered', 'view': 'centre', 'room': [0, 1], 'room_xy': [0.0, 1.0], 'pose': [1.0, 1.0, 3.1]})))
spin(0.5)
expect('read during the photo window', n.count_subscribers('/camera/color/image_raw/compressed') == 1)
expect('the photo answered', spin(12, lambda: any(r.get('ok') for r in res)), res)
qr_ok = 'room code' in open(log).read()
expect('QR read in the window', qr_ok)
spin(4.0)
expect('released after the window', n.count_subscribers('/camera/color/image_raw/compressed') == 0)
# a burst of 3 photos 1.5 s apart: one window, all answered
res.clear()
for k, v in enumerate(('centre', 'left', 'right')):
    trig.publish(String(data=json.dumps({'reason': 'room_entered', 'view': v, 'room': [0, 1], 'room_xy': [0.0, 1.0], 'pose': [1.0, 1.0, 3.1]})))
    spin(1.5)
expect('3 photos in a row all answered', spin(20, lambda: len([r for r in res if r.get('ok')]) >= 3), [r.get('status') for r in res])
os.killpg(launch.pid, signal.SIGINT); launch.wait(15)
text = open(log).read()
expect('no tracebacks', 'Traceback' not in text and 'process has died' not in text)
print('logs', tmp); print('ALL PASSED' if not fails else 'FAILED ' + ', '.join(fails))
n.destroy_node(); rclpy.try_shutdown(); sys.exit(1 if fails else 0)
