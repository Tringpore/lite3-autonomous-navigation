"""Check the depth relay with two made-up domains (99 = "robot", 98 = "ours"); never domain 63 or 6.

Usage: source ROS + ~/korea_gt/install/setup.bash, then python3 depth_relay_check.py

A pretend camera publishes a 640 x 480 depth image at 30 Hz + camera info in domain 99. The relay
(`ros2 run korea_gt_bringup depth_relay --src-domain 99`, run with ROS_DOMAIN_ID=98) must pass on
~10 Hz with matching camera info in domain 98, and must have no publishers at all in domain 99.
"""
import os
import signal
import subprocess
import sys
import threading
import time

import rclpy
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

SRC, DST = 99, 98
failures = []


def expect(name, ok, detail=''):
    print(f'{"ok  " if ok else "FAIL"} {name}' + (f'   ({detail})' if detail else ''))
    if not ok:
        failures.append(name)


def node_in(domain, name):
    ctx = Context()
    rclpy.init(context=ctx, domain_id=domain)
    n = Node(name, context=ctx)
    ex = SingleThreadedExecutor(context=ctx)
    ex.add_node(n)
    th = threading.Thread(target=lambda: _spin(ex), daemon=True)
    th.start()
    return ctx, n, ex, th


def _spin(ex):
    try:
        ex.spin()
    except Exception:
        pass


def main():
    ctx_cam, cam, ex_cam, th_cam = node_in(SRC, 'pretend_camera')
    pub_img = cam.create_publisher(Image, '/camera/depth/image_raw', qos_profile_sensor_data)
    pub_info = cam.create_publisher(CameraInfo, '/camera/depth/camera_info', qos_profile_sensor_data)
    import numpy as np
    full = (np.arange(480)[:, None] * 1000 + np.arange(640)[None, :]).astype(np.uint16)   # pixel (v, u) = 1000v + u
    img = Image(height=480, width=640, encoding='16UC1', step=1280, data=full.tobytes())
    info = CameraInfo(height=480, width=640, k=[600.0, 0.0, 320.0, 0.0, 600.0, 240.0, 0.0, 0.0, 1.0])

    sent = [0]

    def frame():
        sent[0] += 1
        img.header.stamp = cam.get_clock().now().to_msg()
        pub_img.publish(img)
        pub_info.publish(info)
    cam.create_timer(1 / 30, frame)

    ctx_us, us, ex_us, th_us = node_in(DST, 'mapper_stand_in')
    got = {'img': [], 'info': 0, 'raw': 0, 'last': None, 'last_info': None}

    def on_img(m):
        got['img'].append(time.monotonic())
        got['last'] = m

    def on_info(m):
        got['info'] += 1
        got['last_info'] = m
    us.create_subscription(Image, '/camera/depth_relay/image_raw', on_img, qos_profile_sensor_data)
    us.create_subscription(CameraInfo, '/camera/depth_relay/camera_info', on_info, qos_profile_sensor_data)
    us.create_subscription(Image, '/camera/depth/image_raw', lambda m: got.__setitem__('raw', got['raw'] + 1),
                           qos_profile_sensor_data)

    env = dict(os.environ, ROS_DOMAIN_ID=str(DST))
    proc = subprocess.Popen(['ros2', 'run', 'korea_gt_bringup', 'depth_relay', '--src-domain', str(SRC)],
                            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            start_new_session=True)
    try:
        time.sleep(4.0)
        got['img'].clear()
        got['info'] = 0
        sent[0] = 0
        time.sleep(5.0)
        hz, cam_hz = len(got['img']) / 5.0, sent[0] / 5.0
        expect('rate limited to ~10 Hz (8-11 Hz arriving)', 8.0 <= hz <= 11.0,
               f'{hz:.1f} Hz out, pretend camera managed {cam_hz:.1f} Hz')
        expect('camera info relayed with it', got['info'] >= 0.8 * len(got['img']), got['info'])
        m, ci = got['last'], got['last_info']
        if m is not None and ci is not None:
            out = np.frombuffer(bytes(m.data), dtype=np.uint16).reshape(m.height, m.width)
            expect('half size: 320 x 240, pixel (v, u) = full (2v, 2u)', (m.width, m.height) == (320, 240)
                   and int(out[10, 7]) == int(full[20, 14]), (m.width, m.height, int(out[10, 7])))
            expect('camera info halved to match', (ci.width, ci.height) == (320, 240)
                   and list(ci.k[:6]) == [300.0, 0.0, 160.0, 0.0, 300.0, 120.0], list(ci.k[:6]))
        else:
            expect('half size and camera info', False, 'nothing received')
        expect('raw image does not appear in our domain', got['raw'] == 0, got['raw'])
        pubs = [t for t, _ in cam.get_publisher_names_and_types_by_node('depth_relay_reader', '/')]
        expect('relay publishes nothing in the source domain (only the automatic /parameter_events)',
               set(pubs) <= {'/parameter_events'}, pubs)
        subs = [t for t, _ in cam.get_subscriber_names_and_types_by_node('depth_relay_reader', '/')]
        expect('relay reads the camera in the source domain', '/camera/depth/image_raw' in subs, subs)
        services = [t for t, _ in cam.get_service_names_and_types_by_node('depth_relay_reader', '/')]
        expect('no parameter services in the source domain (only Jazzy\'s automatic type description)',
               all(t.endswith('get_type_description') for t in services), services)
    finally:
        os.killpg(proc.pid, signal.SIGINT)
        try:
            out = proc.communicate(timeout=10)[0]
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            out = proc.communicate()[0]
        for c, n, ex, th in ((ctx_cam, cam, ex_cam, th_cam), (ctx_us, us, ex_us, th_us)):
            ex.shutdown(timeout_sec=1.0)
            th.join(timeout=2.0)
            n.destroy_node()
            rclpy.try_shutdown(context=c)
    print('relay output:\n   ' + '\n   '.join(out.strip().splitlines()[-4:]))
    print('\nALL PASSED' if not failures else '\nFAILED: ' + ', '.join(failures))
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
