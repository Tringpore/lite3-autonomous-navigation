"""Run KISS-ICP on a bag's /livox/points and compare with the recorded FAST-LIO /odom, in the base frame.

usage: kiss_vs_fastlio.py BAG [--voxel 0.2] [--max-range 20] [--min-range 0.5]

Needs a bag with /livox/points (the heavy bags) and, in a venv: pip install kiss-icp rosbags.
29 Oct: KISS-ICP stayed sane where FAST-LIO broke (full_2: FAST-LIO z -1.67 m, KISS +0.24 on top;
full_6: FAST-LIO ran off to -150 m, KISS stayed within the stairs) and matched it on good runs;
~70 scans/s on the laptop.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
from kiss_icp import config as kcfg
from kiss_icp.kiss_icp import KissICP
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

ap = argparse.ArgumentParser()
ap.add_argument('bag')
ap.add_argument('--voxel', type=float, default=0.2)
ap.add_argument('--max-range', type=float, default=20.0)
ap.add_argument('--min-range', type=float, default=0.5)
ap.add_argument('--every', type=float, default=1.0)
a = ap.parse_args()

ts = get_typestore(Stores.ROS2_HUMBLE)


def quat_mat(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# base_link -> livox_frame (measured, = /tf_static): 0.187, 0, 0.125, pitched 15 deg
E = np.eye(4)
E[:3, :3] = quat_mat(0.0, 0.1305, 0.0, 0.9914)
E[:3, 3] = [0.187, 0.0, 0.125]
Einv = np.linalg.inv(E)

cfg = kcfg.load_config(None)
cfg.data.max_range, cfg.data.min_range, cfg.data.deskew = a.max_range, a.min_range, True
cfg.mapping.voxel_size = a.voxel
icp = KissICP(cfg)

kiss, odom, pitch = [], [], []
t0 = None
with Reader(Path(a.bag)) as r:
    cons = [c for c in r.connections if c.topic in ('/livox/points', '/odom', '/imu/data')]
    for c, t, raw in r.messages(connections=cons):
        t0 = t0 or t
        tt = (t - t0) * 1e-9
        m = ts.deserialize_cdr(raw, c.msgtype)
        if c.topic == '/odom':
            p = m.pose.pose.position
            odom.append((tt, p.x, p.y, p.z))
        elif c.topic == '/imu/data':
            q = m.orientation
            pitch.append((tt, -math.degrees(math.asin(max(-1, min(1, 2 * (q.w * q.y - q.z * q.x)))))))
        else:
            f = {fl.name: fl.offset for fl in m.fields}
            buf = np.frombuffer(m.data, dtype=np.uint8).reshape(-1, m.point_step)
            xyz = np.stack([buf[:, f[k]:f[k] + 4].copy().view(np.float32)[:, 0] for k in 'xyz'], 1).astype(np.float64)
            tp = buf[:, f['t']:f['t'] + 4].copy().view(np.uint32)[:, 0].astype(np.float64)
            ok = np.isfinite(xyz).all(1) & (np.linalg.norm(xyz, axis=1) > 0.05)
            xyz, tp = xyz[ok], tp[ok]
            span = tp.max() - tp.min()
            tn = (tp - tp.min()) / span if span > 0 else np.zeros_like(tp)
            icp.register_frame(xyz, tn)
            Tb = E @ icp.last_pose @ Einv           # base pose relative to the start
            kiss.append((tt, *Tb[:3, 3]))

kiss, odom, pitch = np.array(kiss), np.array(odom), np.array(pitch)


def at(arr, t):
    i = np.searchsorted(arr[:, 0], t)
    return arr[min(i, len(arr) - 1)]


o0 = odom[0, 1:]
print(f'{a.bag}: {len(kiss)} scans; voxel {a.voxel}, range {a.min_range}-{a.max_range} m')
print('   t    pitch |  FAST-LIO x      y      z |  KISS x      y      z')
for t in np.arange(0, kiss[-1, 0], a.every):
    k, o, p = at(kiss, t), at(odom, t), at(pitch, t)
    print(f'{t:5.1f} {p[1]:+6.1f} | {o[1]-o0[0]:+7.2f} {o[2]-o0[1]:+6.2f} {o[3]-o0[2]:+6.2f} | {k[1]:+6.2f} {k[2]:+6.2f} {k[3]:+6.2f}')


def jumps(arr):
    d = np.linalg.norm(np.diff(arr[:, 1:4], axis=0), axis=1)
    return d.max(), int((d > 0.10).sum())


oj, kj = jumps(odom), jumps(kiss)
print(f'largest step between updates: FAST-LIO {oj[0]:.2f} m ({oj[1]} over 10 cm), KISS {kj[0]:.2f} m ({kj[1]} over 10 cm)')
print(f'end: FAST-LIO z {odom[-1,3]-o0[2]:+.2f}, KISS z {kiss[-1,3]:+.2f}; max z FAST-LIO {odom[:,3].max()-o0[2]:+.2f}, KISS {kiss[:,3].max():+.2f}')
