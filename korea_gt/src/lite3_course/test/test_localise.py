import math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lite3_course import localise as L, findings as F
from lite3_course.geometry import quat_to_R

fx, fy, cx, cy = 462.16, 462.21, 319.42, 240.76          # the Orbbec colour K from the 5 Nov bags
K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
# camera optical (z fwd, x right, y down) -> map, robot at (1, 0) facing +x, camera at height 0.4 m
R = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
t = np.array([1.0, 0.0, 0.4])
wall = np.full((480, 640), 2000, np.uint16)                # a flat wall 2.0 m ahead, in mm

# 1. a pixel 0.5 fx to the right of centre is 1.0 m to the right at 2 m: map y = -1, x = 3
p = L.locate_pixel(wall, cx + 0.5 * fx, cy, K, R, t)
assert abs(p.x - 3.0) < 0.02 and abs(p.y + 1.0) < 0.02 and abs(p.z - 0.4) < 0.02, p
# 2. centre pixel is straight ahead
p = L.locate_pixel(wall, cx, cy, K, R, t)
assert abs(p.x - 3.0) < 0.02 and abs(p.y) < 0.02
# 3. no depth -> None (the caller then sets position_known = False)
assert L.locate_pixel(np.zeros((480, 640), np.uint16), 300, 200, K, R, t) is None
# 4. x_frac only: left edge is to the left (map y > 0)
q = L.locate_xfrac(wall, 0.0, K, R, t)
assert q.y > 0.5 and abs(q.rng - 2.0) < 0.01, q
# 5. noisy depth: median ignores a few bad readings
noisy = wall.copy(); noisy[200:210, 300:310] = 0; noisy[220, 300:310] = 9000
assert abs(L.locate_pixel(noisy, 305, 215, K, R, t).rng - 2.0) < 0.01
# 6. sigma grows with range
far = np.full((480, 640), 5000, np.uint16)
assert L.locate_pixel(far, cx, cy, K, R, t).sigma > L.locate_pixel(wall, cx, cy, K, R, t).sigma
# 7. colour -> depth pixel scaling (640x480 -> 320x240)
assert L.scale_uv(320, 240, (640, 480), (320, 240)) == (160, 120)
# 8. findings: located vs fallback, stable ids
ids = F.FindingIds()
a = F.make_finding('survivor', 'person on wall', 0.8, 10.0, 'scene_node', (1, 0), L.locate_pixel(wall, cx, cy, K, R, t), ids=ids)
b = F.make_finding('survivor', 'person on wall', 0.7, 11.0, 'scene_node', (1, 0.1), L.locate_pixel(wall, cx + 5, cy, K, R, t), ids=ids)
assert a['id'] == b['id'] and a['position_known'] and b['hits'] == 2
c = F.make_finding('hazard', 'electrical', 0.9, 12.0, 'scene_node', (4.0, 1.0), None, ids=ids)
assert not c['position_known'] and (c['x'], c['y']) == (4.0, 1.0) and c['position_sigma'] == 0.0
d = F.make_finding('qr', 'ROOM_A', 1.0, 13.0, 'qr_reader', (0, 0), None, ids=ids)
assert d['id'] == 'qr_ROOM_A'
assert F.make_finding('weird', 'x', 5, 0, 's', (0, 0))['kind'] == 'other'
assert F.make_finding('qr', 'x', 5, 0, 's', (0, 0))['confidence'] == 1.0
print('all localise/findings tests passed')

# 9. DepthRing: nearest frame, and refuses a frame that is too far from the photo time
ring = L.DepthRing(3.0, 10.0)
for i in range(30):
    ring.add(100.0 + i * 0.1, i, 'cam', wall)
assert ring.nearest(101.52)[1] in (15, 16) and ring.nearest(150.0) is None
# 10. scene result -> findings (a late VLM answer), using a locate() that uses the ring + K, R, t
loc = lambda xf, wt: (L.locate_xfrac(ring.nearest(wt)[3], xf, K, R, t) if ring.nearest(wt) else None)
ids = F.FindingIds()
res = {'ok': True, 'photo_stamp': 101.5, 'pose': [1.0, 0.0, 0.0], 'image': 'a.jpg',
       'scene': {'room_type': 'kitchen', 'room_evidence': ['sink', 'stove'], 'confidence': 0.8,
                 'survivors': [{'x_frac': 0.5, 'description': 'photo of a man'}], 'hazard': {'type': 'electrical', 'x_frac': 0.9},
                 'curtain': None}}
out = F.from_scene_result(res, loc, ids, None, '/log')
kinds = sorted(o['kind'] for o in out)
assert kinds == ['hazard', 'room', 'survivor'], kinds
sv = [o for o in out if o['kind'] == 'survivor'][0]
assert sv['position_known'] and abs(sv['x'] - 2.75) < 0.1 and sv['photo'] == '/log/a.jpg'   # wall at 3.0, nudged 0.25 m to the robot
rm = [o for o in out if o['kind'] == 'room'][0]
assert not rm['position_known'] and (rm['x'], rm['y']) == (1.0, 0.0)
# no depth near the photo -> still published, as 'seen from the robot'
res['photo_stamp'] = 999.0
late = F.from_scene_result(res, loc, F.FindingIds(), None)
assert all(not o['position_known'] for o in late) and len(late) == 3
# failed or queued answers make nothing; no pose and no depth -> skipped
assert F.from_scene_result({'ok': False}, loc, ids) == []
assert F.from_scene_result(dict(res, pose=None), loc, F.FindingIds(), None) == []
# 11. QR
q = F.from_qr({'text': 'ROOM_A', 'x_frac': 0.5, 'stamp': 101.5}, loc, ids, (0.0, 0.0))
assert q['id'] == 'qr_ROOM_A' and q['position_known'] and abs(q['x'] - 2.75) < 0.1   # nudged 0.25 m to the robot
assert F.from_qr({'text': 'X', 'x_frac': 0.5, 'stamp': 999.0}, loc, ids, None) is None
print('scene-result and QR conversion tests passed')
