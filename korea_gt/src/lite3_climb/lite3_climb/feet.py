"""Where the Lite3's feet are, from its joint angles, and when each foot touches down.

Leg geometry and joint conventions from the community Lite3 model (DarmawanRobotics/lite3_ros2,
lite3_description, itself from DEEP Robotics' Lite3.urdf). CHECK ON ROBOT 3: with the robot
standing still, every foot should come out ~0.17 m ahead of / behind base_link and ~0.3 m below
it (see foot_timing.py --check).

Joints: FL, FR, HL, HR, each HipX (roll, axis -x), HipY (pitch, axis -y), Knee (axis -y).
Frames follow the URDF: base_link x forward, y left, z up.
"""
import numpy as np

LEGS = ('FL', 'FR', 'HL', 'HR')
JOINT_NAMES = tuple(f'{leg}_{j}_joint' for leg in LEGS for j in ('HipX', 'HipY', 'Knee'))
HOST_NAMES = {f'{h}_Joint{s}': f'{leg}_{j}_joint'
              for h, leg in (('LF', 'FL'), ('RF', 'FR'), ('LB', 'HL'), ('RB', 'HR'))
              for s, j in (('', 'HipX'), ('_1', 'HipY'), ('_2', 'Knee'))}
SIDE = {'FL': (1, 1), 'FR': (1, -1), 'HL': (-1, 1), 'HR': (-1, -1)}   # (front, left)
HIP_X = 0.1745
HIP_Y = 0.062
THIGH_OFFSET = 0.09735
THIGH = 0.20
SHANK = 0.21012


def foot_in_base(leg, hipx, hipy, knee):
    """Foot position(s) in base_link for one leg; angles in rad, scalars or arrays."""
    front, left = SIDE[leg]
    hipx, hipy, knee = (np.asarray(v, float) for v in (hipx, hipy, knee))
    # In the hip frame (after HipX): a rotation about -y by angle q takes (0, 0, -L) to
    # (L sin q, 0, -L cos q).
    x = THIGH * np.sin(hipy) + SHANK * np.sin(hipy + knee)
    z = -THIGH * np.cos(hipy) - SHANK * np.cos(hipy + knee)
    y = left * THIGH_OFFSET
    # HipX: rotation about -x by hipx: (y, z) -> (y cos + z sin, -y sin + z cos)
    c, s = np.cos(hipx), np.sin(hipx)
    y2, z2 = y * c + z * s, -y * s + z * c
    return np.stack([front * HIP_X + x, left * HIP_Y + y2, z2], axis=-1)


def feet_from_joint_state(names, positions):
    """{leg: (3,) foot position in base_link} from one sensor_msgs/JointState's name/position.
    Accepts the URDF names (FL_HipX_joint, ...) or the motion host's names that Robot 3 publishes
    (LF_Joint, LF_Joint_1, LF_Joint_2 = HipX, HipY, Knee; LF/RF/LB/RB = FL/FR/HL/HR; seen 27 Oct).
    Falls back to the motion host's order (FL, FR, HL, HR x HipX, HipY, Knee) without names."""
    if names:
        idx = {HOST_NAMES.get(n, n): i for i, n in enumerate(names)}
        missing = [n for n in JOINT_NAMES if n not in idx]
        if missing:
            raise KeyError(f'joint names not as expected, missing {missing[:3]}... got {list(names)[:6]}')
        q = [positions[idx[n]] for n in JOINT_NAMES]
    else:
        q = list(positions)
    return {leg: foot_in_base(leg, *q[3 * i:3 * i + 3]) for i, leg in enumerate(LEGS)}


def touchdowns(t, z, min_lift=0.03, settle_speed=0.05, window_s=0.6, min_gap_s=0.1):
    """Times (indices) at which a foot lands, from its height z (m) over time t (s).

    A swing starts when the foot is more than min_lift above its stance level (the lowest height
    over the last window_s, reset to the landing height after each touchdown, so a foot that has
    stepped up gets a new level). The touchdown is the first moment, once the foot has started
    coming down (faster than settle_speed), that it moves down slower than settle_speed again.
    Works in base_link or in odom, on flat floor and on steps. Landings closer together than
    min_gap_s count once (sensor noise around the landing).
    """
    t, z = np.asarray(t, float), np.asarray(z, float)
    n = len(t)
    if n < 5:
        return []
    dz = np.gradient(z, t)
    out, i, lo = [], 0, 0
    while i < n:
        while lo < i and t[i] - t[lo] > window_s:
            lo += 1
        if z[i] - z[lo:i + 1].min() <= min_lift:
            i += 1
            continue
        k = i                                            # in a swing: wait for the way down...
        while k < n and dz[k] > -settle_speed:
            k += 1
        while k < n and dz[k] <= -settle_speed:          # ...then for the foot to stop
            k += 1
        if k < n and not (out and t[k] - t[out[-1]] < min_gap_s):
            out.append(k)
        i = lo = k                     # the landing height is the new stance level from here
    return out
