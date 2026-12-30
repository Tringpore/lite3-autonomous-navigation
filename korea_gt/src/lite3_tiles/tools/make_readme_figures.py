#!/usr/bin/env python3
"""
Make the figures for README_tiles.md (repo root) into docs/figures/.

  python3 make_readme_figures.py [--bags ~/bags] [--terrain-pkg PATH]

Figures: the stack before / after, the executor's run in the terrain simulator, the slip and the
walk-on in the ladder_6 bag, and the phased turn on the fake robot. Bag figures are skipped if
the bag is missing.
"""

import argparse
import math
import os
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib.patches import FancyBboxPatch  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
OUT = os.path.join(REPO, 'docs', 'figures')

ROUTINE_COLOUR = {'WALK': '#2a9d8f', 'TURN': '#e76f51', 'CROSS': '#f4a261', '': '#8d99ae'}


def box(ax, x, y, w, h, text, fc, ec='#333333', fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.06',
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            fontweight='bold' if bold else 'normal', wrap=True)


def arrow(ax, x0, y0, x1, y1, text='', colour='#333333'):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops={'arrowstyle': '->', 'color': colour, 'lw': 1.4})
    if text:
        ax.text((x0 + x1) / 2 + 0.05, (y0 + y1) / 2, text, fontsize=7.5, color=colour,
                va='center')


def fig_architecture(path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    for ax, title in zip(axes, ['Before: two drivers taking turns', 'After: one tile at a time']):
        ax.set_xlim(0, 6)
        ax.set_ylim(0, 6)
        ax.axis('off')
        ax.set_title(title, fontsize=12, fontweight='bold')
    a = axes[0]
    box(a, 0.3, 4.8, 2.4, 0.8, 'Nav2\n(goal -> speed stream)', '#e9ecef')
    box(a, 3.3, 4.8, 2.4, 0.8, 'slam_toolbox\n(2D slice: misses modules)', '#e9ecef')
    box(a, 0.3, 2.9, 5.4, 1.1, "Teammate's terrain node\npasses Nav2's speeds on flat, "
        'ignores them on terrain,\nhands steering back only at a wall', '#ffe8cc')
    box(a, 1.6, 0.9, 2.8, 0.9, 'Robot', '#dee2e6', bold=True)
    arrow(a, 1.5, 4.8, 1.5, 4.0, '/cmd_vel_nav')
    arrow(a, 3.0, 2.9, 3.0, 1.8, '/cmd_vel')
    a.text(3.0, 0.3, 'Nobody decides "turn left here": the corner turn needed a hand-made\n'
           'test script, and Nav2 and the terrain node fight over the speed.',
           ha='center', fontsize=8.5, color='#9d0208')
    b = axes[1]
    box(b, 0.2, 5.0, 2.6, 0.75, 'Behaviour tree (Groot2)\nGoToTile / ExploreTiles', '#e7f5ff')
    box(b, 3.2, 5.0, 2.6, 0.75, 'Tile map\n(kind + walls per 1 m tile)', '#e6fcf5')
    box(b, 0.8, 3.3, 4.4, 1.15, 'Tile executor\nplan tile path -> pick a routine per tile ->'
        ' re-plan', '#d3f9d8', bold=True)
    for k, (name, c) in enumerate([('WALK', '#2a9d8f'), ('TURN', '#e76f51'),
                                   ('CROSS', '#f4a261'), ('CLIMB', '#adb5bd'),
                                   ('LOOK', '#adb5bd')]):
        box(b, 0.15 + k * 1.15, 1.9, 1.05, 0.65, name, c, fs=8.5, bold=True)
    box(b, 1.6, 0.4, 2.8, 0.75, "Robot (terrain node does\nthe crossing's gait + walk)",
        '#dee2e6', fs=8.5)
    arrow(b, 1.5, 5.0, 1.8, 4.45, 'goal tile')
    arrow(b, 4.5, 5.0, 4.2, 4.45, 'tiles')
    arrow(b, 3.0, 3.3, 3.0, 2.55)
    arrow(b, 3.0, 1.9, 3.0, 1.15)
    b.text(3.0, 1.55, "grey: exists (stairs climb) or a teammate's (scene look), not wired in "
           'yet', fontsize=7.5, color='#495057', ha='center')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_sim(path, pkg):
    from sim_l_course import run
    out = run(goal=(1, 3), seed=1, pkg=pkg)
    tr = out['trace']
    world = out['world']
    grid = out['tm'].grid
    xs = np.arange(-1.0, 2.2, 0.02)
    ys = np.arange(-0.9, 3.8, 0.02)
    xx, yy = np.meshgrid(xs, ys)
    h = world.fn(xx, yy)
    fig, ax = plt.subplots(figsize=(6.4, 7.2))
    im = ax.imshow(h * 100, origin='lower', extent=(xs[0], xs[-1], ys[0], ys[-1]),
                   cmap='Greys', vmin=-12, vmax=20)
    for seg in world.wall_segs:
        ax.plot([seg[0], seg[2]], [seg[1], seg[3]], color='black', lw=3)
    for i in range(-1, 3):
        for j in range(-1, 5):
            c = grid.corners((i, j))
            poly = np.vstack([c, c[:1]])
            ax.plot(poly[:, 0], poly[:, 1], color='#4dabf7', lw=0.6, alpha=0.6)
            cc = grid.centre((i, j))
            if xs[0] < cc[0] < xs[-1] and ys[0] < cc[1] < ys[-1]:
                ax.text(cc[0], cc[1], f'{i},{j}', fontsize=6.5, color='#1c7ed6', ha='center',
                        va='center', alpha=0.8)
    pts = np.array([(r[1], r[2]) for r in tr])
    names = [r[4] for r in tr]
    for k in range(1, len(pts)):
        ax.plot(pts[k - 1:k + 1, 0], pts[k - 1:k + 1, 1], color=ROUTINE_COLOUR[names[k]], lw=3)
    for t, x, y, yaw, _, _ in tr[::60]:
        ax.arrow(x, y, 0.12 * math.cos(yaw), 0.12 * math.sin(yaw), head_width=0.05,
                 color='#212529', lw=0.8)
    for name, c in ROUTINE_COLOUR.items():
        if name:
            ax.plot([], [], color=c, lw=3, label=name)
    ax.legend(loc='upper left', fontsize=8)
    ax.set_title(f"Terrain simulator, L-course: {out['status']} in {out['t']:.0f} s\n"
                 f"steps: {', '.join(out['ex'].done_steps)}", fontsize=9)
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    fig.colorbar(im, ax=ax, fraction=0.04, label='ground height (cm)')
    for y, name in ((0.0, 'slotted ladder\n(the corner)'), (0.93, 'wedges'), (1.8, 'blocks')):
        ax.text(1.53, y, name, fontsize=7.5, color='#c92a2a', va='center')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return out


def fig_ladder6(path, bag):
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.serialization import deserialize_message
    import rosbag2_py
    from sensor_msgs.msg import Imu
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag), rosbag2_py.ConverterOptions('', ''))
    t0, yaw, odom, cmd_t = None, [], [], []
    while r.has_next():
        tp, d, ts = r.read_next()
        t0 = t0 or ts
        t = (ts - t0) / 1e9
        if not 36.0 <= t <= 48.0:
            continue
        if tp == '/imu/data':
            q = deserialize_message(d, Imu).orientation
            yaw.append((t, math.degrees(math.atan2(2 * (q.w * q.z + q.x * q.y),
                                                   1 - 2 * (q.y * q.y + q.z * q.z)))))
        elif tp == '/odom':
            p = deserialize_message(d, Odometry).pose.pose.position
            odom.append((t, p.x))
        elif tp == '/cmd_vel':
            cmd_t.append((t, deserialize_message(d, Twist).linear.x))
    yaw = np.array(yaw)
    yaw[:, 1] -= yaw[0, 1]
    odom = np.array(odom)
    stop = [t for (t, v), (_, v0) in zip(cmd_t[1:], cmd_t) if v0 > 0.1 and abs(v) < 0.01
            and t > 38.5][0]
    x_stop = np.interp(stop, odom[:, 0], odom[:, 1])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    a = axes[0]
    sel = odom[:, 0] <= 41.0
    a.plot(odom[sel, 0], (odom[sel, 1] - x_stop) * 100, color='#e76f51')
    a.axvline(stop, color='#1c7ed6', lw=1)
    after = odom[(odom[:, 0] >= stop) & (odom[:, 0] <= stop + 1.5), 1]
    over = (after.max() - x_stop) * 100
    a.text(stop + 0.05, -40, f'forward stopped\n(0.4 m from the wall)\nwalked on {over:.0f} cm',
           fontsize=8, color='#1c7ed6')
    a.set_xlabel('time in ladder_6 (s)')
    a.set_ylabel('forward position vs the stop (cm, odometry)')
    a.set_title('Rugged gait: the robot walks on after the stop', fontsize=10)
    b = axes[1]
    b.plot(yaw[:, 0], yaw[:, 1], color='#2a9d8f')
    b.axhline(90, color='#495057', ls='--', lw=1)
    b.text(yaw[0, 0], 85, 'turn target +90 deg (left)', fontsize=8)
    k = int(np.argmin(yaw[:, 1]))
    b.annotate(f'slip: {yaw[k, 1]:.0f} deg the wrong way\nin < 1 s (feet in the slots)',
               xy=(yaw[k, 0], yaw[k, 1]), xytext=(yaw[k, 0] + 1.5, yaw[k, 1] - 5), fontsize=8,
               arrowprops={'arrowstyle': '->'})
    b.set_xlabel('time in ladder_6 (s)')
    b.set_ylabel('heading change from the IMU (deg)')
    b.set_title('One continuous turn on the ladder slots', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return over, float(yaw[k, 1])


def fig_turn(path):
    from lite3_tiles.fake_robot import FakeRobot
    from lite3_tiles.routines import Turn, TurnParams
    r = FakeRobot(seed=5)
    r.schedule_slip(1.0, -27.0, 200.0)
    turn = Turn(math.radians(90), TurnParams(phases=3))
    t, h, cmd = [], [], []
    from lite3_tiles.routines import RUNNING
    st = RUNNING
    while st == RUNNING and r.t < 60:
        c, st = turn.step(r.obs())
        t.append(r.t)
        h.append(math.degrees(r.yaw))
        cmd.append(c.wz)
        r.step(c)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(t, h, color='#e76f51', lw=2, label='heading')
    for k in (30, 60, 90):
        ax.axhline(k, color='#adb5bd', ls='--', lw=0.8)
    moving = np.array(cmd) != 0.0
    ax.fill_between(t, -35, 100, where=~moving, color='#e9ecef', step='post',
                    label='standing still (settle / stop after slip)')
    ax.set_ylim(-35, 100)
    ax.set_xlabel('time (s)')
    ax.set_ylabel('heading (deg)')
    ax.set_title('TURN on the fake robot: a 27 deg wrong-way slip, then 3 phases to 90 deg',
                 fontsize=10)
    ax.legend(loc='lower right', fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_batches(path):
    """Plot the random-course batches of 7 Nov (sim_random.py, 50 courses, goal / explore)."""
    batches = ['1st run', 'batch 2: tile tracking,\nCROSS loop',
               'batch 3: centring turns,\ndoorway alignment',
               'batch 4: doorway floors,\nrealistic doorways',
               'batch 5: settle limit, node\nonly for CROSS']
    goal_ok = [None, 7, 27, 35, 46]
    explore_ok = [None, 10, 19, 33, 44]
    aborts = [None, 6, 11, 14, 0]
    x = np.arange(1, len(batches))
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.bar(x - 0.2, goal_ok[1:], 0.4, color='#2a9d8f', label='goal mode: arrived, no contact')
    ax.bar(x + 0.2, explore_ok[1:], 0.4, color='#f4a261',
           label='explore mode: >= 95 %, no contact')
    for k, v in zip(x, aborts[1:]):
        ax.text(k, 1.5, f'aborts {v}', ha='center', fontsize=7.5, color='white')
    ax.set_xticks(x)
    ax.set_xticklabels(batches[1:], fontsize=8)
    ax.set_ylim(0, 50)
    ax.set_ylabel('runs OK out of 50')
    ax.set_title('50 random tile courses, after each round of fixes', fontsize=10)
    ax.legend(fontsize=8, loc='upper left')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bags', default=os.path.expanduser('~/bags'))
    from sim_l_course import DEFAULT_PKG
    ap.add_argument('--terrain-pkg', default=DEFAULT_PKG)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    fig_architecture(os.path.join(OUT, 'architecture.png'))
    fig_batches(os.path.join(OUT, 'random_batches.png'))
    fig_turn(os.path.join(OUT, 'turn_phases.png'))
    fig_sim(os.path.join(OUT, 'sim_l_course.png'), a.terrain_pkg)
    bag = os.path.join(a.bags, 'ladder_6')
    if os.path.isdir(bag):
        over, slip = fig_ladder6(os.path.join(OUT, 'ladder6_overshoot_slip.png'), bag)
        print(f'ladder_6: walked on {over:.1f} cm after the stop; slip {slip:.0f} deg')
    print('figures in', OUT, sorted(os.listdir(OUT)))


if __name__ == '__main__':
    main()
