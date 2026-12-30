"""Stand-ins for the teammates' nodes, so the mission tree runs end to end before their code exists.
Each piece follows the contract in TEAM_INTERFACES.md (repo root); replace a piece by starting the real
node instead and leaving its flag off. Nothing here moves a robot (no /cmd_vel, no /simple_cmd).

  python3 fake_teammates.py --terrain --cells --scene        # all three
  python3 fake_teammates.py --terrain --terrain-outcome GAVE_UP --terrain-s 2
  python3 fake_teammates.py --cells --cell 2.0 -1.0 0.0      # one cell, entry pose x y yaw (map)

  --terrain  /cross_terrain action server (CrossTerrain): feedback for --terrain-s s, then
             --terrain-outcome (CROSSED by default); cancel -> CANCELED at once
  --cells    /terrain/cells (TerrainCells, transient local, 1 Hz): one 'blocks' cell, 1 m square,
             in front of the --cell entry pose
  --scene    answers /scene/trigger (JSON {"reason", "pose": [x, y, yaw]}) after --scene-s s with a
             /scene/result JSON and a /findings Finding ('room: shop' 1 m ahead of the pose,
             0.8), plus on every second trigger a 'person: maybe' at 0.4 (the tree drops it);
             logs each trigger (reason, pose, tile). The stand-in for the scene node on the
             robot too: python3 fake_teammates.py --scene (moves nothing)
Uses the ROS_DOMAIN_ID you give it (the mission tests set their own).
"""
import argparse
import json
import math
import time

import rclpy
from geometry_msgs.msg import Point32, Pose, PoseStamped
from lite3_interfaces.action import CrossTerrain
from lite3_interfaces.msg import Finding, TerrainCell, TerrainCells
from rclpy.action import ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def pose(x, y, yaw):
    p = Pose()
    p.position.x, p.position.y = float(x), float(y)
    p.orientation.z, p.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    return p


class FakeTeammates(Node):
    def __init__(self, a):
        super().__init__('fake_teammates')
        self.a = a
        self.goals = 0
        if a.terrain:
            ActionServer(self, CrossTerrain, '/cross_terrain', self.cross,
                         cancel_callback=lambda _: CancelResponse.ACCEPT,
                         callback_group=ReentrantCallbackGroup())
        if a.cells:
            self.cells_pub = self.create_publisher(TerrainCells, '/terrain/cells', LATCHED)
            self.create_timer(1.0, self.send_cells)
            self.send_cells()
        if a.scene:
            self.result_pub = self.create_publisher(String, '/scene/result', 10)
            self.finding_pub = self.create_publisher(Finding, '/findings', 10)
            self.create_subscription(String, '/scene/trigger', self.on_trigger, 10)
            self.pending = []
            self.create_timer(0.1, self.answer)
        self.get_logger().info('fake ' + ', '.join(n for n in ('terrain', 'cells', 'scene') if getattr(a, n)))

    # --- terrain action -------------------------------------------------------------------------
    def cross(self, gh):
        self.goals += 1
        g = gh.request
        self.get_logger().info(f'CrossTerrain goal: cell {g.cell_id!r} type {g.cell_type!r}')
        t0 = time.monotonic()
        fb = CrossTerrain.Feedback()
        while time.monotonic() - t0 < self.a.terrain_s:
            if gh.is_cancel_requested:
                gh.canceled()
                return CrossTerrain.Result(outcome='CANCELED', reason='goal cancelled')
            fb.stage = 'CROSS'
            fb.progress = (time.monotonic() - t0) / self.a.terrain_s
            fb.pitch, fb.roll = 5.0 * math.sin(fb.progress * 6.0), 0.0
            gh.publish_feedback(fb)
            time.sleep(0.1)
        r = CrossTerrain.Result(outcome=self.a.terrain_outcome, reason='fake')
        r.end_pose = g.exit if g.exit.header.frame_id else g.entry
        gh.succeed() if self.a.terrain_outcome == 'CROSSED' else gh.abort()
        return r

    # --- terrain cells --------------------------------------------------------------------------
    def send_cells(self):
        x, y, yaw = self.a.cell
        c = TerrainCell(id='blocks_1', type='blocks', crossable=True, confidence=0.9)
        c.entry = pose(x, y, yaw)
        c.exit = pose(x + 1.6 * math.cos(yaw), y + 1.6 * math.sin(yaw), yaw)
        for fx, fy in ((0.3, -0.5), (1.3, -0.5), (1.3, 0.5), (0.3, 0.5)):   # 1 m square ahead
            c.outline.points.append(Point32(x=x + fx * math.cos(yaw) - fy * math.sin(yaw),
                                            y=y + fx * math.sin(yaw) + fy * math.cos(yaw)))
        m = TerrainCells(cells=[c])
        m.header.frame_id, m.header.stamp = 'map', self.get_clock().now().to_msg()
        self.cells_pub.publish(m)

    # --- scene ----------------------------------------------------------------------------------
    def on_trigger(self, msg):
        try:
            d = json.loads(msg.data)
        except ValueError:
            d = {'reason': msg.data}
        self.triggers = getattr(self, 'triggers', 0) + 1
        self.get_logger().info(f'trigger {self.triggers}: reason {d.get("reason")!r} pose '
                               f'{d.get("pose")} frame {d.get("frame")} tile {d.get("tile")}')
        self.pending.append((time.monotonic() + self.a.scene_s, d))

    def answer(self):
        now = time.monotonic()
        for due, d in [p for p in self.pending if p[0] <= now]:
            self.pending.remove((due, d))
            x, y, yaw = (d.get('pose') or [0.0, 0.0, 0.0])[:3]
            self.result_pub.publish(String(data=json.dumps(
                {'reason': d.get('reason', ''), 'pose': [x, y, yaw], 'room_type': 'shop', 'confidence': 0.8})))
            f = Finding(id='room_shop', kind='room', label='shop', position_known=True, position_sigma=0.5,
                        confidence=0.8, evidence='fake: checkout counter seen', source='fake_teammates')
            f.header.frame_id, f.header.stamp = 'map', self.get_clock().now().to_msg()
            f.position.x, f.position.y = x + math.cos(yaw), y + math.sin(yaw)
            self.finding_pub.publish(f)
            if getattr(self, 'triggers', 0) % 2 == 0:
                g = Finding(id=f'person_{self.triggers}', kind='person', label='maybe',
                            position_known=False, confidence=0.4, evidence='fake: low confidence',
                            source='fake_teammates')
                g.header = f.header
                g.position.x, g.position.y = x, y
                self.finding_pub.publish(g)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--terrain', action='store_true')
    ap.add_argument('--terrain-s', type=float, default=3.0)
    ap.add_argument('--terrain-outcome', default='CROSSED', choices=['CROSSED', 'GAVE_UP', 'STOPPED', 'REFUSED'])
    ap.add_argument('--cells', action='store_true')
    ap.add_argument('--cell', type=float, nargs=3, default=[2.0, 0.0, 0.0], metavar=('X', 'Y', 'YAW'))
    ap.add_argument('--scene', action='store_true')
    ap.add_argument('--scene-s', type=float, default=2.0)
    a = ap.parse_args()
    rclpy.init()
    node = FakeTeammates(a)
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
