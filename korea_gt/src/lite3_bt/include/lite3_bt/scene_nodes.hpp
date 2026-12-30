// Behaviour-tree leaves for the scene teammate's photos and findings (TEAM_INTERFACES.md 3.2),
// on top of the tile executor (lite3_tiles tile_executor):
//   PhotosOnNewTiles  while exploring: on a new tile, ask the executor for a still moment
//                     ("photo ID S", lite3_tiles/photo.py: flat tiles and step boundaries only)
//                     and send /scene/trigger while it holds; remembers the tiles photographed.
//   ReportFindings    after exploring: the /findings collected since start-up (FindingsLog),
//                     confidence >= min_confidence, repeats merged by id; log + CSV.
// Neither ever fails the course.
#pragma once

#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>

#include <behaviortree_cpp/action_node.h>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>

#include "lite3_bt/mission_nodes.hpp"
#include "lite3_bt/tile_nodes.hpp"
#include "lite3_interfaces/msg/finding.hpp"

namespace lite3_bt
{

// /findings, subscribed from the start (findings arrive all through the run). Repeats of one
// thing (same id; no id: same kind + label) are merged: the most confident report is kept.
struct FindingsLog
{
  explicit FindingsLog(rclcpp::Node::SharedPtr node);
  static std::string key(const lite3_interfaces::msg::Finding & f);

  rclcpp::Node::SharedPtr node;
  rclcpp::Subscription<lite3_interfaces::msg::Finding>::SharedPtr sub;
  std::map<std::string, lite3_interfaces::msg::Finding> best;
  std::map<std::string, int> reports;   // how many times each was reported
  int received = 0;
};

// Runs beside ExploreTiles (never ends by itself, never fails). On each tile the executor
// reaches that is at least `spacing` tiles (Manhattan) from every tile photographed so far and
// not asked about yet, and not during a CROSS / CLIMB: sends "photo ID seconds". When the
// executor's status says photo_state = holding for that ID: one /scene/trigger
// {"reason", "pose": [x, y, yaw], "frame", "tile": [i, j]} with the robot's pose (map = odom).
// skipped (a module / stairs tile) or expired: asked again on a later tile.
// seconds <= 0: no photos at all. Output photos = triggers sent.
class PhotosOnNewTiles : public BT::StatefulActionNode
{
public:
  PhotosOnNewTiles(const std::string & name, const BT::NodeConfig & config,
    std::shared_ptr<TileLink> link, rclcpp::Node::SharedPtr node, std::shared_ptr<RobotPose> pose);
  static BT::PortsList providedPorts();
  BT::NodeStatus onStart() override;
  BT::NodeStatus onRunning() override;
  void onHalted() override;

private:
  using Tile = std::pair<int, int>;
  static bool parse_tile(const std::string & text, Tile & t);
  void trigger(const Tile & t);
  std::shared_ptr<TileLink> link_;
  rclcpp::Node::SharedPtr node_;
  std::shared_ptr<RobotPose> pose_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pub_;
  std::set<Tile> asked_, photographed_;
  int next_id_ = 0;
  int pending_ = 0;                 // photo ID sent, not finished yet (0: none)
  bool triggered_ = false;
  rclcpp::Time sent_t_, first_t_;
  int photos_ = 0;
};

// Logs every finding kept (confidence >= min_confidence) and writes them to `csv` (default
// ~/findings_<date>_<time>.csv). Always SUCCESS; outputs count and file.
class ReportFindings : public BT::SyncActionNode
{
public:
  ReportFindings(const std::string & name, const BT::NodeConfig & config,
    std::shared_ptr<FindingsLog> log);
  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  std::shared_ptr<FindingsLog> log_;
};

}  // namespace lite3_bt
