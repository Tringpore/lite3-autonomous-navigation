// Behaviour-tree leaves for the tile executor (lite3_tiles tile_executor, PLAN_tiles.md):
// GoToTile and ExploreTiles send "goal I J" / "explore" / "explore exit" on
// /tile_executor/command and follow /tile_executor/status (JSON); WaitForTileGrid waits until
// the executor would take one. The executor runs the routines (WALK / TURN / CROSS / CLIMB);
// these boxes only start, watch and stop it, and put what it is doing on the blackboard so
// Groot2 shows it. CallTrigger calls a std_srvs/Trigger service (the terrain node's ~/reset).
#pragma once

#include <memory>
#include <string>
#include <vector>

#include <behaviortree_cpp/action_node.h>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/trigger.hpp>

namespace lite3_bt
{

// Shared /tile_executor/status subscription and /tile_executor/command publisher.
struct TileLink
{
  explicit TileLink(rclcpp::Node::SharedPtr node);
  void command(const std::string & text);
  // Fields of the last status JSON (flat string / integer fields only).
  std::string field(const std::string & key) const;
  int cmd_id() const;
  bool fresh(double max_age_s) const;

  rclcpp::Node::SharedPtr node;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr sub;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pub;
  std::string last;
  rclcpp::Time last_t;
};

// Pulls a value out of a flat JSON object: "key": "text" -> text, "key": 12 -> "12",
// "key": [1, 2] -> "1, 2", null -> "". Enough for the executor's status.
std::string json_field(const std::string & json, const std::string & key);

// Base for both boxes: send a command, wait for a status with a newer cmd_id, then follow it.
class TileAction : public BT::StatefulActionNode
{
public:
  TileAction(const std::string & name, const BT::NodeConfig & config,
    std::shared_ptr<TileLink> link);
  void onHalted() override;

  // The outputs every tile box has (tile, routine, terrain, status, error, aborted).
  static BT::PortsList commonPorts();

protected:
  BT::NodeStatus start(const std::string & command);
  // RUNNING / SUCCESS / FAILURE from the executor's status; a status in done ends with SUCCESS.
  BT::NodeStatus follow(const std::vector<std::string> & done);
  BT::NodeStatus fail(const std::string & error, bool stop);
  std::shared_ptr<TileLink> link_;
  int sent_id_ = 0;
  bool seen_ = false;
  std::string pending_;             // command waiting for the executor's first status
  double wait_s_ = 5.0;             // ... at most this long
  rclcpp::Time started_;
  double timeout_s_ = 600.0;
  double abort_s_ = 2.0;            // terrain node ABORTED this long: stop, FAILURE (0 = off)
  rclcpp::Time aborted_since_;
  rclcpp::Time taken_;              // when the executor took the command
  std::string last_routine_, last_tile_;
  bool aborted_ = false;
};

// Goes to tile (i, j) of the tile grid. SUCCESS when ARRIVED; FAILURE when FAILED or STOPPED,
// when there is no executor status within 5 s of starting, when it stops arriving (> 2 s),
// when the command isn't taken within 5 s, when the executor stays IDLE after taking it
// (refused: no tile grid / floor height yet), after timeout_s (sends "stop"), or when the
// terrain node has been ABORTED for abort_s (sends "stop"; output aborted = true, so the tree
// can ~/reset it and try again). Halting sends "stop".
// Outputs while running: tile, routine (WALK / TURN / CROSS / CLIMB), terrain (the terrain
// node state), status (the executor's); error says why it failed.
class GoToTile : public TileAction
{
public:
  using TileAction::TileAction;
  static BT::PortsList providedPorts();
  BT::NodeStatus onStart() override;
  BT::NodeStatus onRunning() override;
};

// Explores tile by tile (the nearest unseen tile next, until none is left). SUCCESS when the
// executor reports EXPLORED, or with exit = true ("explore exit": stop once out of the maze)
// EXITED or EXPLORED; FAILURE as GoToTile. Same outputs.
class ExploreTiles : public TileAction
{
public:
  using TileAction::TileAction;
  static BT::PortsList providedPorts();
  BT::NodeStatus onStart() override;
  BT::NodeStatus onRunning() override;

private:
  bool exit_ = false;
};

// RUNNING until the tile executor's status says it would take a goal / explore ("ready": tile
// grid set and, with the terrain node in process, a floor height), then SUCCESS. FAILURE after
// timeout_s; why = what it is waiting for. An executor without the "ready" field: SUCCESS on
// its first status.
class WaitForTileGrid : public BT::StatefulActionNode
{
public:
  WaitForTileGrid(const std::string & name, const BT::NodeConfig & config,
    std::shared_ptr<TileLink> link);
  static BT::PortsList providedPorts();
  BT::NodeStatus onStart() override;
  BT::NodeStatus onRunning() override;
  void onHalted() override {}

private:
  std::shared_ptr<TileLink> link_;
  rclcpp::Time started_;
};

// Calls a std_srvs/Trigger service once (e.g. /uneven_terrain_node/reset). SUCCESS if it answers
// success = true within timeout_s; FAILURE if it isn't there (wait_s), answers false or not at
// all. message = its answer.
class CallTrigger : public BT::StatefulActionNode
{
public:
  CallTrigger(const std::string & name, const BT::NodeConfig & config,
    rclcpp::Node::SharedPtr node);
  static BT::PortsList providedPorts();
  BT::NodeStatus onStart() override;
  BT::NodeStatus onRunning() override;
  void onHalted() override;

private:
  rclcpp::Node::SharedPtr node_;
  rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr client_;
  std::string service_;
  rclcpp::Client<std_srvs::srv::Trigger>::SharedFuture future_;
  bool sent_ = false;
  rclcpp::Time started_;
};

}  // namespace lite3_bt
