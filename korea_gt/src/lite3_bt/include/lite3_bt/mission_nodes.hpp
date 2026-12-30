// Behaviour-tree leaves for the course mission (BehaviorTree.CPP v4): drive with Nav2, cross terrain
// cells (the terrain teammate's CrossTerrain action), switch gait, ask for a look, follow a route.
// The contracts with the teammates' nodes are in TEAM_INTERFACES.md (repo root).
#pragma once

#include <chrono>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include <behaviortree_cpp/action_node.h>
#include <behaviortree_cpp/condition_node.h>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <std_msgs/msg/string.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include "lite3_interfaces/action/cross_terrain.hpp"
#include "lite3_interfaces/msg/terrain_cells.hpp"
#include "nav2_msgs/action/navigate_to_pose.hpp"
#include "transfer_interfaces/msg/motion_simple_cmd.hpp"

namespace lite3_bt
{

// The robot's pose in `map` (slam_toolbox), or in `odom` (FAST-LIO) while there is no map yet.
struct RobotPose
{
  explicit RobotPose(rclcpp::Node::SharedPtr node);
  bool get(double & x, double & y, double & yaw, std::string & frame) const;
  rclcpp::Node::SharedPtr node;
  std::shared_ptr<tf2_ros::Buffer> buffer;
  std::shared_ptr<tf2_ros::TransformListener> listener;
};

// One goal of an action at a time, polled from a tree tick: send, poll, cancel.
template<typename A>
class ActionCall
{
public:
  using GoalHandle = rclcpp_action::ClientGoalHandle<A>;
  enum class State {NOT_SENT, WAITING, DONE, REJECTED};

  ActionCall(rclcpp::Node::SharedPtr node, const std::string & name)
  : node_(node), client_(rclcpp_action::create_client<A>(node, name)), name_(name) {}

  bool ready(double wait_s) {return client_->wait_for_action_server(std::chrono::duration<double>(wait_s));}

  void send(const typename A::Goal & g,
    std::function<void(const std::shared_ptr<const typename A::Feedback>)> on_feedback = nullptr)
  {
    auto opts = typename rclcpp_action::Client<A>::SendGoalOptions();
    if (on_feedback) {
      opts.feedback_callback = [on_feedback](typename GoalHandle::SharedPtr,
        const std::shared_ptr<const typename A::Feedback> f) {on_feedback(f);};
    }
    goal_.reset();
    result_future_ = {};
    goal_future_ = client_->async_send_goal(g, opts);
  }

  // WAITING until the result is in (then DONE, result()), or REJECTED.
  State poll()
  {
    using namespace std::chrono_literals;
    if (!goal_future_.valid()) {
      return State::NOT_SENT;
    }
    if (!goal_) {
      if (goal_future_.wait_for(0s) != std::future_status::ready) {
        return State::WAITING;
      }
      goal_ = goal_future_.get();
      if (!goal_) {
        goal_future_ = {};
        return State::REJECTED;
      }
      result_future_ = client_->async_get_result(goal_);
    }
    if (result_future_.wait_for(0s) != std::future_status::ready) {
      return State::WAITING;
    }
    result_ = result_future_.get();
    goal_.reset();
    goal_future_ = {};
    return State::DONE;
  }

  const typename GoalHandle::WrappedResult & result() const {return result_;}

  void cancel()
  {
    if (goal_) {
      client_->async_cancel_goal(goal_);
    } else if (goal_future_.valid()) {
      client_->async_cancel_all_goals();     // sent but not yet accepted
    }
    goal_.reset();
    goal_future_ = {};
  }

  const std::string & name() const {return name_;}

private:
  rclcpp::Node::SharedPtr node_;
  typename rclcpp_action::Client<A>::SharedPtr client_;
  std::string name_;
  std::shared_future<typename GoalHandle::SharedPtr> goal_future_;
  typename GoalHandle::SharedPtr goal_;
  std::shared_future<typename GoalHandle::WrappedResult> result_future_;
  typename GoalHandle::WrappedResult result_;
};

// Drives to (x, y, yaw) in `frame` with Nav2 (/navigate_to_pose). RUNNING while Nav2 works;
// SUCCESS when reached, FAILURE otherwise (`error` says why). Halting cancels the Nav2 goal.
class NavigateTo : public BT::StatefulActionNode
{
public:
  using Action = nav2_msgs::action::NavigateToPose;
  NavigateTo(const std::string & name, const BT::NodeConfig & config, rclcpp::Node::SharedPtr node);
  static BT::PortsList providedPorts();
  BT::NodeStatus onStart() override;
  BT::NodeStatus onRunning() override;
  void onHalted() override;

private:
  rclcpp::Node::SharedPtr node_;
  ActionCall<Action> call_;
};

// Shared /terrain/cells subscription; remembers the cells already tried, so each is crossed once.
struct TerrainWatch
{
  explicit TerrainWatch(rclcpp::Node::SharedPtr node);
  rclcpp::Subscription<lite3_interfaces::msg::TerrainCells>::SharedPtr sub;
  lite3_interfaces::msg::TerrainCells last;
  std::set<std::string> tried;
};

// SUCCESS if a crossable terrain cell not tried yet has its entry within max_dist of the robot.
// Outputs its id, type and entry pose (map frame) for NavigateTo + CrossTerrain.
class TerrainCellAhead : public BT::ConditionNode
{
public:
  TerrainCellAhead(const std::string & name, const BT::NodeConfig & config,
    std::shared_ptr<TerrainWatch> watch, std::shared_ptr<RobotPose> pose);
  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  std::shared_ptr<TerrainWatch> watch_;
  std::shared_ptr<RobotPose> pose_;
};

// Calls /cross_terrain (the terrain teammate's server). SUCCESS for CROSSED, FAILURE otherwise
// (outcome + reason on the ports). The cell is marked as tried either way. Halting cancels.
class CrossTerrain : public BT::StatefulActionNode
{
public:
  using Action = lite3_interfaces::action::CrossTerrain;
  CrossTerrain(const std::string & name, const BT::NodeConfig & config, rclcpp::Node::SharedPtr node,
    std::shared_ptr<TerrainWatch> watch);
  static BT::PortsList providedPorts();
  BT::NodeStatus onStart() override;
  BT::NodeStatus onRunning() override;
  void onHalted() override;

private:
  rclcpp::Node::SharedPtr node_;
  std::shared_ptr<TerrainWatch> watch_;
  ActionCall<Action> call_;
  std::string cell_id_, last_stage_;
};

// Sends one gait code on /simple_cmd 3 times 0.5 s apart (like the climb routine), then SUCCESS.
// Only codes from the official motion host list (flat slow / medium, RUG general / grip / H-Step)
// are accepted; anything else is FAILURE without sending. dry_run: log only.
class SendGait : public BT::StatefulActionNode
{
public:
  SendGait(const std::string & name, const BT::NodeConfig & config, rclcpp::Node::SharedPtr node);
  static BT::PortsList providedPorts();
  BT::NodeStatus onStart() override;
  BT::NodeStatus onRunning() override;
  void onHalted() override {}

private:
  rclcpp::Node::SharedPtr node_;
  rclcpp::Publisher<transfer_interfaces::msg::MotionSimpleCMD>::SharedPtr pub_;
  int code_ = 0, sent_ = 0;
  bool dry_run_ = false;
  rclcpp::Time last_;
};

// Asks the scene node for a look: /scene/trigger JSON {"reason", "pose": [x, y, yaw]} with the
// robot's pose. Doesn't wait for the answer (it arrives later on /findings).
class LookHere : public BT::SyncActionNode
{
public:
  LookHere(const std::string & name, const BT::NodeConfig & config, rclcpp::Node::SharedPtr node,
    std::shared_ptr<RobotPose> pose);
  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  rclcpp::Node::SharedPtr node_;
  std::shared_ptr<RobotPose> pose_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pub_;
};

// Hands out the next point of a route "x,y,yaw; x,y,yaw; ..." (yaw in degrees) each tick. FAILURE
// once all have been handed out (then `done` is true). For the fixed-route test runs; exploration
// replaces it later.
class NextWaypoint : public BT::SyncActionNode
{
public:
  NextWaypoint(const std::string & name, const BT::NodeConfig & config);
  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  size_t next_ = 0;
};

}  // namespace lite3_bt
