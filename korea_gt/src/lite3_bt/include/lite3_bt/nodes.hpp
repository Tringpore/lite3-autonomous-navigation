// Behaviour-tree leaves for the Lite3 stairs (BehaviorTree.CPP v4). They only read topics and call
// the ClimbStairs action of lite3_climb's climb_action_server; the climb and its safety stops stay
// in the Python routine. All of them use the one rclcpp node of bt_runner, spun between ticks.
#pragma once

#include <deque>
#include <memory>
#include <string>

#include <behaviortree_cpp/action_node.h>
#include <behaviortree_cpp/condition_node.h>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <sensor_msgs/msg/imu.hpp>

#include "lite3_interfaces/action/climb_stairs.hpp"
#include "lite3_interfaces/msg/stairs_status.hpp"

namespace lite3_bt
{

// SUCCESS while /imu/data arrives at min_hz or more (over the last window_s). The course bridge
// throttles everything when it is overloaded (3 Nov: 17-79 Hz); preflight wants >= 120 Hz.
class IMUHealthy : public BT::ConditionNode
{
public:
  IMUHealthy(const std::string & name, const BT::NodeConfig & config, rclcpp::Node::SharedPtr node);
  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  rclcpp::Node::SharedPtr node_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr sub_;
  std::deque<rclcpp::Time> stamps_;
};

// Shared /stairs_status subscription (one per tree).
struct StairsWatch
{
  explicit StairsWatch(rclcpp::Node::SharedPtr node);
  rclcpp::Node::SharedPtr node;
  rclcpp::Subscription<lite3_interfaces::msg::StairsStatus>::SharedPtr sub;
  lite3_interfaces::msg::StairsStatus last;
  rclcpp::Time last_t{0, 0, RCL_ROS_TIME};
  int in_a_row = 0;            // consecutive messages saying stairs ahead
  bool fresh(double max_age_s) const;
};

// SUCCESS if the step detector's latest view (no older than max_age_s) has climbable stairs
// 0.6-2.0 m ahead. Outputs their distance and step height, or why not.
class StairsAhead : public BT::ConditionNode
{
public:
  StairsAhead(const std::string & name, const BT::NodeConfig & config, std::shared_ptr<StairsWatch> watch);
  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  std::shared_ptr<StairsWatch> watch_;
};

// RUNNING until the stairs have been seen `consecutive` times in a row (SUCCESS), or FAILURE
// after timeout_s. Same outputs as StairsAhead.
class WaitForStairs : public BT::StatefulActionNode
{
public:
  WaitForStairs(const std::string & name, const BT::NodeConfig & config, std::shared_ptr<StairsWatch> watch);
  static BT::PortsList providedPorts();
  BT::NodeStatus onStart() override;
  BT::NodeStatus onRunning() override;
  void onHalted() override {}

private:
  std::shared_ptr<StairsWatch> watch_;
  rclcpp::Time start_;
};

// Calls /climb_stairs and stays RUNNING while the climb runs. SUCCESS for CROSSED / CLIMBED,
// FAILURE otherwise (outcome + reason on the output ports). Halting the tree (or Ctrl-C on
// bt_runner) cancels the goal: the routine stops and sends manual mode.
class ClimbStairs : public BT::StatefulActionNode
{
public:
  using Action = lite3_interfaces::action::ClimbStairs;
  using GoalHandle = rclcpp_action::ClientGoalHandle<Action>;

  ClimbStairs(const std::string & name, const BT::NodeConfig & config, rclcpp::Node::SharedPtr node);
  static BT::PortsList providedPorts();
  BT::NodeStatus onStart() override;
  BT::NodeStatus onRunning() override;
  void onHalted() override;

private:
  rclcpp::Node::SharedPtr node_;
  rclcpp_action::Client<Action>::SharedPtr client_;
  std::shared_future<GoalHandle::SharedPtr> goal_future_;
  GoalHandle::SharedPtr goal_;
  std::shared_future<GoalHandle::WrappedResult> result_future_;
  std::string last_stage_;
};

}  // namespace lite3_bt
