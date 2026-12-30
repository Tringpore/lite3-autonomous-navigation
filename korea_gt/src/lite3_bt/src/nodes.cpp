#include "lite3_bt/nodes.hpp"

#include <cmath>
#include <set>

namespace lite3_bt
{

// ---- IMUHealthy -----------------------------------------------------------------------------

IMUHealthy::IMUHealthy(const std::string & name, const BT::NodeConfig & config, rclcpp::Node::SharedPtr node)
: BT::ConditionNode(name, config), node_(node)
{
  sub_ = node_->create_subscription<sensor_msgs::msg::Imu>(
    "/imu/data", rclcpp::QoS(rclcpp::KeepLast(500)).best_effort(),   // up to 200 Hz between 10 Hz ticks
    [this](sensor_msgs::msg::Imu::ConstSharedPtr) { stamps_.push_back(node_->now()); });
}

BT::PortsList IMUHealthy::providedPorts()
{
  return {
    BT::InputPort<double>("min_hz", 120.0, "lowest /imu/data rate that counts as healthy"),
    BT::InputPort<double>("window_s", 1.0, "s of messages the rate is measured over"),
    BT::OutputPort<double>("hz", "measured rate"),
  };
}

BT::NodeStatus IMUHealthy::tick()
{
  const double min_hz = getInput<double>("min_hz").value_or(120.0);
  const double window = getInput<double>("window_s").value_or(1.0);
  const auto now = node_->now();
  while (!stamps_.empty() && (now - stamps_.front()).seconds() > window) {
    stamps_.pop_front();
  }
  const double hz = stamps_.size() / window;
  setOutput("hz", hz);
  if (hz < min_hz) {
    RCLCPP_WARN_THROTTLE(node_->get_logger(), *node_->get_clock(), 2000,
      "IMU %.0f Hz, below %.0f Hz: course bridge overloaded?", hz, min_hz);
    return BT::NodeStatus::FAILURE;
  }
  return BT::NodeStatus::SUCCESS;
}

// ---- stairs status --------------------------------------------------------------------------

StairsWatch::StairsWatch(rclcpp::Node::SharedPtr n)
: node(n)
{
  sub = node->create_subscription<lite3_interfaces::msg::StairsStatus>(
    "/stairs_status", 10, [this](lite3_interfaces::msg::StairsStatus::ConstSharedPtr m) {
      last = *m;
      last_t = node->now();
      in_a_row = m->stairs_ahead ? in_a_row + 1 : 0;
    });
}

bool StairsWatch::fresh(double max_age_s) const
{
  return last_t.nanoseconds() > 0 && (node->now() - last_t).seconds() <= max_age_s;
}

namespace
{
BT::PortsList stairs_outputs()
{
  return {
    BT::OutputPort<double>("distance", "m to the first riser"),
    BT::OutputPort<double>("step_height", "m, first riser"),
    BT::OutputPort<std::string>("why", "what the detector sees instead, when there are no stairs"),
  };
}

template<class N>
void set_stairs_outputs(N & n, const StairsWatch & w)
{
  n.setOutput("distance", static_cast<double>(w.last.distance));
  n.setOutput("step_height", static_cast<double>(w.last.step_height));
  n.setOutput("why", w.last.why);
}
}  // namespace

StairsAhead::StairsAhead(const std::string & name, const BT::NodeConfig & config, std::shared_ptr<StairsWatch> watch)
: BT::ConditionNode(name, config), watch_(watch) {}

BT::PortsList StairsAhead::providedPorts()
{
  auto p = stairs_outputs();
  p.insert(BT::InputPort<double>("max_age_s", 1.0, "ignore a /stairs_status older than this"));
  return p;
}

BT::NodeStatus StairsAhead::tick()
{
  if (!watch_->fresh(getInput<double>("max_age_s").value_or(1.0))) {
    setOutput("why", std::string("no /stairs_status: is climb_action_server (and the stack) running?"));
    return BT::NodeStatus::FAILURE;
  }
  set_stairs_outputs(*this, *watch_);
  return watch_->last.stairs_ahead ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
}

WaitForStairs::WaitForStairs(const std::string & name, const BT::NodeConfig & config, std::shared_ptr<StairsWatch> watch)
: BT::StatefulActionNode(name, config), watch_(watch) {}

BT::PortsList WaitForStairs::providedPorts()
{
  auto p = stairs_outputs();
  p.insert(BT::InputPort<double>("timeout_s", 10.0, "give up after this long"));
  p.insert(BT::InputPort<int>("consecutive", 3, "messages in a row that must say stairs ahead"));
  return p;
}

BT::NodeStatus WaitForStairs::onStart()
{
  start_ = watch_->node->now();
  watch_->in_a_row = 0;          // count afresh from now
  return BT::NodeStatus::RUNNING;
}

BT::NodeStatus WaitForStairs::onRunning()
{
  if (watch_->fresh(1.0)) {
    set_stairs_outputs(*this, *watch_);
    if (watch_->in_a_row >= getInput<int>("consecutive").value_or(3)) {
      RCLCPP_INFO(watch_->node->get_logger(), "stairs ahead: riser %.2f m, step %.0f cm",
        watch_->last.distance, 100.0 * watch_->last.step_height);
      return BT::NodeStatus::SUCCESS;
    }
  }
  if ((watch_->node->now() - start_).seconds() > getInput<double>("timeout_s").value_or(10.0)) {
    RCLCPP_WARN(watch_->node->get_logger(), "no stairs ahead: %s",
      watch_->fresh(1.0) ? watch_->last.why.c_str() : "no /stairs_status");
    return BT::NodeStatus::FAILURE;
  }
  return BT::NodeStatus::RUNNING;
}

// ---- ClimbStairs ----------------------------------------------------------------------------

ClimbStairs::ClimbStairs(const std::string & name, const BT::NodeConfig & config, rclcpp::Node::SharedPtr node)
: BT::StatefulActionNode(name, config), node_(node)
{
  client_ = rclcpp_action::create_client<Action>(node_, "/climb_stairs");
}

BT::PortsList ClimbStairs::providedPorts()
{
  return {
    BT::InputPort<bool>("descend", true, "go straight on down the far side"),
    BT::InputPort<bool>("align", true, "turn square and sidestep onto the stairs' centre first"),
    BT::InputPort<bool>("dry_run", false, "nothing moves: /cmd_vel_dryrun, no /simple_cmd"),
    BT::InputPort<double>("speed", 0.15, "m/s up to the stairs"),
    BT::InputPort<double>("step_speed", 0.25, "m/s from 0.35 m before the first riser"),
    BT::InputPort<double>("top_speed", 0.10, "m/s from 0.30 m past the riser"),
    BT::InputPort<double>("down_speed", 0.10, "m/s down the far side"),
    BT::InputPort<double>("drop_min", 0.06, "m, smallest drop at the feet that counts as stairs down"),
    BT::InputPort<std::string>("label", "bt", "for the CSV log names"),
    BT::OutputPort<std::string>("outcome", "CROSSED, CLIMBED, GAVE_UP, ABORTED, STOPPED, REFUSED, CANCELED"),
    BT::OutputPort<std::string>("reason", "why it stopped or gave up"),
    BT::OutputPort<std::string>("stage", "the routine's current stage"),
  };
}

BT::NodeStatus ClimbStairs::onStart()
{
  if (!client_->wait_for_action_server(std::chrono::seconds(2))) {
    setOutput("outcome", std::string("REFUSED"));
    setOutput("reason", std::string("/climb_stairs not available: start `ros2 run lite3_climb climb_action_server`"));
    RCLCPP_ERROR(node_->get_logger(), "/climb_stairs not available");
    return BT::NodeStatus::FAILURE;
  }
  Action::Goal g;
  g.descend = getInput<bool>("descend").value_or(true);
  g.align = getInput<bool>("align").value_or(true);
  g.dry_run = getInput<bool>("dry_run").value_or(false);
  g.speed = getInput<double>("speed").value_or(0.15);
  g.step_speed = getInput<double>("step_speed").value_or(0.25);
  g.top_speed = getInput<double>("top_speed").value_or(0.10);
  g.down_speed = getInput<double>("down_speed").value_or(0.10);
  g.drop_min = getInput<double>("drop_min").value_or(0.06);
  g.label = getInput<std::string>("label").value_or("bt");
  auto opts = rclcpp_action::Client<Action>::SendGoalOptions();
  opts.feedback_callback = [this](GoalHandle::SharedPtr, const std::shared_ptr<const Action::Feedback> f) {
      const std::string stage = f->phase + " " + f->stage;
      if (stage != last_stage_) {
        RCLCPP_INFO(node_->get_logger(), "climb: %s (pitch %+.0f deg)", stage.c_str(), f->pitch);
        last_stage_ = stage;
      }
      setOutput("stage", stage);
    };
  goal_.reset();
  result_future_ = {};
  last_stage_.clear();
  goal_future_ = client_->async_send_goal(g, opts);
  RCLCPP_INFO(node_->get_logger(), "climb goal sent (descend %d, align %d, dry run %d)", g.descend, g.align, g.dry_run);
  return BT::NodeStatus::RUNNING;
}

BT::NodeStatus ClimbStairs::onRunning()
{
  using namespace std::chrono_literals;
  if (!goal_) {
    if (goal_future_.wait_for(0s) != std::future_status::ready) {
      return BT::NodeStatus::RUNNING;
    }
    goal_ = goal_future_.get();
    if (!goal_) {
      setOutput("outcome", std::string("REFUSED"));
      setOutput("reason", std::string("goal rejected (a climb already running?)"));
      return BT::NodeStatus::FAILURE;
    }
    result_future_ = client_->async_get_result(goal_);
  }
  if (result_future_.wait_for(0s) != std::future_status::ready) {
    return BT::NodeStatus::RUNNING;
  }
  const auto res = result_future_.get();
  const auto & r = res.result;
  setOutput("outcome", r->outcome);
  setOutput("reason", r->reason);
  RCLCPP_INFO(node_->get_logger(), "climb finished: %s (climb %s, descent %s) %s", r->outcome.c_str(),
    r->climb.c_str(), r->descent.c_str(), r->reason.c_str());
  goal_.reset();
  return (r->outcome == "CROSSED" || r->outcome == "CLIMBED") ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
}

void ClimbStairs::onHalted()
{
  if (goal_) {
    RCLCPP_WARN(node_->get_logger(), "tree halted: cancelling the climb (stop + manual mode)");
    client_->async_cancel_goal(goal_);
    goal_.reset();
  } else if (goal_future_.valid()) {
    client_->async_cancel_all_goals();     // sent but not yet accepted
  }
}

}  // namespace lite3_bt
