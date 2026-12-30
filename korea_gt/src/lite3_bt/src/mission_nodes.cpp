#include "lite3_bt/mission_nodes.hpp"

#include <cmath>
#include <cstdio>
#include <map>
#include <sstream>

#include <rclcpp/qos.hpp>

namespace lite3_bt
{

namespace
{
double yaw_of(const geometry_msgs::msg::Quaternion & q)
{
  return std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
}

// The official motion host gait codes (Motion Host Communication Interface V1.1.0, 1.2.5).
const std::map<int, std::string> & gait_codes()
{
  static const std::map<int, std::string> m = {
    {0x21010300, "flat slow"}, {0x21010307, "flat medium"}, {0x21010401, "RUG general"},
    {0x21010402, "RUG grip"}, {0x21010407, "RUG H-Step"}};
  return m;
}
}  // namespace

// ---------------------------------------------------------------------------------------------
RobotPose::RobotPose(rclcpp::Node::SharedPtr n)
: node(n), buffer(std::make_shared<tf2_ros::Buffer>(n->get_clock())),
  listener(std::make_shared<tf2_ros::TransformListener>(*buffer, n, false))
{
}

bool RobotPose::get(double & x, double & y, double & yaw, std::string & frame) const
{
  for (const char * f : {"map", "odom"}) {
    try {
      const auto t = buffer->lookupTransform(f, "base_link", tf2::TimePointZero);
      x = t.transform.translation.x;
      y = t.transform.translation.y;
      yaw = yaw_of(t.transform.rotation);
      frame = f;
      return true;
    } catch (const tf2::TransformException &) {
    }
  }
  return false;
}

// ---------------------------------------------------------------------------------------------
NavigateTo::NavigateTo(const std::string & name, const BT::NodeConfig & config, rclcpp::Node::SharedPtr node)
: BT::StatefulActionNode(name, config), node_(node), call_(node, "navigate_to_pose") {}

BT::PortsList NavigateTo::providedPorts()
{
  return {
    BT::InputPort<double>("x", "m"),
    BT::InputPort<double>("y", "m"),
    BT::InputPort<double>("yaw", 0.0, "deg, heading at the goal"),
    BT::InputPort<std::string>("frame", "map", "frame of x, y, yaw"),
    BT::OutputPort<std::string>("error", "why it failed"),
  };
}

BT::NodeStatus NavigateTo::onStart()
{
  auto x = getInput<double>("x");
  auto y = getInput<double>("y");
  if (!x || !y) {
    setOutput("error", std::string("no x / y"));
    return BT::NodeStatus::FAILURE;
  }
  if (!call_.ready(2.0)) {
    setOutput("error", std::string("/navigate_to_pose not available: is Nav2 running?"));
    RCLCPP_ERROR(node_->get_logger(), "/navigate_to_pose not available");
    return BT::NodeStatus::FAILURE;
  }
  const double yaw = getInput<double>("yaw").value_or(0.0) * M_PI / 180.0;
  Action::Goal g;
  g.pose.header.frame_id = getInput<std::string>("frame").value_or("map");
  g.pose.header.stamp = node_->now();
  g.pose.pose.position.x = x.value();
  g.pose.pose.position.y = y.value();
  g.pose.pose.orientation.z = std::sin(yaw / 2);
  g.pose.pose.orientation.w = std::cos(yaw / 2);
  call_.send(g);
  RCLCPP_INFO(node_->get_logger(), "%s: Nav2 to (%.2f, %.2f, %.0f deg) in %s", name().c_str(), x.value(),
    y.value(), yaw * 180.0 / M_PI, g.pose.header.frame_id.c_str());
  return BT::NodeStatus::RUNNING;
}

BT::NodeStatus NavigateTo::onRunning()
{
  switch (call_.poll()) {
    case ActionCall<Action>::State::WAITING:
      return BT::NodeStatus::RUNNING;
    case ActionCall<Action>::State::DONE:
      if (call_.result().code == rclcpp_action::ResultCode::SUCCEEDED) {
        RCLCPP_INFO(node_->get_logger(), "%s: reached", name().c_str());
        return BT::NodeStatus::SUCCESS;
      }
      setOutput("error", std::string("Nav2 did not reach the goal"));
      RCLCPP_WARN(node_->get_logger(), "%s: Nav2 failed", name().c_str());
      return BT::NodeStatus::FAILURE;
    default:
      setOutput("error", std::string("Nav2 rejected the goal"));
      return BT::NodeStatus::FAILURE;
  }
}

void NavigateTo::onHalted()
{
  call_.cancel();
}

// ---------------------------------------------------------------------------------------------
TerrainWatch::TerrainWatch(rclcpp::Node::SharedPtr node)
{
  sub = node->create_subscription<lite3_interfaces::msg::TerrainCells>(
    "/terrain/cells", rclcpp::QoS(1).reliable().transient_local(),
    [this](const lite3_interfaces::msg::TerrainCells & m) {last = m;});
}

TerrainCellAhead::TerrainCellAhead(const std::string & name, const BT::NodeConfig & config,
  std::shared_ptr<TerrainWatch> watch, std::shared_ptr<RobotPose> pose)
: BT::ConditionNode(name, config), watch_(watch), pose_(pose) {}

BT::PortsList TerrainCellAhead::providedPorts()
{
  return {
    BT::InputPort<double>("max_dist", 1.5, "m from the robot to the cell's entry pose"),
    BT::OutputPort<std::string>("cell_id"),
    BT::OutputPort<std::string>("cell_type"),
    BT::OutputPort<double>("entry_x", "map frame"),
    BT::OutputPort<double>("entry_y", "map frame"),
    BT::OutputPort<double>("entry_yaw", "deg"),
  };
}

BT::NodeStatus TerrainCellAhead::tick()
{
  double x, y, yaw;
  std::string frame;
  if (!pose_->get(x, y, yaw, frame)) {
    return BT::NodeStatus::FAILURE;
  }
  const double max_dist = getInput<double>("max_dist").value_or(1.5);
  for (const auto & c : watch_->last.cells) {
    if (!c.crossable || watch_->tried.count(c.id)) {
      continue;
    }
    if (std::hypot(c.entry.position.x - x, c.entry.position.y - y) <= max_dist) {
      setOutput("cell_id", c.id);
      setOutput("cell_type", c.type);
      setOutput("entry_x", c.entry.position.x);
      setOutput("entry_y", c.entry.position.y);
      setOutput("entry_yaw", yaw_of(c.entry.orientation) * 180.0 / M_PI);
      return BT::NodeStatus::SUCCESS;
    }
  }
  return BT::NodeStatus::FAILURE;
}

// ---------------------------------------------------------------------------------------------
CrossTerrain::CrossTerrain(const std::string & name, const BT::NodeConfig & config, rclcpp::Node::SharedPtr node,
  std::shared_ptr<TerrainWatch> watch)
: BT::StatefulActionNode(name, config), node_(node), watch_(watch), call_(node, "cross_terrain") {}

BT::PortsList CrossTerrain::providedPorts()
{
  return {
    BT::InputPort<std::string>("cell_id", ""),
    BT::InputPort<std::string>("cell_type", "unknown"),
    BT::InputPort<bool>("dry_run", false, "the server moves nothing"),
    BT::InputPort<double>("speed", 0.0, "m/s, 0 = the server's default"),
    BT::InputPort<std::string>("label", "bt", "for log / bag names"),
    BT::OutputPort<std::string>("outcome", "CROSSED, GAVE_UP, STOPPED, REFUSED, CANCELED"),
    BT::OutputPort<std::string>("reason"),
  };
}

BT::NodeStatus CrossTerrain::onStart()
{
  cell_id_ = getInput<std::string>("cell_id").value_or("");
  watch_->tried.insert(cell_id_);
  if (!call_.ready(2.0)) {
    setOutput("outcome", std::string("REFUSED"));
    setOutput("reason", std::string("/cross_terrain not available: is the terrain node running?"));
    RCLCPP_ERROR(node_->get_logger(), "/cross_terrain not available");
    return BT::NodeStatus::FAILURE;
  }
  Action::Goal g;
  g.cell_id = cell_id_;
  g.cell_type = getInput<std::string>("cell_type").value_or("unknown");
  g.dry_run = getInput<bool>("dry_run").value_or(false);
  g.speed = getInput<double>("speed").value_or(0.0);
  g.label = getInput<std::string>("label").value_or("bt");
  for (const auto & c : watch_->last.cells) {           // entry / exit from the detector, if known
    if (c.id == cell_id_) {
      g.entry.header.frame_id = g.exit.header.frame_id = watch_->last.header.frame_id;
      g.entry.pose = c.entry;
      g.exit.pose = c.exit;
    }
  }
  last_stage_.clear();
  call_.send(g, [this](const std::shared_ptr<const Action::Feedback> f) {
      if (f->stage != last_stage_) {
        RCLCPP_INFO(node_->get_logger(), "terrain: %s (pitch %+.0f deg)", f->stage.c_str(), f->pitch);
        last_stage_ = f->stage;
      }
    });
  RCLCPP_INFO(node_->get_logger(), "cross terrain goal sent: %s (%s)%s", cell_id_.c_str(), g.cell_type.c_str(),
    g.dry_run ? ", dry run" : "");
  return BT::NodeStatus::RUNNING;
}

BT::NodeStatus CrossTerrain::onRunning()
{
  switch (call_.poll()) {
    case ActionCall<Action>::State::WAITING:
      return BT::NodeStatus::RUNNING;
    case ActionCall<Action>::State::DONE: {
        const auto & r = call_.result().result;
        setOutput("outcome", r->outcome);
        setOutput("reason", r->reason);
        RCLCPP_INFO(node_->get_logger(), "terrain %s: %s %s", cell_id_.c_str(), r->outcome.c_str(), r->reason.c_str());
        return r->outcome == "CROSSED" ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
      }
    default:
      setOutput("outcome", std::string("REFUSED"));
      setOutput("reason", std::string("goal rejected (busy?)"));
      return BT::NodeStatus::FAILURE;
  }
}

void CrossTerrain::onHalted()
{
  RCLCPP_WARN(node_->get_logger(), "tree halted: cancelling the terrain crossing");
  call_.cancel();
}

// ---------------------------------------------------------------------------------------------
SendGait::SendGait(const std::string & name, const BT::NodeConfig & config, rclcpp::Node::SharedPtr node)
: BT::StatefulActionNode(name, config), node_(node)
{
  // Same QoS as lite3_climb (reliable, transient local, depth 1), so the course bridge gets it.
  pub_ = node->create_publisher<transfer_interfaces::msg::MotionSimpleCMD>(
    "/simple_cmd", rclcpp::QoS(1).reliable().transient_local());
}

BT::PortsList SendGait::providedPorts()
{
  return {
    BT::InputPort<std::string>("code", "0x21010300", "gait code (hex); 0x21010300 = flat slow"),
    BT::InputPort<bool>("dry_run", false, "log only, send nothing"),
  };
}

BT::NodeStatus SendGait::onStart()
{
  const std::string s = getInput<std::string>("code").value_or("0x21010300");
  try {
    code_ = static_cast<int>(std::stoul(s, nullptr, 0));
  } catch (const std::exception &) {
    code_ = 0;
  }
  if (!gait_codes().count(code_)) {
    RCLCPP_ERROR(node_->get_logger(), "SendGait: %s is not an official gait code: not sent", s.c_str());
    return BT::NodeStatus::FAILURE;
  }
  dry_run_ = getInput<bool>("dry_run").value_or(false);
  sent_ = 0;
  last_ = node_->now() - rclcpp::Duration::from_seconds(1.0);
  RCLCPP_INFO(node_->get_logger(), "gait: %s (0x%08X)%s", gait_codes().at(code_).c_str(), code_,
    dry_run_ ? " [dry run, not sent]" : "");
  return onRunning();
}

BT::NodeStatus SendGait::onRunning()
{
  if (dry_run_) {
    return BT::NodeStatus::SUCCESS;
  }
  if ((node_->now() - last_).seconds() >= 0.5) {
    transfer_interfaces::msg::MotionSimpleCMD m;
    m.cmd_code = code_;
    m.size = 0;
    m.type = 0;
    pub_->publish(m);
    last_ = node_->now();
    ++sent_;
  }
  return sent_ >= 3 ? BT::NodeStatus::SUCCESS : BT::NodeStatus::RUNNING;
}

// ---------------------------------------------------------------------------------------------
LookHere::LookHere(const std::string & name, const BT::NodeConfig & config, rclcpp::Node::SharedPtr node,
  std::shared_ptr<RobotPose> pose)
: BT::SyncActionNode(name, config), node_(node), pose_(pose)
{
  pub_ = node->create_publisher<std_msgs::msg::String>("/scene/trigger", 10);
}

BT::PortsList LookHere::providedPorts()
{
  return {BT::InputPort<std::string>("reason", "frontier", "room_entered, frontier, manual, ...")};
}

BT::NodeStatus LookHere::tick()
{
  double x = 0, y = 0, yaw = 0;
  std::string frame = "none";
  pose_->get(x, y, yaw, frame);
  char buf[256];
  std::snprintf(buf, sizeof(buf), "{\"reason\": \"%s\", \"pose\": [%.3f, %.3f, %.3f], \"frame\": \"%s\"}",
    getInput<std::string>("reason").value_or("frontier").c_str(), x, y, yaw, frame.c_str());
  std_msgs::msg::String m;
  m.data = buf;
  pub_->publish(m);
  RCLCPP_INFO(node_->get_logger(), "look: %s", buf);
  return BT::NodeStatus::SUCCESS;
}

// ---------------------------------------------------------------------------------------------
NextWaypoint::NextWaypoint(const std::string & name, const BT::NodeConfig & config)
: BT::SyncActionNode(name, config) {}

BT::PortsList NextWaypoint::providedPorts()
{
  return {
    BT::InputPort<std::string>("route", "x,y,yaw; x,y,yaw; ... (map frame, yaw in deg)"),
    BT::OutputPort<double>("x"),
    BT::OutputPort<double>("y"),
    BT::OutputPort<double>("yaw"),
    BT::OutputPort<int>("index", "1-based number of the point handed out"),
    BT::OutputPort<bool>("done", "true once every point has been handed out"),
  };
}

BT::NodeStatus NextWaypoint::tick()
{
  std::vector<std::vector<double>> pts;
  std::stringstream all(getInput<std::string>("route").value_or(""));
  std::string item;
  while (std::getline(all, item, ';')) {
    std::vector<double> v;
    std::stringstream one(item);
    std::string num;
    while (std::getline(one, num, ',')) {
      try {
        v.push_back(std::stod(num));
      } catch (const std::exception &) {
      }
    }
    if (v.size() >= 2) {
      v.resize(3, 0.0);
      pts.push_back(v);
    }
  }
  if (next_ >= pts.size()) {
    setOutput("done", true);
    return BT::NodeStatus::FAILURE;
  }
  setOutput("x", pts[next_][0]);
  setOutput("y", pts[next_][1]);
  setOutput("yaw", pts[next_][2]);
  setOutput("index", static_cast<int>(next_ + 1));
  setOutput("done", false);
  ++next_;
  return BT::NodeStatus::SUCCESS;
}

}  // namespace lite3_bt
