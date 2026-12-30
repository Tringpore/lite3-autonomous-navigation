#include "lite3_bt/tile_nodes.hpp"

#include <cctype>
#include <chrono>
#include <string>

namespace lite3_bt
{

std::string json_field(const std::string & json, const std::string & key)
{
  const std::string pat = "\"" + key + "\"";
  auto k = json.find(pat);
  if (k == std::string::npos) {
    return "";
  }
  auto i = json.find(':', k + pat.size());
  if (i == std::string::npos) {
    return "";
  }
  ++i;
  while (i < json.size() && std::isspace(static_cast<unsigned char>(json[i]))) {
    ++i;
  }
  if (i >= json.size()) {
    return "";
  }
  if (json[i] == '"') {
    auto e = json.find('"', i + 1);
    return e == std::string::npos ? "" : json.substr(i + 1, e - i - 1);
  }
  if (json[i] == '[') {
    auto e = json.find(']', i);
    return e == std::string::npos ? "" : json.substr(i + 1, e - i - 1);
  }
  auto e = json.find_first_of(",}", i);
  std::string v = json.substr(i, e == std::string::npos ? std::string::npos : e - i);
  while (!v.empty() && std::isspace(static_cast<unsigned char>(v.back()))) {
    v.pop_back();
  }
  return v == "null" ? "" : v;
}

TileLink::TileLink(rclcpp::Node::SharedPtr n)
: node(n), last_t(n->now())
{
  pub = node->create_publisher<std_msgs::msg::String>("/tile_executor/command", 10);
  sub = node->create_subscription<std_msgs::msg::String>(
    "/tile_executor/status", 10, [this](std_msgs::msg::String::SharedPtr m) {
      last = m->data;
      last_t = node->now();
    });
}

void TileLink::command(const std::string & text)
{
  std_msgs::msg::String m;
  m.data = text;
  pub->publish(m);
}

std::string TileLink::field(const std::string & key) const {return json_field(last, key);}

int TileLink::cmd_id() const
{
  const std::string v = field("cmd_id");
  try {
    return v.empty() ? 0 : std::stoi(v);
  } catch (const std::exception &) {
    return 0;
  }
}

bool TileLink::fresh(double max_age_s) const
{
  return !last.empty() && (node->now() - last_t).seconds() <= max_age_s;
}

TileAction::TileAction(const std::string & name, const BT::NodeConfig & config,
  std::shared_ptr<TileLink> link)
: BT::StatefulActionNode(name, config), link_(link) {}

BT::PortsList TileAction::commonPorts()
{
  return {
    BT::InputPort<double>("abort_s", 2.0,
      "s the terrain node may read ABORTED before this stops and fails (0 = never)"),
    BT::OutputPort<std::string>("tile", "tile the executor is on, \"i, j\""),
    BT::OutputPort<std::string>("routine", "WALK / TURN / CROSS / CLIMB / CHECK, empty between"),
    BT::OutputPort<std::string>("terrain", "the terrain node's state (FLAT, CROSSING, ABORTED, ...)"),
    BT::OutputPort<std::string>("status", "the executor's status (RUNNING, HOLD, ...)"),
    BT::OutputPort<std::string>("error", "why it failed"),
    BT::OutputPort<bool>("aborted", "true if it failed because the terrain node ABORTED")};
}

BT::NodeStatus TileAction::start(const std::string & command)
{
  // Right after start-up the first status may not have arrived yet (the subscription takes a
  // moment to connect): hold the command until it does, for up to wait_s_.
  started_ = link_->node->now();
  seen_ = false;
  aborted_ = false;
  last_routine_.clear();
  last_tile_.clear();
  pending_ = command;
  abort_s_ = getInput<double>("abort_s").value_or(2.0);
  setOutput("aborted", false);
  setOutput("error", std::string());
  return BT::NodeStatus::RUNNING;
}

BT::NodeStatus TileAction::fail(const std::string & error, bool stop)
{
  RCLCPP_ERROR(link_->node->get_logger(), "%s: %s%s", name().c_str(), error.c_str(),
    stop ? " (sent stop)" : "");
  if (stop) {
    link_->command("stop");
  }
  setOutput("error", error);
  return BT::NodeStatus::FAILURE;
}

BT::NodeStatus TileAction::follow(const std::vector<std::string> & done)
{
  auto log = link_->node->get_logger();
  if (!pending_.empty()) {
    if (!link_->fresh(2.0)) {
      if ((link_->node->now() - started_).seconds() > wait_s_) {
        pending_.clear();
        return fail("no /tile_executor/status (is tile_executor running?)", false);
      }
      return BT::NodeStatus::RUNNING;
    }
    sent_id_ = link_->cmd_id() + 1;
    started_ = link_->node->now();
    link_->command(pending_);
    RCLCPP_INFO(log, "%s: sent \"%s\"", name().c_str(), pending_.c_str());
    pending_.clear();
    return BT::NodeStatus::RUNNING;
  }
  const auto now = link_->node->now();
  const double age = (now - started_).seconds();
  if (!link_->fresh(2.0)) {
    return fail("tile_executor status stopped", false);
  }
  if (age > timeout_s_) {
    return fail("timed out after " + std::to_string(static_cast<int>(age)) + " s", true);
  }
  if (link_->cmd_id() < sent_id_) {
    if (age > 5.0) {                       // the command was lost: fail rather than wait
      return fail("tile_executor never took the command", false);
    }
    return BT::NodeStatus::RUNNING;
  }
  if (!seen_) {
    seen_ = true;
    taken_ = now;
  }
  const std::string st = link_->field("status");
  const std::string terrain = link_->field("terrain_node");
  const std::string tile = link_->field("tile");
  const std::string routine = link_->field("routine");
  if (routine != last_routine_ || tile != last_tile_) {   // one line per step, for the log
    if (!routine.empty()) {
      RCLCPP_INFO(log, "%s: %s from (%s), terrain node %s", name().c_str(), routine.c_str(),
        tile.c_str(), terrain.empty() ? "-" : terrain.c_str());
    }
    last_routine_ = routine;
    last_tile_ = tile;
  }
  setOutput("tile", tile);
  setOutput("routine", routine);
  setOutput("terrain", terrain);
  setOutput("status", st);
  for (const auto & d : done) {
    if (st == d) {
      RCLCPP_INFO(log, "%s: tile_executor %s", name().c_str(), st.c_str());
      return BT::NodeStatus::SUCCESS;
    }
  }
  if (st == "FAILED" || st == "STOPPED") {
    return fail("tile_executor " + st, false);
  }
  if (st == "IDLE" && (now - taken_).seconds() > 2.0) {
    // _start refused it (no tile grid / no floor height yet: the executor's log says which)
    return fail("tile_executor took the command but stays IDLE (refused?)", false);
  }
  if (terrain == "ABORTED" && abort_s_ > 0.0) {
    if (!aborted_) {
      aborted_ = true;
      aborted_since_ = now;
      RCLCPP_WARN(log, "%s: the terrain node reads ABORTED", name().c_str());
    } else if ((now - aborted_since_).seconds() >= abort_s_) {
      setOutput("aborted", true);
      return fail("terrain node ABORTED", true);
    }
  } else {
    aborted_ = false;
  }
  return BT::NodeStatus::RUNNING;            // RUNNING, HOLD (data stale), ...
}

void TileAction::onHalted()
{
  pending_.clear();
  link_->command("stop");
  RCLCPP_WARN(link_->node->get_logger(), "%s: halted, sent stop", name().c_str());
}

BT::PortsList GoToTile::providedPorts()
{
  auto ports = commonPorts();
  ports.insert(BT::InputPort<int>("i", "tile index ahead of the start pose"));
  ports.insert(BT::InputPort<int>("j", "tile index to the left of the start pose"));
  ports.insert(BT::InputPort<double>("timeout_s", 600.0, "give up (and stop) after this long"));
  return ports;
}

BT::NodeStatus GoToTile::onStart()
{
  auto i = getInput<int>("i");
  auto j = getInput<int>("j");
  if (!i || !j) {
    RCLCPP_ERROR(link_->node->get_logger(), "GoToTile: i and j are required");
    return BT::NodeStatus::FAILURE;
  }
  timeout_s_ = getInput<double>("timeout_s").value_or(600.0);
  return start("goal " + std::to_string(i.value()) + " " + std::to_string(j.value()));
}

BT::NodeStatus GoToTile::onRunning() {return follow({"ARRIVED"});}

BT::PortsList ExploreTiles::providedPorts()
{
  auto ports = commonPorts();
  ports.insert(BT::InputPort<double>("timeout_s", 1800.0, "give up (and stop) after this long"));
  ports.insert(BT::InputPort<bool>("exit", false,
    "\"explore exit\": stop once out of the maze (EXITED); else explore every reachable tile"));
  return ports;
}

BT::NodeStatus ExploreTiles::onStart()
{
  timeout_s_ = getInput<double>("timeout_s").value_or(1800.0);
  exit_ = getInput<bool>("exit").value_or(false);
  return start(exit_ ? "explore exit" : "explore");
}

BT::NodeStatus ExploreTiles::onRunning()
{
  // explore exit ends EXITED once out of the maze, or EXPLORED if nothing is left before that
  return exit_ ? follow({"EXITED", "EXPLORED"}) : follow({"EXPLORED"});
}

WaitForTileGrid::WaitForTileGrid(const std::string & name, const BT::NodeConfig & config,
  std::shared_ptr<TileLink> link)
: BT::StatefulActionNode(name, config), link_(link) {}

BT::PortsList WaitForTileGrid::providedPorts()
{
  return {BT::InputPort<double>("timeout_s", 60.0, "give up after this long"),
    BT::OutputPort<std::string>("why", "what the executor is waiting for (no tile grid, ...)")};
}

BT::NodeStatus WaitForTileGrid::onStart()
{
  started_ = link_->node->now();
  return onRunning();
}

BT::NodeStatus WaitForTileGrid::onRunning()
{
  auto log = link_->node->get_logger();
  const double age = (link_->node->now() - started_).seconds();
  std::string why = "no /tile_executor/status";
  if (link_->fresh(2.0)) {
    const std::string ready = link_->field("ready");
    if (ready == "true" || ready.empty()) {      // empty: an executor without the field
      setOutput("why", std::string());
      RCLCPP_INFO(log, "%s: tile executor ready", name().c_str());
      return BT::NodeStatus::SUCCESS;
    }
    why = link_->field("not_ready");
  }
  setOutput("why", why);
  if (age > getInput<double>("timeout_s").value_or(60.0)) {
    RCLCPP_ERROR(log, "%s: still not ready after %.0f s: %s", name().c_str(), age, why.c_str());
    return BT::NodeStatus::FAILURE;
  }
  RCLCPP_INFO_THROTTLE(log, *link_->node->get_clock(), 3000, "%s: waiting: %s",
    name().c_str(), why.c_str());
  return BT::NodeStatus::RUNNING;
}

CallTrigger::CallTrigger(const std::string & name, const BT::NodeConfig & config,
  rclcpp::Node::SharedPtr node)
: BT::StatefulActionNode(name, config), node_(node) {}

BT::PortsList CallTrigger::providedPorts()
{
  return {BT::InputPort<std::string>("service", "std_srvs/Trigger service to call"),
    BT::InputPort<double>("wait_s", 3.0, "fail if the service isn't there within this long"),
    BT::InputPort<double>("timeout_s", 5.0, "fail if it doesn't answer within this long"),
    BT::OutputPort<std::string>("message", "its answer")};
}

BT::NodeStatus CallTrigger::onStart()
{
  auto srv = getInput<std::string>("service");
  if (!srv || srv.value().empty()) {
    RCLCPP_ERROR(node_->get_logger(), "%s: service is required", name().c_str());
    return BT::NodeStatus::FAILURE;
  }
  if (!client_ || service_ != srv.value()) {
    service_ = srv.value();
    client_ = node_->create_client<std_srvs::srv::Trigger>(service_);
  }
  sent_ = false;
  started_ = node_->now();
  return onRunning();
}

BT::NodeStatus CallTrigger::onRunning()
{
  auto log = node_->get_logger();
  const double age = (node_->now() - started_).seconds();
  if (!sent_) {
    if (!client_->service_is_ready()) {
      if (age > getInput<double>("wait_s").value_or(3.0)) {
        setOutput("message", std::string("no service"));
        RCLCPP_ERROR(log, "%s: %s is not there", name().c_str(), service_.c_str());
        return BT::NodeStatus::FAILURE;
      }
      return BT::NodeStatus::RUNNING;
    }
    future_ = client_->async_send_request(
      std::make_shared<std_srvs::srv::Trigger::Request>()).future.share();
    sent_ = true;
    started_ = node_->now();
    RCLCPP_INFO(log, "%s: called %s", name().c_str(), service_.c_str());
    return BT::NodeStatus::RUNNING;
  }
  if (future_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
    if (age > getInput<double>("timeout_s").value_or(5.0)) {
      client_->prune_pending_requests();
      setOutput("message", std::string("no answer"));
      RCLCPP_ERROR(log, "%s: %s did not answer", name().c_str(), service_.c_str());
      return BT::NodeStatus::FAILURE;
    }
    return BT::NodeStatus::RUNNING;
  }
  auto res = future_.get();
  setOutput("message", res->message);
  RCLCPP_INFO(log, "%s: %s: %s%s", name().c_str(), service_.c_str(),
    res->success ? "" : "FAILED ", res->message.c_str());
  return res->success ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
}

void CallTrigger::onHalted()
{
  if (client_ && sent_) {
    client_->prune_pending_requests();
  }
  sent_ = false;
}

}  // namespace lite3_bt
