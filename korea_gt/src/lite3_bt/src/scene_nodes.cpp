#include "lite3_bt/scene_nodes.hpp"

#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace lite3_bt
{

FindingsLog::FindingsLog(rclcpp::Node::SharedPtr n)
: node(n)
{
  sub = node->create_subscription<lite3_interfaces::msg::Finding>(
    "/findings", 50, [this](lite3_interfaces::msg::Finding::SharedPtr f) {
      ++received;
      const std::string k = key(*f);
      ++reports[k];
      auto it = best.find(k);
      if (it == best.end() || f->confidence > it->second.confidence) {
        best[k] = *f;
      }
      RCLCPP_INFO(node->get_logger(), "finding: %s '%s' conf %.2f at (%.2f, %.2f)%s [%s]",
        f->kind.c_str(), f->label.c_str(), f->confidence, f->position.x, f->position.y,
        f->position_known ? "" : " (robot pose)", k.c_str());
    });
}

std::string FindingsLog::key(const lite3_interfaces::msg::Finding & f)
{
  return f.id.empty() ? f.kind + ":" + f.label : f.id;
}

// ---------------------------------------------------------------------------------------------
PhotosOnNewTiles::PhotosOnNewTiles(const std::string & name, const BT::NodeConfig & config,
  std::shared_ptr<TileLink> link, rclcpp::Node::SharedPtr node, std::shared_ptr<RobotPose> pose)
: BT::StatefulActionNode(name, config), link_(link), node_(node), pose_(pose)
{
  pub_ = node->create_publisher<std_msgs::msg::String>("/scene/trigger", 10);
  // IDs unique across bt_runner restarts (the executor keeps the last one in its status)
  next_id_ = static_cast<int>(std::time(nullptr) % 100000) * 10;
}

BT::PortsList PhotosOnNewTiles::providedPorts()
{
  return {
    BT::InputPort<double>("seconds", 1.0, "stand still this long per photo (executor max 3)"),
    BT::InputPort<int>("spacing", 2, "tiles (Manhattan) from every tile photographed so far"),
    BT::InputPort<std::string>("reason", "frontier", "/scene/trigger reason"),
    BT::OutputPort<int>("photos", "triggers sent"),
  };
}

bool PhotosOnNewTiles::parse_tile(const std::string & text, Tile & t)
{
  return std::sscanf(text.c_str(), "%d , %d", &t.first, &t.second) == 2;
}

BT::NodeStatus PhotosOnNewTiles::onStart()
{
  pending_ = 0;
  setOutput("photos", photos_);
  return BT::NodeStatus::RUNNING;
}

void PhotosOnNewTiles::trigger(const Tile & t)
{
  double x = 0, y = 0, yaw = 0;
  std::string frame = "none";
  pose_->get(x, y, yaw, frame);
  char buf[320];
  std::snprintf(buf, sizeof(buf),
    "{\"reason\": \"%s\", \"pose\": [%.3f, %.3f, %.3f], \"frame\": \"%s\", \"tile\": [%d, %d]}",
    getInput<std::string>("reason").value_or("frontier").c_str(), x, y, yaw, frame.c_str(),
    t.first, t.second);
  std_msgs::msg::String m;
  m.data = buf;
  pub_->publish(m);
  ++photos_;
  setOutput("photos", photos_);
  RCLCPP_INFO(node_->get_logger(), "photo %d: /scene/trigger %s", pending_, buf);
}

BT::NodeStatus PhotosOnNewTiles::onRunning()
{
  if (getInput<double>("seconds").value_or(1.0) <= 0.0 || !link_->fresh(2.0) ||
    link_->field("mode") == "IDLE")
  {
    return BT::NodeStatus::RUNNING;
  }
  const auto now = node_->now();
  if (pending_ != 0) {
    const std::string id = link_->field("photo_id");
    const std::string state = link_->field("photo_state");
    if (id != std::to_string(pending_)) {
      // not taken yet: send again each second (a lost message), give up after 5 s
      if ((now - first_t_).seconds() > 5.0) {
        RCLCPP_WARN(node_->get_logger(), "photo %d: the executor never took it", pending_);
        pending_ = 0;
      } else if ((now - sent_t_).seconds() > 1.0) {
        char cmd[64];
        std::snprintf(cmd, sizeof(cmd), "photo %d %.2f", pending_,
          getInput<double>("seconds").value_or(1.0));
        link_->command(cmd);
        sent_t_ = now;
      }
      return BT::NodeStatus::RUNNING;
    }
    Tile pt{0, 0};
    const bool has_tile = parse_tile(link_->field("photo_tile"), pt);
    if (state == "holding" && !triggered_ && has_tile) {
      trigger(pt);
      triggered_ = true;
      photographed_.insert(pt);
      asked_.insert(pt);
    } else if (state != "waiting" && state != "holding") {
      if (has_tile) {
        asked_.insert(pt);
      }
      if (state != "done") {
        RCLCPP_INFO(node_->get_logger(), "photo %d: %s", pending_, state.c_str());
      }
      pending_ = 0;
    }
    return BT::NodeStatus::RUNNING;
  }
  const std::string routine = link_->field("routine");
  Tile t{0, 0};
  if (routine == "CROSS" || routine == "CLIMB" || !parse_tile(link_->field("tile"), t) ||
    asked_.count(t))
  {
    return BT::NodeStatus::RUNNING;
  }
  const int spacing = getInput<int>("spacing").value_or(2);
  for (const auto & p : photographed_) {
    if (std::abs(p.first - t.first) + std::abs(p.second - t.second) < spacing) {
      asked_.insert(t);                         // close to a photo already taken
      return BT::NodeStatus::RUNNING;
    }
  }
  asked_.insert(t);
  pending_ = ++next_id_;
  triggered_ = false;
  char cmd[64];
  std::snprintf(cmd, sizeof(cmd), "photo %d %.2f", pending_,
    getInput<double>("seconds").value_or(1.0));
  link_->command(cmd);
  sent_t_ = first_t_ = now;
  RCLCPP_INFO(node_->get_logger(), "photo %d: asked on reaching (%d, %d)", pending_, t.first,
    t.second);
  return BT::NodeStatus::RUNNING;
}

void PhotosOnNewTiles::onHalted()
{
  pending_ = 0;     // a hold the executor has started ends by itself (at most 3 s)
}

// ---------------------------------------------------------------------------------------------
ReportFindings::ReportFindings(const std::string & name, const BT::NodeConfig & config,
  std::shared_ptr<FindingsLog> log)
: BT::SyncActionNode(name, config), log_(log) {}

BT::PortsList ReportFindings::providedPorts()
{
  return {
    BT::InputPort<double>("min_confidence", 0.6, "keep findings at least this confident"),
    BT::InputPort<std::string>("csv", "", "file to write ('' = ~/findings_<date>_<time>.csv)"),
    BT::OutputPort<int>("count", "findings kept"),
    BT::OutputPort<std::string>("file", "the CSV written ('' if it couldn't be)"),
  };
}

namespace
{
std::string csv_text(const std::string & s)
{
  std::string out = "\"";
  for (char c : s) {
    if (c == '"') {
      out += "\"\"";
    } else if (c != '\n' && c != '\r') {
      out += c;
    }
  }
  return out + "\"";
}
}  // namespace

BT::NodeStatus ReportFindings::tick()
{
  const double min_c = getInput<double>("min_confidence").value_or(0.6);
  std::string path = getInput<std::string>("csv").value_or("");
  if (path.empty()) {
    char stamp[32];
    const std::time_t now = std::time(nullptr);
    std::strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", std::localtime(&now));
    const char * home = std::getenv("HOME");
    path = std::string(home ? home : ".") + "/findings_" + stamp + ".csv";
  }
  std::vector<std::string> keys;
  for (const auto & kv : log_->best) {
    if (kv.second.confidence >= min_c) {
      keys.push_back(kv.first);
    }
  }
  auto lg = log_->node->get_logger();
  RCLCPP_INFO(lg, "findings: %zu kept (confidence >= %.2f) of %zu things, %d reports", keys.size(),
    min_c, log_->best.size(), log_->received);
  std::ofstream out(path);
  if (out) {
    out << "id,kind,label,x,y,position_known,sigma,confidence,reports,source,photo,evidence\n";
  } else {
    RCLCPP_ERROR(lg, "findings: can't write %s", path.c_str());
  }
  for (const auto & k : keys) {
    const auto & f = log_->best.at(k);
    RCLCPP_INFO(lg, "  %s '%s' at (%.2f, %.2f)%s conf %.2f x%d", f.kind.c_str(), f.label.c_str(),
      f.position.x, f.position.y, f.position_known ? "" : " (robot pose)", f.confidence,
      log_->reports.at(k));
    if (out) {
      out << csv_text(k) << ',' << csv_text(f.kind) << ',' << csv_text(f.label) << ','
          << f.position.x << ',' << f.position.y << ',' << (f.position_known ? 1 : 0) << ','
          << f.position_sigma << ',' << f.confidence << ',' << log_->reports.at(k) << ','
          << csv_text(f.source) << ',' << csv_text(f.photo) << ',' << csv_text(f.evidence)
          << '\n';
    }
  }
  setOutput("count", static_cast<int>(keys.size()));
  setOutput("file", out ? path : std::string());
  if (out) {
    RCLCPP_INFO(lg, "findings: written to %s", path.c_str());
  }
  return BT::NodeStatus::SUCCESS;
}

}  // namespace lite3_bt
