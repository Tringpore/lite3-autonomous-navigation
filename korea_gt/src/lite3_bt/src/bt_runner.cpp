// Runs a Lite3 behaviour tree and streams it live to Groot2.
//
//   ros2 run lite3_bt bt_runner                                   # trees/cross_stairs.xml
//   ros2 run lite3_bt bt_runner --ros-args -p dry_run:=true       # nothing moves
//   ros2 run lite3_bt bt_runner --ros-args -p tree:=/path/to/tree.xml -p imu_min_hz:=100.0
//   ros2 run lite3_bt bt_runner --models models.xml               # node list for Groot2, then exit
//   ros2 run lite3_bt bt_runner --ros-args -p tree:=$(ros2 pkg prefix lite3_bt)/share/lite3_bt/trees/course_v1.xml \
//       -p route:="1.5,0,0; 3,-1,-90"                             # the course mission, fixed route
//   ros2 run lite3_bt bt_runner --ros-args -p tree:=$(ros2 pkg prefix lite3_bt)/share/lite3_bt/trees/tiles_course.xml \
//       [-p main_tree:=TilesCourseExplore] [-p explore_timeout_s:=1800.0]   # the tile course
//       [-p photo_s:=0.0] [-p photo_spacing:=2]      # its photo stops (0, the default: none)
//
// Groot2: Monitor mode, connect to this computer's IP (robot-pc: 192.0.2.76 / 198.51.100.76), port 1667.
// Needs lite3_climb's climb_action_server (and the stack) running. The tree is ticked tick_hz times a
// second, ROS callbacks are handled between ticks. It exits when the tree finishes (exit code 0 =
// SUCCESS) unless loop:=true. Ctrl-C halts the tree first: a running climb is cancelled (the routine
// stops and sends manual mode).
#include <csignal>
#include <fstream>
#include <iostream>

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <behaviortree_cpp/bt_factory.h>
#include <behaviortree_cpp/loggers/bt_cout_logger.h>
#include <behaviortree_cpp/loggers/groot2_publisher.h>
#include <behaviortree_cpp/xml_parsing.h>

#include "lite3_bt/mission_nodes.hpp"
#include "lite3_bt/nodes.hpp"
#include "lite3_bt/scene_nodes.hpp"
#include "lite3_bt/tile_nodes.hpp"

namespace
{
volatile std::sig_atomic_t g_stop = 0;
void on_signal(int) {g_stop = 1;}

void register_nodes(BT::BehaviorTreeFactory & f, rclcpp::Node::SharedPtr node)
{
  auto watch = std::make_shared<lite3_bt::StairsWatch>(node);
  f.registerNodeType<lite3_bt::IMUHealthy>("IMUHealthy", node);
  f.registerNodeType<lite3_bt::StairsAhead>("StairsAhead", watch);
  f.registerNodeType<lite3_bt::WaitForStairs>("WaitForStairs", watch);
  f.registerNodeType<lite3_bt::ClimbStairs>("ClimbStairs", node);
  // course mission (TEAM_INTERFACES.md)
  auto pose = std::make_shared<lite3_bt::RobotPose>(node);
  auto terrain = std::make_shared<lite3_bt::TerrainWatch>(node);
  f.registerNodeType<lite3_bt::NavigateTo>("NavigateTo", node);
  f.registerNodeType<lite3_bt::TerrainCellAhead>("TerrainCellAhead", terrain, pose);
  f.registerNodeType<lite3_bt::CrossTerrain>("CrossTerrain", node, terrain);
  f.registerNodeType<lite3_bt::SendGait>("SendGait", node);
  f.registerNodeType<lite3_bt::LookHere>("LookHere", node, pose);
  f.registerNodeType<lite3_bt::NextWaypoint>("NextWaypoint");
  // tile-by-tile navigation (lite3_tiles tile_executor, PLAN_tiles.md)
  auto tiles = std::make_shared<lite3_bt::TileLink>(node);
  f.registerNodeType<lite3_bt::GoToTile>("GoToTile", tiles);
  f.registerNodeType<lite3_bt::ExploreTiles>("ExploreTiles", tiles);
  f.registerNodeType<lite3_bt::WaitForTileGrid>("WaitForTileGrid", tiles);
  f.registerNodeType<lite3_bt::CallTrigger>("CallTrigger", node);
  // the scene teammate's photos and findings (TEAM_INTERFACES.md 3.2): /findings is
  // subscribed from here on, so nothing reported during the run is missed
  auto findings = std::make_shared<lite3_bt::FindingsLog>(node);
  f.registerNodeType<lite3_bt::PhotosOnNewTiles>("PhotosOnNewTiles", tiles, node, pose);
  f.registerNodeType<lite3_bt::ReportFindings>("ReportFindings", findings);
}
}  // namespace

int main(int argc, char ** argv)
{
  // --models <file>: write the node list (with ports) for Groot2's palette, then exit
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string(argv[i]) == "--models") {
      rclcpp::init(argc, argv);
      auto n = std::make_shared<rclcpp::Node>("bt_models");
      BT::BehaviorTreeFactory f;
      register_nodes(f, n);
      std::ofstream(argv[i + 1]) << BT::writeTreeNodesModelXML(f);
      std::cout << "wrote " << argv[i + 1] << std::endl;
      rclcpp::shutdown();
      return 0;
    }
  }

  // Our own SIGINT handling: halt the tree (cancel the climb) before ROS shuts down.
  rclcpp::init(argc, argv, rclcpp::InitOptions(), rclcpp::SignalHandlerOptions::None);
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  auto node = std::make_shared<rclcpp::Node>("bt_runner");
  const std::string tree_file = node->declare_parameter<std::string>(
    "tree", ament_index_cpp::get_package_share_directory("lite3_bt") + "/trees/cross_stairs.xml");
  const double tick_hz = node->declare_parameter<double>("tick_hz", 10.0);
  const int port = node->declare_parameter<int>("groot_port", 1667);
  const bool loop = node->declare_parameter<bool>("loop", false);
  const bool dry_run = node->declare_parameter<bool>("dry_run", false);
  const double imu_min_hz = node->declare_parameter<double>("imu_min_hz", 120.0);
  const std::string route = node->declare_parameter<std::string>("route", "");
  // Another tree of the file than its main_tree_to_execute (tiles_course.xml: TilesCourseExplore)
  const std::string main_tree = node->declare_parameter<std::string>("main_tree", "");
  const double explore_timeout_s = node->declare_parameter<double>("explore_timeout_s", 1800.0);
  // tiles_course.xml photos: stand still photo_s per photo (0 = no photos), on tiles at least
  // photo_spacing tiles from the last ones. Off by default (18 Nov, the user: survivors and QR
  // codes are only in rooms, which the room photos cover; outside rooms there are only curtains,
  // which the curtain check handles). -p photo_s:=1.0 turns them back on.
  const double photo_s = node->declare_parameter<double>("photo_s", 0.0);
  const int photo_spacing = node->declare_parameter<int>("photo_spacing", 2);

  BT::BehaviorTreeFactory factory;
  register_nodes(factory, node);
  BT::Tree tree;
  if (main_tree.empty()) {
    tree = factory.createTreeFromFile(tree_file);
  } else {
    factory.registerBehaviorTreeFromFile(tree_file);
    tree = factory.createTree(main_tree);
  }
  // Values the tree can use as {dry_run} / {imu_min_hz} / {route}, set from the parameters.
  tree.rootBlackboard()->set("dry_run", dry_run);
  tree.rootBlackboard()->set("imu_min_hz", imu_min_hz);
  tree.rootBlackboard()->set("route", route);
  tree.rootBlackboard()->set("explore_timeout_s", explore_timeout_s);
  tree.rootBlackboard()->set("photo_s", photo_s);
  tree.rootBlackboard()->set("photo_spacing", photo_spacing);
  BT::Groot2Publisher groot(tree, port);
  BT::StdCoutLogger cout_logger(tree);
  RCLCPP_INFO(node->get_logger(), "tree %s%s%s, Groot2 on port %d%s", tree_file.c_str(),
    main_tree.empty() ? "" : " : ", main_tree.c_str(), port,
    dry_run ? ", DRY RUN (nothing moves)" : "");

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node);
  // Between ticks: handle everything that is waiting (spin_some took one IMU message per tick).
  auto spin = [&exec]() {exec.spin_all(std::chrono::milliseconds(20));};
  rclcpp::WallRate rate(tick_hz);
  BT::NodeStatus status = BT::NodeStatus::RUNNING;
  while (rclcpp::ok() && !g_stop) {
    spin();
    status = tree.tickOnce();
    if (status != BT::NodeStatus::RUNNING) {
      RCLCPP_INFO(node->get_logger(), "tree finished: %s", BT::toStr(status).c_str());
      if (!loop) {
        break;
      }
    }
    rate.sleep();
  }
  if (g_stop) {
    RCLCPP_WARN(node->get_logger(), "stopping: halting the tree");
    tree.haltTree();                                  // ClimbStairs cancels its goal
    for (int i = 0; i < 20; ++i) {                    // let the cancel request go out
      spin();
      rclcpp::sleep_for(std::chrono::milliseconds(50));
    }
  }
  rclcpp::shutdown();
  return status == BT::NodeStatus::SUCCESS ? 0 : 1;
}
