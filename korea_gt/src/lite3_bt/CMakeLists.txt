cmake_minimum_required(VERSION 3.8)
project(lite3_bt)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(behaviortree_cpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(lite3_interfaces REQUIRED)
find_package(nav2_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(transfer_interfaces REQUIRED)

add_executable(bt_runner src/bt_runner.cpp src/nodes.cpp src/mission_nodes.cpp src/tile_nodes.cpp
  src/scene_nodes.cpp)
target_include_directories(bt_runner PRIVATE include)
ament_target_dependencies(bt_runner rclcpp rclcpp_action ament_index_cpp behaviortree_cpp sensor_msgs lite3_interfaces
  nav2_msgs std_msgs std_srvs tf2_ros transfer_interfaces)

install(TARGETS bt_runner DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY trees DESTINATION share/${PROJECT_NAME})

ament_package()
