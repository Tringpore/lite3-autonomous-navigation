cmake_minimum_required(VERSION 3.8)
project(lite3_interfaces)

find_package(ament_cmake REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "action/ClimbStairs.action"
  "action/CrossTerrain.action"
  "msg/StairsStatus.msg"
  "msg/TerrainCell.msg"
  "msg/TerrainCells.msg"
  "msg/Finding.msg"
  DEPENDENCIES builtin_interfaces geometry_msgs std_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
