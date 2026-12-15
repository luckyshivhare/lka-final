cmake_minimum_required(VERSION 3.8)
project(a_msgs)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/VehicleControl.msg"
  "msg/VehicleStatus.msg"
  "msg/VehicleState.msg"
  "msg/LaneDetection.msg"
  "msg/RadarObject.msg"
  "msg/RadarObjectArray.msg"
  "msg/SafetyState.msg"
  "msg/SystemHealth.msg"
  DEPENDENCIES std_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
