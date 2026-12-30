cmake_minimum_required(VERSION 3.8)
project(welding_ctrl)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(controller_interface REQUIRED)
find_package(hardware_interface REQUIRED)
find_package(pluginlib REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)

add_library(welding_ctrl SHARED
  src/force_limit_controller.cpp
)

ament_target_dependencies(welding_ctrl
  rclcpp
  rclcpp_lifecycle
  controller_interface
  hardware_interface
  pluginlib
  trajectory_msgs
  std_msgs
  geometry_msgs
)

pluginlib_export_plugin_description_file(controller_interface welding_controller.xml)

install(TARGETS welding_ctrl
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(FILES welding_controller.xml
  DESTINATION share/${PROJECT_NAME}
)

ament_export_libraries(welding_ctrl)
ament_package()
