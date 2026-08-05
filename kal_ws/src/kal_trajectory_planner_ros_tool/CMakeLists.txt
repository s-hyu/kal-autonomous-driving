cmake_minimum_required(VERSION 3.8)
project(kal_trajectory_planner_ros_tool)

# ========= FIND DEPENDENCIES =========
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(kal_trajectory_planner REQUIRED)

# ========= BUILD LIBRARY (COMPONENT) =========
add_library(${PROJECT_NAME} SHARED
  src/trajectory_planner_node.cpp
)

target_include_directories(${PROJECT_NAME}
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

ament_target_dependencies(${PROJECT_NAME}
  rclcpp
  rclcpp_components
  nav_msgs
  geometry_msgs
  std_msgs
  tf2
  tf2_ros
  tf2_eigen
  kal_trajectory_planner
)

# ========= REGISTER COMPONENT =========
rclcpp_components_register_nodes(${PROJECT_NAME}
  "kal_trajectory_planner_ros_tool::TrajectoryPlannerNode")

# ========= INSTALL =========
install(
  TARGETS ${PROJECT_NAME}
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
  RUNTIME DESTINATION bin
)

install(
  DIRECTORY include/
  DESTINATION include
)

install(
  DIRECTORY launch config test
  DESTINATION share/${PROJECT_NAME}
)

# ========= EXPORT =========
ament_export_include_directories(include)
ament_export_libraries(${PROJECT_NAME})
ament_export_dependencies(
  rclcpp
  rclcpp_components
  nav_msgs
  geometry_msgs
  std_msgs
  tf2
  tf2_ros
  tf2_eigen
  builtin_interfaces
  kal_trajectory_planner
)

ament_package()

# ========= TESTING =========

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  find_package(launch_testing_ament_cmake REQUIRED)

  add_launch_test(
    test/test_trajectory_planner_node_launch.py
    TARGET test_trajectory_planner_node
  )
endif()
