cmake_minimum_required(VERSION 3.8)
project(my_perception_ros_tool)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(ament_index_cpp REQUIRED)

set(ONNXRUNTIME_INCLUDE_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/onnxruntime/include")
set(ONNXRUNTIME_LIB_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/YOLOP/.venv/lib/python3.12/site-packages/onnxruntime/capi")
set(ONNXRUNTIME_LIB "${ONNXRUNTIME_LIB_DIR}/libonnxruntime.so.1.26.0")
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(message_filters REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(kal_perception REQUIRED)
find_package(perception_msgs REQUIRED)

add_executable(perception_node src/perception_node.cpp)
ament_target_dependencies(perception_node
  rclcpp
  ament_index_cpp
  sensor_msgs
  geometry_msgs
  cv_bridge
  message_filters
  tf2
  tf2_ros
  kal_perception
  perception_msgs
)
target_include_directories(perception_node PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})
target_link_libraries(perception_node kal_perception::kal_perception ${ONNXRUNTIME_LIB})
set_target_properties(perception_node PROPERTIES BUILD_RPATH "${ONNXRUNTIME_LIB_DIR}")

install(TARGETS perception_node
  DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
