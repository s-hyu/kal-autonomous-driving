cmake_minimum_required(VERSION 3.8)
project(kal)

find_package(ament_cmake REQUIRED)

# Install launch, config, res, rviz folders
install(DIRECTORY
  launch 
  res
  rviz
  DESTINATION share/${PROJECT_NAME}
)

ament_package()

