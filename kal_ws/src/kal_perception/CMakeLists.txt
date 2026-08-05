cmake_minimum_required(VERSION 3.8)
project(kal_perception)

if(NOT CMAKE_CXX_STANDARD)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

if(CMAKE_COMPILER_IS_GNUXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

###################
## Find packages ##
###################

find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(OpenCV REQUIRED)

set(KAL_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
set(ONNXRUNTIME_INCLUDE_DIR
    "${KAL_ROOT}/third_party/onnxruntime/include")
set(ONNXRUNTIME_LIB_DIR
    "${KAL_ROOT}/third_party/YOLOP/.venv/lib/python3.12/site-packages/onnxruntime/capi")
set(ONNXRUNTIME_LIB
    "${ONNXRUNTIME_LIB_DIR}/libonnxruntime.so.1.26.0")

############################
## Read source code files ##
############################

set(PROJECT_SOURCE_FILES_SRC
    src/lane_detector.cpp
    src/obj_detector.cpp)

add_library(${PROJECT_NAME} SHARED
            ${PROJECT_SOURCE_FILES_SRC})

target_include_directories(${PROJECT_NAME}
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>)

target_include_directories(${PROJECT_NAME}
    PUBLIC
        $<BUILD_INTERFACE:${ONNXRUNTIME_INCLUDE_DIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include/${PROJECT_NAME}/internal)

target_link_libraries(${PROJECT_NAME}
    PUBLIC ${OpenCV_LIBS} ament_index_cpp::ament_index_cpp
    PRIVATE ${ONNXRUNTIME_LIB})
set_target_properties(${PROJECT_NAME} PROPERTIES
    BUILD_RPATH "${ONNXRUNTIME_LIB_DIR}")

add_executable(lane_detector_demo
    src/lane_detector.cpp)
target_compile_definitions(lane_detector_demo PRIVATE LANE_DETECTOR_DEMO)
target_include_directories(lane_detector_demo PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${ONNXRUNTIME_INCLUDE_DIR})
target_link_libraries(lane_detector_demo PRIVATE
    ${OpenCV_LIBS}
    ${ONNXRUNTIME_LIB}
    ament_index_cpp::ament_index_cpp)
set_target_properties(lane_detector_demo PROPERTIES
    BUILD_RPATH "${ONNXRUNTIME_LIB_DIR}")

add_executable(obj_detector_demo
    src/obj_detector.cpp)
target_compile_definitions(obj_detector_demo PRIVATE OBJ_DETECTOR_DEMO)
target_include_directories(obj_detector_demo PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${ONNXRUNTIME_INCLUDE_DIR})
target_link_libraries(obj_detector_demo PRIVATE
    ${OpenCV_LIBS}
    ${ONNXRUNTIME_LIB}
    ament_index_cpp::ament_index_cpp)
set_target_properties(obj_detector_demo PROPERTIES
    BUILD_RPATH "${ONNXRUNTIME_LIB_DIR}")

###########
## Exporting ##
###########

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_include_directories(include)
ament_export_dependencies(OpenCV ament_index_cpp)

#############
## Install ##
#############

install(TARGETS ${PROJECT_NAME}
    EXPORT export_${PROJECT_NAME}
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin)

install(TARGETS lane_detector_demo
    RUNTIME DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY include/ DESTINATION include)

install(FILES
    src/kal_cones_yolov8n.onnx
    src/yolop-320-320.onnx
  DESTINATION share/${PROJECT_NAME})


#############
## Testing ##
#############

ament_package()
