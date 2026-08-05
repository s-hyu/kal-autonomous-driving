std_msgs/Header header

# Lane model
perception_msgs/CubicModel left_boundary
perception_msgs/CubicModel right_boundary
perception_msgs/CubicModel divider
perception_msgs/CubicModel left_lane_center
perception_msgs/CubicModel right_lane_center
int8  current_lane      # 0=left lane, 1=right lane, -1=unknown
bool  lane_skipped

# Object detection
bool object_detection_ran  # true only when detections belong to a new YOLO inference
perception_msgs/Detection[] detections
