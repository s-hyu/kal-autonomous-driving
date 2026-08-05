import os
import pytest
import rclpy

from launch import LaunchDescription
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode

import launch_testing
from launch_testing.actions import ReadyToTest

from ament_index_python.packages import get_package_share_directory


def generate_test_description():
    pkg_share = get_package_share_directory('kal_trajectory_planner_ros_tool')
    params_file = os.path.join(pkg_share, 'test', 'trajectory_planner_test_parameters.yaml')

    container = ComposableNodeContainer(
        name='kal_planner_test_container',
        namespace='',
        package='rclcpp_components',
        executable='component_container_mt',
        composable_node_descriptions=[
            ComposableNode(
                package='kal_trajectory_planner_ros_tool',
                plugin='kal_trajectory_planner_ros_tool::TrajectoryPlannerNode',
                name='planning',
                parameters=[params_file],
                remappings=[
                    ('input_path', '/rostest/path'),
                    ('planned_trajectory', '/rostest/trajectory'),
                ],
            ),
        ],
        output='screen',
    )

    static_tf = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='static_tf_map_base_link',
        arguments=['0', '0', '0', '0', '0', '0', 'map', 'base_link'],
    )

    ld = LaunchDescription([
        container,
        static_tf,
        ReadyToTest(),
    ])

    # Second element is a dict of things you might want to share with tests.
    # We don't need to share anything, so return {}.
    return ld, {}


@pytest.mark.launch_test
def test_trajectory_planner_node_publishes_trajectory(proc_output):
    rclpy.init()

    from nav_msgs.msg import Path
    from geometry_msgs.msg import PoseStamped

    node = rclpy.create_node('trajectory_planner_test_client')

    received_trajectory = []

    def traj_callback(msg):
        received_trajectory.append(msg)

    traj_sub = node.create_subscription(
        Path, '/rostest/trajectory', traj_callback, 10)

    path_pub = node.create_publisher(Path, '/rostest/path', 10)

    # Build a simple straight line path in frame 'map'
    path_msg = Path()
    path_msg.header.frame_id = 'map'
    for i in range(10):
        ps = PoseStamped()
        ps.header.frame_id = 'map'
        ps.pose.position.x = float(i)
        ps.pose.position.y = 0.0
        ps.pose.orientation.w = 1.0
        path_msg.poses.append(ps)

    # Give some time for node & subscriptions to be constructed
    rclpy.spin_once(node, timeout_sec=1.0)
    path_pub.publish(path_msg)

    # Wait up to a few seconds for a trajectory to be published
    timeout = 5.0
    dt = 0.1
    elapsed = 0.0
    while not received_trajectory and elapsed < timeout:
        rclpy.spin_once(node, timeout_sec=dt)
        elapsed += dt

    node.destroy_subscription(traj_sub)
    node.destroy_publisher(path_pub)
    rclpy.shutdown()

    assert received_trajectory, "No trajectory received from planner node"

    traj = received_trajectory[0]
    # Check that the node honors trajectory_num_of_points = 50
    assert len(traj.poses) == 50, f"Expected 50 trajectory points, got {len(traj.poses)}"
