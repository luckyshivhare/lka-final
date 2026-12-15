"""Start the LKA perception chain for IPG CarMaker with one command.

    ros2 launch a_bringup sim_lane.launch.py
    ros2 launch a_bringup sim_lane.launch.py gamma:=3.0      (use a decimal number)

Starts: carmaker_bridge_node (camera -> /camera/camera_frame_raw)
        lane_detection_node  (LKA-OD model -> /perception/lane_detection, lane_overlay)
CarMaker must already be running (TestRun started, IPGMovie open).
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    gamma = LaunchConfiguration('gamma')
    weights = LaunchConfiguration('weights')
    return LaunchDescription([
        DeclareLaunchArgument('gamma', default_value='4.0',
                              description='Brightening of the dark CarMaker image (decimal)'),
        DeclareLaunchArgument('weights', default_value='runs/multi/bdd_laptop/weights/best.pt',
                              description='LKA-OD weights, relative to the LKA-OD repo'),
        Node(package='a_hardware', executable='carmaker_bridge_node',
             name='carmaker_bridge_node', output='screen',
             parameters=[{'gamma': gamma}]),
        Node(package='a_perception', executable='lane_detection_node',
             name='lane_detection_node', output='screen',
             parameters=[{'weights': weights}]),
    ])
