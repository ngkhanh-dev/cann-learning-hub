#!/usr/bin/env python3
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _launch_nodes(context):
    pkg_dir = get_package_share_directory('crobot_description')
    robot_model = context.perform_substitution(LaunchConfiguration('robot_model', default='edu_robot'))
    urdf_path = os.path.join(pkg_dir, 'urdf', robot_model + '.urdf')
    with open(urdf_path) as f:
        robot_description = f.read()

    return [
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            parameters=[{'robot_description': robot_description}],
        ),
        # Publish robot_description to the /robot_description topic so RViz2 RobotModel can retrieve it from either the topic or parameter
        Node(
            package='crobot_description',
            executable='robot_description_publisher.py',
            name='robot_description_publisher',
            parameters=[{'robot_description': robot_description}],
        ),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('robot_model', default_value='edu_robot', description='URDF name without .urdf'),
        OpaqueFunction(function=_launch_nodes),
    ])
