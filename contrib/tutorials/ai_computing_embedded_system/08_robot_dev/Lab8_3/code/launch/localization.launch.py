#!/usr/bin/env python3
# Corresponds to ROS1: Map server + AMCL section in navigation.launch
#   map_server + include/amcl.launch (i.e., amcl node + parameters)
# Used for localization-only mode: loads the map and runs AMCL without starting the planner.

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _launch_localization(context):
    pkg_dir = get_package_share_directory('crobot_navigation')
    map_name = context.perform_substitution(LaunchConfiguration('map_name', default='map'))
    map_path = os.path.join(pkg_dir, 'maps', map_name + '.yaml')
    amcl_params = os.path.join(pkg_dir, 'params', 'amcl', 'amcl_nav2_params.yaml')

    map_server_node = Node(
        package='nav2_map_server',
        executable='map_server',
        name='map_server',
        parameters=[{'yaml_filename': map_path}],
        output='screen',
    )

    amcl_node = Node(
        package='nav2_amcl',
        executable='amcl',
        name='amcl',
        output='screen',
        parameters=[amcl_params],
    )

    lifecycle_manager = Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager_localization',
        output='screen',
        parameters=[{'node_names': ['map_server', 'amcl'], 'autostart': True}],
    )

    return [map_server_node, amcl_node, lifecycle_manager]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('map_name', default_value='map',
                             description='Map name (without .yaml), corresponding to maps/<map_name>.yaml'),
        OpaqueFunction(function=_launch_localization),
    ])

