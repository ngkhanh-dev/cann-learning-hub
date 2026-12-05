#!/usr/bin/env python3
# ROS2 save map: invoke map_saver_cli from nav2_map_server
# During mapping, /map is published by slam_toolbox; ensure the mapping node is running before saving.

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    map_name = LaunchConfiguration('map_name', default='map')
    # Default save path (can be overridden with an absolute path without file extension)
    map_path = LaunchConfiguration('map_path', default='/tmp/crobot_map')

    # map_saver_cli from nav2_map_server: saves from the /map topic and must be run while SLAM is active
    # -f output path (without extension), -t map topic (slam_toolbox publishes /map)
    save_cmd = ExecuteProcess(
        cmd=['ros2', 'run', 'nav2_map_server', 'map_saver_cli', '-f', map_path, '-t', 'map'],
        shell=False,
        output='screen',
    )

    return LaunchDescription([
        DeclareLaunchArgument('map_name', default_value='map', description='Map name (legacy parameter, kept for compatibility)'),
        DeclareLaunchArgument('map_path', default_value='/tmp/crobot_map',
                             description='Save path (without .pgm/.yaml), e.g., /tmp/crobot_map or /home/xxx/maps/my_map'),
        save_cmd,
    ])
