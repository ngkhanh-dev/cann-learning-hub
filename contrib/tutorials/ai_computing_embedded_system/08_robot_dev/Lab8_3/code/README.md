# Lab 8.3 Source Code

This directory contains the ROS 2 project for the Orange Pi AI Pro robotics lab. It implements motion control, SLAM mapping, localization, and navigation.

## Subdirectories

### config/ — ROS 2 Parameter Files

| File | Description |
| --- | --- |
| `motor.yaml` | Motor parameters |
| `robot_base_2wd.yaml` | Two-wheel differential-drive base parameters |
| `amcl_params.yaml` | AMCL localization parameters |
| `amcl_nav2_params.yaml` | Nav2 AMCL localization parameters |
| `costmap_common_params.yaml` | Shared costmap parameters |
| `global_costmap_params.yaml` | Global costmap parameters |
| `local_costmap_params.yaml` | Local costmap parameters |
| `nav2_params.yaml` | Nav2 navigation parameters |
| `teb_local_planner_params.yaml` | Timed Elastic Band local planner parameters |
| `mapper_params_online_async.yaml` | Asynchronous online SLAM mapping parameters |

### launch/ — ROS 2 Launch Files

| File | Description |
| --- | --- |
| `crobot.launch.py` | Launches the complete robot system |
| `crobot_control.launch.py` | Launches the robot control node |
| `crobot_description.launch.py` | Launches the robot description |
| `slam_toolbox.launch.py` | Launches SLAM mapping |
| `localization.launch.py` | Launches localization |
| `map_server.launch.py` | Launches the map server |
| `navigation.launch.py` | Launches navigation |
| `save_map.launch.py` | Launches the map-saving task |
| `lslidar_serial.launch.py` | Launches the lidar driver |

### src_control/ — Robot Control Source

| File | Description |
| --- | --- |
| `crobot_control.cpp` / `.hpp` | Main robot control node implementation |
| `controller_core.cpp` / `.h` | Core controller logic |
| `crobot_controller_callbacks.cpp` / `.hpp` | Controller callbacks |
| `crobot_control_node.cpp` | Control node entry point |

### src_lslidar/ — Lidar Driver Source

| File | Description |
| --- | --- |
| `lslidar_driver.cc` | Core lidar driver implementation |
| `lslidar_driver_node.cc` | Lidar driver node entry point |

### urdf/ — Robot Model

| File | Description |
| --- | --- |
| `edu_robot.urdf` | Robot model in URDF |
| `robot_description_publisher.py` | Publishes the robot model description |
