#!/usr/bin/env python3
"""Publish the robot_description parameter to the /robot_description topic for RViz2 and other consumers."""
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from std_msgs.msg import String


def main(args=None):
    rclpy.init(args=args)
    node = Node('robot_description_publisher')

    node.declare_parameter('robot_description', '')
    robot_description = node.get_parameter('robot_description').get_parameter_value().string_value

    # TRANSIENT_LOCAL + RELIABLE: similar to ROS1 latched topics so late-joining RViz2 subscribers receive the message
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
    pub = node.create_publisher(String, '/robot_description', qos)

    # Republish periodically so subscribers connecting later can also receive the description
    def timer_cb():
        pub.publish(String(data=robot_description))

    timer = node.create_timer(1.0, timer_cb)
    timer_cb()  # Publish immediately once

    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
