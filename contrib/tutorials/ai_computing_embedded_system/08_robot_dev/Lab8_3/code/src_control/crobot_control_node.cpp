#include <memory>
#include "rclcpp/rclcpp.hpp"
#include "rclcpp/executors.hpp"
#include "crobot_control/crobot_control.hpp"
#include "crobot_control/crobot_controller_callbacks.hpp"

int main(int argc, char* argv[]) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("crobot_control");
  crobot_ros::Crobot_Control_Callbacks callbacks(node);
  crobot_ros::Crobot_Control crobot_control(node, callbacks);

  if (!crobot_control.start()) {
    RCLCPP_ERROR(node->get_logger(), "Failed to start crobot control");
    rclcpp::shutdown();
    return -1;
  }

  // Multi-threaded executor: run timers and cmd_vel subscription concurrently so timers do not starve cmd_vel callbacks
  // Explicitly specify thread count (0 = CPU core count, which may still be insufficient) to ensure enough threads for cmd_vel
  const size_t kExecutorThreads = 8;
  rclcpp::executors::MultiThreadedExecutor executor(
      rclcpp::ExecutorOptions(), kExecutorThreads);
  executor.add_node(node);
  RCLCPP_INFO(node->get_logger(), "MultiThreadedExecutor started with %zu threads",
              executor.get_number_of_threads());
  executor.spin();
  rclcpp::shutdown();
  return 0;
}
