#pragma once

#include <memory>
#include <string>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "rclcpp_action/rclcpp_action.hpp"

#include "msg_srv_action_interface_example/msg/arithmetic_argument.hpp"
#include "msg_srv_action_interface_example/srv/arithmetic_operator.hpp"
#include "msg_srv_action_interface_example/action/arithmetic_checker.hpp"

class Calculator : public rclcpp::Node
{
public:
  using ArithmeticArgument = msg_srv_action_interface_example::msg::ArithmeticArgument;
  using ArithmeticOperator = msg_srv_action_interface_example::srv::ArithmeticOperator;
  using ArithmeticChecker = msg_srv_action_interface_example::action::ArithmeticChecker;
  using GoalHandleChecker = rclcpp_action::ServerGoalHandle<ArithmeticChecker>;

  explicit Calculator(const rclcpp::NodeOptions & options = rclcpp::NodeOptions());
  ~Calculator() override = default;

private:
  float compute(float a, float b, int8_t op_code);

  rclcpp_action::GoalResponse on_goal(
    const rclcpp_action::GoalUUID & uuid,
    std::shared_ptr<const ArithmeticChecker::Goal> goal);

  rclcpp_action::CancelResponse on_cancel(
    const std::shared_ptr<GoalHandleChecker> goal_handle);

  void on_accepted(const std::shared_ptr<GoalHandleChecker> goal_handle);

  rclcpp::Subscription<ArithmeticArgument>::SharedPtr arg_sub_;
  rclcpp::Service<ArithmeticOperator>::SharedPtr op_srv_;
  rclcpp_action::Server<ArithmeticChecker>::SharedPtr checker_action_srv_;

  float val_a_{0.0f};
  float val_b_{0.0f};
  int8_t current_op_{0};
  float last_result_{0.0f};
  std::string last_formula_;
  std::vector<std::string> op_symbols_{"+", "-", "*", "/"};
};
