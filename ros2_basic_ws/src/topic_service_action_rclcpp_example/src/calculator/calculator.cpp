#include "calculator/calculator.hpp"

#include <functional>
#include <sstream>

using std::placeholders::_1;
using std::placeholders::_2;

Calculator::Calculator(const rclcpp::NodeOptions & options)
: Node("calculator", options)
{
  RCLCPP_INFO(this->get_logger(), "Calculator node started.");

  this->declare_parameter<int>("qos_depth", 10);
  int qos_depth = this->get_parameter("qos_depth").as_int();

  auto qos = rclcpp::QoS(rclcpp::KeepLast(qos_depth))
    .reliable()
    .durability_volatile();

  // 1. Topic Subscriber: arithmetic_argument
  arg_sub_ = this->create_subscription<ArithmeticArgument>(
    "arithmetic_argument",
    qos,
    [this](const ArithmeticArgument::SharedPtr msg) {
      val_a_ = msg->argument_a;
      val_b_ = msg->argument_b;
      RCLCPP_INFO(
        this->get_logger(),
        "[Topic] stamp=(%d.%u) a=%.2f, b=%.2f",
        msg->stamp.sec, msg->stamp.nanosec, val_a_, val_b_);
    });

  // 2. Service Server: arithmetic_operator
  op_srv_ = this->create_service<ArithmeticOperator>(
    "arithmetic_operator",
    [this](
      const std::shared_ptr<ArithmeticOperator::Request> req,
      std::shared_ptr<ArithmeticOperator::Response> res) {
      current_op_ = req->arithmetic_operator;
      last_result_ = this->compute(val_a_, val_b_, current_op_);
      res->arithmetic_result = last_result_;

      if (current_op_ >= 1 && current_op_ <= 4) {
        std::ostringstream oss;
        oss << val_a_ << " " << op_symbols_[current_op_ - 1] << " "
            << val_b_ << " = " << last_result_;
        last_formula_ = oss.str();
        RCLCPP_INFO(this->get_logger(), "[Service] %s", last_formula_.c_str());
      }
    });

  // 3. Action Server: arithmetic_checker
  checker_action_srv_ = rclcpp_action::create_server<ArithmeticChecker>(
    this,
    "arithmetic_checker",
    std::bind(&Calculator::on_goal, this, _1, _2),
    std::bind(&Calculator::on_cancel, this, _1),
    std::bind(&Calculator::on_accepted, this, _1));
}

float Calculator::compute(float a, float b, int8_t op_code)
{
  using Req = ArithmeticOperator::Request;

  switch (op_code) {
    case Req::PLUS:
      return a + b;
    case Req::MINUS:
      return a - b;
    case Req::MULTIPLY:
      return a * b;
    case Req::DIVISION:
      if (b == 0.0f) {
        RCLCPP_ERROR(this->get_logger(), "Division by zero detected.");
        return 0.0f;
      }
      return a / b;
    default:
      RCLCPP_ERROR(this->get_logger(), "Invalid operator code: %d", op_code);
      return 0.0f;
  }
}

rclcpp_action::GoalResponse Calculator::on_goal(
  const rclcpp_action::GoalUUID & uuid,
  std::shared_ptr<const ArithmeticChecker::Goal> goal)
{
  (void)uuid;
  RCLCPP_INFO(this->get_logger(), "[Action] Goal received: %.2f", goal->goal_sum);
  return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
}

rclcpp_action::CancelResponse Calculator::on_cancel(
  const std::shared_ptr<GoalHandleChecker> goal_handle)
{
  (void)goal_handle;
  RCLCPP_INFO(this->get_logger(), "[Action] Cancel request accepted.");
  return rclcpp_action::CancelResponse::ACCEPT;
}

void Calculator::on_accepted(const std::shared_ptr<GoalHandleChecker> goal_handle)
{
  RCLCPP_INFO(this->get_logger(), "[Action] Executing arithmetic_checker...");
  rclcpp::Rate rate(1.0);

  auto feedback = std::make_shared<ArithmeticChecker::Feedback>();
  float total_sum = 0.0f;
  const float goal_sum = goal_handle->get_goal()->goal_sum;

  while (total_sum < goal_sum && rclcpp::ok()) {
    if (last_formula_.empty()) {
      RCLCPP_WARN(this->get_logger(), "Formula is empty. Call operator service first.");
      break;
    }

    total_sum += last_result_;
    feedback->formula.push_back(last_formula_);

    RCLCPP_INFO(this->get_logger(), "[Action] Feedback (sum=%.2f):", total_sum);
    for (const auto & item : feedback->formula) {
      RCLCPP_INFO(this->get_logger(), "\t%s", item.c_str());
    }

    goal_handle->publish_feedback(feedback);
    rate.sleep();
  }

  if (rclcpp::ok()) {
    auto result = std::make_shared<ArithmeticChecker::Result>();
    result->all_formula = feedback->formula;
    result->total_sum = total_sum;
    goal_handle->succeed(result);
    RCLCPP_INFO(this->get_logger(), "[Action] Goal succeeded. Total: %.2f", total_sum);
  }
}
