#include <algorithm>
#include <cmath>
#include <mutex>
#include <string>
#include <vector>

#include "controller_interface/controller_interface.hpp"
#include "geometry_msgs/msg/wrench_stamped.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_lifecycle/state.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_msgs/msg/empty.hpp"
#include "std_msgs/msg/float64.hpp"
#include "trajectory_msgs/msg/joint_trajectory.hpp"

namespace welding_ctrl
{

struct Waypoint
{
  double time_sec;
  std::vector<double> positions;
};

class ForceLimitController : public controller_interface::ControllerInterface
{
public:
  ForceLimitController() : controller_interface::ControllerInterface() {}

  controller_interface::CallbackReturn on_init() override
  {
    try {
      auto_declare<std::vector<std::string>>("joints", {});
      auto_declare<std::vector<double>>("initial_positions", {});
      auto_declare<std::string>("spring_joint", "");
      auto_declare<std::string>("ft_topic", "");
      auto_declare<double>("target_force", 10.0);
      auto_declare<double>("spring_k", 150.0);
      auto_declare<double>("spring_d", 4.0);
      auto_declare<double>("force_ramp_rate", 25.0);
      auto_declare<double>("force_kp", 0.35);
      auto_declare<double>("force_ki", 2.5);
      auto_declare<double>("min_spring_effort", -5.0);
      auto_declare<double>("max_spring_effort", 20.0);
      auto_declare<double>("spring_contact_limit", 0.010);
      auto_declare<int>("pub_divider", 2);
    } catch (const std::exception & e) {
      RCLCPP_ERROR(get_node()->get_logger(), "on_init 예외: %s", e.what());
      return controller_interface::CallbackReturn::ERROR;
    }
    return controller_interface::CallbackReturn::SUCCESS;
  }

  controller_interface::InterfaceConfiguration state_interface_configuration() const override
  {
    std::vector<std::string> names;
    names.reserve(joints_.size() * 2 + 2);
    for (const auto & j : joints_) {
      names.push_back(j + "/position");
      names.push_back(j + "/velocity");
    }
    if (!spring_joint_.empty()) {
      names.push_back(spring_joint_ + "/position");
      names.push_back(spring_joint_ + "/velocity");
    }
    return {controller_interface::interface_configuration_type::INDIVIDUAL, names};
  }

  controller_interface::InterfaceConfiguration command_interface_configuration() const override
  {
    std::vector<std::string> names;
    names.reserve(joints_.size() + 1);
    for (const auto & j : joints_) {
      names.push_back(j + "/position");
    }
    if (!spring_joint_.empty()) {
      names.push_back(spring_joint_ + "/effort");
    }
    return {controller_interface::interface_configuration_type::INDIVIDUAL, names};
  }

  controller_interface::CallbackReturn on_configure(
    const rclcpp_lifecycle::State & /*previous_state*/) override
  {
    joints_ = get_node()->get_parameter("joints").as_string_array();
    if (joints_.empty()) {
      RCLCPP_ERROR(get_node()->get_logger(), "'joints' 파라미터가 비어 있습니다.");
      return controller_interface::CallbackReturn::ERROR;
    }
    n_ = joints_.size();

    init_pos_ = get_node()->get_parameter("initial_positions").as_double_array();
    spring_joint_ = get_node()->get_parameter("spring_joint").as_string();
    ft_topic_ = get_node()->get_parameter("ft_topic").as_string();
    target_force_ = get_node()->get_parameter("target_force").as_double();
    spring_k_ = get_node()->get_parameter("spring_k").as_double();
    spring_d_ = get_node()->get_parameter("spring_d").as_double();
    force_ramp_rate_ = get_node()->get_parameter("force_ramp_rate").as_double();
    force_kp_ = get_node()->get_parameter("force_kp").as_double();
    force_ki_ = get_node()->get_parameter("force_ki").as_double();
    min_spring_effort_ = get_node()->get_parameter("min_spring_effort").as_double();
    max_spring_effort_ = get_node()->get_parameter("max_spring_effort").as_double();
    spring_contact_limit_ = get_node()->get_parameter("spring_contact_limit").as_double();
    pub_divider_ = std::max(1, static_cast<int>(get_node()->get_parameter("pub_divider").as_int()));

    traj_sub_ = get_node()->create_subscription<trajectory_msgs::msg::JointTrajectory>(
      "~/joint_trajectory", 10,
      std::bind(&ForceLimitController::trajectory_cb, this, std::placeholders::_1));

    enable_sub_ = get_node()->create_subscription<std_msgs::msg::Bool>(
      "~/force_control_enable", 10,
      [this](const std_msgs::msg::Bool::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(ft_mutex_);
        force_ctrl_enabled_ = msg->data;
        if (!force_ctrl_enabled_) {
          f_ramp_ = 0.0;
          f_trim_ = 0.0;
        }
      });

    tare_sub_ = get_node()->create_subscription<std_msgs::msg::Empty>(
      "~/tare", 10,
      [this](const std_msgs::msg::Empty::SharedPtr /*msg*/) {
        std::lock_guard<std::mutex> lock(ft_mutex_);
        if (ft_received_) {
          tare_fx_ = smooth_fx_;
          tare_fy_ = smooth_fy_;
          tare_fz_ = smooth_fz_;
          has_tare_ = true;
          filtered_force_ = 0.0;
          RCLCPP_INFO(
            get_node()->get_logger(),
            "F/T 센서 영점(Tare) 완료: (%.2f, %.2f, %.2f) N",
            tare_fx_, tare_fy_, tare_fz_);
        }
      });

    if (!ft_topic_.empty()) {
      ft_sub_ = get_node()->create_subscription<geometry_msgs::msg::WrenchStamped>(
        ft_topic_, 10,
        [this](const geometry_msgs::msg::WrenchStamped::SharedPtr msg) {
          const auto & f = msg->wrench.force;
          std::lock_guard<std::mutex> lock(ft_mutex_);
          if (!ft_received_) {
            smooth_fx_ = f.x;
            smooth_fy_ = f.y;
            smooth_fz_ = f.z;
            ft_received_ = true;
          } else {
            smooth_fx_ = 0.75 * smooth_fx_ + 0.25 * f.x;
            smooth_fy_ = 0.75 * smooth_fy_ + 0.25 * f.y;
            smooth_fz_ = 0.75 * smooth_fz_ + 0.25 * f.z;
          }
          const double dfx = has_tare_ ? (f.x - tare_fx_) : f.x;
          const double dfy = has_tare_ ? (f.y - tare_fy_) : f.y;
          const double dfz = has_tare_ ? (f.z - tare_fz_) : f.z;
          const double mag = std::sqrt(dfx * dfx + dfy * dfy + dfz * dfz);
          filtered_force_ = 0.65 * filtered_force_ + 0.35 * mag;
        });
    }

    force_pub_ = get_node()->create_publisher<std_msgs::msg::Float64>("~/contact_force", 10);
    spring_pos_pub_ = get_node()->create_publisher<std_msgs::msg::Float64>("~/spring_pos_mm", 10);

    last_q_.assign(n_, 0.0);
    hold_q_.assign(n_, 0.0);

    RCLCPP_INFO(
      get_node()->get_logger(),
      "ForceLimitController 설정 완료 (관절 %zu개, 스프링: '%s', 목표 힘: %.1f N)",
      n_, spring_joint_.c_str(), target_force_);
    return controller_interface::CallbackReturn::SUCCESS;
  }

  controller_interface::CallbackReturn on_activate(
    const rclcpp_lifecycle::State & /*previous_state*/) override
  {
    pos_idx_.assign(n_, -1);
    cmd_idx_.assign(n_, -1);
    sp_pos_idx_ = -1;
    sp_vel_idx_ = -1;
    sp_cmd_idx_ = -1;

    for (size_t i = 0; i < state_interfaces_.size(); ++i) {
      const auto & si = state_interfaces_[i];
      for (size_t j = 0; j < n_; ++j) {
        if (si.get_prefix_name() == joints_[j] && si.get_interface_name() == "position") {
          pos_idx_[j] = static_cast<int>(i);
        }
      }
      if (!spring_joint_.empty() && si.get_prefix_name() == spring_joint_) {
        if (si.get_interface_name() == "position") {
          sp_pos_idx_ = static_cast<int>(i);
        } else if (si.get_interface_name() == "velocity") {
          sp_vel_idx_ = static_cast<int>(i);
        }
      }
    }

    for (size_t i = 0; i < command_interfaces_.size(); ++i) {
      const auto & ci = command_interfaces_[i];
      for (size_t j = 0; j < n_; ++j) {
        if (ci.get_prefix_name() == joints_[j] && ci.get_interface_name() == "position") {
          cmd_idx_[j] = static_cast<int>(i);
        }
      }
      if (!spring_joint_.empty() && ci.get_prefix_name() == spring_joint_ &&
          ci.get_interface_name() == "effort")
      {
        sp_cmd_idx_ = static_cast<int>(i);
      }
    }

    for (size_t j = 0; j < n_; ++j) {
      if (pos_idx_[j] < 0 || cmd_idx_[j] < 0) {
        RCLCPP_ERROR(
          get_node()->get_logger(),
          "관절 '%s' 인터페이스를 찾지 못했습니다.", joints_[j].c_str());
        return controller_interface::CallbackReturn::ERROR;
      }
      last_q_[j] = state_interfaces_[pos_idx_[j]].get_optional().value_or(0.0);
      hold_q_[j] = last_q_[j];
      [[maybe_unused]] const bool ok = command_interfaces_[cmd_idx_[j]].set_value(last_q_[j]);
    }

    if (!spring_joint_.empty()) {
      if (sp_pos_idx_ < 0 || sp_vel_idx_ < 0 || sp_cmd_idx_ < 0) {
        RCLCPP_ERROR(
          get_node()->get_logger(),
          "스프링 관절 '%s' 인터페이스를 찾지 못했습니다.", spring_joint_.c_str());
        return controller_interface::CallbackReturn::ERROR;
      }
      [[maybe_unused]] const bool ok = command_interfaces_[sp_cmd_idx_].set_value(0.0);
    }

    std::lock_guard<std::mutex> lock(traj_mutex_);
    waypoints_.clear();
    if (init_pos_.size() == n_) {
      waypoints_.push_back({0.0, last_q_});
      waypoints_.push_back({1.0, init_pos_});
      traj_elapsed_ = 0.0;
      has_traj_ = true;
    } else {
      has_traj_ = false;
    }

    std::lock_guard<std::mutex> ft_lock(ft_mutex_);
    f_ramp_ = 0.0;
    f_trim_ = 0.0;
    force_ctrl_enabled_ = false;
    has_tare_ = false;
    ft_received_ = false;
    filtered_force_ = 0.0;
    tick_count_ = 0;
    return controller_interface::CallbackReturn::SUCCESS;
  }

  controller_interface::CallbackReturn on_deactivate(
    const rclcpp_lifecycle::State & /*previous_state*/) override
  {
    if (sp_cmd_idx_ >= 0) {
      [[maybe_unused]] const bool ok = command_interfaces_[sp_cmd_idx_].set_value(0.0);
    }
    return controller_interface::CallbackReturn::SUCCESS;
  }

  controller_interface::return_type update(
    const rclcpp::Time & /*time*/, const rclcpp::Duration & period) override
  {
    double dt = period.seconds();
    if (dt <= 0.0 || dt > 0.1) {
      dt = 0.01;
    }

    // 1. 로봇 7축: 정밀 위치 궤적 추종
    std::vector<double> q_cur(n_);
    for (size_t i = 0; i < n_; ++i) {
      q_cur[i] = state_interfaces_[pos_idx_[i]].get_optional().value_or(0.0);
    }

    std::vector<double> q_ref = hold_q_;
    if (std::unique_lock<std::mutex> lock(traj_mutex_, std::try_to_lock); lock.owns_lock()) {
      last_q_ = q_cur;
      if (has_traj_ && waypoints_.size() >= 2) {
        traj_elapsed_ += dt;
        if (traj_elapsed_ >= waypoints_.back().time_sec) {
          hold_q_ = waypoints_.back().positions;
          q_ref = hold_q_;
          has_traj_ = false;
        } else {
          size_t k = 0;
          while (k + 1 < waypoints_.size() - 1 && waypoints_[k + 1].time_sec <= traj_elapsed_) {
            ++k;
          }
          const double t0 = waypoints_[k].time_sec;
          const double t1 = waypoints_[k + 1].time_sec;
          const double alpha = std::clamp((traj_elapsed_ - t0) / std::max(1e-4, t1 - t0), 0.0, 1.0);
          const double s = (waypoints_.size() == 2) ? 0.5 * (1.0 - std::cos(M_PI * alpha)) : alpha;
          for (size_t i = 0; i < n_; ++i) {
            q_ref[i] = waypoints_[k].positions[i] +
                       s * (waypoints_[k + 1].positions[i] - waypoints_[k].positions[i]);
          }
          hold_q_ = q_ref;
        }
      }
    }

    for (size_t i = 0; i < n_; ++i) {
      [[maybe_unused]] const bool ok = command_interfaces_[cmd_idx_[i]].set_value(q_ref[i]);
    }

    // 2. 토치 스프링 축: 울퉁불퉁한 비드 표면 위에서 ~10N 접촉력 유지 (PI + 피드포워드 + 댐핑)
    double cur_force = 0.0;
    bool fc_on = false;
    if (std::unique_lock<std::mutex> lock(ft_mutex_, std::try_to_lock); lock.owns_lock()) {
      cur_force = filtered_force_;
      fc_on = force_ctrl_enabled_;
    }

    double q_s = 0.0;
    if (sp_cmd_idx_ >= 0) {
      q_s = state_interfaces_[sp_pos_idx_].get_optional().value_or(0.0);
      const double qd_s = state_interfaces_[sp_vel_idx_].get_optional().value_or(0.0);
      double tau_s = 0.0;

      if (fc_on) {
        if (f_ramp_ < target_force_) {
          f_ramp_ = std::min(target_force_, f_ramp_ + force_ramp_rate_ * dt);
        } else if (f_ramp_ > target_force_) {
          f_ramp_ = std::max(target_force_, f_ramp_ - force_ramp_rate_ * dt);
        }

        double p_term = 0.0;
        // 램프업 완료 후 접촉 범위(q_s < spring_contact_limit_)일 때만 F/T 피드백 보정
        if (std::abs(f_ramp_ - target_force_) < 0.1 && q_s < spring_contact_limit_) {
          const double f_err = target_force_ - cur_force;
          p_term = force_kp_ * f_err;
          f_trim_ = std::clamp(f_trim_ + force_ki_ * f_err * dt, -6.0, 8.0);
        }
        tau_s = std::clamp(
          f_ramp_ + f_trim_ + p_term - spring_d_ * qd_s,
          min_spring_effort_, max_spring_effort_);
      } else {
        // 비용접 구간: 부드러운 스프링으로 원점(0) 유지 (초기 접촉 충격 방지)
        tau_s = std::clamp(
          -spring_k_ * q_s - spring_d_ * qd_s,
          min_spring_effort_, max_spring_effort_);
      }

      [[maybe_unused]] const bool ok = command_interfaces_[sp_cmd_idx_].set_value(tau_s);
    }

    if (++tick_count_ >= pub_divider_) {
      tick_count_ = 0;
      std_msgs::msg::Float64 f_msg;
      f_msg.data = cur_force;
      force_pub_->publish(f_msg);

      if (sp_cmd_idx_ >= 0) {
        std_msgs::msg::Float64 s_msg;
        s_msg.data = q_s * 1000.0;
        spring_pos_pub_->publish(s_msg);
      }
    }

    return controller_interface::return_type::OK;
  }

private:
  void trajectory_cb(const trajectory_msgs::msg::JointTrajectory::SharedPtr msg)
  {
    if (msg->points.empty()) {
      return;
    }
    std::vector<int> map_idx(n_, -1);
    for (size_t i = 0; i < n_; ++i) {
      for (size_t m = 0; m < msg->joint_names.size(); ++m) {
        if (msg->joint_names[m] == joints_[i]) {
          map_idx[i] = static_cast<int>(m);
          break;
        }
      }
      if (map_idx[i] < 0) {
        return;
      }
    }

    std::lock_guard<std::mutex> lock(traj_mutex_);
    waypoints_.clear();
    waypoints_.push_back({0.0, last_q_});
    for (const auto & pt : msg->points) {
      if (pt.positions.size() < msg->joint_names.size()) {
        continue;
      }
      double t = static_cast<double>(pt.time_from_start.sec) +
                 static_cast<double>(pt.time_from_start.nanosec) * 1e-9;
      if (t <= waypoints_.back().time_sec) {
        t = waypoints_.back().time_sec + 0.05;
      }
      std::vector<double> pos(n_, 0.0);
      for (size_t i = 0; i < n_; ++i) {
        pos[i] = pt.positions[map_idx[i]];
      }
      waypoints_.push_back({t, pos});
    }
    if (waypoints_.size() >= 2) {
      traj_elapsed_ = 0.0;
      has_traj_ = true;
    }
  }

  size_t n_{0};
  std::vector<std::string> joints_;
  std::string spring_joint_, ft_topic_;
  std::vector<double> init_pos_;
  double target_force_{10.0}, spring_k_{150.0}, spring_d_{4.0};
  double force_ramp_rate_{25.0}, force_kp_{0.35}, force_ki_{2.5};
  double min_spring_effort_{-5.0}, max_spring_effort_{20.0};
  double spring_contact_limit_{0.010};

  std::vector<int> pos_idx_, cmd_idx_;
  int sp_pos_idx_{-1}, sp_vel_idx_{-1}, sp_cmd_idx_{-1};
  std::vector<double> last_q_, hold_q_;

  std::mutex traj_mutex_;
  std::vector<Waypoint> waypoints_;
  double traj_elapsed_{0.0};
  bool has_traj_{false};

  std::mutex ft_mutex_;
  bool ft_received_{false}, has_tare_{false};
  double smooth_fx_{0.0}, smooth_fy_{0.0}, smooth_fz_{0.0};
  double tare_fx_{0.0}, tare_fy_{0.0}, tare_fz_{0.0};
  double filtered_force_{0.0};
  bool force_ctrl_enabled_{false};
  double f_ramp_{0.0}, f_trim_{0.0};

  int pub_divider_{2}, tick_count_{0};
  rclcpp::Subscription<trajectory_msgs::msg::JointTrajectory>::SharedPtr traj_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr enable_sub_;
  rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr tare_sub_;
  rclcpp::Subscription<geometry_msgs::msg::WrenchStamped>::SharedPtr ft_sub_;
  rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr force_pub_;
  rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr spring_pos_pub_;
};

}  // namespace welding_ctrl

#include "pluginlib/class_list_macros.hpp"
PLUGINLIB_EXPORT_CLASS(welding_ctrl::ForceLimitController, controller_interface::ControllerInterface)
