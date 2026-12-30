#!/usr/bin/env python3
"""듀얼 FR3 협동 용접 시퀀스 제어 노드 (마그네틱 이송 -> 2줄 x 24비드 10N 힘 유지 순차 용접 -> 원위치 반납)"""
import os
import threading
import time
import yaml

import rclpy
from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Duration
from rclpy.node import Node
from std_msgs.msg import Bool, Empty, Float64
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
import tf2_ros


R1_JOINTS = [f'r1_fr3_joint{i}' for i in range(1, 8)]
R2_JOINTS = [f'r2_fr3_joint{i}' for i in range(1, 8)]


class DualWeldingRobot(Node):
    def __init__(self):
        super().__init__('welding_robot')

        pkg_share = get_package_share_directory('welding_project')
        with open(os.path.join(pkg_share, 'config', 'welding.yaml'), 'r', encoding='utf-8') as f:
            self.cfg = yaml.safe_load(f)
        with open(os.path.join(pkg_share, 'config', 'welding_motion.yaml'), 'r', encoding='utf-8') as f:
            self.motion = yaml.safe_load(f)

        self.target_force = float(self.cfg.get('target_force_n', 10.0))
        self.force_tol = float(self.cfg.get('force_tol_n', 2.0))

        # 로봇 1(용접), 로봇 2(핸들링) 궤적 Publisher
        self.welder_pub = self.create_publisher(JointTrajectory, '/welder_controller/joint_trajectory', 10)
        self.handler_pub = self.create_publisher(JointTrajectory, '/handler_controller/joint_trajectory', 10)

        # 힘 제어 ON/OFF + F/T 공중 영점(Tare) Publisher
        self.force_en_pub = self.create_publisher(Bool, '/welder_controller/force_control_enable', 10)
        self.tare_pub = self.create_publisher(Empty, '/welder_controller/tare', 10)

        # 실시간 접촉력(N) 및 스프링 변위(mm) 구독
        self.cur_force = 0.0
        self.cur_spring_mm = 0.0
        self.force_sub = self.create_subscription(
            Float64, '/welder_controller/contact_force',
            lambda msg: setattr(self, 'cur_force', msg.data), 10
        )
        self.spring_sub = self.create_subscription(
            Float64, '/welder_controller/spring_pos_mm',
            lambda msg: setattr(self, 'cur_spring_mm', msg.data), 10
        )

        # Gazebo DetachableJoint (자석 ON/OFF) Publisher
        self.mag_attach_pub = self.create_publisher(Empty, '/magnet/attach', 10)
        self.mag_detach_pub = self.create_publisher(Empty, '/magnet/detach', 10)

        # 시작 트리거 (/weld)
        self.sub = self.create_subscription(Empty, '/weld', self.on_weld, 10)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.is_running = False
        self.ready_timer = self.create_timer(0.5, self.check_ready)

    def check_ready(self):
        if (
            self.welder_pub.get_subscription_count() > 0
            and self.handler_pub.get_subscription_count() > 0
            and self.tf_buffer.can_transform('world', 'tool_tip', rclpy.time.Time())
        ):
            self.ready_timer.cancel()
            threading.Thread(target=self.init_detach, daemon=True).start()

    def init_detach(self):
        self.wait_sim(1.0)
        for _ in range(3):
            self.mag_detach_pub.publish(Empty())
            time.sleep(0.2)
        self.get_logger().info('준비됨 (/weld 토픽 대기 중 - 2줄 x 24비드 10N 힘 유지 협동 용접)')

    def on_weld(self, _msg):
        if self.is_running:
            self.get_logger().warn('이미 용접 작업이 진행 중입니다.')
            return
        self.is_running = True
        threading.Thread(target=self.run_sequence, daemon=True).start()

    def to_duration(self, sec):
        whole = int(sec)
        nano = int(round((sec - whole) * 1e9))
        return Duration(sec=whole, nanosec=nano)

    def send_single(self, pub, joints, path, sec):
        traj = JointTrajectory()
        traj.joint_names = joints
        pt = JointTrajectoryPoint()
        pt.positions = [float(v) for v in path]
        pt.time_from_start = self.to_duration(sec)
        traj.points.append(pt)
        pub.publish(traj)

    def send_path(self, pub, joints, points, total_sec):
        traj = JointTrajectory()
        traj.joint_names = joints
        moving_pts = points[1:] if len(points) > 1 else points
        n = len(moving_pts)
        for i, pos in enumerate(moving_pts, start=1):
            pt = JointTrajectoryPoint()
            pt.positions = [float(v) for v in pos]
            pt.time_from_start = self.to_duration(total_sec * i / n)
            traj.points.append(pt)
        pub.publish(traj)

    def wait_sim(self, sec):
        start = self.get_clock().now()
        while rclpy.ok():
            elapsed = (self.get_clock().now() - start).nanoseconds * 1e-9
            if elapsed >= sec:
                break
            time.sleep(0.02)

    def sample_bead_force(self, sec):
        """비드 1개 구간을 지나는 동안 접촉력(평균/최소/최대)과 스프링 변위 측정"""
        start = self.get_clock().now()
        samples = []
        spring_samples = []
        while rclpy.ok():
            elapsed = (self.get_clock().now() - start).nanoseconds * 1e-9
            if elapsed >= sec:
                break
            samples.append(self.cur_force)
            spring_samples.append(self.cur_spring_mm)
            time.sleep(0.02)
        if not samples:
            return self.cur_force, self.cur_force, self.cur_force, self.cur_spring_mm
        return (
            sum(samples) / len(samples),
            min(samples),
            max(samples),
            sum(spring_samples) / len(spring_samples),
        )

    def run_steps(self, pub, joints, steps):
        for item in steps:
            self.get_logger().info(item['step'])
            self.send_single(pub, joints, item['path'], float(item['sec']))
            self.wait_sim(float(item['sec']) + 0.3)

            action = item.get('action')
            if action == 'magnet_attach':
                self.mag_attach_pub.publish(Empty())
                self.get_logger().info('  -> 마그네틱 그리퍼 ON (철판 부착)')
                self.wait_sim(0.4)
            elif action == 'magnet_detach':
                self.mag_detach_pub.publish(Empty())
                self.get_logger().info('  -> 마그네틱 그리퍼 OFF (철판 해제)')
                self.wait_sim(0.4)
            elif action == 'tare':
                self.wait_sim(0.4)
                self.tare_pub.publish(Empty())
                self.get_logger().info('  -> F/T 센서 공중 영점(Tare) 완료')
                self.wait_sim(0.2)

    def run_sequence(self):
        try:
            # 1. 로봇 2: 공급 책상에서 철판 흡착 -> 공중 작업공간(z=0.70m)에 고정 유지
            self.run_steps(self.handler_pub, R2_JOINTS, self.motion['handler_pick_and_hold'])

            # 2. 로봇 1: 2줄 용접선(각 24개 비드) 순차 용접 (로봇 2는 고정 유지)
            f_low = self.target_force - self.force_tol
            f_high = self.target_force + self.force_tol

            for line in self.motion['welder_lines']:
                self.get_logger().info(f'========== {line["name"]} 시작 ==========')
                self.run_steps(self.welder_pub, R1_JOINTS, line['before'])

                # 10N 힘 유지 제어 ON 후 안정화 대기
                self.force_en_pub.publish(Bool(data=True))
                self.wait_sim(0.6)

                weld = line['weld']
                num_beads = int(line.get('num_beads', 24))
                total_sec = float(weld['sec'])
                bead_sec = total_sec / num_beads
                label = line['label']

                self.get_logger().info(weld['step'])
                self.send_path(self.welder_pub, R1_JOINTS, weld['points'], total_sec)

                ok_cnt = 0
                line_avgs = []
                for b in range(1, num_beads + 1):
                    avg_f, min_f, max_f, avg_sp = self.sample_bead_force(bead_sec)
                    line_avgs.append(avg_f)
                    is_ok = (f_low <= avg_f <= f_high)
                    if is_ok:
                        ok_cnt += 1
                    status = 'OK' if is_ok else '주의'
                    self.get_logger().info(
                        f'  [{label} 비드 {b:2d}/{num_beads}] '
                        f'접촉력: {avg_f:5.2f} N ({min_f:4.1f}~{max_f:4.1f} N) | '
                        f'스프링: {avg_sp:+5.2f} mm [{status}]'
                    )

                self.force_en_pub.publish(Bool(data=False))
                self.wait_sim(0.3)

                overall_avg = sum(line_avgs) / len(line_avgs)
                self.get_logger().info(
                    f'==> {line["name"]} 완료 | 평균 힘: {overall_avg:.2f} N | '
                    f'범위({f_low:.1f}~{f_high:.1f} N) 유지: {ok_cnt}/{num_beads} 비드'
                )

                self.run_steps(self.welder_pub, R1_JOINTS, line['after'])

            # 3. 로봇 1: Idle 복귀
            self.run_steps(self.welder_pub, R1_JOINTS, self.motion['welder_finish'])

            # 4. 로봇 2: 철판을 원래 자리(공급 책상)로 반납 -> Idle 복귀
            self.run_steps(self.handler_pub, R2_JOINTS, self.motion['handler_return'])

            self.get_logger().info('전체 협동 용접 시퀀스 완료! (2줄 x 24비드 용접 및 원위치 반납)')
        finally:
            self.force_en_pub.publish(Bool(data=False))
            self.is_running = False


def main(args=None):
    rclpy.init(args=args)
    node = DualWeldingRobot()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
