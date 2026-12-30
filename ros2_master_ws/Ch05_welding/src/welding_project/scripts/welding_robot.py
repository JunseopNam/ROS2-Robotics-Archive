#!/usr/bin/env python3
import math
import os
import threading
import time
import yaml

import rclpy
from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Duration
from rclpy.node import Node
from std_msgs.msg import Empty
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
import tf2_ros
from std_msgs.msg import Bool, Empty, Float64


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

        self.declare_parameter('seam_x', float(self.cfg['seam_center'][0]))
        self.declare_parameter('seam_z', float(self.cfg['seam_center'][2]))
        self.force_en_pub = self.create_publisher(Bool, '/welder_controller/force_control_enable', 10)
        self.cur_force = 0.0
        self.force_sub = self.create_subscription(
            Float64, '/welder_controller/contact_force',
            lambda msg: setattr(self, 'cur_force', msg.data), 10
        )

        seam_x = self.get_parameter('seam_x').value
        seam_z = self.get_parameter('seam_z').value
        gap = float(self.cfg['gap'])
        self.tolerance_mm = float(self.cfg.get('tolerance_mm', 1.0))

        self.target_x = seam_x - gap * math.cos(math.radians(45.0))
        self.target_z = seam_z + gap * math.sin(math.radians(45.0))

        # 로봇 1(용접), 로봇 2(핸들링) 제어 Publisher
        self.welder_pub = self.create_publisher(JointTrajectory, '/welder_controller/joint_trajectory', 10)
        self.handler_pub = self.create_publisher(JointTrajectory, '/handler_controller/joint_trajectory', 10)

        # Gazebo DetachableJoint (자석 ON/OFF, 용접 합체/해제) Publisher
        self.mag_attach_pub = self.create_publisher(Empty, '/magnet/attach', 10)
        self.mag_detach_pub = self.create_publisher(Empty, '/magnet/detach', 10)
        self.weld_attach_pub = self.create_publisher(Empty, '/plate/weld_attach', 10)
        self.weld_detach_pub = self.create_publisher(Empty, '/plate/weld_detach', 10)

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
            # 시작 시 기본 부착된 DetachableJoint 2개를 미리 해제
            threading.Thread(target=self.init_detach, daemon=True).start()

    def init_detach(self):
        self.wait_sim(1.0)
        for _ in range(3):
            self.mag_detach_pub.publish(Empty())
            self.weld_detach_pub.publish(Empty())
            time.sleep(0.2)
        self.get_logger().info('준비됨 (/weld 토픽 대기 중 - 듀얼 로봇 협동 용접)')

    def on_weld(self, _msg):
        if self.is_running:
            self.get_logger().warn('이미 작업이 진행 중입니다.')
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

    def wait_sim(self, sec, measure=False):
        start = self.get_clock().now()
        worst_mm = 0.0
        while rclpy.ok():
            elapsed = (self.get_clock().now() - start).nanoseconds * 1e-9
            if elapsed >= sec:
                break
            if measure:
                try:
                    tf = self.tf_buffer.lookup_transform('world', 'tool_tip', rclpy.time.Time())
                    x = tf.transform.translation.x
                    z = tf.transform.translation.z
                    dist_mm = math.hypot(x - self.target_x, z - self.target_z) * 1000.0
                    if dist_mm > worst_mm:
                        worst_mm = dist_mm
                except Exception:
                    pass
            time.sleep(0.02)
        return worst_mm

    def run_steps(self, pub, joints, steps):
        for item in steps:
            self.get_logger().info(item['step'])
            self.send_single(pub, joints, item['path'], float(item['sec']))
            self.wait_sim(float(item['sec']) + 0.3)

            action = item.get('action')
            if action == 'magnet_attach':
                self.mag_attach_pub.publish(Empty())
                self.get_logger().info('  -> 마그네틱 그리퍼 ON (철판 2 부착)')
                self.wait_sim(0.4)
            elif action == 'magnet_detach':
                self.mag_detach_pub.publish(Empty())
                self.get_logger().info('  -> 마그네틱 그리퍼 OFF (완성품 해제)')
                self.wait_sim(0.4)

            if 'hold_sec' in item:
                self.wait_sim(float(item['hold_sec']))

    def run_sequence(self):
        try:
            # 1. 로봇 2: 책상 2에서 철판 2 집어 와서 바닥 철판 위에 T자로 고정
            self.run_steps(self.handler_pub, R2_JOINTS, self.motion['handler_pick_and_hold'])

            # 2. 로봇 1: 앞면 용접선 용접 (로봇 2는 고정 유지)
            self.run_steps(self.welder_pub, R1_JOINTS, self.motion['welder_before'])

            weld = self.motion['welder_weld']
            self.get_logger().info(weld['step'])
            self.force_en_pub.publish(Bool(data=True))  # 10N 힘 유지 제어 ON
            self.send_path(self.welder_pub, R1_JOINTS, weld['points'], float(weld['sec']))

            # 10토막으로 나누어 토막별 누른 힘(N) 출력
            seg_sec = float(weld['sec']) / 10.0
            worst = 0.0
            for seg in range(1, 11):
                w = self.wait_sim(seg_sec, measure=True)
                worst = max(worst, w)
                status = 'OK' if 8.0 <= self.cur_force <= 12.0 else '주의'
                self.get_logger().info(f'  [용접 토막 {seg:2d}/10] 누른 힘: {self.cur_force:5.2f} N ({status})')

            self.force_en_pub.publish(Bool(data=False))  # 힘 제어 OFF
            self.wait_sim(0.3)

            # 3. 용접 성공 시 두 철판 T자 합체
            if worst < self.tolerance_mm:
                self.weld_attach_pub.publish(Empty())
                self.get_logger().info(
                    f'용접 성공! (최대 오차 {worst:.2f} mm) -> 바닥 철판 + 철판 2 T자 결합 완료'
                )
            else:
                self.get_logger().error(
                    f'용접 실패 (최대 오차 {worst:.2f} mm / 기준 {self.tolerance_mm:.1f} mm) -> 미결합 상태 유지'
                )

            # 4. 로봇 1: 토치 올리고 Idle 복귀
            self.run_steps(self.welder_pub, R1_JOINTS, self.motion['welder_after'])

            # 5. 로봇 2: T자 완성품 들어 올려 붙었는지 확인 -> 책상 2 반납 -> Idle 복귀
            self.run_steps(self.handler_pub, R2_JOINTS, self.motion['handler_verify_and_return'])

            self.get_logger().info('전체 협동 용접 시퀀스 완료! (양팔 Idle 복귀)')
        finally:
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