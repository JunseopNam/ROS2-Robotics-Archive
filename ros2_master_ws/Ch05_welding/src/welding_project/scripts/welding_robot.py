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


JOINT_NAMES = [
    'fr3_joint1', 'fr3_joint2', 'fr3_joint3',
    'fr3_joint4', 'fr3_joint5', 'fr3_joint6', 'fr3_joint7',
]


class WeldingRobot(Node):
    def __init__(self):
        super().__init__('welding_robot')

        pkg_share = get_package_share_directory('welding_project')
        with open(os.path.join(pkg_share, 'config', 'welding.yaml'), 'r', encoding='utf-8') as f:
            self.cfg = yaml.safe_load(f)
        with open(os.path.join(pkg_share, 'config', 'welding_motion.yaml'), 'r', encoding='utf-8') as f:
            self.motion = yaml.safe_load(f)

        # 런치에서 넘겨주는 실제 철판 위치 (shift_mm 반영용)
        self.declare_parameter('seam_x', float(self.cfg['seam_center'][0]))
        self.declare_parameter('seam_z', float(self.cfg['seam_center'][2]))

        seam_x = self.get_parameter('seam_x').value
        seam_z = self.get_parameter('seam_z').value
        gap = float(self.cfg['gap'])
        self.tolerance_mm = float(self.cfg.get('tolerance_mm', 1.0))

        # 용접선에서 45도 방향으로 3 mm 띄운 '있어야 할 자리'
        self.target_x = seam_x - gap * math.cos(math.radians(45.0))
        self.target_z = seam_z + gap * math.sin(math.radians(45.0))

        self.pub = self.create_publisher(
            JointTrajectory,
            '/arm_controller/joint_trajectory',
            10,
        )
        self.sub = self.create_subscription(Empty, '/weld', self.on_weld, 10)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.is_welding = False
        self.ready_timer = self.create_timer(0.5, self.check_ready)

    def check_ready(self):
        if (
            self.pub.get_subscription_count() > 0
            and self.tf_buffer.can_transform('world', 'tool_tip', rclpy.time.Time())
        ):
            self.get_logger().info('준비됨 (/weld 토픽 대기 중)')
            self.ready_timer.cancel()

    def on_weld(self, _msg):
        if self.is_welding:
            self.get_logger().warn('이미 용접 중입니다.')
            return
        self.is_welding = True
        threading.Thread(target=self.run_sequence, daemon=True).start()

    def to_duration(self, sec):
        whole = int(sec)
        nano = int(round((sec - whole) * 1e9))
        return Duration(sec=whole, nanosec=nano)

    def send_single(self, path, sec):
        traj = JointTrajectory()
        traj.joint_names = JOINT_NAMES
        pt = JointTrajectoryPoint()
        pt.positions = [float(v) for v in path]
        pt.time_from_start = self.to_duration(sec)
        traj.points.append(pt)
        self.pub.publish(traj)

    def send_path(self, points, total_sec):
        traj = JointTrajectory()
        traj.joint_names = JOINT_NAMES
        # points[0]은 이미 도착해 있는 시작점이므로 points[1:]을 균등 시간 배분
        moving_pts = points[1:] if len(points) > 1 else points
        n = len(moving_pts)
        for i, pos in enumerate(moving_pts, start=1):
            pt = JointTrajectoryPoint()
            pt.positions = [float(v) for v in pos]
            pt.time_from_start = self.to_duration(total_sec * i / n)
            traj.points.append(pt)
        self.pub.publish(traj)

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

    def run_sequence(self):
        try:
            # 1. before (시작점 위로 -> 토치 내림)
            for item in self.motion['before']:
                self.get_logger().info(item['step'])
                self.send_single(item['path'], float(item['sec']))
                self.wait_sim(float(item['sec']) + 0.3)

            # 2. weld (15초 동안 30 cm 이동하며 TF 오차 측정)
            weld = self.motion['weld']
            self.get_logger().info(weld['step'])
            self.send_path(weld['points'], float(weld['sec']))
            worst = self.wait_sim(float(weld['sec']), measure=True)
            self.wait_sim(0.3)

            # 3. after (토치 올림 -> 처음 자세 복귀)
            for item in self.motion['after']:
                self.get_logger().info(item['step'])
                self.send_single(item['path'], float(item['sec']))
                self.wait_sim(float(item['sec']) + 0.3)

            # 4. 성공/실패 판정
            if worst < self.tolerance_mm:
                self.get_logger().info(f'성공: 있어야 할 자리에서 벗어난 거리 최대 {worst:.2f} mm')
            else:
                self.get_logger().error(
                    f'실패: 있어야 할 자리에서 벗어난 거리 최대 {worst:.2f} mm (기준 {self.tolerance_mm:.1f} mm 이내)'
                )

            for item in self.motion.get('greeting', []):
                self.get_logger().info(item['step'])
                self.send_single(item['path'], float(item['sec']))
                self.wait_sim(float(item['sec']) + 0.3)
        finally:
            self.is_welding = False


def main(args=None):
    rclpy.init(args=args)
    node = WeldingRobot()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()