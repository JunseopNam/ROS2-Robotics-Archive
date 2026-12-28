#!/usr/bin/env python3
import math
import os
import time
import yaml

import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from ament_index_python.packages import get_package_share_directory
from std_msgs.msg import Empty
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration as MsgDuration
import tf2_ros

JOINTS = [
    'fr3_joint1', 'fr3_joint2', 'fr3_joint3', 'fr3_joint4',
    'fr3_joint5', 'fr3_joint6', 'fr3_joint7',
]


class WeldingRobot(Node):
    def __init__(self):
        super().__init__('welding_robot')
        pkg = get_package_share_directory('welding_project')

        with open(os.path.join(pkg, 'config', 'welding.yaml')) as f:
            self.cfg = yaml.safe_load(f)
        with open(os.path.join(pkg, 'config', 'welding_motion.yaml')) as f:
            self.motion = yaml.safe_load(f)

        cx, _, cz = self.cfg['seam_center']
        gap = self.cfg['gap']
        self.target_x = cx - gap * math.cos(math.radians(45.0))
        self.target_z = cz + gap * math.sin(math.radians(45.0))
        self.tol_mm = self.cfg['tolerance_mm']

        self.pub = self.create_publisher(
            JointTrajectory, '/arm_controller/joint_trajectory', 10
        )
        self.sub = self.create_subscription(Empty, '/weld', self.on_weld, 10)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.busy = False

        self.get_logger().info('준비됨! 다른 터미널에서 /weld 토픽을 보내세요.')

    def send_single(self, positions, sec):
        msg = JointTrajectory()
        msg.joint_names = JOINTS
        pt = JointTrajectoryPoint()
        pt.positions = [float(p) for p in positions]
        pt.time_from_start = MsgDuration(
            sec=int(sec), nanosec=int((sec - int(sec)) * 1e9)
        )
        msg.points = [pt]
        self.pub.publish(msg)

    def send_multi(self, points_list, total_sec):
        msg = JointTrajectory()
        msg.joint_names = JOINTS
        n = len(points_list)
        for i, pos in enumerate(points_list):
            t = total_sec * (i + 1) / n
            pt = JointTrajectoryPoint()
            pt.positions = [float(p) for p in pos]
            pt.time_from_start = MsgDuration(
                sec=int(t), nanosec=int((t - int(t)) * 1e9)
            )
            msg.points.append(pt)
        self.pub.publish(msg)

    def wait_and_measure(self, sec, measure=False):
        end = time.time() + sec + 0.3
        worst_mm = 0.0
        while time.time() < end and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
            if measure:
                try:
                    tf = self.tf_buffer.lookup_transform(
                        'world', 'tool_tip', rclpy.time.Time(),
                        timeout=Duration(seconds=0.1)
                    )
                    x = tf.transform.translation.x
                    z = tf.transform.translation.z
                    err_mm = math.hypot(x - self.target_x, z - self.target_z) * 1000.0
                    worst_mm = max(worst_mm, err_mm)
                except Exception:
                    pass
        return worst_mm

    def on_weld(self, _msg):
        if self.busy:
            return
        self.busy = True

        for item in self.motion['before']:
            self.get_logger().info(f"▶ {item['step']}")
            self.send_single(item['path'], item['sec'])
            self.wait_and_measure(item['sec'], measure=False)

        weld = self.motion['weld']
        self.get_logger().info(f"▶ {weld['step']} ({weld['sec']}초)")
        self.send_multi(weld['points'], weld['sec'])
        worst_mm = self.wait_and_measure(weld['sec'], measure=True)

        for item in self.motion['after']:
            self.get_logger().info(f"▶ {item['step']}")
            self.send_single(item['path'], item['sec'])
            self.wait_and_measure(item['sec'], measure=False)

        if worst_mm < self.tol_mm:
            self.get_logger().info(f'성공: 있어야 할 자리에서 벗어난 거리 최대 {worst_mm:.2f} mm')
        else:
            self.get_logger().warn(f'실패: 최대 오차 {worst_mm:.2f} mm (기준 {self.tol_mm} mm 초과)')

        self.busy = False


def main():
    rclpy.init()
    node = WeldingRobot()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()