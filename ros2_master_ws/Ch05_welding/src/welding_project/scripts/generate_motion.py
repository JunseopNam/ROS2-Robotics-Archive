#!/usr/bin/env python3
"""현재 URDF(FR3 + torch.stl)를 직접 파싱해 1 mm 이내 정확도의 welding_motion.yaml 생성"""
import math
import os
import subprocess
import xml.etree.ElementTree as ET
import numpy as np
import yaml

# 토치 노즐이 용접선을 향하는 각도 (도): 45.0 = 모서리 정중앙 45도, 60.75 = 토치 손잡이 완전 수직
NOZZLE_ANGLE_DEG = 45.0
APPROACH_DZ = 0.10       # 시작점 위 / 퇴피 높이 (+10 cm)
NUM_WELD_POINTS = 31     # 30 cm를 1 cm 간격 30구간(31개 점)으로 분할
INIT_Q = np.array([0.0, -0.50, 0.0, -2.10, 0.0, 1.60, 0.785], dtype=float)


def rpy_to_rot(r, p, y):
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def axis_angle_to_rot(axis, angle):
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    c, s = math.cos(angle), math.sin(angle)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def make_tf(xyz, rpy):
    T = np.eye(4)
    T[:3, :3] = rpy_to_rot(*rpy)
    T[:3, 3] = xyz
    return T


def load_chain(xacro_path, base_link='world', tip_link='tool_tip'):
    urdf_xml = subprocess.check_output(['xacro', xacro_path], text=True)
    root = ET.fromstring(urdf_xml)

    child_to_joint = {}
    for j in root.findall('joint'):
        child_name = j.find('child').attrib['link']
        child_to_joint[child_name] = j

    chain = []
    cur = tip_link
    while cur != base_link:
        j = child_to_joint[cur]
        origin = j.find('origin')
        xyz = [float(v) for v in origin.attrib.get('xyz', '0 0 0').split()] if origin is not None else [0, 0, 0]
        rpy = [float(v) for v in origin.attrib.get('rpy', '0 0 0').split()] if origin is not None else [0, 0, 0]
        axis_el = j.find('axis')
        axis = [float(v) for v in axis_el.attrib.get('xyz', '0 0 1').split()] if axis_el is not None else [0, 0, 1]
        limit_el = j.find('limit')
        lower = float(limit_el.attrib.get('lower', '-3.14')) if limit_el is not None else -3.14
        upper = float(limit_el.attrib.get('upper', '3.14')) if limit_el is not None else 3.14

        chain.append({
            'name': j.attrib['name'],
            'type': j.attrib['type'],
            'T_origin': make_tf(xyz, rpy),
            'axis': axis,
            'lower': lower,
            'upper': upper,
        })
        cur = j.find('parent').attrib['link']

    chain.reverse()
    rev_joints = [c for c in chain if c['type'] == 'revolute']
    print(f"체인의 회전 관절 {len(rev_joints)}개 확인:", [c['name'] for c in rev_joints])
    return chain, rev_joints


def fk(chain, q):
    T = np.eye(4)
    idx = 0
    for c in chain:
        T = T @ c['T_origin']
        if c['type'] == 'revolute':
            T_rot = np.eye(4)
            T_rot[:3, :3] = axis_angle_to_rot(c['axis'], q[idx])
            T = T @ T_rot
            idx += 1
    return T


def rot_error(R_target, R_cur):
    R_err = R_target @ R_cur.T
    cos_th = np.clip((np.trace(R_err) - 1.0) * 0.5, -1.0, 1.0)
    th = math.acos(cos_th)
    if th < 1e-7:
        return np.zeros(3)
    if th > math.pi - 1e-4:
        return np.array([0.0, 0.1, 0.0])
    w = np.array([
        R_err[2, 1] - R_err[1, 2],
        R_err[0, 2] - R_err[2, 0],
        R_err[1, 0] - R_err[0, 1],
    ]) / (2.0 * math.sin(th))
    return w * th


def solve_ik(chain, rev_joints, p_target, R_target, q_init, max_iter=200):
    q = q_init.copy()
    lowers = np.array([c['lower'] + 0.05 for c in rev_joints])
    uppers = np.array([c['upper'] - 0.05 for c in rev_joints])
    eps = 1e-6
    lam = 0.02

    for _ in range(max_iter):
        T = fk(chain, q)
        e_pos = p_target - T[:3, 3]
        e_rot = rot_error(R_target, T[:3, :3])
        if np.linalg.norm(e_pos) < 1e-5 and np.linalg.norm(e_rot) < 1e-4:
            break

        e = np.concatenate([5.0 * e_pos, 1.0 * e_rot])
        J = np.zeros((6, len(q)))
        for i in range(len(q)):
            q_eps = q.copy()
            q_eps[i] += eps
            T_eps = fk(chain, q_eps)
            dp = (T_eps[:3, 3] - T[:3, 3]) / eps
            dr = rot_error(T_eps[:3, :3], T[:3, :3]) / eps
            J[:3, i] = 5.0 * dp
            J[3:, i] = 1.0 * dr

        JT = J.T
        J_pinv = JT @ np.linalg.inv(J @ JT + (lam ** 2) * np.eye(6))
        null_proj = np.eye(len(q)) - J_pinv @ J
        dq = J_pinv @ e + 0.05 * null_proj @ (INIT_Q - q)
        q = np.clip(q + dq, lowers, uppers)

    T_final = fk(chain, q)
    pos_err_mm = np.linalg.norm(p_target - T_final[:3, 3]) * 1000.0
    return q, pos_err_mm


def main():
    pkg_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    xacro_path = os.path.join(pkg_dir, 'urdf', 'welding_robot.urdf.xacro')
    welding_cfg_path = os.path.join(pkg_dir, 'config', 'welding.yaml')
    motion_out_path = os.path.join(pkg_dir, 'config', 'welding_motion.yaml')

    with open(welding_cfg_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    cx, cy, cz = cfg['seam_center']
    seam_len = float(cfg['seam_length'])
    gap = float(cfg['gap'])

    # 용접선에서 45도 방향(-X, +Z)으로 3 mm 띄운 목표 좌표
    tx = cx - gap * math.cos(math.radians(45.0))
    tz = cz + gap * math.sin(math.radians(45.0))

    # tool_tip 목표 자세: 노즐(+Z)이 모서리(+X, -Z)를 45도 각도로 겨눔
    ang = math.radians(NOZZLE_ANGLE_DEG)
    R_target = np.array([
        [math.cos(ang),  0.0,  math.sin(ang)],
        [0.0,           -1.0,  0.0          ],
        [math.sin(ang),  0.0, -math.cos(ang)],
    ])

    chain, rev_joints = load_chain(xacro_path)

    # 1. 시작점 위 (+10 cm)
    y_start = cy + seam_len / 2.0
    y_end = cy - seam_len / 2.0
    q_above_start, err1 = solve_ik(chain, rev_joints, np.array([tx, y_start, tz + APPROACH_DZ]), R_target, INIT_Q)

    # 2. 용접선 31개 점 (y = +0.15 -> -0.15, 1 cm 간격)
    weld_qs = []
    max_err = err1
    q_prev = q_above_start
    for y in np.linspace(y_start, y_end, NUM_WELD_POINTS):
        q_pt, err = solve_ik(chain, rev_joints, np.array([tx, float(y), tz]), R_target, q_prev)
        weld_qs.append(q_pt)
        max_err = max(max_err, err)
        q_prev = q_pt

    # 3. 끝점 위 (+10 cm)
    q_above_end, err_end = solve_ik(chain, rev_joints, np.array([tx, y_end, tz + APPROACH_DZ]), R_target, weld_qs[-1])
    max_err = max(max_err, err_end)

    fmt = lambda arr: [round(float(v), 5) for v in arr]
    motion = {
        'before': [
            {'step': '용접선 시작점 위로 감', 'sec': 3.0, 'path': fmt(q_above_start)},
            {'step': '토치를 내림', 'sec': 2.0, 'path': fmt(weld_qs[0])},
        ],
        'weld': {
            'step': '용접선을 따라감',
            'sec': 30.0,
            'points': [fmt(q) for q in weld_qs],
        },
        'after': [
            {'step': '토치를 올림', 'sec': 2.0, 'path': fmt(q_above_end)},
            {'step': '처음 자세로 돌아감', 'sec': 3.0, 'path': fmt(INIT_Q)},
        ],
        'greeting': [
            {'step': '일자로 세움', 'sec': 2.0, 'path': [0.0, 0.0, 0.0, -0.2, 0.0, 0.6, 0.785]},
            {'step': '관절 하나를 내려서 인사', 'sec': 2.0, 'path': [0.0, 0.0, 0.0, -1.2, 0.0, 0.6, 0.785]},
            {'step': '관절을 다시 올림', 'sec': 2.0, 'path': [0.0, 0.0, 0.0, -0.2, 0.0, 0.6, 0.785]},
            {'step': '원위치', 'sec': 2.0, 'path': [0.0, -0.5, 0.0, -2.1, 0.0, 1.6, 0.785]},
        ],
    }

    with open(motion_out_path, 'w', encoding='utf-8') as f:
        yaml.dump(motion, f, allow_unicode=True, sort_keys=False, default_flow_style=None)

    print(f"저장 완료: {motion_out_path}")
    print(f"목표 용접 좌표: x={tx:.4f}, y={y_start:+.2f} -> {y_end:+.2f}, z={tz:.4f}")
    print(f"IK 최대 위치 오차: {max_err:.4f} mm")


if __name__ == '__main__':
    main()