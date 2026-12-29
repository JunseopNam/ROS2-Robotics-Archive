#!/usr/bin/env python3
"""듀얼 FR3 URDF를 파싱해 로봇 1(용접) + 로봇 2(마그네틱 핸들링) 모션 YAML 자동 생성"""
import math
import os
import subprocess
import xml.etree.ElementTree as ET
import numpy as np
import yaml

NOZZLE_ANGLE_DEG = 45.0
APPROACH_DZ = 0.10
NUM_WELD_POINTS = 31
INIT_Q = np.array([0.0, -0.85, 0.0, -2.35, 0.0, 1.60, 0.785], dtype=float)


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


def load_chain(root, base_link, tip_link):
    child_to_joint = {j.find('child').attrib['link']: j for j in root.findall('joint')}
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
    print(f"[{tip_link}] 회전 관절 {len(rev_joints)}개:", [c['name'] for c in rev_joints])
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


def solve_ik(chain, rev_joints, p_target, R_target, q_init, q_null=None, max_iter=300):
    q = q_init.copy()
    q_ref = q_init if q_null is None else q_null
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
            J[:3, i] = 5.0 * (T_eps[:3, 3] - T[:3, 3]) / eps
            J[3:, i] = 1.0 * rot_error(T_eps[:3, :3], T[:3, :3]) / eps

        JT = J.T
        J_pinv = JT @ np.linalg.inv(J @ JT + (lam ** 2) * np.eye(6))
        null_proj = np.eye(len(q)) - J_pinv @ J
        dq = J_pinv @ e + 0.05 * null_proj @ (q_ref - q)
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

    urdf_xml = subprocess.check_output(['xacro', xacro_path], text=True)
    root = ET.fromstring(urdf_xml)

    # ================= 1. 로봇 1 (용접) IK =================
    r1_chain, r1_rev = load_chain(root, 'world', 'tool_tip')
    tx = cx - gap * math.cos(math.radians(45.0))
    tz = cz + gap * math.sin(math.radians(45.0))
    ang = math.radians(NOZZLE_ANGLE_DEG)
    R_weld = np.array([
        [math.cos(ang),  0.0,  math.sin(ang)],
        [0.0,           -1.0,  0.0          ],
        [math.sin(ang),  0.0, -math.cos(ang)],
    ])

    y_start = cy + seam_len / 2.0
    y_end = cy - seam_len / 2.0
    r1_above_start, r1_max_err = solve_ik(r1_chain, r1_rev, np.array([tx, y_start, tz + APPROACH_DZ]), R_weld, INIT_Q)

    weld_qs = []
    q_prev = r1_above_start
    for y in np.linspace(y_start, y_end, NUM_WELD_POINTS):
        q_pt, err = solve_ik(r1_chain, r1_rev, np.array([tx, float(y), tz]), R_weld, q_prev, INIT_Q)
        weld_qs.append(q_pt)
        r1_max_err = max(r1_max_err, err)
        q_prev = q_pt

    r1_above_end, err = solve_ik(r1_chain, r1_rev, np.array([tx, y_end, tz + APPROACH_DZ]), R_weld, weld_qs[-1], INIT_Q)
    r1_max_err = max(r1_max_err, err)

    # ================= 2. 로봇 2 (마그네틱 핸들링) IK =================
    r2_chain, r2_rev = load_chain(root, 'world', 'r2_magnet_tip')

    # 자석 +Z가 작업대(-X)를 향하는 자세 / 책상 2(+Y)를 향하는 자세 / 중간 45도 자세
    R_place = np.array([
        [0.0, 0.0, -1.0],
        [0.0, 1.0,  0.0],
        [1.0, 0.0,  0.0],
    ])
    R_pick = rpy_to_rot(0.0, 0.0, -math.pi / 2.0) @ R_place
    R_mid = rpy_to_rot(0.0, 0.0, -math.pi / 4.0) @ R_place

    seed_pick = np.array([-1.57, -0.2, 0.0, -1.8, 0.0, 1.6, 0.785])
    seed_mid = np.array([-0.785, -0.2, 0.0, -1.8, 0.0, 1.6, 0.785])
    seed_place = np.array([0.0, -0.2, 0.0, -1.8, 0.0, 1.6, 0.785])

    # 철판 2 집기 (책상 2: x=1.18, y=0.58, 앞면 y=0.575 -> 2 mm 앞 y=0.573)
    q_app_pick, e1 = solve_ik(r2_chain, r2_rev, np.array([1.18, 0.44, 0.615]), R_pick, seed_pick)
    q_pick, e2 = solve_ik(r2_chain, r2_rev, np.array([1.18, 0.573, 0.615]), R_pick, q_app_pick, seed_pick)
    q_lift_pick, e3 = solve_ik(r2_chain, r2_rev, np.array([1.18, 0.573, 0.780]), R_pick, q_pick, seed_pick)

    # 책상 2 -> 메인 작업대 이동 (중간 45도 경유)
    p_mid = np.array([1.12 - 0.56 * math.cos(math.pi / 4.0), 0.56 * math.sin(math.pi / 4.0), 0.780])
    q_mid, e4 = solve_ik(r2_chain, r2_rev, p_mid, R_mid, seed_mid)
    q_above_place, e5 = solve_ik(r2_chain, r2_rev, np.array([0.562, 0.0, 0.780]), R_place, seed_place)
    # 메인 작업대 중앙에 T자로 내려 고정 (철판 2 중심 x=0.555, z=0.585 -> 바닥판 z=0.51 딱 맞춤)
    q_hold, e6 = solve_ik(r2_chain, r2_rev, np.array([0.562, 0.0, 0.625]), R_place, q_above_place, seed_place)

    # 용접 후 T자 완성품 반납 (바닥판 두께 1 cm 고려해 z=0.640에 내려놓기)
    q_return_place, e7 = solve_ik(r2_chain, r2_rev, np.array([1.18, 0.573, 0.640]), R_pick, q_lift_pick, seed_pick)
    q_retreat, e8 = solve_ik(r2_chain, r2_rev, np.array([1.18, 0.42, 0.640]), R_pick, q_return_place, seed_pick)

    r2_max_err = max(e1, e2, e3, e4, e5, e6, e7, e8)

    fmt = lambda arr: [round(float(v), 5) for v in arr]
    motion = {
        'handler_pick_and_hold': [
            {'step': '[로봇2] 철판 2 앞으로 접근', 'sec': 2.5, 'path': fmt(q_app_pick)},
            {'step': '[로봇2] 철판 2 뒷면에 자석 밀착', 'sec': 1.5, 'path': fmt(q_pick), 'action': 'magnet_attach'},
            {'step': '[로봇2] 철판 2 들어 올림', 'sec': 1.5, 'path': fmt(q_lift_pick)},
            {'step': '[로봇2] 작업대 방향으로 선회', 'sec': 2.0, 'path': fmt(q_mid)},
            {'step': '[로봇2] 바닥 철판 중앙 위로 이동', 'sec': 2.0, 'path': fmt(q_above_place)},
            {'step': '[로봇2] T자 모양으로 내려 고정', 'sec': 2.0, 'path': fmt(q_hold)},
        ],
        'welder_before': [
            {'step': '[로봇1] 용접선 시작점 위로 감', 'sec': 2.5, 'path': fmt(r1_above_start)},
            {'step': '[로봇1] 토치를 내림', 'sec': 1.5, 'path': fmt(weld_qs[0])},
        ],
        'welder_weld': {
            'step': '[로봇1] 용접선을 따라감',
            'sec': 15.0,
            'points': [fmt(q) for q in weld_qs],
        },
        'welder_after': [
            {'step': '[로봇1] 토치를 올림', 'sec': 1.5, 'path': fmt(r1_above_end)},
            {'step': '[로봇1] Idle 자세로 돌아감', 'sec': 2.5, 'path': fmt(INIT_Q)},
        ],
        'handler_verify_and_return': [
            {'step': '[로봇2] T자 완성품 들어 올려 결합 확인', 'sec': 2.0, 'path': fmt(q_above_place), 'hold_sec': 1.5},
            {'step': '[로봇2] 책상 2 방향으로 선회', 'sec': 2.0, 'path': fmt(q_mid)},
            {'step': '[로봇2] 책상 2 위로 이동', 'sec': 2.0, 'path': fmt(q_lift_pick)},
            {'step': '[로봇2] 책상 2에 T자 완성품 내려놓기', 'sec': 2.0, 'path': fmt(q_return_place), 'action': 'magnet_detach'},
            {'step': '[로봇2] 그리퍼 후퇴', 'sec': 1.5, 'path': fmt(q_retreat)},
            {'step': '[로봇2] Idle 자세로 돌아감', 'sec': 2.5, 'path': fmt(INIT_Q)},
        ],
    }

    with open(motion_out_path, 'w', encoding='utf-8') as f:
        yaml.dump(motion, f, allow_unicode=True, sort_keys=False, default_flow_style=None)

    print(f"저장 완료: {motion_out_path}")
    print(f"로봇 1 (용접) IK 최대 위치 오차: {r1_max_err:.4f} mm")
    print(f"로봇 2 (자석) IK 최대 위치 오차: {r2_max_err:.4f} mm")


if __name__ == '__main__':
    main()