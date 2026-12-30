#!/usr/bin/env python3
"""2줄 x 24개 울퉁불퉁 비드 철판 SDF 자동 생성 + 듀얼 FR3 2줄 순차 용접 모션 YAML 생성"""
import math
import os
import subprocess
import xml.etree.ElementTree as ET
import numpy as np
import yaml

NOZZLE_ANGLE_DEG = 90.0  # 수평(+X) 진입: 스프링 축이 철판/비드에 직각으로 밀착
NUM_TRAJ_POINTS = 49     # 비드 24개 구간을 부드럽게 통과하는 보간 포인트 수
INIT_Q = np.array([0.0, -0.85, 0.0, -2.35, 0.0, 1.60, 0.785], dtype=float)


def build_vertical_plate_sdf(seam_len=0.30, num_beads=24, bead_radius=0.0080, upper_dz=0.032, lower_dz=-0.032):
    """앞면(-X)에 울퉁불퉁한 2줄 x 24개 겹침 구형 비드가 달린 vertical_plate.sdf 문자열 생성"""
    y_positions = np.linspace(seam_len / 2.0, -seam_len / 2.0, num_beads)
    beads_xml = []
    for row_name, z_off, phase in [('upper', upper_dz, 0.0), ('lower', lower_dz, 1.7)]:
        for i, y_pos in enumerate(y_positions):
            # 비드마다 0.0 ~ 2.5 mm 높낮이 편차 부여 (울퉁불퉁한 실제 용접선 구현)
            bump = 0.0025 * (0.5 + 0.5 * math.sin(i * 1.15 + phase))
            x_pos = -0.0030 - bump
            name = f'bead_{row_name}_{i + 1:02d}'
            beads_xml.append(f"""
      <collision name="{name}_col">
        <pose>{x_pos:.5f} {y_pos:.5f} {z_off:.5f} 0 0 0</pose>
        <geometry><sphere><radius>{bead_radius:.4f}</radius></sphere></geometry>
        <surface>
          <friction><ode><mu>0.02</mu><mu2>0.02</mu2></ode></friction>
          <contact><ode><kp>3000.0</kp><kd>80.0</kd><min_depth>0.0005</min_depth></ode></contact>
        </surface>
      </collision>
      <visual name="{name}_vis">
        <pose>{x_pos:.5f} {y_pos:.5f} {z_off:.5f} 0 0 0</pose>
        <geometry><sphere><radius>{bead_radius:.4f}</radius></sphere></geometry>
        <material>
          <ambient>0.95 0.50 0.12 1.0</ambient>
          <diffuse>0.95 0.50 0.12 1.0</diffuse>
        </material>
      </visual>""")

    return f"""<?xml version="1.0"?>
<sdf version="1.8">
  <model name="vertical_plate">
    <self_collide>true</self_collide>
    <link name="vertical_plate_link">
      <self_collide>true</self_collide>
      <inertial>
        <mass>1.0</mass>
        <inertia>
          <ixx>0.0110</ixx><iyy>0.0020</iyy><izz>0.0100</izz>
          <ixy>0</ixy><ixz>0</ixz><iyz>0</iyz>
        </inertia>
      </inertial>
      <collision name="plate_col">
        <geometry><box><size>0.01 0.36 0.15</size></box></geometry>
        <surface>
          <friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction>
          <contact><ode><kp>3000.0</kp><kd>80.0</kd></ode></contact>
        </surface>
      </collision>
      <visual name="plate_vis">
        <geometry><box><size>0.01 0.36 0.15</size></box></geometry>
        <material>
          <ambient>0.55 0.58 0.62 1.0</ambient>
          <diffuse>0.55 0.58 0.62 1.0</diffuse>
        </material>
      </visual>
      {''.join(beads_xml)}
    </link>
  </model>
</sdf>
"""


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
    vert_sdf_path = os.path.join(pkg_dir, 'urdf', 'vertical_plate.sdf')
    welding_cfg_path = os.path.join(pkg_dir, 'config', 'welding.yaml')
    motion_out_path = os.path.join(pkg_dir, 'config', 'welding_motion.yaml')

    with open(welding_cfg_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    sx, sy, sz = [float(v) for v in cfg['plate_spawn']]
    hx, hy, hz = [float(v) for v in cfg['plate_hold_center']]
    seam_len = float(cfg['seam_length'])
    num_beads = int(cfg['num_beads'])
    bead_radius = float(cfg['bead_radius'])
    upper_dz = float(cfg['upper_dz'])
    lower_dz = float(cfg['lower_dz'])
    weld_x_nom = float(cfg['weld_x_nom'])
    approach_dx = float(cfg['approach_dx'])
    weld_sec = float(cfg['weld_sec_per_line'])

    # 1. 2줄 x 24비드 철판 SDF 먼저 갱신
    sdf_text = build_vertical_plate_sdf(
        seam_len=seam_len,
        num_beads=num_beads,
        bead_radius=bead_radius,
        upper_dz=upper_dz,
        lower_dz=lower_dz,
    )
    with open(vert_sdf_path, 'w', encoding='utf-8') as f:
        f.write(sdf_text)
    print(f"2줄 x {num_beads}비드 철판 SDF 생성 완료: {vert_sdf_path}")

    urdf_xml = subprocess.check_output(['xacro', xacro_path], text=True)
    root = ET.fromstring(urdf_xml)

    # ================= 2. 로봇 1 (2줄 순차 용접) IK =================
    r1_chain, r1_rev = load_chain(root, 'world', 'tool_tip')
    ang = math.radians(NOZZLE_ANGLE_DEG)
    R_weld = np.array([
        [math.cos(ang),  0.0,  math.sin(ang)],
        [0.0,           -1.0,  0.0          ],
        [math.sin(ang),  0.0, -math.cos(ang)],
    ])

    fmt = lambda arr: [round(float(v), 5) for v in arr]
    r1_max_err = 0.0
    welder_lines = []

    # 윗줄(+Y -> -Y), 아랫줄(-Y -> +Y) 지그재그 순차 용접
    line_specs = [
        ('윗줄', hz + upper_dz, hy + seam_len / 2.0, hy - seam_len / 2.0),
        ('아랫줄', hz + lower_dz, hy - seam_len / 2.0, hy + seam_len / 2.0),
    ]

    x_pre = weld_x_nom - approach_dx
    q_seed_line = INIT_Q.copy()

    for idx_line, (label, z_line, y_start, y_end) in enumerate(line_specs, start=1):
        q_pre, err = solve_ik(r1_chain, r1_rev, np.array([x_pre, y_start, z_line]), R_weld, q_seed_line, INIT_Q)
        r1_max_err = max(r1_max_err, err)

        q_touch, err = solve_ik(r1_chain, r1_rev, np.array([weld_x_nom, y_start, z_line]), R_weld, q_pre, INIT_Q)
        r1_max_err = max(r1_max_err, err)

        weld_qs = []
        q_prev = q_touch
        for y in np.linspace(y_start, y_end, NUM_TRAJ_POINTS):
            q_pt, err = solve_ik(r1_chain, r1_rev, np.array([weld_x_nom, float(y), z_line]), R_weld, q_prev, INIT_Q)
            weld_qs.append(q_pt)
            r1_max_err = max(r1_max_err, err)
            q_prev = q_pt

        q_ret, err = solve_ik(r1_chain, r1_rev, np.array([x_pre, y_end, z_line]), R_weld, weld_qs[-1], INIT_Q)
        r1_max_err = max(r1_max_err, err)
        q_seed_line = q_ret

        welder_lines.append({
            'name': f'{label} 용접선 ({idx_line}/2)',
            'label': label,
            'z_line': round(z_line, 4),
            'num_beads': num_beads,
            'before': [
                {'step': f'[로봇1] {label} 용접선 시작점 앞(공중) 대기', 'sec': 2.2 if idx_line == 1 else 1.5, 'path': fmt(q_pre), 'action': 'tare'},
                {'step': f'[로봇1] {label} 용접선 첫 비드에 토치 밀착', 'sec': 1.5, 'path': fmt(q_touch)},
            ],
            'weld': {
                'step': f'[로봇1] {label} 용접선({num_beads}개 비드) 10N 유지 용접 진행',
                'sec': weld_sec,
                'points': [fmt(q) for q in weld_qs],
            },
            'after': [
                {'step': f'[로봇1] {label} 용접선 완료 후 토치 후퇴', 'sec': 1.2, 'path': fmt(q_ret)},
            ],
        })

    # ================= 3. 로봇 2 (마그네틱 핸들링) IK =================
    r2_chain, r2_rev = load_chain(root, 'world', 'r2_magnet_tip')

    R_place = np.array([
        [0.0, 0.0, -1.0],
        [0.0, 1.0,  0.0],
        [1.0, 0.0,  0.0],
    ])
    R_pick = rpy_to_rot(0.0, 0.0, -math.pi / 2.0) @ R_place
    R_mid = rpy_to_rot(0.0, 0.0, -math.pi / 4.0) @ R_place

    seed_pick = np.array([-1.57, -0.2, 0.0, -1.8, 0.0, 3.6, 0.0])
    seed_mid = np.array([-0.785, -0.2, 0.0, -1.8, 0.0, 3.6, 0.0])
    seed_place = np.array([0.0, -0.2, 0.0, -1.8, 0.0, 3.6, 0.0])

    # 철판 뒷면(y = sy - 0.005) 앞 0.5 mm에 정밀 밀착 -> 부착 후 hold 시 철판 중심 hx=0.570 정렬
    y_pick = sy - 0.0055
    x_hold_tip = hx + 0.0055
    z_lift = 0.820

    q_app_pick, e1 = solve_ik(r2_chain, r2_rev, np.array([sx, sy - 0.140, sz]), R_pick, seed_pick)
    q_pre_pick, e1b = solve_ik(r2_chain, r2_rev, np.array([sx, sy - 0.035, sz]), R_pick, q_app_pick, seed_pick)
    q_pick, e2 = solve_ik(r2_chain, r2_rev, np.array([sx, y_pick, sz]), R_pick, q_pre_pick, seed_pick)
    q_lift_pick, e3 = solve_ik(r2_chain, r2_rev, np.array([sx, y_pick, z_lift]), R_pick, q_pick, seed_pick)

    p_mid = np.array([sx - sy * math.cos(math.pi / 4.0), sy * math.sin(math.pi / 4.0), z_lift])
    q_mid, e4 = solve_ik(r2_chain, r2_rev, p_mid, R_mid, seed_mid)
    q_above_hold, e5 = solve_ik(r2_chain, r2_rev, np.array([x_hold_tip, hy, z_lift]), R_place, seed_place)
    q_hold, e6 = solve_ik(r2_chain, r2_rev, np.array([x_hold_tip, hy, hz]), R_place, q_above_hold, seed_place)

    # 용접 완료 후 원래 자리(공급 책상)로 반납 (1 mm 여유 두고 부드럽게 해제)
    q_return_place, e7 = solve_ik(r2_chain, r2_rev, np.array([sx, y_pick, sz + 0.001]), R_pick, q_lift_pick, seed_pick)
    q_retreat, e8 = solve_ik(r2_chain, r2_rev, np.array([sx, sy - 0.140, sz + 0.001]), R_pick, q_return_place, seed_pick)

    r2_max_err = max(e1, e1b, e2, e3, e4, e5, e6, e7, e8)

    motion = {
        'handler_pick_and_hold': [
            {'step': '[로봇2] 공급 책상 철판 앞으로 접근', 'sec': 2.5, 'path': fmt(q_app_pick)},
            {'step': '[로봇2] 철판 뒷면 정중앙 정렬', 'sec': 1.2, 'path': fmt(q_pre_pick)},
            {'step': '[로봇2] 철판 뒷면 정중앙 자석 밀착', 'sec': 1.2, 'path': fmt(q_pick), 'action': 'magnet_attach'},
            {'step': '[로봇2] 철판 수직 들어 올림', 'sec': 1.5, 'path': fmt(q_lift_pick)},
            {'step': '[로봇2] 작업대 방향으로 선회', 'sec': 2.0, 'path': fmt(q_mid)},
            {'step': '[로봇2] 용접 작업공간 위로 이동', 'sec': 2.0, 'path': fmt(q_above_hold)},
            {'step': '[로봇2] 용접 위치(공중 z=0.70m)에 철판 고정 유지', 'sec': 1.5, 'path': fmt(q_hold)},
        ],
        'welder_lines': welder_lines,
        'welder_finish': [
            {'step': '[로봇1] 모든 용접 완료 -> Idle 자세 복귀', 'sec': 2.5, 'path': fmt(INIT_Q)},
        ],
        'handler_return': [
            {'step': '[로봇2] 용접 완료 철판 들어 올림', 'sec': 1.5, 'path': fmt(q_above_hold)},
            {'step': '[로봇2] 공급 책상 방향으로 선회', 'sec': 2.0, 'path': fmt(q_mid)},
            {'step': '[로봇2] 공급 책상 위로 이동', 'sec': 2.0, 'path': fmt(q_lift_pick)},
            {'step': '[로봇2] 원래 자리에 철판 내려놓기', 'sec': 1.8, 'path': fmt(q_return_place), 'action': 'magnet_detach'},
            {'step': '[로봇2] 마그네틱 그리퍼 후퇴', 'sec': 1.5, 'path': fmt(q_retreat)},
            {'step': '[로봇2] Idle 자세 복귀', 'sec': 2.5, 'path': fmt(INIT_Q)},
        ],
    }

    with open(motion_out_path, 'w', encoding='utf-8') as f:
        yaml.dump(motion, f, allow_unicode=True, sort_keys=False, default_flow_style=None)

    print(f"모션 YAML 저장 완료: {motion_out_path}")
    print(f"로봇 1 (용접 2줄) IK 최대 위치 오차: {r1_max_err:.4f} mm")
    print(f"로봇 2 (마그네틱) IK 최대 위치 오차: {r2_max_err:.4f} mm")


if __name__ == '__main__':
    main()
