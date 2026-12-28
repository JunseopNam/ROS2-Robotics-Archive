"""
mini_project.py - 미니 프로젝트: 센서로 찾고 · 집고 · 옮기기

기준 버전 : robosuite 1.5.2, mujoco 3.9.x, opencv-python
실행      : python mini_project.py

시나리오
1. 버드뷰로 큐브를 찾아 월드 좌표 계산
2. 큐브 위로 가서 내려가 잡기
3. 들어 올려 목표 위치(TARGET) 위로 옮기기
4. 내려가다 힘 센서로 테이블에 닿으면 멈추고 놓기
5. 놓인 위치와 목표의 차이 확인
"""
import os
import sys
import time
import traceback

import cv2
import numpy as np
import robosuite as suite
import robosuite.macros as macros
from robosuite import load_composite_controller_config
from robosuite.utils.camera_utils import (
    get_camera_transform_matrix,
    get_real_depth_map,
    transform_from_pixels_to_world,
)

macros.IMAGE_CONVENTION = "opencv"     # 픽셀 좌표와 카메라 행렬의 방향을 맞춤 (suite.make 전에)

# -- 옵션 ---------------------------------------------
CAM_HEIGHT = 840
CAM_WIDTH = 840
INIT_Z = 1.40                          # 로봇을 올릴 높이 [m] (버드뷰 화면 밖으로)
BIRDVIEW_POS = [0, 0, 1.5]             # table_arena.xml 45줄 수정값
AGENTVIEW_POS = [1.2, 0, 2.2]          # table_arena.xml 47줄 수정값
STEP_MAX = 0.05                        # OSC_POSE : 행동 1.0 = 5 cm
MAX_STEPS = 500
SHOW_MS = 1500                         # 검출 결과 화면 유지 [ms]
END_PAUSE = 2.0
FORCE_LIMIT = 10.0                     # [N] 테이블 닿음 판단 기준
TARGET_XY = np.array([0.05, 0.15])     # 내려놓을 목표 위치 [m] (5 cm, 15 cm)
PLACE_TOL = 0.02                       # 최종 목표 허용 오차 [m] (2 cm)
NUM_TRIALS = 5                         # 반복 횟수
CUBE_HALF = 0.02                       # 큐브 반 높이 [m] (깊이 z는 윗면 -> 이만큼 더 내려 잡음)

# -- ① 환경 생성 -------------------------------------
config = load_composite_controller_config(robot="Panda")
env = suite.make(
    env_name="Lift",
    robots="Panda",
    controller_configs=config,
    has_renderer=False,
    has_offscreen_renderer=True,
    use_camera_obs=True,
    camera_depths=True,
    camera_names=["agentview", "birdview"],
    camera_heights=CAM_HEIGHT,
    camera_widths=CAM_WIDTH,
    horizon=3000,
)
env.reset()

EEF = env.sim.model.body_name2id("gripper0_right_eef")
CUBE = env.sim.model.body_name2id("cube_main")
robot_pos_init = env.sim.data.body_xpos[EEF].copy()
DT = 1.0 / env.control_freq            # 한 스텝 = 0.05 초 (20 Hz)


def set_camera_pos(name, pos):
    cam_id = env.sim.model.camera_name2id(name)
    env.sim.model.cam_pos[cam_id] = pos
    env.sim.forward()


def show(name, rgb, wait=1):
    cv2.imshow(name, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    cv2.waitKey(wait)


def detect_cube(obs):
    """이미지만 보고 큐브 월드 좌표를 돌려준다.
    Canny -> findContours -> approxPolyDP -> 중심 / 깊이 + 변환 행렬 -> 월드 좌표
    """
    color = obs["birdview_image"].copy()                  # RGB
    gray = cv2.cvtColor(color, cv2.COLOR_RGB2GRAY)        # 흑백
    edges = cv2.Canny(gray, threshold1=200, threshold2=200)
    contours, _ = cv2.findContours(edges.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    approx = None
    for contour in contours:
        if len(contour) >= 4:                             # 점이 4개 이상인 윤곽만
            poly = cv2.approxPolyDP(contour, 0.04 * cv2.arcLength(contour, True), True)
            if len(poly) == 4:                            # 꼭짓점 4개 -> 사각형
                approx = poly
                cv2.drawContours(color, [approx], 0, (0, 255, 0), 2)

    if approx is None:
        print("큐브(꼭짓점 4개 윤곽)를 찾지 못했습니다.")
        return None

    average_width = int(np.mean(approx[:, 0, 0]))
    average_height = int(np.mean(approx[:, 0, 1]))
    cv2.circle(color, (average_width, average_height), radius=5, color=(0, 0, 255), thickness=-1)
    print(f"큐브 픽셀 : (height, width) = ({average_height}, {average_width})")
    show("birdview", color, SHOW_MS)

    depth_img = get_real_depth_map(env.sim, obs["birdview_depth"])     # 실제 거리 [m]
    world_to_cam_matrix = get_camera_transform_matrix(
        sim=env.sim, camera_name="birdview", camera_height=CAM_HEIGHT, camera_width=CAM_WIDTH
    )
    cam_to_world_matrix = np.linalg.inv(world_to_cam_matrix)           # 역 행렬
    cube_world = transform_from_pixels_to_world(
        pixels=np.array([average_height, average_width]),
        depth_map=depth_img,
        camera_to_world_transform=cam_to_world_matrix,
    )
    print(f"cube_pos (카메라) : {np.round(cube_world, 4)}")
    print(f"real_pos (실제)   : {np.round(obs['cube_pos'], 4)}")
    print(f"차이  [cm]        : {np.round((cube_world - obs['cube_pos']) * 100, 2)}")
    return cube_world    # [x, y, z_윗면]


def ee_force_z():
    """엔드 이펙터 힘 센서의 z 성분 [N]"""
    return robot.ee_force["right"][2]


def move_axis(axis, target, tol, grip, check_force=False):
    """한 축 이동. Z축 이동 시 X·Y를 고정하고, check_force=True면 닿을 때 멈춘다.
    반환: (스텝 수, 상태 문자열, 최신 obs)
    """
    obs = None
    target_pos = env.sim.data.body_xpos[EEF].copy()
    target_pos[axis] = target

    for n in range(MAX_STEPS):
        pos = env.sim.data.body_xpos[EEF]

        action = np.zeros(7)
        action[:3] = np.clip((target_pos - pos) / STEP_MAX, -1, 1)
        action[6] = grip

        obs, reward, done, info = env.step(action)
        show("agentview", obs["agentview_image"])

        if check_force and n >= 3 and ee_force_z() > FORCE_LIMIT:
            print(f"--> {n} 스텝에서 접촉 (Fz = {ee_force_z():.1f} N)")
            obs = hold(-1, 20)
            return n, "힘감지", obs

        dist_after = target - env.sim.data.body_xpos[EEF][axis]
        if abs(dist_after) <= tol:
            obs = hold(grip, 3)
            return n, "도착", obs

    return MAX_STEPS, "시간초과", obs


def hold(grip, steps):
    """팔을 멈추고 그리퍼만 열거나 닫는다"""
    obs = None
    for _ in range(steps):
        obs, reward, done, info = env.step(np.array([0, 0, 0, 0, 0, 0, grip]))
        show("agentview", obs["agentview_image"])
    return obs


ok = False
results = []

try:
    for trial in range(1, NUM_TRIALS + 1):        # 5번 반복
        obs = env.reset()
        robot = env.robots[0]                     # reset 후 새 로봇 객체로 갱신
        set_camera_pos("birdview", BIRDVIEW_POS)  # reset 후 카메라 위치 재적용
        set_camera_pos("agentview", AGENTVIEW_POS)
        cube_init_z = obs["cube_pos"][2]

        # 1) 찾기
        _, _, obs = move_axis(2, INIT_Z, 0.05, -1)
        cube = detect_cube(obs)
        if cube is None:
            results.append((trial, None, None, False, "큐브 검출 실패"))
            continue

        err_detect = np.linalg.norm(cube[:2] - obs["cube_pos"][:2])

        # 2) 잡기
        move_axis(2, robot_pos_init[2], PLACE_TOL, -1)
        move_axis(0, cube[0], 0.002, -1)
        move_axis(1, cube[1], 0.002, -1)
        move_axis(2, cube[2] - CUBE_HALF, 0.005, -1)
        hold(1, 20)
        _, _, obs = move_axis(2, robot_pos_init[2], PLACE_TOL, 1)
        lifted = obs["cube_pos"][2] > (cube_init_z + 0.05)

        # 3) 옮겨 놓기
        move_axis(1, TARGET_XY[1], 0.005, 1)
        move_axis(0, TARGET_XY[0], 0.005, 1)
        _, place_status, _ = move_axis(2, -5, PLACE_TOL, 1, True)
        _, _, obs = move_axis(2, robot_pos_init[2], PLACE_TOL, -1)  # 최신 obs 갱신

        # 4) 오차 계산 및 판정
        err_place = np.linalg.norm(obs["cube_pos"][:2] - TARGET_XY)
        print(f"\n[{trial}회차] 검출 오차: {err_detect * 100:.2f} cm | 목표 오차: {err_place * 100:.2f} cm")

        if not lifted:
            success, reason = False, "큐브 파지 실패 (공중에 들리지 않음)"
        elif place_status != "힘감지":
            success, reason = False, f"힘 감지 실패 ({place_status})"
        elif err_place > PLACE_TOL:
            success, reason = False, f"목표 오차 초과 ({err_place * 100:.2f} cm)"
        else:
            success, reason = True, "-"

        results.append((trial, err_detect * 100, err_place * 100, success, reason))

    # -- 결과표 출력 ------------------------------------
    print("\n" + "=" * 68)
    print(f"{'회차':^4} | {'검출XY오차[cm]':^14} | {'목표오차[cm]':^12} | {'결과':^4} | 실패 원인")
    print("-" * 68)
    success_cnt = 0
    for trial, det_err, plc_err, success, reason in results:
        if success:
            success_cnt += 1
        det_str = f"{det_err:.2f}" if det_err is not None else "-"
        plc_str = f"{plc_err:.2f}" if plc_err is not None else "-"
        res_str = "성공" if success else "실패"
        print(f"{trial:^4} | {det_str:^14} | {plc_str:^12} | {res_str:^4} | {reason}")
    print("=" * 68)
    print(f"총 성공 : {success_cnt} / {NUM_TRIALS}")

    ok = True
    time.sleep(END_PAUSE)
except KeyboardInterrupt:
    print("\n사용자가 중단했습니다.")
except Exception:
    traceback.print_exc()
finally:
    cv2.destroyAllWindows()
    env.close()
    print("종료합니다.")
    sys.stdout.flush()
    os._exit(0 if ok else 1)