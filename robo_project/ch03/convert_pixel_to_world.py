"""
convert_pixel_to_world.py - 검출한 큐브 픽셀 좌표를 월드 좌표로 바꾸고 실제 위치와 비교한다. (이전버전 p.32~35)
get_camera_transform_matrix -> np.linalg.inv -> transform_from_pixels_to_world
※ 깊이 이미지는 큐브 윗면까지의 거리 -> z는 큐브 중심보다 약 2 cm 높게 나온다

기준 버전 : robosuite 1.5.2, mujoco 3.9.x, opencv-python, h5py
실행      : python convert_pixel_to_world.py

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
INIT_Z = 1.5                    # 로봇을 올릴 높이 [m] (버드뷰 화면 밖으로)
BIRDVIEW_POS = [0, 0, 1.5]      # 이전버전 table_arena.xml 45줄 수정값
AGENTVIEW_POS = [1.2, 0, 2.2]   # 이전버전 table_arena.xml 47줄 수정값
CUBE_HALF = 0.02                # 큐브 반 높이 [m] (깊이 z는 윗면 -> 이만큼 내려 잡음)
STEP_MAX = 0.05                 # OSC_POSE : 행동 1.0 = 5 cm
MAX_STEPS = 500
SHOW_MS = 2000                  # 검출 결과 화면 유지 [ms]
END_PAUSE = 2.0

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


def set_camera_pos(name, pos):
    cam_id = env.sim.model.camera_name2id(name)
    env.sim.model.cam_pos[cam_id] = pos
    env.sim.forward()


def show(name, rgb, wait=1):
    cv2.imshow(name, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    cv2.waitKey(wait)


def move_axis(axis, target, tol, grip, label, hold_xy=None):
    """axis 방향으로 target까지 이동하며 agentview를 보여 준다.
    hold_xy=(x, y)를 주면 z로 내려가는 동안 x·y도 그 위치로 계속 맞춘다
    (긴 거리를 내려가면 그리퍼가 1 cm 이상 밀려 잡기에 실패하는 것을 막음)"""
    obs = None
    for n in range(MAX_STEPS):
        pos = env.sim.data.body_xpos[EEF]
        dist = target - pos[axis]
        if abs(dist) <= tol:
            break
        action = np.zeros(7)
        action[axis] = np.clip(dist / STEP_MAX, -1, 1)
        if hold_xy is not None:
            action[0] = np.clip((hold_xy[0] - pos[0]) / STEP_MAX, -1, 1)
            action[1] = np.clip((hold_xy[1] - pos[1]) / STEP_MAX, -1, 1)
        action[6] = grip
        obs, reward, done, info = env.step(action)
        show("agentview", obs["agentview_image"])
    print(f"{label:<8}: {n} 스텝, 남은 거리 {abs(dist) * 100:.2f} cm")
    return obs


def hold(grip, steps):
    obs = None
    for _ in range(steps):
        obs, reward, done, info = env.step(np.array([0, 0, 0, 0, 0, 0, grip]))
        show("agentview", obs["agentview_image"])
    return obs


set_camera_pos("birdview", BIRDVIEW_POS)
set_camera_pos("agentview", AGENTVIEW_POS)

ok = False
try:
    # 로봇을 INIT_Z로 올림 (그리퍼 열림)
    obs = move_axis(2, INIT_Z, 0.05, -1, "초기 위치")

    # -- ② 큐브 픽셀 위치 검출 --------------------------
    color = obs["birdview_image"].copy()                  # RGB
    gray = cv2.cvtColor(color, cv2.COLOR_RGB2GRAY)        # 흑백
    edges = cv2.Canny(gray, threshold1=200, threshold2=200)      # 가장자리
    contours, _ = cv2.findContours(edges.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    approx = None
    for contour in contours:
        if len(contour) >= 4:                            # 점이 4개 이상인 윤곽만
            poly = cv2.approxPolyDP(contour, 0.04 * cv2.arcLength(contour, True), True)
            if len(poly) == 4:                           # 꼭짓점 4개 -> 사각형
                approx = poly
                cv2.drawContours(color, [approx], 0, (0, 255, 0), 2)
    if approx is None:
        print("큐브(꼭짓점 4개 윤곽)를 찾지 못했습니다.")
        raise SystemExit

    average_width = int(np.mean(approx[:, 0, 0]))     # 꼭짓점 4개의 평균 = 중심
    average_height = int(np.mean(approx[:, 0, 1]))
    cv2.circle(color, (average_width, average_height), radius=5, color=(0, 0, 255), thickness=-1)  # 파란 점 (큐브가 빨간색이라 빨간 점은 안 보임)
    print(f"큐브 픽셀 : (height, width) = ({average_height}, {average_width})")
    show("birdview", color, SHOW_MS)

    # -- ③ 픽셀 -> 월드 좌표 --------------------------
    depth_img = get_real_depth_map(env.sim, obs["birdview_depth"])     # 실제 거리 [m]
    world_to_cam_matrix = get_camera_transform_matrix(
        sim=env.sim, camera_name="birdview", camera_height=CAM_HEIGHT, camera_width=CAM_WIDTH
    )
    cam_to_world_matrix = np.linalg.inv(world_to_cam_matrix)             # 역 행렬
    cube_pos = transform_from_pixels_to_world(
        pixels=np.array([average_height, average_width]),
        depth_map=depth_img,
        camera_to_world_transform=cam_to_world_matrix,
    )
    real_pos = env.sim.data.body_xpos[CUBE]
    print(f"cube_pos (카메라) : {np.round(cube_pos, 4)}")
    print(f"real_pos (실제)   : {np.round(real_pos, 4)}")
    print(f"차이  [cm]        : {np.round((cube_pos - real_pos) * 100, 2)}")

    ok = True
    time.sleep(END_PAUSE)
except KeyboardInterrupt:
    print("\n사용자가 중단했습니다.")
except Exception:                                    # 그 밖의 오류 : 내용을 보여 준다
    traceback.print_exc()
finally:
    cv2.destroyAllWindows()
    env.close()
    print("종료합니다.")
    sys.stdout.flush()
    os._exit(0 if ok else 1)
