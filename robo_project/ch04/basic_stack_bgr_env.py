"""
basic_stack_bgr_env.py

기준 버전 : robosuite 1.5.2, mujoco 3.9.x, opencv-python
실행      : python basic_stack_rgb_env.py

준비      : 이 파일과 수업용 stack.py를 같은 폴더(ch04)에 두고, 그 폴더에서 실행
            (robosuite 설치 폴더의 stack.py는 바꾸지 않음 - import stack이 대신 등록)
"""

import os
import sys
import traceback

import cv2
import numpy as np
import robosuite as suite
import robosuite.macros as macros
from robosuite import load_composite_controller_config

import stack   # 같은 폴더의 수업용 stack.py로 "Stack" 환경 등록을 덮어씀 (suite.make 전에, 지우지 말것)
import time
macros.IMAGE_CONVENTION = "opencv"   # 이미지 위쪽 = 실제 위쪽 (suite.make 전에 설정)

# 로봇 컨트롤러 설정
config = load_composite_controller_config(robot="Panda")

cam_height = 840   # 이미지 크기 설정 (높이)
cam_width = 840    # 이미지 크기 설정 (너비)
act_period = 5     # 행동값 = 1/act_period = 0.2 -> 한 스텝 목표 1cm 위로
init_z_pos = 1.2   # 로봇 초기 높이 (단위 : meter)
MAX_STEPS = 300    # 홈 포즈 이동 최대 스텝
SHOW_MS = 10000    # 이미지 표시 시간 [ms] (아무 키나 누르면 바로 종료)

# 환경 인스턴스 생성
env = suite.make(
    env_name="Stack",
    robots="Panda",
    controller_configs=config,

    has_renderer=False,              # 화면 창 없음 (cv2.imshow로 확인)
    has_offscreen_renderer=True,     # 카메라 이미지 생성에 필요
    use_camera_obs=True,             # 관측값에 카메라 이미지 포함
    camera_depths=True,              # 깊이 이미지도 함께

    camera_names=["agentview", "birdview"],
    camera_heights=cam_height,
    camera_widths=cam_width,
)
env.reset()

def set_camera_pos(name, pos):
    """카메라 위치를 코드에서 바꾼다 (수업용 table_arena.xml 45 · 47줄과 같은 값)"""
    cam_id = env.sim.model.camera_name2id(name)
    env.sim.model.cam_pos[cam_id] = pos
    env.sim.forward()

set_camera_pos("birdview", [0, 0, 1.5])
set_camera_pos("agentview", [1.2, 0, 2.2])
EEF = env.sim.model.body_name2id("gripper0_right_eef")

ok = False
try:
    # 로봇의 홈 포즈로 이동 (z = 1.2 m 근처까지 위로)
    for n in range(MAX_STEPS):
        action = np.array([0, 0, 1 / act_period, 0, 0, 0, 0])
        obs, reward, done, info = env.step(action)
        robot_pos = env.sim.data.body_xpos[EEF]
        if abs(robot_pos[2] - init_z_pos) <= 0.05:
            break
    print(f"홈 포즈 : {n + 1} 스텝, 그리퍼 높이 {robot_pos[2]:3f} m")

    # 변환 없이 그대로 표시 -> 빨간 큐브가 파랗게 보임
    agentview_ing = obs["agentview_image"]   # 실제 순서 : RGB
    birdview_ing = obs["birdview_image"]
    cv2.imshow("agentview", agentview_ing)   # imshow는 BGR로 해석
    cv2.imshow("birdview", birdview_ing)
    cv2.waitKey(SHOW_MS) # 창을 실제로 그림
    ok = True
except KeyboardInterrupt:
    print("\n사용자가 중단했습니다.")
except Exception:                                   # 그 밖의 오류 : 내용을 보여 준다
    traceback.print_exc()
finally:
    cv2.destroyAllWindows()
    env.close()
    print("종료합니다.")
    sys.stdout.flush()
    os._exit(0 if ok else 1)