"""
check_camera.py - robosuite 카메라 센서 이미지를 OpenCV 창으로 본다.

기준 버전 : robosuite 1.5.2, mujoco 3.9.x, opencv-python
실행      : python check_camera.py

camera_names에 "birdview"를 추가하면 위에서 내려다본 이미지도 얻는다 (버드뷰 실습).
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

macros.IMAGE_CONVENTION = "opencv"     # 이미지 위쪽 = 실제 위쪽 (suite.make 전에 설정)

# -- 옵션 ---------------------------------------------
CAMERA_NAMES = ["agentview", "birdview"]   # 볼 카메라 (frontview, sideview 도 있음)
CAM_HEIGHT = 840                           # 이미지 높이 [픽셀]
CAM_WIDTH = 840                            # 이미지 너비 [픽셀]
N_STEPS = 300
END_PAUSE = 2.0

config = load_composite_controller_config(robot="Panda")
env = suite.make(
    env_name="Lift",
    robots="Panda",
    controller_configs=config,
    has_renderer=False,               # True -> False : env.render() 창은 쓰지 않음
    has_offscreen_renderer=True,      # False -> True : 카메라 이미지를 만들기 위해 필요
    use_camera_obs=True,              # False -> True : obs에 카메라 이미지 포함
    camera_depths=True,               # 깊이 이미지도 포함 (obs["agentview_depth"])
    camera_names=CAMERA_NAMES,
    camera_heights=CAM_HEIGHT,
    camera_widths=CAM_WIDTH,
)
obs = env.reset()
print({k: v.shape for k, v in obs.items() if k.endswith("_image") or k.endswith("_depth")})


def show(name, rgb):
    """robosuite의 RGB 이미지를 OpenCV 창에 표시"""
    cv2.imshow(name, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


ok = False
try:
    for i in range(N_STEPS):
        action = np.random.randn(env.action_dim)
        obs, reward, done, info = env.step(action)
        for cam in CAMERA_NAMES:
            show(cam, obs[f"{cam}_image"])        # env.render() 대신 cv2로 화면 확인
        if cv2.waitKey(1) & 0xFF == ord("q"):     # q 키로 중간 종료
            break
        if done:
            break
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
