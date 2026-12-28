"""
rgbd_view.py - 같은 카메라의 RGB(색)와 Depth(거리)를 나란히 보여 준다.

기준 버전 : robosuite 1.5.2, mujoco 3.9.x (3.10 미만)
실행      : python rgbd_view.py   (종료 : 창에서 q 또는 Esc)
필요      : opencv-python, h5py (camera_utils import에 필요)

Ch03 20쪽 check_camera.py에 깊이 이미지 표시를 더한 것.
"""
import numpy as np
import cv2
import robosuite as suite
import robosuite.macros as macros
from robosuite import load_composite_controller_config
from robosuite.utils.camera_utils import get_real_depth_map

macros.IMAGE_CONVENTION = "opencv"     # 위아래 뒤집힘 방지 (suite.make 전에, 19쪽)

CAM = "birdview"                       # 위에서 내려다 보는 카메라 (agentview로 바꿔도 됨)
SIZE = 480                             # 이미지 크기 [픽셀]
N_STEPS = 500

config = load_composite_controller_config(robot="Panda")
env = suite.make(
    env_name="Lift",
    robots="Panda",
    controller_configs=config,
    has_renderer=False,                # 시뮬레이션 창 없음
    has_offscreen_renderer=True,       # 카메라 이미지를 만들기 위해 필요
    use_camera_obs=True,
    camera_names=[CAM],
    camera_heights=SIZE,
    camera_widths=SIZE,
    camera_depths=True,                # 깊이 이미지 추가 -> RGB-D
)
obs = env.reset()

for i in range(N_STEPS):
    action = np.random.randn(env.action_dim) * 0.3          # 팔을 조금씩 움직임
    obs, reward, done, info = env.step(action)

    # -- RGB : robosuite는 RGB, OpenCV는 BGR --
    rgb = obs[f"{CAM}_image"]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    # -- Depth : 0~1 정규화 값 -> 실제 거리 [m] -> 보기 좋게 색 입히기 --
    depth_m = get_real_depth_map(env.sim, obs[f"{CAM}_depth"])[..., 0]   # (H, W) [m]
    near, far = np.percentile(depth_m, 1), np.percentile(depth_m, 99)    # 화면에 보이는 거리 범위
    depth_8u = np.clip((depth_m - near) / (far - near + 1e-6) * 255, 0, 255).astype(np.uint8)
    depth_color = cv2.applyColorMap(255 - depth_8u, cv2.COLORMAP_JET)    # 가까울수록 빨강

    # -- 글자 넣고 나란히 붙이기 --
    cv2.putText(bgr, "RGB", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(depth_color, f"Depth {near:.2f}~{far:.2f} m", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.imshow("RGB-D", np.hstack([bgr, depth_color]))

    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), 27) or done:
        break

cv2.destroyAllWindows()
env.close()
