"""좌표 변환 검증. 실행: python test_frames.py"""
import numpy as np
from frames import C_CAM_TO_ROBOT, cam_points_to_robot, body_velocity


def test_axes():
    assert abs(np.linalg.det(C_CAM_TO_ROBOT) - 1) < 1e-12
    P = cam_points_to_robot([[0, 0, 5],    # 카메라 앞(+Z)   -> 로봇 전방 +x
                             [2, 0, 0],    # 카메라 오른쪽(+X) -> 로봇 -y (우측)
                             [0, -1, 0]])  # 카메라 위(-Y)   -> 로봇 +z
    assert np.allclose(P, [[5, 0, 0], [0, -2, 0], [0, 0, 1]])


def _poses(vz=0.0, vx_cam=0.0, w_cam_y=0.0, n=11, dt=0.1):
    """카메라가 +Z로 vz, +X로 vx_cam 이동하며 Y축(아래) 둘레로 w_cam_y rad/s 회전하는 궤적."""
    T = np.zeros((n, 3, 4)); t = np.arange(n) * dt
    for k in range(n):
        a = w_cam_y * t[k]
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        T[k, :, :3] = R
        T[k, :, 3] = [vx_cam * t[k], 0, vz * t[k]]  # world 좌표 위치 (world 축 = 시작 카메라 축)
    return T, t


def test_forward_speed():
    T, t = _poses(vz=1.5)
    _, vx, vy, wz = body_velocity(T, t)
    assert np.allclose(vx, 1.5) and np.allclose(vy, 0) and np.allclose(wz, 0)


def test_leftward_and_yaw():
    # 카메라 -X 방향 이동 = 로봇 좌측(+y)
    T, t = _poses(vx_cam=-0.5)
    _, vx, vy, _ = body_velocity(T, t)
    assert np.allclose(vy, 0.5) and np.allclose(vx, 0)
    # 카메라 Y(아래)축 +회전은 위에서 볼 때 시계방향 -> 로봇 yaw(반시계 +)는 음수
    T, t = _poses(w_cam_y=0.2)
    _, _, _, wz = body_velocity(T, t)
    assert np.allclose(wz, -0.2, atol=1e-9)


if __name__ == "__main__":
    test_axes(); test_forward_speed(); test_leftward_and_yaw(); print("OK")
