"""좌표계 변환과 poses.csv -> 로봇 속도.

RealSense(depth3d 규약): X 오른쪽, Y 아래, Z 앞
로봇/라이다(cpp 코드 규약): x 전방, y 좌측, z 상방
"""
import csv
import numpy as np

# 카메라축 -> 로봇축 (x=Z, y=-X, z=-Y). det=+1 (순수 회전)
C_CAM_TO_ROBOT = np.array([[0.0, 0.0, 1.0],
                           [-1.0, 0.0, 0.0],
                           [0.0, -1.0, 0.0]])


def cam_points_to_robot(P):
    """(N,3) RealSense 좌표 -> 로봇 좌표. 카메라 장착 위치/각도 보정은 포함하지 않음(extrinsics 별도)."""
    return np.asarray(P, float) @ C_CAM_TO_ROBOT.T


def read_poses(path):
    """build_map.py가 만든 poses.csv. T = world<-camera 3x4. 반환: dict of arrays."""
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    t = np.array([float(r["time_s"]) for r in rows])
    T = np.array([[float(r[f"T{i}{j}"]) for i in range(3) for j in range(4)] for r in rows]).reshape(-1, 3, 4)
    deg = np.array([int(r["degenerate"]) for r in rows])
    fit = np.array([float(r["fitness"]) for r in rows])
    return dict(frame=np.array([int(r["frame"]) for r in rows]), t=t, T=T, degenerate=deg, fitness=fit)


def body_velocity(T, t):
    """프레임 k -> k+1 의 로봇 몸체 좌표 속도.
    반환 (t_mid, vx[전방 m/s], vy[좌측 m/s], yaw_rate[rad/s, 반시계(+)]). 길이 N-1.
    카메라 좌표의 이동량을 계산한 뒤 C로 로봇축에 옮긴다."""
    R, p = T[:, :, :3], T[:, :, 3]
    dt = np.diff(t)
    with np.errstate(divide="ignore", invalid="ignore"):
        # 카메라 k 좌표계에서 본 이동량
        d_cam = np.einsum("kji,kj->ki", R[:-1], p[1:] - p[:-1])
        d_rob = d_cam @ C_CAM_TO_ROBOT.T
        R_rel = np.einsum("kji,kjl->kil", R[:-1], R[1:])       # R_k^T R_{k+1} (카메라 좌표)
        R_rob = np.einsum("ij,kjl,ml->kim", C_CAM_TO_ROBOT, R_rel, C_CAM_TO_ROBOT)
        yaw = np.arctan2(R_rob[:, 1, 0], R_rob[:, 0, 0])
        vx, vy, wz = d_rob[:, 0] / dt, d_rob[:, 1] / dt, yaw / dt
    return 0.5 * (t[:-1] + t[1:]), vx, vy, wz
