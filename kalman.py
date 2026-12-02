"""등속(CV) 칼만 필터. 상태 [x, y, vx, vy], 측정 [x, y] (라이다 클러스터 중심, 로봇 좌표계)."""
import numpy as np


class CVKalman:
    def __init__(self, z0, meas_std=0.30, accel_std=1.5, init_vel_std=3.0):
        """meas_std: 측정 잡음 [m] (클러스터 중심 흔들림 포함, 크게 잡을 것)
        accel_std: 프로세스 가속도 잡음 [m/s^2] (차량 가감속 정도)"""
        self.x = np.array([z0[0], z0[1], 0.0, 0.0])
        self.P = np.diag([meas_std**2, meas_std**2, init_vel_std**2, init_vel_std**2])
        self.R = np.eye(2) * meas_std**2
        self.q = accel_std**2
        self.H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])

    def predict(self, dt):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        # 이산 백색 가속도 모델
        g = np.array([[dt**2 / 2, 0], [0, dt**2 / 2], [dt, 0], [0, dt]])
        Q = g @ g.T * self.q
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def mahalanobis2(self, z):
        """데이터 연관(gating)용 마할라노비스 거리^2. 보통 > 9.21(χ², 2자유도, 99%)이면 다른 객체로 간주."""
        y = np.asarray(z, float) - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        return float(y @ np.linalg.solve(S, y))

    def update(self, z):
        y = np.asarray(z, float) - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P

    @property
    def pos(self):
        return self.x[:2].copy()

    @property
    def vel(self):
        return self.x[2:].copy()
