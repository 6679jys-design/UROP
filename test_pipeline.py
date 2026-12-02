"""합성 데이터 검증: 접근 차량 + 잡음 측정 → 칼만 → TTC → 속도 지령.
실행: python test_pipeline.py   (pytest도 가능)"""
import math
import numpy as np
from kalman import CVKalman
from ttc import compute_ttc, roi_length
from speed_controller import SpeedController


def test_ttc_basic():
    assert abs(compute_ttc((20, 0), (-5, 0), d_safe=0) - 4.0) < 1e-9
    assert math.isinf(compute_ttc((20, 0), (5, 0)))      # 멀어지는 객체
    assert math.isinf(compute_ttc((20, 0), (0, 0)))      # 정지 객체


def test_roi_length():
    # 식 (1) 직접 계산: T_req = 0.2+0.3+4/1+1 = 5.5, L = 3*5.5+2 = 18.5
    assert abs(roi_length(3, 0.2, 0.3, 4, 1, 1, 2) - 18.5) < 1e-9


def test_kalman_velocity_and_controller():
    rng = np.random.default_rng(0)
    dt, true_v = 0.1, -4.0           # 10 Hz 라이다, 차량 4 m/s로 접근
    kf, ctrl = None, SpeedController()
    pos = np.array([30.0, 0.5])
    ttc_hist, v_hist = [], []
    for k in range(60):
        pos = pos + np.array([true_v * dt, 0])
        z = pos + rng.normal(0, 0.25, 2)
        if kf is None:
            kf = CVKalman(z)
        else:
            kf.predict(dt)
            assert kf.mahalanobis2(z) < 9.21 * 3      # gating 통과
            kf.update(z)
        ttc = compute_ttc(kf.pos, kf.vel, d_safe=1.0)
        ttc_hist.append(ttc)
        v_hist.append(ctrl.step(ttc, dt))
    assert abs(kf.vel[0] - true_v) < 0.5, kf.vel      # 속도 추정 수렴
    assert v_hist[-1] < v_hist[5] or v_hist[-1] == 0  # 접근하며 감속
    assert all(abs(b - a) <= ctrl.d_max * dt + 1e-9 for a, b in zip(v_hist, v_hist[1:]))
    print(f"est vel={kf.vel.round(2)}  last TTC={ttc_hist[-1]:.2f}s  v_cmd={v_hist[-1]:.2f}")


if __name__ == "__main__":
    test_ttc_basic(); test_roi_length(); test_kalman_velocity_and_controller()
    print("OK")
