"""TTC 기반 속도 지령. 구간별 목표속도 + 가감속 제한.

TTC >= ttc_free            : v_cruise (평상 주행)
ttc_stop < TTC < ttc_free  : 선형 감속
TTC <= ttc_stop            : 0 (정지 / 대피 공간 이동은 상위 상태기계가 결정)
"""
import math


class SpeedController:
    def __init__(self, v_cruise=1.0, ttc_free=6.0, ttc_stop=1.5, a_max=0.8, d_max=1.5):
        if not 0 < ttc_stop < ttc_free:
            raise ValueError("0 < ttc_stop < ttc_free 이어야 함")
        self.v_cruise, self.ttc_free, self.ttc_stop = v_cruise, ttc_free, ttc_stop
        self.a_max, self.d_max = a_max, d_max  # 가속/감속 한계 [m/s^2]
        self.v = 0.0

    def target(self, ttc):
        if math.isinf(ttc) or ttc >= self.ttc_free:
            return self.v_cruise
        if ttc <= self.ttc_stop:
            return 0.0
        return self.v_cruise * (ttc - self.ttc_stop) / (self.ttc_free - self.ttc_stop)

    def step(self, ttc, dt):
        """현재 속도에서 목표 속도로 가감속 제한을 두고 이동한 속도를 반환."""
        tgt = self.target(ttc)
        dv = tgt - self.v
        dv = min(dv, self.a_max * dt) if dv > 0 else max(dv, -self.d_max * dt)
        self.v += dv
        return self.v
