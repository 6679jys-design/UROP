"""골목 속도 제어 시뮬레이터 (1차원 종방향): 가짜 장애물 + 센서 모델 + 트랙 단위 칼만 퓨전 + TTC/MPC 제어 + 로봇 동역학.

사용:
  python sim.py demo [scenario] [ctrl=mpc|ttc] [sensor=fused|lidar|depth] [out.png]   한 번 돌려 그림 저장
  python sim.py sweep [out_dir]                                                       시나리오 x 센서 x 제어기 x 난수 반복
  python sim.py list                                                                  시나리오 목록

구성(모두 파라미터는 Cfg 에 모음):
  World   : 장애물 목록(위치 s, 속도 v, 차선 점유 구간, 정지/양보 규칙). 로봇은 s=0 에서 출발, 목표 s=goal.
  Sensors : 라이다(25 Hz, 잡음 L0+L1 d) / depth(30 Hz, 잡음 C0+C1 d^2, 결측 확률, 최대거리) + 오검출.
            잡음 계수는 fusion_clearance.py 와 같은 값(실측 기반 가정).
  Tracker : 장애물별 1차원 CV 칼만(상태 [d, v_rel]), 마할라노비스 게이팅, 두 센서를 같은 트랙에 갱신.
  Control : 'ttc' = speed_controller.SpeedController(구간별 목표속도),  'mpc' = 샘플링 MPC(거리 제약 + 제동거리 종단 제약).
  Plant   : 지령속도 -> 지연 -> 1차 지연(tau) -> 가감속 한계. 제어기가 아는 한계와 실제 한계를 따로 둘 수 있음.
실제 로봇(ROMO-B)의 가감속/지연 값은 아직 모르므로 기본값은 가정값이다. 측정되면 Cfg 만 바꾸면 된다."""
import csv
import math
import os
import sys
from dataclasses import dataclass, field, replace

import numpy as np

from speed_controller import SpeedController


# ----------------------------------------------------------------------------- 설정
@dataclass
class Cfg:
    dt: float = 0.01
    t_max: float = 90.0
    goal: float = 40.0
    v_cruise: float = 1.0
    d_safe: float = 1.0
    # 센서
    lidar_hz: float = 25.0
    depth_hz: float = 30.0
    L0: float = 0.06
    L1: float = 0.004
    C0: float = 0.03
    C1: float = 0.0037
    noise_scale: float = 1.0
    lidar_range: float = 30.0
    depth_range: float = 8.0
    depth_dropout: float = 0.12           # 로그 추정(calib_report.txt [C]): 라이다가 8 m 이내로 본 시각 650회 중 depth 무효 12%
    lidar_dropout: float = 0.01           # 로그 추정: depth 가 본 649회 중 라이다 무효 0회(상한 약 0.5%), 보수적으로 1%
    false_pos: float = 0.01              # 스캔당 오검출 확률
    # 연속 결측(블랙아웃): blk_period 초마다 *_blk_s 초 동안 그 센서 측정이 전혀 없다 (0 = 없음)
    blk_period: float = 5.0
    lidar_blk_s: float = 0.0
    depth_blk_s: float = 0.0
    # 우선순위 선택 융합 (sensor="priority"): 라이다 트랙 우선, depth 는 빈틈 채우기
    prio_closer: float = 1.0             # depth 가 라이다보다 이만큼 이상 가까운 것을 보면 depth 거리에 반응 [m]
    fill_v: str = "min"                  # depth 거리를 쓸 때의 상대속도: static(정지 물체로 가정) / depth(추정값) / min(둘 중 더 빨리 다가오는 쪽)
    ego_noise: float = 0.02             # 오도메트리 속도 잡음 [m/s]
    # 트래커
    qa: float = 1.0
    gate: float = 9.0
    confirm_hits: int = 5                 # 확정 조건: 최근 confirm_win 초 안에 측정 confirm_hits 개 이상
    confirm_win: float = 0.4
    gate_abs: float = 1.0                 # 마할라노비스 게이트와 별개로, 예측 거리와 측정 거리 차이의 절대 상한 [m]
    max_miss_s: float = 0.5
    max_sd: float = 1.5                   # 위치 불확실성이 이보다 커지면 트랙 삭제(가짜 트랙 방지)
    # 로봇(실제)
    a_max: float = 0.8
    d_max: float = 1.5
    tau: float = 0.3
    latency: float = 0.15
    lat_err: float = 0.0                  # 지연 보상 MPC 가 믿는 지연 = latency + lat_err (불일치 실험)
    # 제어기가 믿는 한계 (실제와 다르게 두면 모델 불일치 실험)
    ctrl_a_max: float = 0.8
    ctrl_d_max: float = 1.5
    ctrl_hz: float = 10.0
    ctrl: str = "mpc"
    sensor: str = "fused"
    # TTC 제어기
    ttc_free: float = 6.0
    ttc_stop: float = 2.0
    # MPC
    horizon: int = 20
    h_dt: float = 0.2
    w_v: float = 1.0
    w_a: float = 0.2
    w_j: float = 0.5
    margin: float = 0.4                   # 모델 오차 여유 [m] (정지 지연/가감속 모델 불일치 대비)
    sigma_k: float = 2.0                 # 거리 불확실성 여유 [표준편차 배수]
    worst_case_stop: bool = True          # 앞 장애물이 멀어지고 있어도 멈출 수 있다고 가정
    cmd_legacy: bool = False              # True: 지령 = v_ego + a*dt (초기 구현, 실제 가속도가 의도의 1/3). False: 지령 누적(기본)
    # 장애물 종류별 정책 (ctrl=mpc_cls). 모두 가정값이며 d_safe/margin/cap/cap_range 를 바꿔 조정한다.
    measure_width: bool = False           # 라이다가 장애물 폭(클러스터 y 범위)도 재서 트랙에 평균 저장
    width_noise: float = 0.12
    v_static: float = 0.3                 # 절대속도가 이보다 작으면 '정지 물체'
    w_car: float = 1.2                    # 이동 물체 중 폭이 이 이상이면 '차량'
    policy: dict = field(default_factory=lambda: {
        # d_safe: 목표 안전거리 [m], margin: MPC 여유 [m], cap: 근처에서의 속도 상한 [m/s], cap_range: 상한이 걸리는 거리 [m]
        "static": dict(d_safe=1.0, margin=0.4, cap=0.7, cap_range=5.0),
        "person": dict(d_safe=1.5, margin=0.4, cap=0.6, cap_range=8.0),
        "car":    dict(d_safe=3.0, margin=0.6, cap=0.5, cap_range=15.0),
    })


# ----------------------------------------------------------------------------- 세계
@dataclass
class Obstacle:
    s0: float                       # 초기 위치 [m] (또는 rel=True 면 t_in 시점 로봇 앞 거리)
    v: float                        # 속도 [m/s] (+ = 진행 방향)
    t_in: float = 0.0               # 차선 점유 시작
    t_out: float = 1e9              # 차선 점유 종료
    stop_at: float = None           # 이 위치에 도달하면 정지
    yield_gap: float = None         # 로봇과의 실제 간격이 이보다 작아지면 차선에서 비켜남
    yield_delay: float = 0.5
    rel: bool = False
    kind: str = "person"            # 표시/평가용 (제어기는 센서로 추정한 종류만 쓴다)
    width: float = 0.5              # 실제 폭 [m] (라이다가 잰다)
    trig_s: float = None            # 로봇이 이 위치에 도달하면 로봇 앞 s0 m 에 나타남(경로 위 사건용)
    life: float = None              # 나타난 뒤 이 시간이 지나면 차선에서 사라짐
    clear_wait: float = None        # 로봇이 가까이(6 m 이내)에서 이 시간 정지해 있으면 사라짐(경로 생성이 비켜 갈 길을 찾았다고 가정)
    refuge_ok: bool = False         # 로봇이 정지(대피)해 있는 동안은 지나가도 충돌로 세지 않음(차량이 비켜 지나감)
    # 실행 중 상태
    s: float = 0.0
    _yield_t: float = None
    _started: bool = False
    _t0: float = 0.0
    _stop_t: float = 0.0
    _cleared: bool = False

    def reset(self):
        self.s, self._yield_t, self._started, self.vcur = self.s0, None, False, self.v
        self._t0, self._stop_t, self._cleared = 0.0, 0.0, False

    def active(self, t):
        if self._cleared or (self.life is not None and self._started and t - self._t0 >= self.life): return False
        return self.t_in <= t < self.t_out and not (self._yield_t is not None and t >= self._yield_t)


SCENARIOS = {
    "static":   lambda: [Obstacle(15.0, 0.0, t_out=25.0)],
    "oncoming": lambda: [Obstacle(32.0, -1.0, yield_gap=2.0)],
    "lead":     lambda: [Obstacle(7.0, 0.4, t_out=45.0)],
    "popout":   lambda: [Obstacle(4.0, 0.0, t_in=8.0, t_out=14.0, rel=True)],
    "stopper":  lambda: [Obstacle(32.0, -1.2, stop_at=17.0, t_out=30.0)],
    "two":      lambda: [Obstacle(12.0, 0.0, t_out=15.0), Obstacle(30.0, -0.8, yield_gap=2.0)],
}


# ----------------------------------------------------------------------------- 센서
class Sensors:
    def __init__(self, cfg, rng):
        self.c, self.rng = cfg, rng
        self.tl = self.tc = 0.0
        # 블랙아웃 시작 위상은 시드마다 다르게. 블랙아웃을 안 쓰면 난수를 뽑지 않아 기존 결과가 그대로 재현된다.
        self.ph = {k: (rng.uniform(0, cfg.blk_period) if d > 0 else 0.0)
                   for k, d in (("lidar", cfg.lidar_blk_s), ("depth", cfg.depth_blk_s))}

    def blocked(self, src, t):
        d = self.c.lidar_blk_s if src == "lidar" else self.c.depth_blk_s
        return d > 0 and (t + self.ph[src]) % self.c.blk_period < d

    def sigma_l(self, d): return (self.c.L0 + self.c.L1 * d) * self.c.noise_scale
    def sigma_c(self, d): return (self.c.C0 + self.c.C1 * d * d) * self.c.noise_scale

    def read(self, t, gaps, widths=None):
        """gaps: 차선 안 장애물의 실제 간격 목록(widths: 같은 순서의 실제 폭). 반환 [(src, z, sigma[, width])]"""
        c, out = self.c, []
        if t >= self.tl:
            self.tl += 1.0 / c.lidar_hz
            for i, g in enumerate(gaps):
                if g < c.lidar_range and self.rng.random() > c.lidar_dropout:
                    s = self.sigma_l(g); zz = g + self.rng.normal(0, s)
                    if c.measure_width and widths is not None:
                        out.append(("lidar", zz, s, max(0.05, widths[i] + self.rng.normal(0, c.width_noise))))
                    else:
                        out.append(("lidar", zz, s))
            if self.rng.random() < c.false_pos:
                z = self.rng.uniform(2, 12); out.append(("lidar", z, self.sigma_l(z)))
        if t >= self.tc:
            self.tc += 1.0 / c.depth_hz
            if self.rng.random() > c.depth_dropout:       # depth 는 프레임 단위로 통째로 결측
                for g in gaps:
                    if 0.4 < g < c.depth_range:
                        s = self.sigma_c(g); out.append(("depth", g + self.rng.normal(0, s), s))
                if self.rng.random() < c.false_pos:
                    z = self.rng.uniform(1, 7); out.append(("depth", z, self.sigma_c(z)))
        return [m for m in out if not self.blocked(m[0], t)]


# ----------------------------------------------------------------------------- 트래커 (장애물별 [d, v_rel])
class Track:
    def __init__(self, t, z, s, tid, w=None):
        self.id, self.t, self.d, self.v, self.hits, self.last = tid, t, z, 0.0, 1, t
        self.times, self.ok, self.w = [t], False, w
        self.P = np.array([[s * s, 0.0], [0.0, 4.0]])

    def predict(self, t, qa):
        dt = t - self.t
        if dt <= 0: return
        F = np.array([[1, dt], [0, 1.0]])
        Q = qa * qa * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
        x = F @ np.array([self.d, self.v]); self.d, self.v = x
        self.P = F @ self.P @ F.T + Q; self.t = t

    def innov(self, z, s):
        S = self.P[0, 0] + s * s
        return z - self.d, S

    def update(self, z, s):
        y, S = self.innov(z, s)
        K = self.P[:, 0] / S
        x = np.array([self.d, self.v]) + K * y; self.d, self.v = x
        self.P = self.P - np.outer(K, self.P[0, :]); self.hits += 1


class Tracker:
    def __init__(self, cfg, sources):
        self.c, self.src, self.tracks, self.nid = cfg, sources, [], 0

    def step(self, t, meas):
        c = self.c
        for tr in self.tracks: tr.predict(t, c.qa)
        meas = [m for m in meas if m[0] in self.src]
        for m in meas:
            src, z, s = m[:3]; w = m[3] if len(m) > 3 else None
            best, bd = None, c.gate
            for tr in self.tracks:
                y, S = tr.innov(z, s); m2 = y * y / S
                if m2 < bd and abs(y) < c.gate_abs: best, bd = tr, m2
            if best is None:
                self.tracks.append(Track(t, z, s, self.nid, w)); self.nid += 1
            else:
                best.update(z, s); best.last = t
                if w is not None: best.w = w if best.w is None else 0.9 * best.w + 0.1 * w
                best.times = [x for x in best.times if t - x <= c.confirm_win] + [t]
                if len(best.times) >= c.confirm_hits: best.ok = True
        self.tracks = [tr for tr in self.tracks
                       if t - tr.last < c.max_miss_s and tr.P[0, 0] < c.max_sd ** 2]

    def confirmed(self):
        return [tr for tr in self.tracks if tr.ok]

    def nearest(self):
        cs = [tr for tr in self.confirmed() if tr.d > 0]
        return min(cs, key=lambda tr: tr.d) if cs else None


# ----------------------------------------------------------------------------- 우선순위 선택 융합
class View:
    """제어기에 넘기는 장애물 정보 (Track 과 같은 이름: d, v, P, w)."""
    def __init__(self, d, v, P, w, src):
        self.d, self.v, self.P, self.w, self.src = d, v, P, w, src


class PriorityTracker:
    """센서별로 따로 추적하고 항목별로 고른다 (측정을 섞지 않는다).
      1) 라이다 트랙이 있으면 라이다의 거리/속도/불확실성
      2) depth 가 라이다보다 prio_closer 이상 가까운 것을 보면 depth 거리 (가까운 쪽에 반응)
      3) 라이다 트랙이 없으면 depth 거리
    2), 3) 의 속도는 fill_v 규칙(보수적 가정). v_ego 는 run() 이 제어 직전에 넣어 준다."""
    def __init__(self, cfg):
        self.c, self.v_ego = cfg, 0.0
        self.lidar, self.depth = Tracker(cfg, {"lidar"}), Tracker(cfg, {"depth"})

    def step(self, t, meas):
        self.lidar.step(t, meas); self.depth.step(t, meas)

    def nearest(self):
        lt, dt_ = self.lidar.nearest(), self.depth.nearest()
        if lt is not None and (dt_ is None or dt_.d > lt.d - self.c.prio_closer):
            return View(lt.d, lt.v, lt.P, lt.w, "lidar")
        if dt_ is None:
            return None
        static_v = -self.v_ego
        v = {"static": static_v, "depth": dt_.v, "min": min(static_v, dt_.v)}[self.c.fill_v]
        return View(dt_.d, v, dt_.P, dt_.w, "depth")


# ----------------------------------------------------------------------------- 제어기
def ttc_of(d, v_rel, d_safe):
    return (d - d_safe) / -v_rel if v_rel < -0.05 and d > d_safe else (0.0 if d <= d_safe else math.inf)


class TtcCtrl:
    def __init__(self, c):
        self.c = c
        self.sc = SpeedController(c.v_cruise, c.ttc_free, c.ttc_stop, c.ctrl_a_max, c.ctrl_d_max)

    def command(self, tr, v_ego, dt):
        if self.c.cmd_legacy: self.sc.v = v_ego            # 초기 구현: 지령을 현재 속도 기준으로 만든다 (실제 가속도가 약해진다)
        t = math.inf if tr is None else ttc_of(tr.d, tr.v, self.c.d_safe)
        return self.sc.step(t, dt), t


class MpcCtrl:
    """샘플링 MPC: 두 구간 상수 가속도 프로파일 후보를 모두 시뮬레이션해 비용이 가장 작은 것 선택.
    비용 = w_v (v - v_ref)^2 + w_a a^2 + w_j (a0 - a_prev)^2 + 큰 가중치 x (간격 제약 위반)^2
    제약: 예측 간격 >= d_safe + sigma_k * 표준편차,  종단: 간격 - v^2/(2 d_max) >= d_safe (정지 가능)."""
    def __init__(self, c):
        self.c, self.a_prev = c, 0.0
        n = 13
        a1 = np.linspace(-c.ctrl_d_max, c.ctrl_a_max, n)
        self.A1, self.A2 = [x.ravel() for x in np.meshgrid(a1, a1)]
        K = c.horizon; sw = K // 3
        self.acc = np.where(np.arange(K)[None, :] < sw, self.A1[:, None], self.A2[:, None])

    def command(self, tr, v_ego, dt):
        c = self.c; K, hd = c.horizon, c.h_dt
        v = np.clip(v_ego + np.cumsum(self.acc, 1) * hd, 0, c.v_cruise * 1.05)
        a_eff = np.diff(np.concatenate([np.full((len(v), 1), v_ego), v], 1), axis=1) / hd
        s = np.cumsum(v, 1) * hd                                  # 로봇 이동거리
        cost = (c.w_v * (v - c.v_cruise) ** 2).sum(1) + c.w_a * (a_eff ** 2).sum(1)
        cost += c.w_j * (self.acc[:, 0] - self.a_prev) ** 2 * K
        ttc = math.inf
        if tr is not None:
            sd = math.sqrt(max(tr.P[0, 0], 0))
            v_o = tr.v + v_ego                                    # 장애물 절대 속도
            if c.worst_case_stop and v_o > 0: v_o = 0.0
            tt = hd * np.arange(1, K + 1)
            # 지연(latency)+1차 지연(tau) 동안 지령이 아직 반영되지 않아 현재 속도로 더 간다고 보고 간격에서 뺀다
            lag = v_ego * (c.latency + c.tau)
            gap = tr.d + v_o * tt[None, :] - s - lag - (c.d_safe + c.margin + c.sigma_k * sd)
            cost += 1e3 * (np.minimum(gap, 0) ** 2).sum(1)
            brake = v[:, -1] ** 2 / (2 * c.ctrl_d_max)
            term = gap[:, -1] - brake
            cost += 1e3 * np.minimum(term, 0) ** 2 * K
            ttc = ttc_of(tr.d, tr.v, c.d_safe)
        k = int(np.argmin(cost)); a = float(self.acc[k, 0]); self.a_prev = a
        if c.cmd_legacy: return float(np.clip(v_ego + a * dt, 0, c.v_cruise)), ttc
        u_old = getattr(self, "u", 0.0)
        self.u = float(np.clip(u_old + a * dt, 0, c.v_cruise))                       # 지령 누적
        self.a_prev = (self.u - u_old) / dt                                          # 실제로 나간 변화량 기준(0 으로 잘린 가속을 기억하면 정지에서 못 떠난다)
        return self.u, ttc


class MpcDcCtrl:
    """지연 보상 MPC (Smith 예측기 방식).
    1) 이미 보냈지만 아직 적용 안 된 지령(최근 L_est 초)을 플랜트 모델(1차 지연 tau)에 통과시켜 L_est 뒤의 속도/이동거리 예측
    2) 그 상태에서 시작해 지령 u(속도)를 계획하고, 실제 속도는 1차 지연으로 따라가는 것으로 전개
    3) 지연 동안 늘어난 불확실성 sd'^2 = sd^2 + qa L^4/4 를 안전 여유에 반영, 종단 제동거리에 v*L 포함
    L_est = latency + lat_err (제어기가 믿는 지연. lat_err != 0 이면 모델 불일치 실험)."""
    def __init__(self, c):
        self.c, self.a_prev, self.hist = c, 0.0, []
        n = 13
        a1 = np.linspace(-c.ctrl_d_max, c.ctrl_a_max, n)
        self.A1, self.A2 = [x.ravel() for x in np.meshgrid(a1, a1)]
        K = c.horizon; sw = K // 3
        self.acc = np.where(np.arange(K)[None, :] < sw, self.A1[:, None], self.A2[:, None])
        self.L = max(0.0, c.latency + c.lat_err)
        self.n_if = int(round(self.L / c.dt))
        self.d_safe, self.margin, self.v_ref = c.d_safe, c.margin, c.v_cruise     # 정책(MpcClsCtrl)이 매번 바꾼다
        self.state, self.cls = "free", None

    def observe(self, v_cmd):
        self.hist.append(v_cmd)
        if len(self.hist) > 400: self.hist = self.hist[-400:]

    def command(self, tr, v_ego, dt):
        c = self.c; K, hd, L = c.horizon, c.h_dt, self.L
        inflight = self.hist[-self.n_if:] if self.n_if > 0 else []
        v, s_L = v_ego, 0.0
        for u in inflight:                                        # 이미 보낸 지령이 만드는 속도/이동거리
            a = float(np.clip((u - v) / max(c.tau, 1e-3), -c.d_max, c.a_max))
            v = max(0.0, v + a * c.dt); s_L += v * c.dt
        u0 = inflight[-1] if inflight else v_ego
        u = np.clip(u0 + np.cumsum(self.acc, 1) * hd, 0, self.v_ref * 1.05)
        al = 1 - math.exp(-hd / max(c.tau, 1e-3))
        vk = np.empty_like(u); prev = np.full(len(u), v)
        for k in range(K):
            prev = prev + al * (u[:, k] - prev); vk[:, k] = prev
        a_eff = np.diff(np.concatenate([np.full((len(u), 1), v), vk], 1), axis=1) / hd
        s = np.cumsum(vk, 1) * hd
        cost = (c.w_v * (vk - self.v_ref) ** 2).sum(1) + c.w_a * (a_eff ** 2).sum(1)
        cost += c.w_j * (self.acc[:, 0] - self.a_prev) ** 2 * K
        ttc = math.inf
        if tr is not None:
            sd = math.sqrt(max(tr.P[0, 0], 0) + c.qa * L ** 4 / 4)
            v_o = tr.v + v_ego
            if c.worst_case_stop and v_o > 0: v_o = 0.0
            tt = hd * np.arange(1, K + 1)
            d0 = tr.d + v_o * L - s_L
            gap = d0 + v_o * tt[None, :] - s - (self.d_safe + self.margin + c.sigma_k * sd)
            cost += 1e3 * (np.minimum(gap, 0) ** 2).sum(1)
            vT = vk[:, -1]
            term = gap[:, -1] - (vT * L + vT ** 2 / (2 * c.ctrl_d_max))
            cost += 1e3 * np.minimum(term, 0) ** 2 * K
            ttc = ttc_of(tr.d, tr.v, c.d_safe)
        k = int(np.argmin(cost)); a = float(self.acc[k, 0])
        # 속도 상한이 낮아지면 지령은 감속 한계로만 내려간다(순간 낙하 방지). a_prev 는 '실제로 나간' 변화량(0 으로 잘린 가속을 기억하면 정지에서 못 떠난다)
        out = float(np.clip(u0 + a * dt, 0, max(self.v_ref, u0 - c.ctrl_d_max * dt)))
        self.a_prev = (out - u0) / dt
        return out, ttc


def classify(tr, v_ego, c):
    """퓨전 트랙 -> 장애물 종류. 절대속도(상대속도 + 로봇속도)와 라이다가 잰 폭만 쓴다 (RGB/YOLO 없음)."""
    v_abs = tr.v + v_ego
    w = tr.w if tr.w is not None else 0.5
    if w < c.w_car: return "person"                       # 좁은 물체는 서 있어도 사람일 수 있어 보수적으로 사람으로 취급(RGB 없이는 구분 불가)
    return "static" if abs(v_abs) < c.v_static else "car"  # 넓은 물체: 정지면 정지 물체(주차 차량 등), 움직이면 차량


class MpcClsCtrl(MpcDcCtrl):
    """장애물 종류별 정책을 쓰는 지연 보상 MPC: 종류에 따라 d_safe, margin, 근처 속도 상한(v_ref)을 바꾼다.
    종류가 없으면(트랙 없음) 평상시 순항 속도 v_cruise."""
    def command(self, tr, v_ego, dt):
        c = self.c
        self.cls, self.d_safe, self.margin, self.v_ref = None, c.d_safe, c.margin, c.v_cruise
        pol = None
        if tr is not None:
            self.cls = classify(tr, v_ego, c); pol = c.policy[self.cls]
            self.d_safe, self.margin = pol["d_safe"], pol["margin"]
            if tr.d < pol["cap_range"]: self.v_ref = min(c.v_cruise, pol["cap"])
        u, ttc = super().command(tr, v_ego, dt)
        if pol is None: self.state = "free"
        elif v_ego < 0.05 and u < 0.05: self.state = "stop"
        elif tr.d < pol["cap_range"]: self.state = "slow"
        else: self.state = "free"
        return u, ttc


# ----------------------------------------------------------------------------- 시뮬레이션
def run(cfg: Cfg, scenario="static", seed=0, log=False, obstacles=None, trace=None):
    """obstacles: 장애물 목록을 직접 줄 수 있다(미션용). trace: 리스트를 주면 0.1 s 마다 상세 상태를 추가한다."""
    rng = np.random.default_rng(seed)
    obs = obstacles if obstacles is not None else SCENARIOS[scenario](); [o.reset() for o in obs]
    sens = Sensors(cfg, rng)
    if cfg.sensor == "priority":
        trk = PriorityTracker(cfg)
    else:
        trk = Tracker(cfg, {"fused": {"lidar", "depth"}, "lidar": {"lidar"}, "depth": {"depth"}}[cfg.sensor])
    ctrl = {"mpc": MpcCtrl, "mpc_dc": MpcDcCtrl, "mpc_cls": MpcClsCtrl, "ttc": TtcCtrl}[cfg.ctrl](cfg)
    s_r, v_r, v_cmd = 0.0, 0.0, 0.0
    lat = [0.0] * max(1, int(round(cfg.latency / cfg.dt)))
    t, next_ctrl, hist = 0.0, 0.0, []
    min_gap, collided, a_prev, jerk2, nj, v_sum, nv = 1e9, False, 0.0, 0.0, 0, 0.0, 0
    t_done, ttc_est = None, math.inf
    while t < cfg.t_max:
        # 장애물 갱신
        gaps, widths, true_gap = [], [], 1e9
        for o in obs:
            if not o._started:
                if o.trig_s is not None:
                    if s_r >= o.trig_s: o.s, o._started, o._t0 = s_r + o.s0, True, t
                elif o.rel:
                    if t >= o.t_in: o.s, o._started, o._t0 = s_r + o.s0, True, t
                elif t >= 0: o._started, o._t0 = True, t
            if o._started:
                if o.stop_at is not None and ((o.v < 0 and o.s <= o.stop_at) or (o.v > 0 and o.s >= o.stop_at)): o.vcur = 0.0
                o.s += o.vcur * cfg.dt
            g = o.s - s_r
            if o.clear_wait is not None and o._started and not o._cleared and 0 < g < 6.0 and v_r < 0.05:
                o._stop_t += cfg.dt
                if o._stop_t >= o.clear_wait: o._cleared = True
            if o.active(t) and o._started and g > 0:
                if o.yield_gap is not None and g < o.yield_gap and o._yield_t is None: o._yield_t = t + o.yield_delay
                gaps.append(g); widths.append(o.width)
                if not (o.refuge_ok and v_r < 0.05): true_gap = min(true_gap, g)     # 대피(정지) 중 지나가는 차량은 충돌로 세지 않음
        # 센서 + 트래커
        meas = sens.read(t, gaps, widths)
        trk.step(t, meas)                 # 측정이 없어도 예측과 트랙 삭제는 매 스텝 수행
        # 제어
        if t >= next_ctrl:
            next_ctrl += 1.0 / cfg.ctrl_hz
            v_odo = v_r + rng.normal(0, cfg.ego_noise)
            trk.v_ego = v_odo
            tr = trk.nearest()
            v_cmd, ttc_est = ctrl.command(tr, v_odo, 1.0 / cfg.ctrl_hz)
        # 플랜트: 지연 -> 1차 지연 -> 가감속 한계
        if hasattr(ctrl, "observe"): ctrl.observe(v_cmd)
        lat.append(v_cmd); vc = lat.pop(0)
        a = (vc - v_r) / max(cfg.tau, 1e-3)
        a = float(np.clip(a, -cfg.d_max, cfg.a_max))
        v_r = max(0.0, v_r + a * cfg.dt); s_r += v_r * cfg.dt
        jerk2 += ((a - a_prev) / cfg.dt) ** 2 if nj else 0.0; nj += 1; a_prev = a
        v_sum += v_r; nv += 1
        if true_gap < 1e8:
            min_gap = min(min_gap, true_gap)
            if true_gap <= 0.3: collided = True
        if trace is not None and int(round(t / cfg.dt)) % 10 == 0:
            tr_ = trk.nearest()
            trace.append(dict(t=t, s=s_r, v=v_r, cmd=v_cmd, a=a, state=getattr(ctrl, "state", ""), cls=getattr(ctrl, "cls", None),
                              v_ref=getattr(ctrl, "v_ref", cfg.v_cruise), d_safe=getattr(ctrl, "d_safe", cfg.d_safe),
                              gap=true_gap if true_gap < 1e8 else None, trk_d=tr_.d if tr_ else None,
                              obs=[(i, o.kind, o.s, o.width) for i, o in enumerate(obs) if o._started and o.active(t)]))
        if log and int(round(t / cfg.dt)) % 5 == 0:
            tr = trk.nearest()
            hist.append((t, s_r, v_r, true_gap if true_gap < 1e8 else np.nan, tr.d if tr else np.nan,
                         tr.v if tr else np.nan, ttc_est if math.isfinite(ttc_est) else np.nan, a, v_cmd))
        if s_r >= cfg.goal: t_done = t; break
        t += cfg.dt
    res = dict(done=t_done is not None, time=t_done if t_done else cfg.t_max, collided=collided,
               min_gap=min_gap if min_gap < 1e8 else float("nan"), violated=min_gap < cfg.d_safe,
               mean_v=v_sum / nv, rms_jerk=math.sqrt(jerk2 / max(nj - 1, 1)))
    return (res, np.array(hist)) if log else res


# ----------------------------------------------------------------------------- 실행
def demo(args):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sc = args[0] if args and "=" not in args[0] and not args[0].endswith(".png") else "oncoming"
    kv = dict(a.split("=") for a in args if "=" in a)
    seed = int(kv.pop("seed", 1))
    out = next((a for a in args if a.endswith(".png")), f"sim_{sc}.png")
    cfg = replace(Cfg(), ctrl=kv.get("ctrl", "mpc"), sensor=kv.get("sensor", "fused"))
    for k, v in kv.items():
        if k not in ("ctrl", "sensor"): setattr(cfg, k, type(getattr(cfg, k))(v))
    res, h = run(cfg, sc, seed=seed, log=True)
    print(sc, cfg.ctrl, cfg.sensor, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in res.items()})
    fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    ax[0].plot(h[:, 0], h[:, 3], label="true gap"); ax[0].plot(h[:, 0], h[:, 4], label="track gap", alpha=.7)
    ax[0].axhline(cfg.d_safe, color="r", ls="--", lw=.8); ax[0].set_ylim(0, 12); ax[0].set_ylabel("gap [m]"); ax[0].legend()
    ax[1].plot(h[:, 0], h[:, 2], label="robot v"); ax[1].plot(h[:, 0], h[:, 8], label="cmd", alpha=.6)
    ax[1].plot(h[:, 0], h[:, 5], label="track v_rel", alpha=.6); ax[1].set_ylabel("speed [m/s]"); ax[1].legend()
    ax[2].plot(h[:, 0], h[:, 6]); ax[2].set_ylim(0, 15); ax[2].set_ylabel("TTC [s]"); ax[2].set_xlabel("t [s]")
    fig.suptitle(f"{sc} / {cfg.ctrl} / {cfg.sensor}   time {res['time']:.1f}s  min gap {res['min_gap']:.2f}m")
    fig.tight_layout(); fig.savefig(out, dpi=110); print("saved", out)


def sweep(args):
    out_dir = args[0] if args else "sim_out"; os.makedirs(out_dir, exist_ok=True)
    seeds = range(12)
    rows = []
    variants = [(c, s) for c in ("ttc", "mpc", "mpc_dc") for s in ("lidar", "depth", "fused")]
    for sc in SCENARIOS:
        for ctrl, sensor in variants:
            rs = [run(replace(Cfg(), ctrl=ctrl, sensor=sensor), sc, seed=k) for k in seeds]
            rows.append(dict(scenario=sc, ctrl=ctrl, sensor=sensor,
                             collision_rate=np.mean([r["collided"] for r in rs]),
                             violation_rate=np.mean([r["violated"] for r in rs]),
                             done_rate=np.mean([r["done"] for r in rs]),
                             time=np.mean([r["time"] for r in rs]),
                             min_gap=np.nanmean([r["min_gap"] for r in rs]),
                             rms_jerk=np.mean([r["rms_jerk"] for r in rs])))
            print(f"{sc:9s}{ctrl:4s}{sensor:6s} coll {rows[-1]['collision_rate']:.2f} viol {rows[-1]['violation_rate']:.2f}"
                  f" done {rows[-1]['done_rate']:.2f} time {rows[-1]['time']:5.1f} gap {rows[-1]['min_gap']:.2f} jerk {rows[-1]['rms_jerk']:.2f}")
    with open(os.path.join(out_dir, "sweep.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("saved", os.path.join(out_dir, "sweep.csv"))


STRESS = [  # (이름, Cfg 변경)
    ("base", {}),
    ("noise x2", dict(noise_scale=2.0)),
    ("noise x4", dict(noise_scale=4.0)),
    ("depth drop 0.8", dict(depth_dropout=0.8)),
    ("lidar drop 0.5", dict(lidar_dropout=0.5)),
    ("lidar drop .5+depth noise x3", dict(lidar_dropout=0.5, C1=0.0111)),
    ("false pos 0.3", dict(false_pos=0.3)),
    ("latency 0.5", dict(latency=0.5)),
    ("decel mismatch (real 0.8, ctrl 1.5)", dict(d_max=0.8)),
    ("worst: noise x3+drops+fp+latency", dict(noise_scale=3.0, depth_dropout=0.7, lidar_dropout=0.3, false_pos=0.2, latency=0.3)),
]


def stress(args):
    out_dir = args[0] if args else "sim_out"; os.makedirs(out_dir, exist_ok=True)
    scs = ["static", "oncoming", "lead", "popout", "stopper"]; seeds = range(8)
    rows = []
    for name, kw in STRESS:
        for ctrl in ("ttc", "mpc", "mpc_dc"):
            for sensor in ("lidar", "depth", "fused"):
                rs = [run(replace(Cfg(), ctrl=ctrl, sensor=sensor, **kw), sc, seed=k) for sc in scs for k in seeds]
                r = dict(cond=name, ctrl=ctrl, sensor=sensor,
                         collision=np.mean([x["collided"] for x in rs]), violation=np.mean([x["violated"] for x in rs]),
                         done=np.mean([x["done"] for x in rs]), time=np.mean([x["time"] for x in rs]),
                         min_gap=np.nanmean([x["min_gap"] for x in rs]))
                rows.append(r)
                print(f"{name:38s}{ctrl:4s}{sensor:6s} coll {r['collision']:.2f} viol {r['violation']:.2f} done {r['done']:.2f} time {r['time']:5.1f} gap {r['min_gap']:.2f}", flush=True)
    with open(os.path.join(out_dir, "stress.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def robust(args):
    """실측 전 모르는 값(지연, 실제 감속 한계)과 MPC 여유(margin)를 범위로 스윕: 제어기가 아는 감속은 1.5 로 고정."""
    out_dir = args[0] if args else "sim_out"; os.makedirs(out_dir, exist_ok=True)
    scs = ["static", "oncoming", "lead", "popout", "stopper"]; seeds = range(6)
    rows = []
    for lat in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        for dmax in (0.5, 0.8, 1.5):
            for margin in (0.0, 0.2, 0.4, 0.6):
                for ctrl in ("mpc", "ttc"):
                    if ctrl == "ttc" and margin != 0.4: continue       # TTC 는 margin 을 쓰지 않으므로 한 번만
                    rs = [run(replace(Cfg(), ctrl=ctrl, sensor="fused", latency=lat, d_max=dmax, margin=margin), sc, seed=k)
                          for sc in scs for k in seeds]
                    r = dict(ctrl=ctrl, latency=lat, d_max_real=dmax, margin=margin,
                             collision=np.mean([x["collided"] for x in rs]), violation=np.mean([x["violated"] for x in rs]),
                             time=np.mean([x["time"] for x in rs]), min_gap=np.nanmean([x["min_gap"] for x in rs]))
                    rows.append(r)
                    print(f"{ctrl} lat {lat:.1f} dmax {dmax:.1f} margin {margin:.1f}  coll {r['collision']:.2f} viol {r['violation']:.2f} time {r['time']:5.1f} gap {r['min_gap']:.2f}", flush=True)
    with open(os.path.join(out_dir, "robust.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def robust_dc(args):
    """지연 보상 MPC 평가: 실제 지연 x (제어기가 믿는 지연 오차) 를 MPC / 지연보상 MPC / TTC 와 비교 (퓨전, d_max 1.5)."""
    out_dir = args[0] if args else "sim_out"; os.makedirs(out_dir, exist_ok=True)
    scs = ["static", "oncoming", "lead", "popout", "stopper"]; seeds = range(6)
    rows = []
    for lat in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        for ctrl, err in [("ttc", 0.0), ("mpc", 0.0)] + [("mpc_dc", e) for e in (-0.2, -0.1, 0.0, 0.1, 0.2)]:
            if lat + err < 0: continue
            rs = [run(replace(Cfg(), ctrl=ctrl, sensor="fused", latency=lat, lat_err=err), sc, seed=k) for sc in scs for k in seeds]
            r = dict(ctrl=ctrl, latency=lat, lat_err=err,
                     collision=np.mean([x["collided"] for x in rs]), violation=np.mean([x["violated"] for x in rs]),
                     done=np.mean([x["done"] for x in rs]), time=np.mean([x["time"] for x in rs]),
                     min_gap=np.nanmean([x["min_gap"] for x in rs]), rms_jerk=np.mean([x["rms_jerk"] for x in rs]))
            rows.append(r)
            print(f"{ctrl:6s} lat {lat:.1f} err {err:+.1f}  coll {r['collision']:.2f} viol {r['violation']:.2f} done {r['done']:.2f} time {r['time']:5.1f} gap {r['min_gap']:.2f} jerk {r['rms_jerk']:.2f}", flush=True)
    with open(os.path.join(out_dir, "robust_dc.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    if cmd == "robust": robust(sys.argv[2:])
    elif cmd == "robust_dc": robust_dc(sys.argv[2:])
    elif cmd == "stress": stress(sys.argv[2:])
    elif cmd == "demo": demo(sys.argv[2:])
    elif cmd == "sweep": sweep(sys.argv[2:])
    else: print("scenarios:", ", ".join(SCENARIOS))
