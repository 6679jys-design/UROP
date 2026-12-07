"""2차원 위치·속도 칼만 추적 + 시야 밖 예측 (실차 rt_fusion 용).

상태 (로봇 좌표: x 앞, y 왼쪽, 원점 = 차체 전단)
    s = [x, y, vx, vy]      x, y: 물체 위치 [m],  vx, vy: 물체의 지면 기준 속도를 '지금 로봇 축'으로 나타낸 값 [m/s]
    상대 속도 v_rel = vx - v_ego (MPC 에 넘기는 값, 기존 1차원 트랙의 v 와 같은 뜻)

예측 (등속 모델, 로봇 이동 보정)     dt, 로봇 전진 속도 v_ego, 회전 속도 omega
    p' = R(-omega dt) (p + v dt - [v_ego dt, 0]),   v' = R(-omega dt) v
    Q  = 축마다 이산 백색 가속도 잡음 qa^2 [[dt^4/4, dt^3/2], [dt^3/2, dt^2]]  (+ 로봇 속도 오차 sigma_ego^2 dt^2)
측정 z = [front_x, y_center],  H = [I 0],  R = diag(sigma_x(d)^2, sigma_y(d)^2)
    라이다 sigma_x = L0 + L1 d, sigma_y = 0.05 + 0.005 d      depth sigma_x = C0 + C1 d^2, sigma_y = 0.05 + 0.01 d   (가정값)
연관: 예측 위치와의 마할라노비스 거리^2 < gate2 (2자유도 99 %: 9.21) 이고 유클리드 거리 < gate_abs (예측 중인 트랙은 gate_abs_coast),
    마할라노비스 거리가 작은 쌍부터 1:1.
확정: 최근 confirm_win 초 안에 측정 confirm_hits 개.

시야 밖 예측 (coasting)
    측정이 없을 때 예측 위치가 센서가 볼 수 있는 곳이면 '놓침' 으로 보고 max_miss_s 뒤 삭제(기존과 같음).
    볼 수 없는 곳이면 삭제하지 않고 예측을 이어 간다. 볼 수 없는 곳 =
      - near: 최소 거리(x_min) 안쪽,  fov: 시야각 밖,  side: 추적 폭(track_half) 밖,  range: 최대 거리 밖
      - occl: 더 가까운 다른 물체에 가려짐 (방위각이 그 물체의 폭 안에 들어감)
      측정 coast_min_hits 개 이상 쌓인 확정 트랙만 예측한다(잠깐 보인 벽 끝 덩어리 제외).
      MPC 에는 occl 과, 차체 폭 앞에 있는 near / fov 만 넘긴다. side / range 는 다시 들어올 때 같은 번호로 잡기 위해 예측만 한다.
    예측 중에는 속도가 coast_tau 시정수로 줄어든다(사람은 멈추거나 방향을 바꾸므로 등속을 오래 믿지 않음).
    차체를 뚫고 지나가는 예측은 하지 않는다: 차체 앞 폭 안에서 x < hold_x 가 되면 x = hold_x, 상대 속도 0 으로 둔다.
    삭제: 마지막 측정 뒤 max_coast_s 초, 위치 표준편차 > coast_sd_max, 또는 x < -behind_m (로봇 뒤로 지나감).
한계: 회전 속도 omega 를 주지 않으면 0 으로 본다(제자리 회전 중 예측이 틀어짐). 가림 판정은 방위각만 쓰는 단순 판정이다."""
import math

import numpy as np

CHI2_2DOF_99 = 9.21


class Track2D:
    def __init__(self, t, z, R, tid, w=None, src=""):
        self.id, self.t, self.last, self.src = tid, t, t, src
        self.x = np.array([z[0], z[1], 0.0, 0.0])
        self.P = np.diag([R[0, 0], R[1, 1], 4.0, 4.0])
        self.times, self.ok, self.w, self.hits = [t], False, w, 1
        self.coast, self.v_ego = "", 0.0                 # coast: 예측만 하는 이유 ("" = 아님)

    # ---- 예측 / 갱신 --------------------------------------------------------
    def predict(self, t, v_ego, omega, p):
        dt = t - self.t
        if dt <= 0:
            return
        if not (math.isfinite(v_ego) and math.isfinite(omega)):  # 잘못된 입력이 상태를 NaN 으로 만들지 않게
            v_ego, omega = (v_ego if math.isfinite(v_ego) else self.v_ego), 0.0
        self.v_ego = v_ego
        if self.coast and p["coast_tau"] > 0:                 # 시야 밖에서는 속도를 서서히 줄인다
            k = math.exp(-dt / p["coast_tau"])
            self.x[2:] *= k
            self.P[2:, :] *= k
            self.P[:, 2:] *= k
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        x = F @ self.x
        x[0] -= v_ego * dt
        q = p["qa"] ** 2
        Q1 = q * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
        Q = np.zeros((4, 4))
        Q[np.ix_([0, 2], [0, 2])] = Q1
        Q[np.ix_([1, 3], [1, 3])] = Q1
        Q[0, 0] += (p["sigma_ego"] * dt) ** 2
        P = F @ self.P @ F.T + Q
        th = -omega * dt
        if th != 0.0:
            c, s = math.cos(th), math.sin(th)
            Rb = np.array([[c, -s], [s, c]])
            T = np.zeros((4, 4))
            T[:2, :2] = T[2:, 2:] = Rb
            x, P = T @ x, T @ P @ T.T
        self.x, self.P, self.t = x, P, t
        if self.coast and x[0] < p["hold_x"] and abs(x[1]) - (self.w or 0.5) / 2 < p["body_half_y"]:
            self.x[0] = p["hold_x"]                           # 차체를 뚫고 지나가지 않는다: 바로 앞에 붙어 있는 것으로 둔다
            self.x[2] = v_ego                                 # 상대 속도 0

    def innov(self, z, R):
        y = np.asarray(z, float) - self.x[:2]
        S = self.P[:2, :2] + R
        return y, S

    def update(self, z, R, t, w, p):
        y, S = self.innov(z, R)
        K = self.P[:, :2] @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ np.hstack([np.eye(2), np.zeros((2, 2))])) @ self.P
        self.P = 0.5 * (self.P + self.P.T)
        self.last, self.coast, self.hits = t, "", self.hits + 1
        if w is not None:
            self.w = w if self.w is None else 0.9 * self.w + 0.1 * w
        self.times = [s for s in self.times if t - s <= p["confirm_win"]] + [t]
        if len(self.times) >= p["confirm_hits"]:
            self.ok = True

    # ---- 값 -------------------------------------------------------------------
    @property
    def d(self):
        return float(self.x[0])

    @property
    def v(self):                                              # 상대 속도 (기존 1차원 트랙과 같은 뜻)
        return float(self.x[2] - self.v_ego)

    def sd_pos(self):
        return math.sqrt(max(float(np.linalg.eigvalsh(self.P[:2, :2])[-1]), 0.0))

    def at(self, t, v_ego):
        """시각 t 로 외삽한 (x, y) (상태는 바꾸지 않음)."""
        dt = max(0.0, t - self.t)
        return self.x[0] + (self.x[2] - v_ego) * dt, self.x[1] + self.x[3] * dt


class Tracker2D:
    def __init__(self, params, sources):
        self.p, self.src, self.tracks, self.nid = params, set(sources), [], 0

    def sigma(self, src, x):
        p, d = self.p, max(x, 0.0)
        if src == "lidar":
            return p["L0"] + p["L1"] * d, p["Ly0"] + p["Ly1"] * d
        return p["C0"] + p["C1"] * d * d, p["Cy0"] + p["Cy1"] * d

    # ---- 시야 -----------------------------------------------------------------
    def blind(self, src, x, y):
        """센서 src 가 (x, y) 를 못 보는 이유: "" = 보임, near / side / fov / range."""
        p, m = self.p, self.p["fov_margin"]
        fov = p["lidar_fov"] if src == "lidar" else p["depth_fov"]
        rng = p["lidar_range"] if src == "lidar" else p["depth_range"]
        if x < p["x_min"] + m:
            return "near"
        if abs(math.atan2(y, x)) > fov / 2 - math.radians(2):
            return "fov"
        if abs(y) > p["track_half"] - m:
            return "side"
        return "range" if x > rng - m else ""

    def occluded(self, tr, seen):
        """tr 이 이번 프레임에 측정된 더 가까운 물체에 가려졌는가 (방위각 판정)."""
        r = math.hypot(tr.x[0], tr.x[1])
        b = math.atan2(tr.x[1], tr.x[0])
        for o in seen:
            ro = math.hypot(o.x[0], o.x[1])
            if o is tr or ro >= r - 0.3 or ro <= 0.1:
                continue
            half = math.atan2((o.w or 0.5) / 2 + 0.2, ro)
            if abs(b - math.atan2(o.x[1], o.x[0])) < half:
                return True
        return False

    def hidden(self, tr, seen, alive):
        """트랙이 지금 측정될 수 없는 이유 ("" = 보여야 함). 센서가 여럿이면 하나라도 보면 보이는 것."""
        if tr.x[0] <= 0:
            return "near"
        why = [self.blind(s, tr.x[0], tr.x[1]) for s in self.src if s in alive] or ["dead"]
        if "" not in why:
            return why[0]
        return "occl" if self.occluded(tr, seen) else ""

    # ---- 프레임 -----------------------------------------------------------------
    def frame(self, t, src, meas, v_ego, omega, alive):
        """meas: [(x, y, width 또는 None)]  (이 추적기가 받는 센서 src 의 한 프레임)."""
        p = self.p
        for tr in self.tracks:
            tr.predict(t, v_ego, omega, p)
        Rs = []
        for x, y, _ in meas:
            sx, sy = self.sigma(src, x)
            Rs.append(np.diag([sx * sx, sy * sy]))
        pairs = []
        for i, (x, y, _) in enumerate(meas):
            for j, tr in enumerate(self.tracks):
                yv, S = tr.innov((x, y), Rs[i])
                m2 = float(yv @ np.linalg.solve(S, yv))
                lim = p["gate_abs_coast"] if tr.coast else p["gate_abs"]   # 오래 예측한 트랙은 다시 잡을 범위를 넓힌다
                if m2 < p["gate2"] and math.hypot(*yv) < lim:
                    pairs.append((m2, i, j))
        used_m, used_t = set(), set()
        for _, i, j in sorted(pairs):
            if i in used_m or j in used_t:
                continue
            used_m.add(i); used_t.add(j)
            self.tracks[j].update(meas[i][:2], Rs[i], t, meas[i][2], p)
        seen = [self.tracks[j] for j in used_t]
        for i, (x, y, w) in enumerate(meas):
            if i not in used_m:
                tr = Track2D(t, (x, y), Rs[i], self.nid, w, src)
                tr.v_ego = v_ego
                self.tracks.append(tr); self.nid += 1
                seen.append(tr)
        for tr in self.tracks:
            if tr.t == t and tr.last != t:                    # 이번 프레임에 측정이 없었던 트랙
                why = self.hidden(tr, seen, alive | {src}) if tr.ok and tr.hits >= p["coast_min_hits"] else ""
                tr.coast = why                                # "" 이면 놓침(max_miss_s 뒤 삭제), 아니면 예측 유지
        self.expire(t)

    def expire(self, t):
        p = self.p
        keep = []
        for tr in self.tracks:
            age = t - tr.last
            if tr.coast:
                ok = age < p["max_coast_s"] and tr.sd_pos() < p["coast_sd_max"] and tr.x[0] > -p["behind_m"]
            else:
                ok = age < p["max_miss_s"] and tr.P[0, 0] < p["max_sd"] ** 2
            if ok:
                keep.append(tr)
        self.tracks = keep

    def confirmed(self):
        return [tr for tr in self.tracks if tr.ok]

    def usable(self, tr):
        """MPC 에 넘겨도 되는 트랙인가. 통로 거름(track_half) 옆으로 나간 것과 최대 거리 밖은 예측만 하고 쓰지 않는다
        (옆으로 비켜 간 사람/벽 끝 덩어리 때문에 계속 서는 것을 막음)."""
        if not tr.ok or tr.coast in ("side", "range", "dead"):
            return False
        if tr.coast in ("near", "fov"):                       # 최소 거리 안/시야각 밖(=가까운 옆): 차체 폭 앞에 있는 것만 (옆을 스쳐 지나가는 벽 모서리 제외)
            return abs(tr.x[1]) - (tr.w or 0.5) / 2 < self.p["body_half_y"]
        return True

    def in_corridor(self, tr, half, lat_pred_s):
        """지금 통로(|y| < half) 에 걸치거나, lat_pred_s 초 안에 옆에서 통로로 들어올 것으로 예측되는가."""
        w2 = (tr.w or 0.5) / 2
        y, vy = tr.x[1], tr.x[3]
        if abs(y) - w2 < half:
            return True
        if lat_pred_s <= 0:
            return False
        y2 = y + vy * lat_pred_s
        if y * y2 <= 0:
            return True
        return min(abs(y), abs(y2)) - w2 < half
