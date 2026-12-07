"""실차용 속도 생성 핵심: 라이다/depth 측정 -> 칼만 트랙 -> 융합 -> 안전 정지 / MPC / 대피 속도 -> 로깅.
센서 수신과 분리되어 있어 실시간(rt_live.py)과 로그 재생(rt_replay.py)이 같은 코드를 쓴다.

    core = FusionSpeed(load_config("rt_config.json"), logger=RunLogger("logs/run1", cfg))
    core.on_lidar(host_ns, [(front_x, y, width, n), ...])
    core.on_depth_image(host_ns, depth_m, intrinsics)          # 또는 core.on_depth(host_ns, clusters)
    out = core.step(host_ns, v_ego)                            # 10 Hz. out["v_cmd"], out["reason"], ...

시뮬레이터(sim.py)와 같은 것: 트랙 상태/잡음/게이트/확정 값, 우선순위 융합 규칙, 지연 보상 MPC + 종류별 정책.
실차용으로 더한 것(시뮬레이션에서 시험하지 않음): 센서 끊김 정지, 근접 비상 정지, 로봇 속도 끊김 정지, 대피 속도 연결.
좌표: x 전방, y 좌측, 원점 = 차체 전단 (두 센서의 전후 위치 차이는 0 으로 가정).
추적기: tracker="2d"(기본) = 위치 (x, y) 와 속도 (vx, vy) 칼만 + 시야 밖/가림 예측 (track2d.py),
        tracker="1d" = 예전 거리/상대속도 칼만 (sim.Track, 시뮬레이션 결과와 같은 것)."""
import csv
import json
import math
import os
import time

import numpy as np

import sim
from depth_clusters import clusters as depth_cluster_xy
from ground import fit_ground
from refuge_speed import decide
from track2d import CHI2_2DOF_99, Tracker2D

DEPTH_STRIDE = 4
H_MIN, H_MAX = 0.15, 1.8
Z_MIN = 0.3


def load_config(path=None):
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "rt_config.json")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


class DepthExtractor:
    """depth 영상(m) -> 지면 평면 -> 통로 안 덩어리 [(front_x, y, width, n)] (depth_clearance/depth_clusters 와 같은 방식)."""
    def __init__(self, cfg):
        self.c = cfg
        self.plane = (0.0, 0.0, -cfg["camera_height"])
        self.ground_ok = False
        self._grid = None

    def __call__(self, depth_m, intr):
        z = np.asarray(depth_m, np.float32)[::DEPTH_STRIDE, ::DEPTH_STRIDE]
        if self._grid is None:
            v, u = np.mgrid[0:intr["height"]:DEPTH_STRIDE, 0:intr["width"]:DEPTH_STRIDE].astype(np.float32)
            self._grid = ((u - intr["ppx"]) / intr["fx"], (v - intr["ppy"]) / intr["fy"])
        xn, yn = self._grid
        y, up = -xn * z, -yn * z
        self.plane, self.ground_ok, _ = fit_ground(z, y, up, (z > Z_MIN) & (z < 15.0), self.plane)
        a, b, c = self.plane
        h = up - (a * z + b * y + c)
        x_min, half = self.c["x_min"], self.c.get("track_half", self.c["corr_half"])
        m = (z >= x_min) & (z <= 8.0) & (np.abs(y) < half) & (h > H_MIN) & (h < H_MAX)
        found = depth_cluster_xy(z[m], y[m], x_min=x_min, corr_half=half, widths=True)
        return [(fx, ym, w, n) for fx, ym, n, w in found]


class FrameTracker(sim.Tracker):
    """sim.Tracker 와 같되 한 프레임 안에서는 측정과 트랙을 1:1 로 연관한다 (track_fusion.py 와 같은 규칙)."""
    def frame(self, t, meas):
        """meas: [(z, sigma, width 또는 None)]"""
        c = self.c
        for tr in self.tracks:
            tr.predict(t, c.qa)
        pairs = []
        for i, (z, s, _) in enumerate(meas):
            for j, tr in enumerate(self.tracks):
                y, S = tr.innov(z, s)
                if y * y / S < c.gate and abs(y) < c.gate_abs:
                    pairs.append((y * y / S, i, j))
        used_m, used_t = set(), set()
        for _, i, j in sorted(pairs):
            if i in used_m or j in used_t:
                continue
            used_m.add(i); used_t.add(j)
            z, s, w = meas[i]
            tr = self.tracks[j]
            tr.update(z, s); tr.last = max(tr.last, t)
            if w is not None:
                tr.w = w if tr.w is None else 0.9 * tr.w + 0.1 * w
            tr.times = [x for x in tr.times if t - x <= c.confirm_win] + [t]
            if len(tr.times) >= c.confirm_hits:
                tr.ok = True
        for i, (z, s, w) in enumerate(meas):
            if i not in used_m:
                self.tracks.append(sim.Track(t, z, s, self.nid, w)); self.nid += 1
        self.expire(t)

    def expire(self, t):
        c = self.c
        self.tracks = [tr for tr in self.tracks if t - tr.last < c.max_miss_s and tr.P[0, 0] < c.max_sd ** 2]

    def nearest_at(self, t):
        """시각 t 로 외삽한 가장 가까운 확정 트랙 -> sim.View 또는 None."""
        self.expire(t)
        best = None
        for tr in self.tracks:
            if not tr.ok:
                continue
            d = tr.d + tr.v * max(0.0, t - tr.t)
            if d > 0 and (best is None or d < best.d):
                best = sim.View(d, tr.v, tr.P, tr.w, "")
        return best


def track2d_params(cfg, c):
    """Tracker2D 설정: 측정 잡음/게이트/확정/삭제는 1차원 추적기(sim.Cfg)와 같은 값, 나머지는 rt_config (없으면 기본값)."""
    g = cfg.get
    return dict(qa=g("track_qa", c.qa), sigma_ego=g("track_sigma_ego", 0.05),
                L0=c.L0, L1=c.L1, C0=c.C0, C1=c.C1,
                Ly0=g("track_sy_lidar0", 0.05), Ly1=g("track_sy_lidar1", 0.005),
                Cy0=g("track_sy_depth0", 0.05), Cy1=g("track_sy_depth1", 0.01),
                gate2=CHI2_2DOF_99, gate_abs=c.gate_abs, gate_abs_coast=g("coast_gate_abs", 2.0),
                confirm_hits=c.confirm_hits, confirm_win=c.confirm_win, max_miss_s=c.max_miss_s, max_sd=c.max_sd,
                x_min=cfg["x_min"], track_half=g("track_half", cfg["corr_half"]), fov_margin=g("fov_margin", 0.1),
                lidar_fov=math.radians(g("lidar_fov_deg", 133.0)), depth_fov=math.radians(g("depth_fov_deg", 87.0)),
                lidar_range=cfg["lidar_range"], depth_range=cfg["depth_range"],
                max_coast_s=g("max_coast_s", 3.0), coast_min_hits=g("coast_min_hits", 10), coast_sd_max=g("coast_sd_max", 2.0), coast_tau=g("coast_tau", 1.0),
                hold_x=g("coast_hold_x", 0.3), body_half_y=g("body_half", 0.35), behind_m=g("behind_m", 1.0))


class Tracker2DView(Tracker2D):
    """Tracker2D -> MPC 가 쓰는 sim.View (d, v_rel, P(2x2, [x, vx]), w) + y, vy, coast, id."""
    def __init__(self, params, sources, cfg):
        super().__init__(params, sources)
        self.half, self.lat_pred_s = cfg["corr_half"], cfg.get("lat_pred_s", 1.0)

    def nearest_at(self, t, v_ego=0.0):
        self.expire(t)
        best = None
        for tr in self.confirmed():
            if not self.usable(tr):
                continue
            d, y = tr.at(t, v_ego)
            if d <= 0 or not self.in_corridor(tr, self.half, self.lat_pred_s):
                continue
            if best is None or d < best.d:
                best = sim.View(float(d), float(tr.x[2] - v_ego), tr.P[np.ix_([0, 2], [0, 2])].copy(), tr.w, "")
                best.y, best.vy, best.coast, best.id = float(y), float(tr.x[3]), tr.coast, tr.id   # coast: 예측 이유
        return best


class FusionSpeed:
    def __init__(self, cfg, logger=None):
        self.cfg, self.log = cfg, logger
        if cfg["fusion"] not in ("priority", "fused", "lidar", "depth"):
            raise ValueError("fusion 은 priority / fused / lidar / depth")
        self.sim_cfg = sim.Cfg(v_cruise=cfg["v_cruise"], d_safe=cfg["d_safe"], a_max=cfg["a_max"], d_max=cfg["d_max"],
                               ctrl_a_max=cfg["a_max"], ctrl_d_max=cfg["d_max"], latency=cfg["latency"], tau=cfg["tau"],
                               lidar_range=cfg["lidar_range"], depth_range=cfg["depth_range"])
        self.ctrl = sim.MpcClsCtrl(self.sim_cfg)
        self.depth_extractor = DepthExtractor(cfg)
        self.mode2d = cfg.get("tracker", "2d") == "2d"
        if self.mode2d:
            prm = track2d_params(cfg, self.sim_cfg)
            self.trk = {k: Tracker2DView(prm, {k}, cfg) for k in ("lidar", "depth")}
            self.trk["fused"] = Tracker2DView(prm, {"lidar", "depth"}, cfg)
        else:
            self.trk = {k: FrameTracker(self.sim_cfg, {k}) for k in ("lidar", "depth")}
            self.trk["fused"] = FrameTracker(self.sim_cfg, {"lidar", "depth"})
        self.v_last, self.omega_last = 0.0, 0.0      # 측정 프레임 사이 로봇 이동 보정에 쓰는 최근 값
        self.t0 = None
        self.last = {"lidar": None, "depth": None}
        self.count = {"lidar": 0, "depth": 0}
        self.near = {"lidar": 0, "depth": 0}          # 비상 정지 거리 안 측정이 연속으로 나온 프레임 수
        self.near_d = {"lidar": math.nan, "depth": math.nan}
        self.hold_until = -1.0
        self.v_cmd = 0.0
        self.v_model, self._queue, self._applied = 0.0, [], 0.0   # 로봇 속도를 못 받을 때 쓰는 추정 모델
        self.t_step = None
        self.refuge = None                            # (t, L_forward, L_back, t_man, width_here)

    def _t(self, host_ns):
        if self.t0 is None:
            self.t0 = host_ns
        return (host_ns - self.t0) * 1e-9

    # ---- 입력 ----------------------------------------------------------------
    def _frame(self, src, host_ns, found):
        t, c = self._t(host_ns), self.sim_cfg
        rng = c.lidar_range if src == "lidar" else c.depth_range
        found = [f for f in found if self.cfg["x_min"] <= f[0] < rng]
        if self.mode2d:
            alive = {k for k, v in self.last.items() if v is not None and t - v <= self.cfg["sensor_stale_s"]}
            meas = [(f[0], f[1], f[2]) for f in found]
            for k in (src, "fused"):
                self.trk[k].frame(t, src, meas, self.v_last, self.omega_last, alive)
        else:
            sigma = (lambda z: c.L0 + c.L1 * z) if src == "lidar" else (lambda z: c.C0 + c.C1 * z * z)
            meas = [(f[0], sigma(f[0]), f[2]) for f in found]
            self.trk[src].frame(t, meas)
            self.trk["fused"].frame(t, meas)
        self.last[src] = t
        self.count[src] += 1
        half = self.cfg["corr_half"]                 # 추적 폭(track_half)을 넓혀도 비상 정지는 통로에 걸친 것만
        close = [f[0] for f in found if f[0] < self.cfg["estop_d"] and abs(f[1]) - (f[2] or 0.0) / 2 < half]
        self.near[src] = self.near[src] + 1 if close else 0
        self.near_d[src] = min(close) if close else math.nan
        if self.log:
            for f in found:
                self.log.meas(host_ns, src, f)

    def on_lidar(self, host_ns, found):
        self._frame("lidar", host_ns, found)

    def on_depth(self, host_ns, found):
        self._frame("depth", host_ns, found)

    def on_depth_image(self, host_ns, depth_m, intr):
        self._frame("depth", host_ns, self.depth_extractor(depth_m, intr))

    def on_refuge(self, host_ns, L_forward, L_back=math.inf, t_man=3.0, width_here=0.0):
        """경로 쪽에서 주는 대피 정보: 앞/뒤 대피 공간까지 거리 [m] (없으면 inf), 진입 기동 시간 [s], 지금 자리 폭 [m]."""
        self.refuge = (self._t(host_ns), L_forward, L_back, t_man, width_here)

    # ---- 제어 주기 -------------------------------------------------------------
    def _obstacle(self, t, v_ego):
        mode = self.cfg["fusion"]
        near = (lambda k: self.trk[k].nearest_at(t, v_ego)) if self.mode2d else (lambda k: self.trk[k].nearest_at(t))
        lt, dp = near("lidar"), near("depth")
        if mode == "fused":
            view = near("fused")
            if view is not None:
                view.src = "fused"
        elif mode == "lidar" or (mode == "priority" and lt is not None and
                                 (dp is None or dp.d > lt.d - self.sim_cfg.prio_closer)):
            view = lt
            if view is not None:
                view.src = "lidar"
        else:
            view = dp
            if view is not None:
                view.src = "depth"
                if mode == "priority":                # depth 로 메울 때는 속도를 보수적으로
                    view.v = min(-v_ego, view.v)
        return view, lt, dp

    def _ego(self, v_ego, dt):
        if v_ego is not None:
            self.v_model = max(0.0, v_ego)
            return v_ego, "measured"
        return self.v_model, "estimated"

    def _advance_model(self, t, dt):
        self._queue.append((t, self.v_cmd))
        while self._queue and self._queue[0][0] <= t - self.cfg["latency"]:
            self._applied = self._queue.pop(0)[1]
        a = (self._applied - self.v_model) / max(self.cfg["tau"], 1e-3)
        self.v_model = max(0.0, self.v_model + float(np.clip(a, -self.cfg["d_max"], self.cfg["a_max"])) * dt)

    def step(self, host_ns, v_ego=None, require_ego=False, omega=None):
        """v_ego: 오도메트리 전진 속도 [m/s] (없으면 None). require_ego=True 면 None 일 때 정지.
        omega: 회전 속도 [rad/s, 반시계 +] (없으면 0 으로 보고 추적 예측에 회전 보정을 하지 않음)."""
        w0 = time.perf_counter()
        t, cfg = self._t(host_ns), self.cfg
        dt = 1.0 / cfg["control_hz"] if self.t_step is None else min(max(t - self.t_step, 0.0), 0.2)
        self.t_step = t
        v_used, ego_src = self._ego(v_ego, dt)
        w = float(omega) if omega is not None else 0.0
        self.v_last = v_used
        self.omega_last = float(np.clip(w, -self.cfg.get("omega_max", 2.0), self.cfg.get("omega_max", 2.0))) if math.isfinite(w) else 0.0
        age = {k: (t - self.last[k]) if self.last[k] is not None else math.inf for k in self.last}
        for _ in range(int(round(dt / self.sim_cfg.dt))):     # 직전 지령이 유지된 시간을 제어기에 기록
            self.ctrl.observe(self.v_cmd)
        view, lt, dp = self._obstacle(t, v_used)

        cls, v_limit, decision, reason, v_cmd = None, cfg["v_cruise"], "", "mpc", None
        close = [s for s in self.near if self.near[s] >= cfg["estop_hits"] and age[s] <= cfg["sensor_stale_s"]]
        if close:
            self.hold_until = t + cfg["stop_hold_s"]
        alive = [s for s in age if age[s] <= cfg["sensor_stale_s"]]
        if cfg["fusion"] in ("lidar", "depth"):
            alive = [s for s in alive if s == cfg["fusion"]]

        if not alive:
            v_cmd, reason = 0.0, "no_sensor"
        elif require_ego and v_ego is None:
            v_cmd, reason = 0.0, "no_ego"
        elif t <= self.hold_until:
            v_cmd, reason = 0.0, "estop"
        else:
            if view is not None:
                cls = sim.classify(view, v_used, self.sim_cfg)
            fresh = self.refuge is not None and t - self.refuge[0] <= cfg["refuge_stale_s"]
            v_car = -(view.v + v_used) if view is not None else 0.0
            if fresh and cls == "car" and v_car >= cfg["refuge_min_car_speed"]:
                _, L, Lb, t_man, width = self.refuge
                decision, v_ref, _ = decide(L, view.d, v_car, width, v_now=v_used, v_max=cfg["refuge_v_max"],
                                            L_back=Lb, v_back_max=cfg["refuge_v_back_max"], t_man=t_man,
                                            v_cruise=cfg["v_cruise"], a_max=cfg["a_max"], d_max=cfg["d_max"])
                reason, v_limit = "refuge", abs(v_ref)
                if decision in ("GO", "FAST"):       # 대피 속도를 목표로, 간격 제약은 MPC 가 지킨다
                    self.sim_cfg.v_cruise = v_ref
                    self.sim_cfg.policy["car"], saved = dict(self.sim_cfg.policy["car"], cap=v_ref), self.sim_cfg.policy["car"]
                    v_cmd, _ = self.ctrl.command(view, v_used, dt)
                    self.sim_cfg.v_cruise, self.sim_cfg.policy["car"] = cfg["v_cruise"], saved
                elif decision == "BACK":             # 후진 (설정에서 refuge_v_back_max > 0 일 때만 나온다)
                    v_cmd = max(v_ref, min(self.v_cmd, 0.0) - cfg["a_max"] * dt) if self.v_cmd <= 0 else max(0.0, self.v_cmd - cfg["d_max"] * dt)
                else:                                # SIDE / NONE: 정지 (옆으로 붙는 동작은 경로 쪽)
                    v_cmd = max(0.0, self.v_cmd - cfg["d_max"] * dt)
            else:
                v_cmd, _ = self.ctrl.command(view, v_used, dt)
                v_limit = self.ctrl.v_ref
        self.v_cmd = float(v_cmd)
        self._advance_model(t, dt)

        out = dict(host_ns=host_ns, t=t, dt=dt, v_cmd=self.v_cmd, reason=reason, decision=decision,
                   v_ego=v_used, ego_source=ego_src, obs_class=cls or "", v_limit=v_limit,
                   obs_src=view.src if view else "", obs_d=view.d if view else "", obs_v_rel=view.v if view else "",
                   obs_var=float(view.P[0, 0]) if view else "",
                   obs_width=view.w if view is not None and view.w is not None else "",
                   lidar_d=lt.d if lt else "", lidar_v_rel=lt.v if lt else "",
                   depth_d=dp.d if dp else "", depth_v_rel=dp.v if dp else "",
                   lidar_age=age["lidar"] if math.isfinite(age["lidar"]) else "",
                   depth_age=age["depth"] if math.isfinite(age["depth"]) else "",
                   lidar_frames=self.count["lidar"], depth_frames=self.count["depth"],
                   estop_src="+".join(close))
        if self.mode2d:
            tr_all = [tr for k in self._log_trackers() for tr in self.trk[k].confirmed()]
            out.update(obs_y=getattr(view, "y", "") if view else "", obs_vy=getattr(view, "vy", "") if view else "",
                       obs_coast=getattr(view, "coast", "") if view else "",
                       obs_id=getattr(view, "id", "") if view else "",
                       n_tracks=len(tr_all), n_coast=sum(bool(tr.coast) for tr in tr_all))
        out["compute_ms"] = (time.perf_counter() - w0) * 1000
        self.count = {"lidar": 0, "depth": 0}
        if self.log:
            self.log.step(out)
            if self.mode2d:
                for k in self._log_trackers():
                    self.log.tracks(host_ns, k, self.trk[k].tracks)
        return out

    def _log_trackers(self):
        m = self.cfg["fusion"]
        return ("fused",) if m == "fused" else (m,) if m in ("lidar", "depth") else ("lidar", "depth")


class RunLogger:
    """한 번의 주행 = 폴더 하나: config.json, steps.csv(제어 주기마다), meas.csv(측정 원본), marks.csv(사람이 남긴 표시)."""
    def __init__(self, out_dir, cfg, info=None):
        os.makedirs(out_dir, exist_ok=True)
        if os.path.exists(os.path.join(out_dir, "steps.csv")):
            raise FileExistsError(f"{out_dir} 에 이미 로그가 있다. 다른 폴더를 쓸 것")
        self.dir = out_dir
        with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as fh:
            json.dump(dict(config=cfg, info=info or {}), fh, ensure_ascii=False, indent=2)
        self._steps = open(os.path.join(out_dir, "steps.csv"), "w", newline="", encoding="utf-8")
        self._meas = open(os.path.join(out_dir, "meas.csv"), "w", newline="", encoding="utf-8")
        self._marks = open(os.path.join(out_dir, "marks.csv"), "w", newline="", encoding="utf-8")
        self._trk = open(os.path.join(out_dir, "tracks.csv"), "w", newline="", encoding="utf-8")
        self._sw, self._mw, self._kw = None, csv.writer(self._meas), csv.writer(self._marks)
        self._tw = csv.writer(self._trk)
        self._tw.writerow(["host_ns", "tracker", "id", "x", "y", "vx", "vy", "sd_x", "sd_y", "width", "state", "src"])
        self._mw.writerow(["host_ns", "src", "front_x", "y", "width", "n"])
        self._kw.writerow(["host_ns", "note"])
        self._n = 0

    def meas(self, host_ns, src, f):
        self._mw.writerow([host_ns, src, f"{f[0]:.3f}", f"{f[1]:.3f}", f"{f[2]:.3f}", f[3]])

    def step(self, out):
        if self._sw is None:
            self._sw = csv.DictWriter(self._steps, fieldnames=list(out)); self._sw.writeheader()
        self._sw.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in out.items()})
        self._n += 1
        if self._n % 20 == 0:                       # 전원이 끊겨도 대부분 남도록
            self._steps.flush(); self._meas.flush(); self._trk.flush()

    def tracks(self, host_ns, name, tracks):
        """2차원 추적기의 트랙 (제어 주기마다). state: tentative / confirmed / coast_<이유>. vx, vy 는 지면 기준 속도."""
        for tr in tracks:
            st = f"coast_{tr.coast}" if tr.coast else "confirmed" if tr.ok else "tentative"
            self._tw.writerow([host_ns, name, tr.id, f"{tr.x[0]:.3f}", f"{tr.x[1]:.3f}", f"{tr.x[2]:.3f}", f"{tr.x[3]:.3f}",
                               f"{math.sqrt(max(tr.P[0, 0], 0)):.3f}", f"{math.sqrt(max(tr.P[1, 1], 0)):.3f}",
                               "" if tr.w is None else f"{tr.w:.3f}", st, tr.src])

    def mark(self, host_ns, note):
        self._kw.writerow([host_ns, note]); self._marks.flush()

    def close(self):
        for f in (self._steps, self._meas, self._marks, self._trk):
            f.close()
