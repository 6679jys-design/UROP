"""전방 거리 칼만 퓨전 (속도 퓨전의 1단계): 라이다 d_fwd + D435 depth d_cam -> 거리 d, 접근 속도 v, TTC.

입력(모두 같은 PC 시계 host_ns):
  lidar scans.csv (replay 출력: host_ns, d_fwd_m)     depth_clear.csv (depth_clearance.py 출력: host_ns, d_cam_m)
  ego.csv (make_ego.py 출력)  <- 필터에 넣지 않고 '검증'에만 사용
사용: python fusion_clearance.py <scans.csv> <depth_clear.csv> <ego.csv> <out_dir>

필터: 상태 [d, v], 등속 모델(가속도 잡음 qa). 두 센서 측정을 시간순으로 섞어 넣는다.
  라이다 잡음 sigma_L(d) = L0 + L1*d,  depth 잡음 sigma_C(d) = C0 + C1*d^2 (스테레오 오차는 거리 제곱에 비례)
  게이트: 혁신^2/S > 6.63(1자유도 99%)이면 기각, 연속 N번 기각되면 새 장애물로 보고 재초기화.
검증(정답 없음): 정지한 장애물이면 접근 속도 v = -로봇 전방속도. 재초기화 직후 1초를 뺀 구간에서 v + v_ego 의 RMSE."""
import csv
import os
import sys

import numpy as np

L0, L1 = 0.06, 0.004          # 라이다 거리 잡음 [m]
C0, C1 = 0.03, 0.0037         # depth 거리 잡음 [m] (C1*d^2)
QA = 1.0                      # 접근 가속도 잡음 [m/s^2]
GATE, N_REJ = 6.63, 4
D_SAFE = 1.0


class KF1D:
    def __init__(self, t, d, sd=0.3, v0=0.0, sv=2.0):
        self.t, self.d, self.v = t, d, v0
        self.P = np.array([[sd * sd, 0.0], [0.0, sv * sv]]); self.rej = 0

    def predict(self, t):
        dt = t - self.t
        if dt <= 0:
            return
        F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = QA * QA * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
        x = F @ np.array([self.d, self.v]); self.d, self.v = x
        self.P = F @ self.P @ F.T + Q; self.t = t

    def update(self, t, z, sigma):
        """반환: 'ok' | 'rej' | 'reset'"""
        self.predict(t)
        S = self.P[0, 0] + sigma * sigma
        y = z - self.d
        if y * y / S > GATE:
            self.rej += 1
            if self.rej >= N_REJ:                         # 새 장애물: 재초기화
                self.d, self.v = z, 0.0
                self.P = np.array([[sigma * sigma, 0.0], [0.0, 4.0]]); self.rej = 0
                return "reset"
            return "rej"
        K = self.P[:, 0] / S
        x = np.array([self.d, self.v]) + K * y; self.d, self.v = x
        self.P = self.P - np.outer(K, self.P[0, :]); self.rej = 0
        return "ok"


def run(meas, sources):
    """meas: [(t, z, sigma, src)] 시간순. sources: 사용할 센서 이름 집합. 반환 기록 [(t, d, v, event)]."""
    kf, out = None, []
    for t, z, s, src in meas:
        if src not in sources:
            continue
        if kf is None:
            kf = KF1D(t, z, sd=s); out.append((t, kf.d, kf.v, "init")); continue
        ev = kf.update(t, z, s)
        out.append((t, kf.d, kf.v, ev))
    return out


def ttc(d, v):
    return (d - D_SAFE) / -v if v < -0.1 and d > D_SAFE else np.inf


def main(scans_csv, depth_csv, ego_csv, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    S = list(csv.DictReader(open(scans_csv, encoding="utf-8")))
    D = list(csv.DictReader(open(depth_csv, encoding="utf-8")))
    E = np.genfromtxt(ego_csv, delimiter=",", names=True)
    t0 = int(S[0]["host_ns"])
    meas = []
    for r in S:
        z = float(r["d_fwd_m"])
        if z > 0: meas.append(((int(r["host_ns"]) - t0) * 1e-9, z, L0 + L1 * z, "lidar"))
    for r in D:
        z = float(r["d_cam_m"])
        if z > 0: meas.append(((int(r["host_ns"]) - t0) * 1e-9, z, C0 + C1 * z * z, "depth"))
    meas.sort(key=lambda m: m[0])
    te = (E["host_ns"].astype(np.int64) - t0) * 1e-9; ve = E["v_fwd_mps"]
    results, rows = {}, {}
    for name, src in (("lidar", {"lidar"}), ("depth", {"depth"}), ("fused", {"lidar", "depth"})):
        rec = run(meas, src); results[name] = rec
        a = np.array([(t, d, v) for t, d, v, _ in rec]); ev = np.array([e for *_, e in rec])
        veg = np.interp(a[:, 0], te, ve)
        resets = a[:, 0][(ev == "reset")]
        keep = np.ones(len(a), bool)
        for tr in resets: keep &= ~((a[:, 0] >= tr) & (a[:, 0] < tr + 1.0))
        keep &= a[:, 0] > 2.0                                 # 초기 수렴 구간 제외
        keep &= (a[:, 1] < 15) & (a[:, 1] > 1.5)
        err = a[:, 2] + veg                                   # 정지 장애물이면 0
        tt = np.array([ttc(d, v) for d, v in zip(a[:, 1], a[:, 2])])
        al = tt < 3.0
        tog = int(np.sum(al[1:] != al[:-1]))
        rows[name] = dict(n=len(a), resets=len(resets), rej=int((ev == "rej").sum()),
                          rmse=float(np.sqrt(np.mean(err[keep] ** 2))), bias=float(np.mean(err[keep])), nkeep=int(keep.sum()),
                          alarm_frac=float(al.mean()), toggles=tog)
        with open(os.path.join(out_dir, f"{name}.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh); w.writerow(["t_s", "d_m", "v_mps", "ttc_s", "event"])
            for (t, d, v, e), x in zip(rec, tt): w.writerow([f"{t:.4f}", f"{d:.3f}", f"{v:.3f}", "" if np.isinf(x) else f"{x:.2f}", e])
    print(f"측정 수: lidar {sum(1 for m in meas if m[3]=='lidar')}  depth {sum(1 for m in meas if m[3]=='depth')}")
    print(f"{'':8s}{'갱신수':>7s}{'재초기화':>9s}{'기각':>6s}{'v+v_ego RMSE':>14s}{'편향':>8s}{'평가점':>7s}{'TTC<3s 비율':>12s}{'경보 토글':>9s}")
    for k, r in rows.items():
        print(f"{k:8s}{r['n']:7d}{r['resets']:9d}{r['rej']:6d}{r['rmse']:14.2f}{r['bias']:8.2f}{r['nkeep']:7d}{r['alarm_frac']*100:11.1f}%{r['toggles']:9d}")
    return results, meas, te, ve


if __name__ == "__main__":
    main(*sys.argv[1:5])
