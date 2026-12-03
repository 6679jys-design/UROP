"""장애물별 트랙 퓨전(sim.py 의 Tracker 방식)을 실제 로그에 적용하고, 라이다 단독 / depth 단독 / 퓨전을 비교한다.

사용: python track_fusion.py <lidar_tracks.csv> <lidar_scans.csv> <depth_clusters.csv> <depth_clear.csv> <ego.csv> <out_dir>
  lidar_tracks.csv, scans.csv : replay 를 y_half=0.8 (전방 통로만) 로 돌린 출력. 측정 = 클러스터 앞면 front_x
  depth_clusters.csv          : depth_clusters.py 출력. 측정 = 덩어리 앞면 front_x

트랙: sim.Track (상태 [거리 d, 상대속도 v]), 게이트/확정/삭제 값은 sim.Cfg 그대로.
시뮬레이터와 다른 점: 같은 프레임의 두 덩어리가 한 트랙을 두 번 갱신하지 않도록 프레임 안에서는 1:1 로 연관한다.

평가 (정답 없음. 제어 주기 10 Hz 시각마다 '가장 가까운 확정 트랙'을 본다)
  coverage : 확정 트랙이 있는 시각 비율
  vel err  : 정지 장애물이면 v = -v_ego 이어야 한다 -> e = v + v_ego. 로봇이 V_MOVING 이상으로 움직일 때만.
             '공통' = 세 방식 모두 트랙이 있고 거리 차이가 SAME_D 안(같은 물체로 간주)인 시각만 -> 같은 조건 비교.
             실제로 움직이는 물체도 e 에 섞이므로 중앙값(median |e|)을 함께 본다.
  jump     : 연속한 두 시각에 가장 가까운 거리가 JUMP_D 넘게 튀는 비율
  alarm    : TTC < 3 s 시각 비율과 켜짐/꺼짐 전환 횟수
  baseline : 이전 방식(가장 가까운 거리 하나를 1차원 필터에 넣기, fusion_clearance.py)도 같은 시각에서 평가.
"""
import csv
import math
import os
import sys

import numpy as np

import fusion_clearance as fc
from sim import Cfg, Track, ttc_of

X_MIN = 1.0
HZ = 10.0
V_MOVING = 0.3
SAME_D = 1.0
JUMP_D = 1.0
SOURCES = {"lidar": ("lidar",), "depth": ("depth",), "fused": ("lidar", "depth")}


class FrameTracker:
    def __init__(self, cfg):
        self.c, self.tracks, self.nid, self.life = cfg, [], 0, []

    def step(self, t, zs, sigmas):
        """한 센서 프레임: 거리 측정 목록 zs."""
        c = self.c
        for tr in self.tracks:
            tr.predict(t, c.qa)
        pairs = []
        for i, (z, s) in enumerate(zip(zs, sigmas)):
            for j, tr in enumerate(self.tracks):
                y, S = tr.innov(z, s)
                if y * y / S < c.gate and abs(y) < c.gate_abs:
                    pairs.append((y * y / S, i, j))
        used_m, used_t = set(), set()
        for _, i, j in sorted(pairs):
            if i in used_m or j in used_t:
                continue
            used_m.add(i); used_t.add(j)
            tr = self.tracks[j]
            tr.update(zs[i], sigmas[i]); tr.last = t
            tr.times = [x for x in tr.times if t - x <= c.confirm_win] + [t]
            if len(tr.times) >= c.confirm_hits:
                tr.ok = True
        for i, (z, s) in enumerate(zip(zs, sigmas)):
            if i not in used_m:
                tr = Track(t, z, s, self.nid); tr.born = t; self.nid += 1
                self.tracks.append(tr)
        keep = []
        for tr in self.tracks:
            if t - tr.last < c.max_miss_s and tr.P[0, 0] < c.max_sd ** 2:
                keep.append(tr)
            elif tr.ok:
                self.life.append(tr.last - tr.born)
        self.tracks = keep

    def nearest(self, t):
        best = None
        for tr in self.tracks:
            if tr.ok:
                d = tr.d + tr.v * (t - tr.t)
                if d > 0 and (best is None or d < best[0]):
                    best = (d, tr.v)
        return best


def read_frames(tracks_csv, scans_csv, dclu_csv, dclear_csv, cfg):
    """[(t, src, [z], [sigma])] 시간순. 덩어리가 없는 프레임도 넣는다(예측/삭제가 돌아야 함)."""
    scans = list(csv.DictReader(open(scans_csv, encoding="utf-8")))
    t0 = int(scans[0]["host_ns"])
    lid = {int(r["host_ns"]): [] for r in scans}
    for r in csv.DictReader(open(tracks_csv, encoding="utf-8")):
        z = float(r["front_x_m"])
        if z >= X_MIN and z < cfg.lidar_range:
            lid[int(r["host_ns"])].append(z)
    dep = {int(r["host_ns"]): [] for r in csv.DictReader(open(dclear_csv, encoding="utf-8"))}
    for r in csv.DictReader(open(dclu_csv, encoding="utf-8")):
        z = float(r["front_x"])
        if z >= X_MIN and z < cfg.depth_range:
            dep[int(r["host_ns"])].append(z)
    frames = []
    for src, table in (("lidar", lid), ("depth", dep)):
        for ns, zs in table.items():
            if src == "lidar":
                sg = [cfg.L0 + cfg.L1 * z for z in zs]
            else:
                sg = [cfg.C0 + cfg.C1 * z * z for z in zs]
            frames.append(((ns - t0) * 1e-9, src, zs, sg))
    frames.sort(key=lambda f: f[0])
    return frames, t0


def run_tracks(frames, srcs, ticks, cfg, bias=0.0):
    trk = FrameTracker(cfg)
    out, k = [], 0
    for tk in ticks:
        while k < len(frames) and frames[k][0] <= tk:
            t, src, zs, sg = frames[k]; k += 1
            if src in srcs:
                if src == "depth" and bias:
                    zs = [z + bias for z in zs]
                trk.step(t, zs, sg)
        out.append(trk.nearest(tk))
    d = np.array([o[0] if o else np.nan for o in out])
    v = np.array([o[1] if o else np.nan for o in out])
    return d, v, trk


def sample(rec, ticks, max_age):
    """fusion_clearance.run 의 기록을 10 Hz 시각에 맞춘다. 마지막 갱신이 max_age 보다 오래되면 없음."""
    t = np.array([r[0] for r in rec]); d = np.array([r[1] for r in rec]); v = np.array([r[2] for r in rec])
    i = np.searchsorted(t, ticks, side="right") - 1
    ok = (i >= 0) & (ticks - t[np.maximum(i, 0)] <= max_age)
    return np.where(ok, d[np.maximum(i, 0)], np.nan), np.where(ok, v[np.maximum(i, 0)], np.nan)


def lidar_depth_bias(frames):
    """같은 시각(20 ms 안)의 가장 가까운 두 센서 덩어리 거리 차이(라이다 - depth)의 중앙값 (1~8 m, 차이 0.5 m 안)."""
    lt = np.array([f[0] for f in frames if f[1] == "lidar" and f[2]])
    lz = [min(f[2]) for f in frames if f[1] == "lidar" and f[2]]
    diff = []
    for t, src, zs, _ in frames:
        if src != "depth" or not zs:
            continue
        i = int(np.searchsorted(lt, t))
        for j in (i - 1, i):
            if 0 <= j < len(lt) and abs(lt[j] - t) < 0.02:
                e = lz[j] - min(zs)
                if abs(e) < 0.5:
                    diff.append(e)
                break
    return (float(np.median(diff)) if diff else 0.0), len(diff)


def metrics(d, v, ve, common):
    have = np.isfinite(d)
    mov = ve > V_MOVING
    e_all = (v + ve)[have & mov]
    e_com = (v + ve)[common & mov]
    both = have[1:] & have[:-1]
    jump = np.abs(np.diff(d))[both] > JUMP_D
    al = np.array([bool(h) and ttc_of(a, b, 1.0) < 3.0 for h, a, b in zip(have, d, v)])
    rmse = lambda e: float(np.sqrt(np.mean(e ** 2))) if e.size else math.nan
    med = lambda e: float(np.median(np.abs(e))) if e.size else math.nan
    return dict(coverage=float(have.mean()), n_all=int(e_all.size), rmse_all=rmse(e_all), med_all=med(e_all),
                n_common=int(e_com.size), rmse_common=rmse(e_com), med_common=med(e_com),
                jump=float(jump.mean()) if jump.size else math.nan,
                alarm=float(al.mean()), toggles=int(np.sum(al[1:] != al[:-1])))


def common_mask(res):
    return common_mask_of([res[k][0] for k in SOURCES])


def common_mask_of(dists):
    """모두 값이 있고 거리 차이가 SAME_D 안인 시각."""
    ds = np.stack(dists)
    ok = np.all(np.isfinite(ds), axis=0)
    spread = np.where(ok, np.nanmax(np.nan_to_num(ds), axis=0) - np.nanmin(np.nan_to_num(ds), axis=0), np.inf)
    return ok & (spread < SAME_D)


def main(tracks_csv, scans_csv, dclu_csv, dclear_csv, ego_csv, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    cfg = Cfg()
    frames, t0 = read_frames(tracks_csv, scans_csv, dclu_csv, dclear_csv, cfg)
    E = np.genfromtxt(ego_csv, delimiter=",", names=True)
    te = (E["host_ns"].astype(np.int64) - t0) * 1e-9
    ticks = np.arange(2.0, frames[-1][0], 1.0 / HZ)
    ve = np.interp(ticks, te, E["v_fwd_mps"])
    bias, nb = lidar_depth_bias(frames)
    print(f"프레임: lidar {sum(f[1] == 'lidar' for f in frames)}, depth {sum(f[1] == 'depth' for f in frames)}, "
          f"평가 시각 {len(ticks)}개 (로봇 이동 중 {np.mean(ve > V_MOVING) * 100:.0f}%)")
    print(f"라이다 - depth 거리 편향 추정 {bias * 100:+.1f} cm (쌍 {nb}개)")

    rows, series = [], {}
    for label, b in (("track", 0.0), ("track+bias", bias)):
        res, life = {}, {}
        for name, srcs in SOURCES.items():
            d, v, trk = run_tracks(frames, srcs, ticks, cfg, bias=b)
            res[name] = (d, v); life[name] = trk
        com = common_mask(res)
        for name in SOURCES:
            if label == "track+bias" and name != "fused":
                continue
            d, v = res[name]
            m = metrics(d, v, ve, com)
            trk = life[name]
            m.update(tracks_per_min=len(trk.life) / (ticks[-1] / 60),
                     life_med_s=float(np.median(trk.life)) if trk.life else math.nan)
            rows.append(dict(method=label, sensor=name, **m)); series[(label, name)] = (d, v)

    # 이전 방식(가장 가까운 거리 하나 -> 1차원 필터)
    S = list(csv.DictReader(open(scans_csv, encoding="utf-8")))
    D = list(csv.DictReader(open(dclear_csv, encoding="utf-8")))
    meas = [((int(r["host_ns"]) - t0) * 1e-9, float(r["d_fwd_m"]), "lidar") for r in S if float(r["d_fwd_m"]) > 0]
    meas = [(t, z, cfg.L0 + cfg.L1 * z, s) for t, z, s in meas]
    for r in D:
        z = float(r["d_cam_m"])
        if z > 0:
            meas.append(((int(r["host_ns"]) - t0) * 1e-9, z, cfg.C0 + cfg.C1 * z * z, "depth"))
    meas.sort(key=lambda m: m[0])
    res = {n: sample(fc.run(meas, set(s)), ticks, cfg.max_miss_s) for n, s in SOURCES.items()}
    com = common_mask(res)
    for name in SOURCES:
        d, v = res[name]
        rows.append(dict(method="nearest-1D", sensor=name, **metrics(d, v, ve, com), tracks_per_min=math.nan, life_med_s=math.nan))
        series[("nearest-1D", name)] = (d, v)

    # 방식끼리 비교: 두 방식 x 세 센서가 모두 같은 물체를 본 시각만
    keys = [(m, s) for m in ("nearest-1D", "track") for s in SOURCES]
    same = common_mask_of([series[k][0] for k in keys]) & (ve > V_MOVING)
    for r in rows:
        key = (r["method"], r["sensor"])
        e = (series[key][1] + ve)[same] if key in keys else np.array([])
        r["n_same"] = int(e.size)
        r["med_same"] = float(np.median(np.abs(e))) if e.size else math.nan
        r["rmse_same"] = float(np.sqrt(np.mean(e ** 2))) if e.size else math.nan
    print(f"\n방식 간 같은 시각 비교 (n={int(same.sum())}):  method sensor  med|e|  RMSE  |e|>1")
    table = [("zero", "-", ve[same])] + [(m, s, (series[(m, s)][1] + ve)[same]) for m, s in keys]     # zero: 상대속도를 늘 0 으로 두는 기준선
    with open(os.path.join(out_dir, "same_ticks.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["method", "sensor", "n", "median_abs_e", "rmse", "frac_abs_e_gt1"])
        for m, s, e in table:
            med, rm, big = float(np.median(np.abs(e))), float(np.sqrt(np.mean(e ** 2))), float(np.mean(np.abs(e) > 1))
            w.writerow([m, s, e.size, f"{med:.3f}", f"{rm:.3f}", f"{big:.3f}"])
            print(f"  {m:11s}{s:7s}{med:6.2f}{rm:7.2f}{big * 100:6.0f}%")

    print(f"\n{'방식':11s}{'센서':7s}{'coverage':>9s}{'RMSE(전체)':>11s}{'med|e|':>8s}{'n':>6s}{'RMSE(공통)':>11s}{'med|e|':>8s}{'n':>6s}"
          f"{'jump':>7s}{'TTC<3s':>8s}{'토글':>6s}{'트랙/분':>8s}{'수명[s]':>8s}")
    for r in rows:
        print(f"{r['method']:11s}{r['sensor']:7s}{r['coverage'] * 100:8.1f}%{r['rmse_all']:11.2f}{r['med_all']:8.2f}{r['n_all']:6d}"
              f"{r['rmse_common']:11.2f}{r['med_common']:8.2f}{r['n_common']:6d}{r['jump'] * 100:6.1f}%{r['alarm'] * 100:7.1f}%"
              f"{r['toggles']:6d}{r['tracks_per_min']:8.1f}{r['life_med_s']:8.2f}")
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader()
        w.writerows([{k: (f"{x:.4f}" if isinstance(x, float) else x) for k, x in r.items()} for r in rows])
    with open(os.path.join(out_dir, "series.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        keys = list(series)
        w.writerow(["t_s", "v_ego"] + [f"{m}_{s}_{q}" for m, s in keys for q in ("d", "v")])
        for i, t in enumerate(ticks):
            w.writerow([f"{t:.1f}", f"{ve[i]:.3f}"] +
                       ["" if not np.isfinite(series[k][q][i]) else f"{series[k][q][i]:.3f}" for k in keys for q in (0, 1)])
    plot(rows, out_dir)


def plot(rows, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in ("Malgun Gothic", "NanumGothic"):
        if any(f == q.name for q in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = f; break
    plt.rcParams["axes.unicode_minus"] = False
    get = {(r["method"], r["sensor"]): r for r in rows}
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    x = np.arange(3)
    for a, key, title, k in ((ax[0], "coverage", "확정 트랙이 있는 시각 [%]", 100), (ax[1], "med_same", "접근 속도 오차 median |v+v_ego| [m/s]\n(여섯 경우 모두 같은 물체를 본 시각)", 1),
                             (ax[2], "rmse_same", "접근 속도 오차 RMSE [m/s]\n(여섯 경우 모두 같은 물체를 본 시각)", 1)):
        for off, m, col, lab in ((-0.2, "nearest-1D", "#b0bec5", "이전: 가장 가까운 거리 1개"), (0.2, "track", "#1565c0", "장애물별 트랙")):
            vals = [get[(m, s)][key] * k for s in SOURCES]
            a.bar(x + off, vals, 0.38, color=col, label=lab)
            for i, v in enumerate(vals):
                a.text(i + off, v, f"{v:.0f}" if k == 100 else f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        a.set_xticks(x); a.set_xticklabels(["라이다", "depth", "퓨전"]); a.set_title(title, fontsize=10)
    ax[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "track_fusion.png"), dpi=130)
    print("->", os.path.join(out_dir, "track_fusion.png"))


if __name__ == "__main__":
    main(*sys.argv[1:7])
