"""실제 골목 경로(route.csv) 위 모든 지점에서 정면 차량 조우를 놓고, 대피 성공 여부를 센서 범위와 속도 정책별로 비교한다.

모델 (1차원 + 운동학, sim.run 의 전체 플랜트는 쓰지 않음; 가정값 모두 아래 상수)
  - 로봇은 s0 에서 평상시 속도 V_CRUISE 로 달리고, 차량은 s0 + R_APPEAR 에서 v_c 로 마주 온다.
  - 감지: 둘 사이 간격이 센서 범위 R_sens 이하가 되면 T_CONFIRM 뒤 확정, 다시 T_PLAN 뒤 속도 정책이 바뀐다.
  - 속도 정책: cruise  = 계속 V_CRUISE (대피 공간으로 서둘러 감)
               cap     = 차량 감지 뒤 속도 상한 V_CAP (종류별 정책, mpc_cls 의 차량 값)
  - 대피: 앞쪽 가장 가까운 대피 가능 구간(폭 >= W_PASS) 입구 s_ref 까지 가서 T_MAN 동안 기동(옆으로 붙기)해야 한다.
    성공 = 로봇이 입구에 닿고 T_MAN 이 지난 시각 <= 차량이 s_ref 에서 D_SAFE 앞에 오는 시각.
    대피 공간이 앞에 없으면(경로 끝까지 없음) 실패.
  - 뒤로 물러나는 대피는 후방 센서가 없어 제외한다.
사용: python route_encounter.py <route.csv> <out_dir>
"""
import csv
import os
import sys

import numpy as np

W_PASS = 2.8
V_CRUISE, V_CAP = 1.0, 0.5
R_APPEAR = 60.0                  # 차량이 처음 나타나는(보이지 않아도 존재하는) 거리 [m]
T_CONFIRM, T_PLAN = 0.4, 0.3
T_MAN = 3.0                      # 대피 기동 시간 (팀원 설계의 기동 조각 시간 대신 쓰는 가정)
D_SAFE = 2.0
SENSORS = {"depth": 8.0, "lidar": 30.0, "fused": 30.0}   # 퓨전은 범위가 라이다와 같고 한쪽이 빠져도 유지(시뮬레이션 5.2)
V_C = (2.0, 3.0)


def medfilt(a, k=3):
    p = k // 2
    b = np.pad(a, p, mode="edge")
    return np.median(np.stack([b[i:i + len(a)] for i in range(k)]), axis=0)


def outcome(s0, R_sens, v_c, policy, sg, fwd):
    """대피 성공 여부와 여유 시간 [s]. 감지(행동 가능) 시점의 위치에서 앞쪽 가장 가까운 대피 구간으로 간다.
    감지 전에 지나친 대피 구간은 쓸 수 없다. sg/fwd = 경로 위치와 그 지점에서 앞쪽 대피 입구까지 거리."""
    v_r = V_CRUISE
    t_det = max(0.0, (R_APPEAR - R_sens) / (v_r + v_c))   # 간격 R_APPEAR - (v_r + v_c) t <= R_sens
    t_act = t_det + T_CONFIRM + T_PLAN
    s_act = s0 + v_r * t_act                              # t_act 까지는 평상시 속도
    if s_act >= sg[-1]:
        return False, -np.inf
    d_ref = float(np.interp(s_act, sg, np.where(np.isfinite(fwd), fwd, 1e6)))
    if d_ref >= 1e5:
        return False, -np.inf
    v_after = V_CRUISE if policy == "cruise" else V_CAP
    t_reach = t_act + d_ref / v_after
    s_ref = s_act + d_ref
    t_car = (s0 + R_APPEAR - s_ref - D_SAFE) / v_c       # 차량이 s_ref 의 D_SAFE 앞에 오는 시각
    t_done = t_reach + T_MAN
    return t_done <= t_car, t_car - t_done


def main(route, out):
    global T_MAN
    os.makedirs(out, exist_ok=True)
    rows = list(csv.DictReader(open(route)))
    s = np.array([float(r["s"]) for r in rows]); x = np.array([float(r["x"]) for r in rows]); y = np.array([float(r["y"]) for r in rows])
    w = medfilt(np.array([float(r["width"]) for r in rows]), 3)
    ok = w >= W_PASS
    n = len(s)
    fwd = np.full(n, np.inf); last = None
    for i in range(n - 1, -1, -1):
        if ok[i]: last = s[i]
        if last is not None: fwd[i] = last - s[i]
    sites = np.arange(0, n - 20, 5)                  # 5 m 간격 조우 지점 (경로 끝 20 m 제외)
    print(f"조우 지점 {len(sites)}개, 앞쪽 대피 구간 없음 {np.mean(~np.isfinite(fwd[sites]))*100:.1f}%, 이미 대피 구간 안 {np.mean(fwd[sites]==0)*100:.1f}%")
    res = {}
    print(f"\n대피 성공률 [%]  (T_MAN={T_MAN} s, 차량이 {R_APPEAR:.0f} m 앞에서 출발)")
    print(f"{'v_c':>4} | " + " | ".join(f"{k}/{p}" for k in SENSORS for p in ("cruise", "cap")) + " | 기하학적 한계(센서 무한)")
    for vc in V_C:
        line = []
        for k, R in SENSORS.items():
            for p in ("cruise", "cap"):
                suc = np.array([outcome(s[i], R, vc, p, s, fwd)[0] for i in sites])
                res[(vc, k, p)] = suc
                line.append(f"{suc.mean()*100:11.1f}")
        inf_suc = np.array([outcome(s[i], 1e9, vc, "cruise", s, fwd)[0] for i in sites])
        res[(vc, "inf", "cruise")] = inf_suc
        print(f"{vc:4.1f} | " + " | ".join(line) + f" | {inf_suc.mean()*100:6.1f}")
    t_keep = T_MAN
    print("\n민감도: 대피 기동 시간 T_MAN 에 따른 성공률 [%] (v_c=3, 서둘러 대피)")
    print(f"{'T_MAN':>6} | depth(8m) | 라이다/퓨전(30m) | 센서 무한")
    sens = []
    for tm in (0.5, 1.0, 2.0, 3.0, 5.0, 8.0):
        T_MAN = tm
        a = [np.mean([outcome(s[i], R, 3.0, "cruise", s, fwd)[0] for i in sites]) * 100 for R in (8.0, 30.0, 1e9)]
        sens.append((tm, *a)); print(f"{tm:6.1f} | {a[0]:9.1f} | {a[1]:16.1f} | {a[2]:9.1f}")
    T_MAN = t_keep
    with open(os.path.join(out, "encounter_tman_sensitivity.csv"), "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(["T_MAN", "depth_8m", "lidar_fused_30m", "unlimited"])
        for r in sens: wr.writerow([f"{v:.1f}" for v in r])
    with open(os.path.join(out, "encounter_summary.csv"), "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(["v_c", "sensor", "policy", "success_pct"])
        for (vc, k, p), v in res.items(): wr.writerow([vc, k, p, f"{v.mean()*100:.1f}"])
    with open(os.path.join(out, "encounter_sites.csv"), "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(["s", "d_refuge_fwd", "ok_vc3_fused_cruise", "ok_vc3_fused_cap", "ok_vc3_depth_cruise", "ok_vc3_inf"])
        for j, i in enumerate(sites):
            wr.writerow([f"{s[i]:.0f}", f"{fwd[i]:.1f}"] + [int(res[(3.0, k, p)][j]) for k, p in (("fused", "cruise"), ("fused", "cap"), ("depth", "cruise"), ("inf", "cruise"))])
    # 그림
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in ("Malgun Gothic", "NanumGothic"):
        if any(f == q.name for q in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = f; break
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(1, 3, figsize=(17, 6), gridspec_kw={"width_ratios": [1, 1, 1.3]})
    for a, (k, p, t) in zip(ax[:2], [("fused", "cruise", "퓨전(30 m) + 서둘러 대피"), ("depth", "cruise", "depth 단독(8 m) + 서둘러 대피")]):
        suc = res[(3.0, k, p)]
        a.plot(x, y, color="#cfd8dc", lw=3, zorder=1)
        a.scatter(x[sites], y[sites], c=np.where(suc, "#2e7d32", "#c62828"), s=14, zorder=2)
        a.set_aspect("equal"); a.set_title(f"{t}\n성공 {suc.mean()*100:.0f}% (v_c=3 m/s)", fontsize=10)
        a.set_xlabel("x [m]")
    labels = ["depth\n서둘러", "depth\n상한0.5", "퓨전\n서둘러", "퓨전\n상한0.5", "센서 무한\n(기하 한계)"]
    for off, vc, col in ((-0.2, 2.0, "#90a4ae"), (0.2, 3.0, "#1565c0")):
        vals = [res[(vc, "depth", "cruise")].mean(), res[(vc, "depth", "cap")].mean(), res[(vc, "fused", "cruise")].mean(),
                res[(vc, "fused", "cap")].mean(), res[(vc, "inf", "cruise")].mean()]
        ax[2].bar(np.arange(5) + off, np.array(vals) * 100, 0.38, color=col, label=f"차량 {vc:.0f} m/s")
        for i, v in enumerate(vals): ax[2].text(i + off, v * 100 + 1, f"{v*100:.0f}", ha="center", fontsize=8)
    ax[2].set_xticks(range(5)); ax[2].set_xticklabels(labels, fontsize=9); ax[2].set_ylabel("대피 성공률 [%]"); ax[2].set_ylim(0, 100)
    ax[2].legend(); ax[2].set_title("센서 범위와 속도 정책에 따른 대피 성공률")
    fig.tight_layout(); fig.savefig(os.path.join(out, "encounter.png"), dpi=130)
    print("->", os.path.join(out, "encounter.png"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
