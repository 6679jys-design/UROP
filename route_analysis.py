"""실제 골목 지오메트리(route.csv)에서 '접근 차량이 왔을 때 필요한 감지 거리'를 위치별로 계산한다.

  대피 가능 구간 : 폭 width >= W_PASS (= 로봇 폭 + 차량 폭 + 2*옆 여유)
  d_refuge(s)    : 위치 s 에서 가장 가까운 대피 가능 구간까지 거리 (앞쪽 / 뒤쪽 중 작은 값, 이미 그 안이면 0)
  식 (1)         : T_req = t_perc + t_plan + d_refuge / v_r + t_settle
                   L_ROI = v_c * T_req + d_safe          (이만큼 먼저 차량을 알아야 대피가 끝난다)
  비교           : L_ROI 가 depth 범위 8 m / 라이다 범위 30 m 안에 들어오는가.

모든 파라미터(차량 속도 v_c, 폭, 시간 항)는 가정값이다.
사용: python route_analysis.py <route.csv> <out_dir>
"""
import csv
import os
import sys

import numpy as np

W_ROBOT, W_CAR, MARGIN = 0.7, 1.7, 0.2          # [m] 가정
W_PASS = W_ROBOT + W_CAR + 2 * MARGIN
T_PERC, T_PLAN, T_SETTLE, D_SAFE = 0.2, 0.3, 1.0, 2.0
V_C = (2.0, 3.0)                                # 접근 차량 속도 후보 [m/s]
V_R = (1.0, 0.5)                                # 대피 중 로봇 속도 후보 [m/s] (평상시 / 차량 상한)
R_DEPTH, R_LIDAR = 8.0, 30.0


def l_roi(d_ref, v_r, v_c):
    return v_c * (T_PERC + T_PLAN + d_ref / v_r + T_SETTLE) + D_SAFE


def medfilt(a, k=3):
    p = k // 2
    b = np.pad(a, p, mode="edge")
    return np.median(np.stack([b[i:i + len(a)] for i in range(k)]), axis=0)


def main(route, out):
    os.makedirs(out, exist_ok=True)
    rows = list(csv.DictReader(open(route)))
    s = np.array([float(r["s"]) for r in rows]); x = np.array([float(r["x"]) for r in rows]); y = np.array([float(r["y"]) for r in rows])
    w = medfilt(np.array([float(r["width"]) for r in rows]), 3)
    ok = w >= W_PASS
    n = len(s)
    fwd = np.full(n, np.inf); back = np.full(n, np.inf)
    last = None
    for i in range(n):                                  # 뒤쪽 대피 구간까지
        if ok[i]: last = s[i]
        if last is not None: back[i] = s[i] - last
    last = None
    for i in range(n - 1, -1, -1):                      # 앞쪽
        if ok[i]: last = s[i]
        if last is not None: fwd[i] = last - s[i]
    d_ref = np.minimum(fwd, back)
    print(f"대피 가능 폭 W_PASS = {W_PASS:.2f} m   (로봇 {W_ROBOT} + 차량 {W_CAR} + 여유 2x{MARGIN})")
    print(f"경로 {s[-1]:.0f} m 중 대피 가능 구간 {ok.mean()*100:.1f}%, 폭 중앙값 {np.median(w):.2f} m")
    fin = d_ref[np.isfinite(d_ref)]
    print("d_refuge [m] 분위(50/75/90/95/최대):", np.percentile(fin, [50, 75, 90, 95]).round(1), fin.max().round(1))
    res = {}
    print("\n접근 차량 감지에 필요한 거리 L_ROI 와 센서 범위 (경로 위치 비율)")
    print(f"{'v_c':>4} {'v_r':>4} | {'L_ROI 중앙값':>11} {'p90':>6} | {'depth 8m 안':>11} {'라이다 30m 안':>13}")
    for vc in V_C:
        for vr in V_R:
            L = l_roi(d_ref, vr, vc)
            res[(vc, vr)] = L
            print(f"{vc:4.1f} {vr:4.1f} | {np.median(L):11.1f} {np.percentile(L, 90):6.1f} | {(L <= R_DEPTH).mean()*100:10.1f}% {(L <= R_LIDAR).mean()*100:12.1f}%")
    with open(os.path.join(out, "route_analysis.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["s", "x", "y", "width", "refuge_ok", "d_refuge", "L_ROI_vc3_vr1.0", "L_ROI_vc3_vr0.5"])
        for i in range(n):
            wr.writerow([f"{s[i]:.1f}", f"{x[i]:.2f}", f"{y[i]:.2f}", f"{w[i]:.2f}", int(ok[i]), f"{d_ref[i]:.1f}",
                         f"{res[(3.0, 1.0)][i]:.1f}", f"{res[(3.0, 0.5)][i]:.1f}"])
    # 그림
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in ("Malgun Gothic", "NanumGothic", "AppleGothic"):
        if any(f == q.name for q in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = f; break
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1, 1.25]})
    L = res[(3.0, 0.5)]
    cat = np.where(L <= R_DEPTH, 0, np.where(L <= R_LIDAR, 1, 2))
    col = np.array(["#2e7d32", "#f9a825", "#c62828"])[cat]
    ax[0].scatter(x, y, c=col, s=6)
    ax[0].set_aspect("equal"); ax[0].set_xlabel("x [m]"); ax[0].set_ylabel("y [m]")
    ax[0].set_title("실제 경로 위 차량 대응 가능성 (v_c=3, v_r=0.5)\n초록: depth 8 m 로 충분 / 노랑: 라이다 필요 / 빨강: 30 m 로도 부족", fontsize=9)
    ax[1].plot(s, w, color="#455a64", lw=1, label="골목 폭 [m]")
    ax[1].axhline(W_PASS, color="#1565c0", ls="--", lw=1, label=f"대피 가능 폭 {W_PASS:.1f} m")
    ax2 = ax[1].twinx()
    ax2.plot(s, np.minimum(L, 60), color="#c62828", lw=1, alpha=0.8, label="L_ROI [m] (v_c=3, v_r=0.5)")
    ax2.axhline(R_DEPTH, color="#2e7d32", ls=":", label="depth 범위 8 m"); ax2.axhline(R_LIDAR, color="#f9a825", ls=":", label="라이다 범위 30 m")
    ax[1].set_xlabel("경로 위치 s [m]"); ax[1].set_ylabel("폭 [m]"); ax2.set_ylabel("L_ROI [m] (60 에서 자름)")
    ax[1].set_ylim(0, 7)
    h1, l1 = ax[1].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax[1].legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)
    ax[1].set_title("폭과 필요한 감지 거리")
    fig.tight_layout(); fig.savefig(os.path.join(out, "route_analysis.png"), dpi=130)
    print("->", os.path.join(out, "route_analysis.png"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
