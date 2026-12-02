"""lidar_poses.csv(스캔별 x, y, yaw) -> ego.csv (로봇 몸체 좌표 속도).
출력 열: host_ns, v_fwd_mps(전방), v_left_mps(좌측), yaw_rate_rps(반시계 +)
사용: python make_ego.py <lidar_poses.csv> <out ego.csv> [smooth_scans=9]

처리: 1) 위치를 중앙값 필터로 튄 값 완화  2) 중앙 차분(±half 스캔)으로 월드 속도  3) 몸체 좌표로 회전
정합 실패(degenerate) 구간은 속도를 0으로 두지 않고 직전 값 유지(없으면 0)."""
import csv
import sys

import numpy as np


def medfilt(a, n):
    h = n // 2
    p = np.pad(a, h, mode="edge")
    return np.array([np.median(p[i:i + n]) for i in range(len(a))])


def main(src, dst, n=9):
    rows = list(csv.DictReader(open(src, encoding="utf-8")))
    ns = np.array([int(r["host_ns"]) for r in rows], dtype=np.int64)
    t = ns * 1e-9
    x = np.array([float(r["x"]) for r in rows])
    y = np.array([float(r["y"]) for r in rows])
    deg = np.array([int(r["degenerate"]) for r in rows])
    xs, ys = medfilt(x, n), medfilt(y, n)
    ys_yaw = medfilt(np.unwrap(np.deg2rad([float(r["yaw_deg"]) for r in rows])), n)
    half = max(n // 2, 1)
    N = len(t)
    vf = np.zeros(N); vl = np.zeros(N); w = np.zeros(N)
    for i in range(N):
        a, b = max(0, i - half), min(N - 1, i + half)
        dt = t[b] - t[a]
        if dt <= 0:
            continue
        dx, dy = (xs[b] - xs[a]) / dt, (ys[b] - ys[a]) / dt
        th = ys_yaw[i]
        vf[i] = np.cos(th) * dx + np.sin(th) * dy       # 월드 -> 몸체
        vl[i] = -np.sin(th) * dx + np.cos(th) * dy
        w[i] = (ys_yaw[b] - ys_yaw[a]) / dt
    for i in range(1, N):                                 # 정합 실패 구간은 직전 값 유지
        if deg[i]:
            vf[i], vl[i], w[i] = vf[i - 1], vl[i - 1], w[i - 1]
    with open(dst, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["host_ns", "v_fwd_mps", "v_left_mps", "yaw_rate_rps"])
        for i in range(N):
            wr.writerow([int(ns[i]), f"{vf[i]:.4f}", f"{vl[i]:.4f}", f"{w[i]:.5f}"])
    print(f"ego.csv: {N} rows, v_fwd mean={vf.mean():.2f} p95={np.percentile(np.abs(vf), 95):.2f} max={np.abs(vf).max():.2f} m/s, "
          f"|v_left| p95={np.percentile(np.abs(vl), 95):.2f}, |yaw rate| p95={np.percentile(np.abs(w), 95):.3f} rad/s")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 9)
