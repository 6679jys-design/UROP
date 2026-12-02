"""라이다 누적 지도(lidar_map.ply)와 경로(lidar_poses.csv)에서 골목 형상을 만든다.

경로를 1 m 간격 호 길이 s 로 다시 샘플링하고, 각 지점에서 로봇 좌표계의 좌우 벽까지 거리를 잰다.
  slab: 로봇 앞뒤 +-slab_half [m] 안, 지면 위 h_min~h_max [m] 의 지도 점
  left = 그 중 y>0 최소 y,  right = y<0 최소 -y  (없으면 cap)
출력: route.csv  (s, x, y, yaw, left, right, width, curv)
사용: python build_route.py <session_dir> <out_route.csv>
"""
import csv
import os
import sys

import numpy as np

GROUND_Z = None      # 지도 z 에서 지면 높이를 추정해 쓴다
H_MIN, H_MAX = 0.3, 2.0
SLAB = 0.75
CAP = 6.0
DS = 1.0


def load_ply(path):
    with open(path, "rb") as f:
        n = None
        while True:
            ln = f.readline().decode("ascii").strip()
            if ln.startswith("element vertex"):
                n = int(ln.split()[-1])
            if ln == "end_header":
                break
        dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
        a = np.fromfile(f, dtype=dt, count=n)
    return np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float64)


def main(sess, out):
    P = load_ply(os.path.join(sess, "map", "lidar_map.ply"))
    po = list(csv.DictReader(open(os.path.join(sess, "map", "lidar_poses.csv"))))
    x = np.array([float(r["x"]) for r in po]); y = np.array([float(r["y"]) for r in po])
    yaw = np.unwrap(np.radians([float(r["yaw_deg"]) for r in po]))
    s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    # 지면 높이: 경로 근처 점의 z 분포에서 가장 낮은 두꺼운 층
    z0 = np.percentile(P[:, 2], 5)
    print(f"map points {len(P)}, z p5={z0:.2f} median={np.median(P[:,2]):.2f}, path {s[-1]:.1f} m")
    sg = np.arange(0, s[-1], DS)
    gx, gy, gyaw = np.interp(sg, s, x), np.interp(sg, s, y), np.interp(sg, s, yaw)
    CELL = 8.0                                            # scipy 없이: 8 m 격자 해시로 근처 점만 모은다
    cx_, cy_ = np.floor(P[:, 0] / CELL).astype(np.int64), np.floor(P[:, 1] / CELL).astype(np.int64)
    key = cx_ * 100003 + cy_
    order = np.argsort(key, kind="stable"); ks = key[order]
    rows = []
    for i in range(len(sg)):
        ci, cj = int(np.floor(gx[i] / CELL)), int(np.floor(gy[i] / CELL))
        parts = []
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                k = (ci + a) * 100003 + (cj + b)
                lo, hi = np.searchsorted(ks, k, "left"), np.searchsorted(ks, k, "right")
                if hi > lo:
                    parts.append(order[lo:hi])
        q = P[np.concatenate(parts)] if parts else np.zeros((0, 3))
        c, sn = np.cos(gyaw[i]), np.sin(gyaw[i])
        dx, dy = q[:, 0] - gx[i], q[:, 1] - gy[i]
        fx, fy = c * dx + sn * dy, -sn * dx + c * dy
        slab = np.abs(fx) < SLAB
        floor = slab & (np.abs(fy) < 0.8)                  # 경로 바로 아래 점들의 중앙값 = 그 지점의 지면
        gz = float(np.median(q[floor, 2])) if floor.sum() >= 5 else (rows[-1][6] if rows else z0)
        h = q[:, 2] - gz
        m = slab & (h > H_MIN) & (h < H_MAX) & (np.abs(fy) > 0.3)   # 로봇 반폭 안쪽은 제외
        fyy = fy[m]
        left = float(fyy[fyy > 0].min()) if (fyy > 0).any() else CAP
        right = float(-fyy[fyy < 0].max()) if (fyy < 0).any() else CAP
        rows.append([sg[i], gx[i], gy[i], gyaw[i], min(left, CAP), min(right, CAP), gz])
    r = np.array(rows)
    dyaw = np.gradient(r[:, 3], r[:, 0])
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["s", "x", "y", "yaw", "left", "right", "width", "curv"])
        for k in range(len(r)):
            w.writerow([f"{r[k,0]:.1f}", f"{r[k,1]:.3f}", f"{r[k,2]:.3f}", f"{r[k,3]:.4f}", f"{r[k,4]:.2f}", f"{r[k,5]:.2f}",
                        f"{r[k,4]+r[k,5]:.2f}", f"{dyaw[k]:.4f}"])
    wd = r[:, 4] + r[:, 5]
    print("width percentiles 5/25/50/75/95:", np.percentile(wd, [5, 25, 50, 75, 95]).round(2))
    print("narrow(<2.0 m) frac", (wd < 2.0).mean().round(3), " wide(>=4 m) frac", (wd >= 4.0).mean().round(3))
    print(f"-> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
