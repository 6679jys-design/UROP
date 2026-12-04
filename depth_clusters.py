"""D435 depth 로그만 사용: 전방 통로(|y| < corr_half) 안의 장애물 덩어리를 프레임별로 추출 (트랙 퓨전용 측정).

사용: python depth_clusters.py <d435_dir> <depth_clear.csv> <out.csv> [workers=4]
출력: host_ns, front_x, y, n   (한 프레임에 덩어리가 여러 개면 여러 행, 없으면 행 없음)

지면 평면은 depth_clearance.py 가 프레임별로 이미 맞춘 값(gnd_a, gnd_b, gnd_c)을 그대로 쓴다.
덩어리: XY 평면 CELL 크기 격자에서 점이 있는 칸의 8방향 연결 성분. 점 MIN_PTS 개 미만은 버림.
front_x = 덩어리 점들의 x 5% 분위(튀는 점에 강건), 범위는 1.0 m ~ X_MAX (라이다 쪽과 같은 앞쪽 하한)."""
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from depth_clearance import CAM_H, H_MAX, H_MIN, STRIDE, Z_MIN, load_retry

CORR_HALF = 0.8
X_MIN, X_MAX = 1.0, 8.0
CELL = 0.25
CELL_PTS = 3             # 칸에 점이 이보다 적으면 빈 칸 취급(흩어진 잡음점)
MIN_PTS = 20             # 덩어리 최소 점 수


def clusters(x, y, x_min=X_MIN, corr_half=CORR_HALF, widths=False):
    """(x, y) 점들 (x_min <= x <= X_MAX, |y| < corr_half) -> [(front_x, y_mean, n)]. widths=True 면 좌우 폭을 덧붙인다."""
    if x.size < MIN_PTS:
        return []
    i = ((x - x_min) / CELL).astype(int)
    j = ((y + corr_half) / CELL).astype(int)
    ni, nj = int((X_MAX - x_min) / CELL) + 1, int(2 * corr_half / CELL) + 1
    key = i * nj + j
    cnt = np.bincount(key, minlength=ni * nj)
    left = set(np.nonzero(cnt >= CELL_PTS)[0].tolist())
    label = np.full(ni * nj, -1)
    k = 0
    while left:
        stack = [left.pop()]
        while stack:
            c = stack.pop()
            label[c] = k
            ci, cj = divmod(c, nj)
            for a in (ci - 1, ci, ci + 1):
                for b in (cj - 1, cj, cj + 1):
                    if 0 <= a < ni and 0 <= b < nj and a * nj + b in left:
                        left.remove(a * nj + b)
                        stack.append(a * nj + b)
        k += 1
    lab = label[key]
    out = []
    for q in range(k):
        m = lab == q
        n = int(m.sum())
        if n >= MIN_PTS:
            row = (float(np.percentile(x[m], 5)), float(y[m].mean()), n)
            out.append(row + (float(np.ptp(y[m])),) if widths else row)
    return out


def work(args):
    d, rows, k, scale = args
    fx, fy, cx, cy = k["fx"], k["fy"], k["ppx"], k["ppy"]
    v, u = np.mgrid[0:k["height"]:STRIDE, 0:k["width"]:STRIDE].astype(np.float32)
    xn, yn = (u - cx) / fx, (v - cy) / fy
    res = []
    for host_ns, name, a, b, c in rows:
        z = load_retry(os.path.join(d, name))[::STRIDE, ::STRIDE].astype(np.float32) * scale
        ok = (z > Z_MIN) & (z >= X_MIN) & (z <= X_MAX)
        y = -xn * z
        h = -yn * z - (a * z + b * y + c)
        m = ok & (np.abs(y) < CORR_HALF) & (h > H_MIN) & (h < H_MAX)
        for fxm, ym, n in clusters(z[m], y[m]):
            res.append((host_ns, f"{fxm:.3f}", f"{ym:.3f}", n))
    return res


def main(d, depth_clear, out, workers=4):
    meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
    names = {int(r["host_ns"]): r["file"] for r in csv.DictReader(open(os.path.join(d, "index.csv"), encoding="utf-8"))}
    rows = [(int(r["host_ns"]), names[int(r["host_ns"])], float(r["gnd_a"]), float(r["gnd_b"]),
             float(r["gnd_c"]) if r["gnd_c"] else -CAM_H)
            for r in csv.DictReader(open(depth_clear, encoding="utf-8"))]
    chunks = [(d, rows[i:i + 500], meta["intrinsics"], meta["depth_scale_m"]) for i in range(0, len(rows), 500)]
    total = 0
    with ProcessPoolExecutor(workers) as ex, open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["host_ns", "front_x", "y", "n"])
        for i, res in enumerate(ex.map(work, chunks)):
            w.writerows(res)
            total += len(res)
            print(f"  {i + 1}/{len(chunks)} chunks, {total} clusters", file=sys.stderr, flush=True)
    print(f"depth_clusters: {len(rows)} frames, {total} clusters -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 4)
