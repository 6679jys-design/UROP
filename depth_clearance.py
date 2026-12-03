"""D435 depth 로그만 사용: 전방 통로 안 가장 가까운 물체까지의 거리(라이다 d_fwd와 같은 정의)를 프레임별로 계산.
(RGB/컬러 파일은 열지 않는다.)

사용: python depth_clearance.py <d435_dir> <out.csv> <host_ns_start> <host_ns_end> [corr_half=0.8]
출력: host_ns, d_cam_m, n_corr   (d_cam_m = -1 이면 통로 안 유효 점이 5개 미만)

좌표: RealSense(X 오른쪽, Y 아래, Z 앞) -> 로봇(x 전방, y 좌측, z 상방), 카메라 높이 0.485 m(session.json), 피치 0 가정.
지면 제거: 지면 위 높이 0.15 m 미만은 바닥으로 보고 제외, 1.8 m 초과는 제외."""
import csv
import json
import os
import sys
import time

import numpy as np

from ground import fit_ground

CAM_H = 0.485
D_MIN_PTS = 10
H_MIN, H_MAX = 0.15, 1.8
Z_MIN, Z_MAX = 0.3, 15.0
STRIDE = 4


def load_retry(path, tries=8):
    """OneDrive 파일을 한꺼번에 읽으면 일시적으로 OSError 가 나므로 잠시 쉬고 다시 읽는다."""
    for k in range(tries):
        try:
            return np.load(path, allow_pickle=False)
        except OSError as e:
            if k == tries - 1:
                raise
            print(f"  retry {k + 1}: {os.path.basename(path)} ({e})", file=sys.stderr, flush=True)
            time.sleep(min(60, 3 * 2 ** k))


def main(d, out, t0, t1, corr_half=0.8):
    meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
    k = meta["intrinsics"]; scale = meta["depth_scale_m"]
    fx, fy, cx, cy = k["fx"], k["fy"], k["ppx"], k["ppy"]
    rows = [r for r in csv.DictReader(open(os.path.join(d, "index.csv"), encoding="utf-8"))
            if t0 <= int(r["host_ns"]) <= t1]
    v, u = np.mgrid[0:k["height"]:STRIDE, 0:k["width"]:STRIDE].astype(np.float32)
    xn, yn = (u - cx) / fx, (v - cy) / fy
    plane = (0.0, 0.0, -CAM_H)                           # 처음엔 평평한 지면 가정
    res = []
    for i, r in enumerate(rows):
        z = load_retry(os.path.join(d, r["file"]))[::STRIDE, ::STRIDE].astype(np.float32) * scale
        ok = (z > Z_MIN) & (z < Z_MAX)                   # 0=무효, 65.535 m(포화) 제외
        x_rob = z                                        # 전방
        y_rob = -xn * z                                  # 좌측
        zrel = -yn * z                                   # 카메라 기준 높이(위쪽 +)
        plane, gok, ginl = fit_ground(x_rob, y_rob, zrel, ok, plane)
        h = zrel - (plane[0] * x_rob + plane[1] * y_rob + plane[2])      # 지면 평면 위 높이
        m = ok & (np.abs(y_rob) < corr_half) & (x_rob >= 1.0) & (h > H_MIN) & (h < H_MAX)
        xs = np.sort(x_rob[m])
        d_cam = -1.0
        if xs.size >= D_MIN_PTS:                         # 0.5 m 구간에 점이 D_MIN_PTS개 이상 모인 가장 가까운 곳
            cnt = np.searchsorted(xs, xs + 0.5, side="right") - np.arange(xs.size)
            hit = np.nonzero(cnt >= D_MIN_PTS)[0]
            if hit.size:
                d_cam = float(xs[hit[0]])
        res.append((int(r["host_ns"]), d_cam, int(xs.size), plane[0], plane[1], plane[2], ginl, int(gok)))
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(rows)}", file=sys.stderr, flush=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["host_ns", "d_cam_m", "n_corr", "gnd_a", "gnd_b", "gnd_c", "gnd_inl", "gnd_ok"]); w.writerows(res)
    print(f"depth_clearance: {len(res)} frames -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]) if len(sys.argv) > 5 else 0.8)
