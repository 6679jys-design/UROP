"""D435 depth 로그만 사용: 로그 전체(프레임 N개마다)를 로봇 위치로 월드 좌표에 모아 위에서 본 밀도 지도(npz)로 저장.
(RGB/컬러 파일은 열지 않는다.)

사용: python depth_map.py <d435_dir> <lidar_poses.csv> <out.npz> [every=15] [cell=0.25] [range=12]
저장: grid(점 수), x0, y0, cell  (월드 좌표 = lidar_poses 의 시작 좌표계, x 전방 y 좌측)
높이 필터: 카메라 기준 -0.3 ~ +2.0 m (지면 평면 추정은 아직 없음 -> 오르막에서는 바닥이 섞일 수 있음)"""
import csv
import json
import os
import sys

import numpy as np


def main(d, poses_csv, out, every=15, cell=0.25, rng=12.0):
    meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
    k = meta["intrinsics"]; scale = meta["depth_scale_m"]
    fx, fy, cx, cy = k["fx"], k["fy"], k["ppx"], k["ppy"]
    P = list(csv.DictReader(open(poses_csv, encoding="utf-8")))
    pt = np.array([int(r["host_ns"]) for r in P]) * 1e-9
    px = np.array([float(r["x"]) for r in P]); py = np.array([float(r["y"]) for r in P])
    pyaw = np.unwrap(np.deg2rad([float(r["yaw_deg"]) for r in P]))
    pad = rng + 3
    x0, y0 = px.min() - pad, py.min() - pad
    nx, ny = int((px.max() + pad - x0) / cell) + 1, int((py.max() + pad - y0) / cell) + 1
    grid = np.zeros((nx, ny), np.uint32)
    I = list(csv.DictReader(open(os.path.join(d, "index.csv"), encoding="utf-8")))
    v, u = np.mgrid[0:k["height"]:4, 0:k["width"]:4].astype(np.float32)
    xn, yn = (u - cx) / fx, (v - cy) / fy
    used = 0
    for i in range(0, len(I), every):
        r = I[i]; t = int(r["host_ns"]) * 1e-9
        if t < pt[0] or t > pt[-1]:
            continue
        z = np.load(os.path.join(d, r["file"]), allow_pickle=False)[::4, ::4].astype(np.float32) * scale
        ok = (z > 0.3) & (z < rng)
        zr = -yn * z                                    # 카메라 기준 위쪽 높이
        ok &= (zr > -0.3) & (zr < 2.0)
        fwd, left = z[ok], (-xn * z)[ok]
        X, Y, Yaw = np.interp(t, pt, px), np.interp(t, pt, py), np.interp(t, pt, pyaw)
        wx = X + np.cos(Yaw) * fwd - np.sin(Yaw) * left
        wy = Y + np.sin(Yaw) * fwd + np.cos(Yaw) * left
        ix, iy = ((wx - x0) / cell).astype(int), ((wy - y0) / cell).astype(int)
        np.add.at(grid, (ix, iy), 1)
        used += 1
        if used % 100 == 0:
            print(f"  {used} frames ({i}/{len(I)})", file=sys.stderr, flush=True)
    np.savez_compressed(out, grid=grid, x0=x0, y0=y0, cell=cell, frames=used)
    print(f"depth_map: {used} frames -> {out}  grid {grid.shape}")


if __name__ == "__main__":
    a = dict(s.split("=") for s in sys.argv[4:])
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(a.get("every", 15)), float(a.get("cell", 0.25)), float(a.get("range", 12)))
