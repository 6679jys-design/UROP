"""주행 로그 폴더 -> 검증에 쓸 값(report.csv). 사용: python rt_report.py <log_dir> [<log_dir> ...]

센서가 본 값 기준이다. 실제 최소 간격처럼 '정답'이 필요한 값은 줄자/영상으로 따로 재서 비교할 것.
  min_obs_d_m          융합이 본 장애물까지 최소 거리 (움직이는 동안)
  violation_ratio      움직이는 동안 장애물이 있는 주기 중 거리 < d_safe 인 비율
  jerk_rms             실제 속도(measured)의 2차 미분 RMS. 오도메트리가 없으면 비움
  lag_s                지령과 실제 속도의 상관이 가장 큰 지연 (latency + tau 추정용). measured 일 때만
  decel_p99 / accel_p99  실제 가감속의 99 백분위 (d_max, a_max 확인용)
  lidar_hz / depth_hz  받은 프레임률
  *_ratio              각 상태가 차지한 주기 비율"""
import csv
import json
import os
import sys

import numpy as np


def col(rows, key):
    return np.array([float(r[key]) if r[key] != "" else np.nan for r in rows])


def analyze(d):
    rows = list(csv.DictReader(open(os.path.join(d, "steps.csv"), encoding="utf-8")))
    if len(rows) < 3:
        raise ValueError(f"{d}: steps.csv 가 너무 짧다")
    saved = json.load(open(os.path.join(d, "config.json"), encoding="utf-8"))
    cfg, open_loop = saved["config"], bool(saved.get("info", {}).get("open_loop"))
    t, v_cmd, v_ego, obs = col(rows, "t"), col(rows, "v_cmd"), col(rows, "v_ego"), col(rows, "obs_d")
    reason = np.array([r["reason"] for r in rows])
    measured = np.array([r["ego_source"] == "measured" for r in rows])
    moving = np.abs(v_ego) > 0.05
    dur = t[-1] - t[0]
    out = dict(log=os.path.basename(os.path.normpath(d)), duration_s=dur, steps=len(rows),
               lidar_hz=col(rows, "lidar_frames")[1:].sum() / dur, depth_hz=col(rows, "depth_frames")[1:].sum() / dur,
               obstacle_ratio=np.mean(np.isfinite(obs)),
               min_obs_d_m=np.nanmin(obs[moving]) if np.isfinite(obs[moving]).any() else "",
               violation_ratio=np.mean(obs[moving & np.isfinite(obs)] < cfg["d_safe"]) if (moving & np.isfinite(obs)).any() else "",
               mean_v_cmd=v_cmd.mean(), max_v_cmd=v_cmd.max(), min_v_cmd=v_cmd.min(),
               stops=int(np.sum((v_cmd[1:] <= 0.01) & (v_cmd[:-1] > 0.01))),
               estop_events=int(np.sum((reason[1:] == "estop") & (reason[:-1] != "estop"))))
    for name in ("mpc", "estop", "no_sensor", "no_ego", "refuge"):
        out[f"{name}_ratio"] = np.mean(reason == name)
    for src in ("lidar", "depth", "fused"):
        out[f"obs_from_{src}_ratio"] = np.mean([r["obs_src"] == src for r in rows])
    out.update(jerk_rms="", lag_s="", accel_p99="", decel_p99="")
    if measured.mean() > 0.9:
        grid = np.arange(t[0], t[-1], 0.1)
        ve, vc = np.interp(grid, t, v_ego), np.interp(grid, t, v_cmd)
        if len(grid) > 40:
            sm = np.convolve(ve, np.ones(5) / 5, mode="valid")
            acc = np.diff(sm) / 0.1
            out.update(jerk_rms=float(np.sqrt(np.mean((np.diff(acc) / 0.1) ** 2))),
                       accel_p99=float(np.percentile(acc, 99)), decel_p99=float(-np.percentile(acc, 1)))
            if not open_loop and vc.std() > 0.02 and ve.std() > 0.02:     # 로봇이 지령을 따르지 않은 재생에서는 의미 없음
                cc = [np.corrcoef(vc[:len(vc) - k], ve[k:])[0, 1] for k in range(21)]
                out["lag_s"] = 0.1 * int(np.argmax(cc))
    comp = col(rows, "compute_ms")
    out.update(compute_ms_median=np.median(comp), compute_ms_max=comp.max(), open_loop=int(open_loop))
    return {k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in out.items()}


def main(dirs):
    res = [analyze(d) for d in dirs]
    for r in res:
        print(json.dumps(r, ensure_ascii=False, indent=1))
    for d, r in zip(dirs, res):
        with open(os.path.join(d, "report.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(r)); w.writeheader(); w.writerow(r)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
