"""녹화한 세션을 실차 코드(rt_fusion)에 그대로 흘려서 로그를 만든다 (실차에서 얻게 될 값의 형식 확인용).
지령이 로봇에 반영되지 않는 개루프 재생이므로 안전 성능의 검증이 아니다.

사용: cpp\\build\\lidar_bridge.exe replay <session>\\lidar clusters.csv
      python rt_replay.py <session> clusters.csv <out_dir> [--ego ego.csv] [--start 0] [--end 1e9] [--config rt_config.json]
<session> 은 d435\\ (index.csv, meta.json, depth npy) 를 가진 폴더. 컬러 파일은 열지 않는다."""
import argparse
import csv
import json
import os

import numpy as np

from depth_clearance import load_retry
from rt_fusion import FusionSpeed, RunLogger, load_config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("lidar_clusters")
    ap.add_argument("out_dir")
    ap.add_argument("--ego")
    ap.add_argument("--config")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=1e9)
    a = ap.parse_args()

    cfg = load_config(a.config)
    scans = {}
    for r in csv.DictReader(open(a.lidar_clusters, encoding="utf-8")):
        s = scans.setdefault(int(r["host_ns"]), [])
        if int(r["n"]):
            s.append((float(r["front_x"]), float(r["y"]), float(r["width"]), int(r["n"])))
    t0 = min(scans)
    lo, hi = t0 + int(a.start * 1e9), t0 + int(min(a.end, 1e7) * 1e9)

    d = os.path.join(a.session, "d435")
    meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
    events = [(ns, "lidar", v) for ns, v in scans.items() if lo <= ns <= hi]
    events += [(int(r["host_ns"]), "depth", r["file"])
               for r in csv.DictReader(open(os.path.join(d, "index.csv"), encoding="utf-8")) if lo <= int(r["host_ns"]) <= hi]
    events.sort(key=lambda e: e[0])

    ego_t = ego_v = None
    if a.ego:
        rows = list(csv.reader(open(a.ego, encoding="utf-8")))[1:]
        ego_t = np.array([int(r[0]) for r in rows], np.int64)
        ego_v = np.array([float(r[1]) for r in rows])

    log = RunLogger(a.out_dir, cfg, info=dict(replay_of=a.session, start_s=a.start, end_s=a.end, ego=a.ego, open_loop=True))
    core = FusionSpeed(cfg, log)
    period = int(1e9 / cfg["control_hz"])
    next_ns, n = events[0][0], 0
    for ns, kind, v in events:
        while next_ns <= ns:
            v_ego = float(np.interp(next_ns - t0, ego_t - t0, ego_v)) if ego_t is not None else None
            core.step(next_ns, v_ego)
            next_ns += period
        if kind == "lidar":
            core.on_lidar(ns, v)
        else:
            core.on_depth_image(ns, load_retry(os.path.join(d, v)).astype(np.float32) * meta["depth_scale_m"], meta["intrinsics"])
            n += 1
            if n % 600 == 0:
                print(f"  depth {n} frames", flush=True)
    log.close()
    print("로그:", a.out_dir)


if __name__ == "__main__":
    main()
