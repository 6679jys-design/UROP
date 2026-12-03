"""센서 결측 조건에서 라이다 단독 / depth 단독 / 측정 융합(fused) / 우선순위 선택 융합(priority) 비교.

사용: python compare_fusion.py [out_dir=fusion_cmp] [seeds=12] [key=value ...]
  key=value 는 모든 조건에 공통으로 덮어쓰는 sim.Cfg 값 (예: latency=0.3 v_cruise=1.2 prio_closer=0.5)
출력: compare.csv (조건 x 제어기 x 센서), fill_v.csv (depth 빈틈의 속도 가정 비교), compare.png"""
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

import sim

SCENARIOS = ["static", "oncoming", "lead", "popout", "stopper", "two"]
SENSORS = ["lidar", "depth", "fused", "priority"]
CTRLS = ["ttc", "mpc"]
CONDS = [  # (이름, Cfg 변경)
    ("base", {}),
    ("noise x4", dict(noise_scale=4.0)),
    ("lidar drop 50%", dict(lidar_dropout=0.5)),
    ("lidar drop 90%", dict(lidar_dropout=0.9)),
    ("lidar out 2s/5s", dict(lidar_blk_s=2.0)),
    ("lidar out 4s/5s", dict(lidar_blk_s=4.0)),
    ("lidar dead", dict(lidar_dropout=1.0, false_pos=0.0)),
    ("depth drop 80%", dict(depth_dropout=0.8)),
    ("depth out 4s/5s", dict(depth_blk_s=4.0)),
    ("depth dead", dict(depth_dropout=1.0, false_pos=0.0)),
    ("both out 1.5s/5s", dict(lidar_blk_s=1.5, depth_blk_s=1.5)),
    ("false pos 30%", dict(false_pos=0.3)),
    ("noise x3+drops+fp+lat0.3", dict(noise_scale=3.0, depth_dropout=0.7, lidar_dropout=0.3, false_pos=0.2, latency=0.3)),
]


def one(job):
    kw, sc, seed = job
    return sim.run(replace(sim.Cfg(), **kw), sc, seed=seed)


def evaluate(ex, kw, seeds):
    rs = list(ex.map(one, [(kw, sc, k) for sc in SCENARIOS for k in range(seeds)], chunksize=4))
    m = lambda key: float(np.mean([r[key] for r in rs]))
    return dict(n=len(rs), collision=m("collided"), violation=m("violated"), done=m("done"), time=m("time"),
                min_gap=float(np.nanmean([r["min_gap"] for r in rs])), rms_jerk=m("rms_jerk"))


def save(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader()
        w.writerows([{k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows])


def parse(args):
    base = sim.Cfg()
    out = {}
    for a in args:
        k, v = a.split("=", 1)
        out[k] = type(getattr(base, k))(v)
    return out


def main(argv):
    kv = [a for a in argv if "=" in a]
    pos = [a for a in argv if "=" not in a]
    out = pos[0] if pos else "fusion_cmp"
    seeds = int(pos[1]) if len(pos) > 1 else 12
    common = parse(kv)
    os.makedirs(out, exist_ok=True)
    rows, fill = [], []
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as ex:
        for name, kw in CONDS:
            for ctrl in CTRLS:
                for sensor in SENSORS:
                    r = evaluate(ex, {**common, **kw, "ctrl": ctrl, "sensor": sensor}, seeds)
                    rows.append(dict(cond=name, ctrl=ctrl, sensor=sensor, **r))
                    print(f"{name:26s}{ctrl:4s}{sensor:9s} coll {r['collision']:.2f} viol {r['violation']:.2f} done {r['done']:.2f}"
                          f" time {r['time']:5.1f} gap {r['min_gap']:.2f}", flush=True)
            save(os.path.join(out, "compare.csv"), rows)
        print("\n[priority: depth 거리를 쓸 때의 속도 가정]")
        for name, kw in CONDS:
            if name not in ("base", "lidar out 4s/5s", "lidar dead", "noise x3+drops+fp+lat0.3"):
                continue
            for ctrl in CTRLS:
                for fv in ("static", "depth", "min"):
                    r = evaluate(ex, {**common, **kw, "ctrl": ctrl, "sensor": "priority", "fill_v": fv}, seeds)
                    fill.append(dict(cond=name, ctrl=ctrl, fill_v=fv, **r))
                    print(f"{name:26s}{ctrl:4s}{fv:7s} coll {r['collision']:.2f} viol {r['violation']:.2f} done {r['done']:.2f}"
                          f" time {r['time']:5.1f} gap {r['min_gap']:.2f}", flush=True)
        save(os.path.join(out, "fill_v.csv"), fill)
    plot(rows, out)


def plot(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in ("Malgun Gothic", "NanumGothic"):
        if any(f == q.name for q in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = f; break
    get = {(r["cond"], r["ctrl"], r["sensor"]): r for r in rows}
    names = [c for c, _ in CONDS]
    fig, ax = plt.subplots(len(CTRLS), 3, figsize=(17, 9), sharey=True)
    for i, ctrl in enumerate(CTRLS):
        for j, (key, title) in enumerate((("collision", "충돌 비율"), ("violation", "안전거리 위반 비율"), ("done", "완주 비율"))):
            M = np.array([[get[(c, ctrl, s)][key] for s in SENSORS] for c in names])
            ax[i, j].imshow(M, cmap="RdYlGn" if key == "done" else "RdYlGn_r", vmin=0, vmax=1, aspect="auto")
            for y in range(len(names)):
                for x in range(len(SENSORS)):
                    ax[i, j].text(x, y, f"{M[y, x]:.2f}", ha="center", va="center", fontsize=8)
            ax[i, j].set_xticks(range(len(SENSORS))); ax[i, j].set_xticklabels(["라이다", "depth", "측정 융합", "우선순위"], fontsize=9)
            ax[i, j].set_yticks(range(len(names))); ax[i, j].set_yticklabels(names, fontsize=9)
            ax[i, j].set_title(f"{ctrl.upper()}: {title}", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out, "compare.png"), dpi=120)
    print("->", os.path.join(out, "compare.png"))


if __name__ == "__main__":
    main(sys.argv[1:])
