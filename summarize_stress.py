"""sim_out*/stress.csv 와 robust_dc.csv 요약."""
import csv
import sys

d = sys.argv[1] if len(sys.argv) > 1 else "sim_out3"
R = list(csv.DictReader(open(f"{d}/stress.csv", encoding="utf-8")))
print("극한 조건: 충돌/위반 (제어기 x 센서)")
conds = list(dict.fromkeys(r["cond"] for r in R))
for c in conds:
    cells = []
    for ctrl in ("ttc", "mpc", "mpc_dc"):
        for s in ("lidar", "depth", "fused"):
            r = [x for x in R if x["cond"] == c and x["ctrl"] == ctrl and x["sensor"] == s][0]
            cells.append(f"{float(r['collision']):.2f}/{float(r['violation']):.2f}")
    print(f"{c:38s} " + " ".join(cells))
print(f"{'':38s} " + " ".join(f"{c}-{s[:2]}" for c in ("ttc", "mpc", "dc") for s in ("lidar", "depth", "fused")))
print("\n지연 x 지연 오차 (퓨전)")
D = list(csv.DictReader(open(f"{d}/robust_dc.csv", encoding="utf-8")))
for lat in sorted(set(float(r["latency"]) for r in D)):
    cells = []
    for r in D:
        if float(r["latency"]) == lat:
            cells.append(f"{r['ctrl']}{'' if r['ctrl'] != 'mpc_dc' else '(' + format(float(r['lat_err']), '+.1f') + ')'} {float(r['collision']):.2f}/{float(r['violation']):.2f}")
    print(f"지연 {lat:.1f}: " + "  ".join(cells))
