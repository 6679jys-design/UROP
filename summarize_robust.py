"""sim_out2/robust.csv 요약: 지연 x 실제 감속 한계 x MPC 여유별 충돌/위반 비율."""
import csv
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "sim_out2/robust.csv"
R = list(csv.DictReader(open(path)))
for r in R:
    for k in ("latency", "d_max_real", "margin", "collision", "violation", "time", "min_gap"):
        r[k] = float(r[k])
print("MPC(퓨전) 충돌/안전거리위반 비율, 여유 margin = 0.0 0.2 0.4 0.6  |  TTC(퓨전)")
for dm in (1.5, 0.8, 0.5):
    print(f"실제 감속 한계 {dm}")
    for lat in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        cells = []
        for m in (0.0, 0.2, 0.4, 0.6):
            r = [x for x in R if x["ctrl"] == "mpc" and x["latency"] == lat and x["d_max_real"] == dm and x["margin"] == m][0]
            cells.append(f"{r['collision']:.2f}/{r['violation']:.2f}")
        t = [x for x in R if x["ctrl"] == "ttc" and x["latency"] == lat and x["d_max_real"] == dm][0]
        print(f"  지연 {lat:.1f}  " + "  ".join(cells) + f"   | {t['collision']:.2f}/{t['violation']:.2f}")
for m in (0.0, 0.2, 0.4, 0.6):
    xs = [x for x in R if x["ctrl"] == "mpc" and x["margin"] == m]
    print(f"margin {m}: 평균 완주시간 {sum(x['time'] for x in xs)/len(xs):.1f} s, 충돌 평균 {sum(x['collision'] for x in xs)/len(xs):.3f}")
