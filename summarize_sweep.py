"""sim_out*/sweep.csv 요약: 제어기 x 센서별 6개 시나리오 평균, 그리고 시나리오별 퓨전 결과."""
import collections
import csv
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "sim_out3/sweep.csv"
R = list(csv.DictReader(open(path)))
agg = collections.defaultdict(list)
for r in R: agg[(r["ctrl"], r["sensor"])].append(r)
print("제어기  센서   충돌 위반 완주  시간   간격  jerk   (6개 시나리오 평균)")
for k, v in agg.items():
    f = lambda key: sum(float(x[key]) for x in v) / len(v)
    print(f"{k[0]:7s}{k[1]:7s}{f('collision_rate'):5.2f}{f('violation_rate'):5.2f}{f('done_rate'):5.2f}{f('time'):6.1f}{f('min_gap'):6.2f}{f('rms_jerk'):6.2f}")
print("\n시나리오별 (퓨전): 충돌/위반/최소간격/jerk")
for sc in dict.fromkeys(r["scenario"] for r in R):
    cells = []
    for c in ("ttc", "mpc", "mpc_dc"):
        r = [x for x in R if x["scenario"] == sc and x["ctrl"] == c and x["sensor"] == "fused"][0]
        cells.append(f"{c} {float(r['collision_rate']):.2f}/{float(r['violation_rate']):.2f}/{float(r['min_gap']):.2f}/{float(r['rms_jerk']):.1f}")
    print(f"{sc:9s} " + "   ".join(cells))
