"""논문 식 (6)(7)의 조건으로 속도 제어 평가: 논문의 대피 공간 목록과 기동 소요시간(t_settle)을 입력으로 쓴다.

식 (7): t_perc + t_plan + t_r(k) + t_settle + tau_margin <= TTA_c(k) = (s_c - s_k) / v_c
  s_k      = 대피 공간 끝에서 STOP_AFTER 지난 정지점 (기동은 여기서 시작)
  t_r(k)   = 속도 v_max(앞) 또는 v_back(후진)로 그 정지점까지 가는 최소 시간 (가감속 포함)
  t_settle = 대피 기동 시간 (경로 계획 쪽 시뮬레이션 값을 인자로 준다)

사용: python paper_eval.py <refuges.json> <out_dir>
  refuges.json 은 {"refuges": [{"s0":..,"s1":..}, ...]} 형식 (이 저장소에는 넣지 않는다)."""
import csv
import json
import os
import sys

import numpy as np

from refuge_speed import travel_time

V0 = 1.0                  # 감지 시점 로봇 속도
ACC = 0.5                 # 논문 4.2 의 가감속 한계 [m/s^2]
V_BACK = 1.0
L_BACK_MAX = 15.0
STOP_AFTER = 1.0
T_PERC_PLAN = 0.7
TAU_MARGIN = 1.0
T_REV = 0.5
# (이름, t_settle [s]) : 팀원 전략 지도(2026-12-04, 1.0 m/s 실제 구간)의 평균/p90 과 템플릿 T3 평균, 그리고 이전 가정 3 s
T_SETTLE = (("old_assumption", 3.0), ("template_T3_mean", 12.9), ("search_mean", 19.6), ("search_p90", 24.8))


def reach_time(d, v_max):
    """정지점까지 상대 거리 d(+앞, -뒤)에 가는 시간. 못 가면 inf."""
    if d >= 0:
        return travel_time(d, min(V0, v_max), v_max, ACC)
    if -d > L_BACK_MAX:
        return np.inf
    back = -d + V0 * V0 / (2 * ACC)                      # 멈추는 동안 더 간 만큼
    return V0 / ACC + T_REV + travel_time(back, 0.0, V_BACK, ACC)


def evaluate(stops, sites, v_car, t_settle, v_max, use_back):
    ok, need = [], []
    for s in sites:
        best = np.inf                                     # 필요한 감지 거리(로봇-차 간격) = 식 (6)
        for sk in stops:
            d = sk - s
            if d < 0 and not use_back:
                continue
            tr = reach_time(d, v_max)
            if not np.isfinite(tr):
                continue
            gap = d + v_car * (T_PERC_PLAN + tr + t_settle + TAU_MARGIN)
            best = min(best, max(gap, 0.0))
        need.append(best)
    return np.array(need)


def main(refuges_json, out):
    os.makedirs(out, exist_ok=True)
    R = json.load(open(refuges_json, encoding="utf-8"))["refuges"]
    stops = np.array(sorted(r["s1"] + STOP_AFTER for r in R))
    sites = np.arange(0.0, max(r["s1"] for r in R) - 20.0, 1.0)
    print(f"대피 공간 {len(R)}곳, 평가 위치 {len(sites)}개")
    print(f"{'v_car':>5} {'t_settle':>17} {'v_max':>5} {'후진':>4} | {'30 m 감지로 성공':>14} {'60 m':>6} | 필요한 감지거리 중앙값/p90 [m]")
    rows = []
    for v_car in (2.0, 3.0):
        for name, ts in T_SETTLE:
            for v_max, back in ((1.0, False), (1.5, False), (1.5, True)):
                need = evaluate(stops, sites, v_car, ts, v_max, back)
                fin = need[np.isfinite(need)]
                r = dict(v_car=v_car, t_settle_name=name, t_settle=ts, v_max=v_max, backward=int(back),
                         success_30m=round(float(np.mean(need <= 30)) * 100, 1), success_60m=round(float(np.mean(need <= 60)) * 100, 1),
                         need_median=round(float(np.median(fin)), 1), need_p90=round(float(np.percentile(fin, 90)), 1))
                rows.append(r)
                print(f"{v_car:5.1f} {name:>17} {v_max:5.1f} {int(back):4d} | {r['success_30m']:13.1f}% {r['success_60m']:5.1f}% | {r['need_median']}/{r['need_p90']}")
    with open(os.path.join(out, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
