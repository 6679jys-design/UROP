"""차량 조우 시 속도 결정: 앞쪽 골목(대피 가능 구간)에 제시간에 갈 수 있으면 필요한 만큼 속도를 올려 들어가고,
못 가면 옆으로 붙는다. 사람/오토바이의 국소 회피는 여기서 다루지 않는다(그 감속 상한은 v_limit 으로 받는다).

결정 (decide)
  t_car  = (차까지 거리 - 골목까지 거리 L - d_safe) / 차 속도        차가 골목 입구 앞까지 오는 시간
  t_av   = t_car - T_man                                            로봇이 달릴 수 있는 시간 (T_man = 꺾어 들어가는 시간)
  v_need = t_av 안에 L 을 가는 가장 낮은 속도 (가속 한계 포함)
  GO    : v_need <= v_cruise        평상시 속도로 골목으로
  FAST  : v_need <= v_max           속도를 올려 골목으로 (v_need x SPEED_MARGIN, v_max 상한)
  BACK  : 앞 골목은 불가, 지나온 뒤쪽 골목(거리 L_back <= L_BACK_MAX)까지 v_back_max 이내로 가능   멈춘 뒤 후진 (지령은 음수)
          t_av = (차까지 거리 + L_back - d_safe) / 차 속도 - T_man - 정지 시간 - T_REV
          정지하는 동안 앞으로 더 간 거리도 후진 거리에 더한다. v_back_max = 0 이면 후진 안 함.
  SIDE  : 그 외, 지금 자리의 폭이 (로봇+차) 이상      옆으로 붙어 정지
  NONE  : 그 외                      골목도 못 가고 옆 공간도 없음 (정지 후 알림 등 별도 대책 필요)

평가: 실제 골목 폭(route.csv) 위 5 m 마다 정면 차량을 놓고 v_max 별로 어떤 결정이 나오는지 센다.
한계: 골목 = '폭 >= W_PASS 인 지점'으로 대신함(갈림길을 따로 검출하지 않음), 곡선/모퉁이의 가림 무시,
      후진은 후방 센서가 없어 뒤에 아무것도 없다고 가정(실차에서는 확인 수단 필요), 파라미터는 모두 가정값.
사용: python refuge_speed.py <route.csv> <out_dir>"""
import csv
import os
import sys

import numpy as np

from route_analysis import W_CAR, W_PASS, W_ROBOT, medfilt

V_CRUISE = 1.0
A_MAX = 0.8
D_MAX = 1.5
T_REV = 0.5                           # 전진 -> 후진 전환 시간 [s]
L_BACK_MAX = 15.0                     # 후방 센서 없이 물러날 수 있다고 보는 최대 거리 [m] (가정)
T_MAN = 3.0
D_SAFE = 2.0
SPEED_MARGIN = 1.2                    # 필요한 속도보다 이만큼 여유 있게
T_DELAY = 0.7                         # 감지 확정 0.4 + 계획 0.3 [s]
R_SENS, R_APPEAR = 30.0, 60.0
W_SIDE = W_ROBOT + W_CAR              # 옆으로 붙었을 때 차가 지나갈 최소 폭 (여유 0)


def travel_time(L, v0, v, a=A_MAX):
    """속도 v0 에서 가속 a 로 v 까지 올린 뒤 등속으로 L 을 가는 시간."""
    if L <= 0:
        return 0.0
    v = max(v, v0)
    sa = (v * v - v0 * v0) / (2 * a)
    if L <= sa:
        return (-v0 + (v0 * v0 + 2 * a * L) ** 0.5) / a
    return (v - v0) / a + (L - sa) / v


def min_speed(L, t_av, v0, v_max, a=A_MAX):
    """t_av 안에 L 을 가는 가장 낮은 속도. v_max 로도 안 되면 inf."""
    if t_av < 0 or v_max <= 0 or travel_time(L, v0, v_max, a) > t_av:
        return float("inf")
    lo, hi = 0.0, v_max
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        ok = (travel_time(L, v0, mid, a) <= t_av) if mid >= v0 else (L / max(mid, 1e-9) <= t_av)
        lo, hi = (lo, mid) if ok else (mid, hi)
    return hi


def decide(L, d_car, v_car, width_here, v_now=V_CRUISE, v_max=2.0, v_limit=None, L_back=np.inf, v_back_max=0.0, t_man=T_MAN,
           v_cruise=V_CRUISE, a_max=A_MAX, d_max=D_MAX):
    """L: 앞쪽 골목까지 거리(없으면 inf), d_car: 차까지 거리, v_car: 차의 접근 속도(절대, +),
    width_here: 지금 자리 폭, v_limit: 사람 등 때문에 지금 낼 수 있는 속도 상한.
    L_back: 뒤쪽 골목까지 거리, v_back_max: 후진 최대 속도(0 = 후진 안 함).
    반환 (결정, 속도 지령(후진은 음수), 골목으로 가는 데 필요한 속도)."""
    if v_limit is not None:
        v_max = min(v_max, v_limit)
        v_back_max = min(v_back_max, v_limit)
    v0 = min(v_now, v_max)
    need = float("inf")
    if np.isfinite(L):
        need = min_speed(L, (d_car - L - D_SAFE) / v_car - t_man, v0, v_max, a_max)
    if need <= min(v_cruise, v_max) + 1e-6:
        return "GO", min(v_cruise, v_max), need
    if need <= v_max:
        return "FAST", min(v_max, need * SPEED_MARGIN), need
    if v_back_max > 0 and L_back <= L_BACK_MAX:
        t_stop = v_now / d_max
        dist = L_back + v_now * v_now / (2 * d_max)               # 멈추는 동안 앞으로 더 간 만큼 더 물러나야 한다
        t_av = (d_car + L_back - D_SAFE) / v_car - t_man - t_stop - T_REV
        nb = min_speed(dist, t_av, 0.0, v_back_max, a_max)
        if nb <= v_back_max:
            return "BACK", -min(v_back_max, nb * SPEED_MARGIN), nb
    return ("SIDE" if width_here >= W_SIDE else "NONE"), 0.0, need


def forward_refuge(s, width):
    """각 지점에서 앞쪽 가장 가까운 대피 가능 구간까지 거리."""
    fwd = np.full(len(s), np.inf)
    last = None
    for i in range(len(s) - 1, -1, -1):
        if width[i] >= W_PASS:
            last = s[i]
        if last is not None:
            fwd[i] = last - s[i]
    return fwd


def backward_refuge(s, width):
    """각 지점에서 뒤쪽 가장 가까운 대피 가능 구간까지 거리."""
    back = np.full(len(s), np.inf)
    last = None
    for i in range(len(s)):
        if width[i] >= W_PASS:
            last = s[i]
        if last is not None:
            back[i] = s[i] - last
    return back


def encounters(s, w, fwd, v_car, v_max, v_back_max=0.0):
    back = backward_refuge(s, w)
    out = []
    for i in range(0, len(s) - 20, 5):
        t_det = max(0.0, (R_APPEAR - R_SENS) / (V_CRUISE + v_car))
        t = t_det + T_DELAY
        s_act = s[i] + V_CRUISE * t                          # 결정 시점 로봇 위치
        d_car = s[i] + R_APPEAR - v_car * t - s_act
        L = float(np.interp(s_act, s, np.where(np.isfinite(fwd), fwd, 1e6)))
        L = np.inf if L >= 1e5 else L
        here = float(np.interp(s_act, s, w))
        Lb = float(np.interp(s_act, s, np.where(np.isfinite(back), back, 1e6)))
        Lb = np.inf if Lb >= 1e5 else Lb
        kind, v_cmd, need = decide(L, d_car, v_car, here, v_max=v_max, L_back=Lb, v_back_max=v_back_max)
        out.append(dict(s=s[i], L=L, L_back=Lb, d_car=d_car, width=here, decision=kind, v_cmd=v_cmd, v_need=need))
    return out


def main(route, out):
    os.makedirs(out, exist_ok=True)
    rows = list(csv.DictReader(open(route)))
    s = np.array([float(r["s"]) for r in rows])
    w = medfilt(np.array([float(r["width"]) for r in rows]), 3)
    fwd = forward_refuge(s, w)
    kinds = ("GO", "FAST", "BACK", "SIDE", "NONE")
    table = []
    print(f"{'v_car':>5} {'v_max':>5} {'v_back':>6} | " + " ".join(f"{k:>6}" for k in kinds) + " | 후진 거리 중앙값/최대")
    for v_car in (2.0, 3.0):
        for v_max, v_back in ((1.0, 0.0), (2.0, 0.0), (2.0, 0.5), (2.0, 1.0), (2.0, 2.0), (3.0, 1.0)):
            E = encounters(s, w, fwd, v_car, v_max, v_back)
            pct = {k: 100 * np.mean([e["decision"] == k for e in E]) for k in kinds}
            lb = [e["L_back"] for e in E if e["decision"] == "BACK"]
            med, mx = (float(np.median(lb)), float(np.max(lb))) if lb else (0.0, 0.0)
            table.append(dict(v_car=v_car, v_max=v_max, v_back_max=v_back, n=len(E), **{k: f"{pct[k]:.1f}" for k in kinds},
                              back_dist_med=f"{med:.1f}", back_dist_max=f"{mx:.1f}"))
            print(f"{v_car:5.1f} {v_max:5.1f} {v_back:6.1f} | " + " ".join(f"{pct[k]:5.1f}%" for k in kinds) + f" | {med:.1f}/{mx:.1f}")
            if v_car == 3.0 and v_max == 2.0 and v_back == 1.0:
                with open(os.path.join(out, "decisions_vc3_vmax2_back1.csv"), "w", newline="") as fh:
                    wr = csv.DictWriter(fh, fieldnames=list(E[0])); wr.writeheader()
                    wr.writerows([{k: (f"{x:.2f}" if isinstance(x, float) else x) for k, x in e.items()} for e in E])
    with open(os.path.join(out, "summary.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(table[0])); wr.writeheader(); wr.writerows(table)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
