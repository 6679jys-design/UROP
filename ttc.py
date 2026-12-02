"""TTC(충돌까지 남은 시간)와 가변 ROI 길이(논문 식 (1))."""
import math
import numpy as np


def compute_ttc(obj_pos, obj_vel, robot_vel=(0.0, 0.0), d_safe=1.0, eps=1e-3):
    """로봇 원점 기준. 접근 중이 아니면 inf.
    TTC = (거리 - d_safe) / 접근속도 (거리 방향 상대속도 성분)."""
    r = np.asarray(obj_pos, float)
    v = np.asarray(obj_vel, float) - np.asarray(robot_vel, float)
    dist = float(np.linalg.norm(r))
    if dist < 1e-6:
        return 0.0
    closing = -float(r @ v) / dist  # >0 이면 접근
    if closing <= eps:
        return math.inf
    return max(0.0, (dist - d_safe) / closing)


def roi_length(v_c, t_perc, t_plan, d_refuge, v_r, t_settle, d_safe):
    """식 (1): L_ROI = v_c * T_req + d_safe,  T_req = t_perc + t_plan + d_refuge / v_r + t_settle."""
    t_req = t_perc + t_plan + d_refuge / v_r + t_settle
    return v_c * t_req + d_safe
