// TTC(충돌까지 남은 시간)와 가변 ROI 길이(논문 식 (1)).
#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include "kalman.hpp"

namespace alley {

constexpr double kInf = std::numeric_limits<double>::infinity();

// 로봇 원점 기준. 접근 중이 아니면 inf. TTC = (거리 - d_safe) / 접근속도.
inline double computeTtc(Vec2 obj_pos, Vec2 obj_vel, Vec2 robot_vel = {0, 0},
                         double d_safe = 1.0, double eps = 1e-3) {
    const double vx = obj_vel.x - robot_vel.x, vy = obj_vel.y - robot_vel.y;
    const double dist = std::hypot(obj_pos.x, obj_pos.y);
    if (dist < 1e-6) return 0.0;
    const double closing = -(obj_pos.x * vx + obj_pos.y * vy) / dist;  // >0 이면 접근
    if (closing <= eps) return kInf;
    return std::max(0.0, (dist - d_safe) / closing);
}

// 식 (1): L_ROI = v_c * T_req + d_safe,  T_req = t_perc + t_plan + d_refuge / v_r + t_settle
inline double roiLength(double v_c, double t_perc, double t_plan, double d_refuge,
                        double v_r, double t_settle, double d_safe) {
    return v_c * (t_perc + t_plan + d_refuge / v_r + t_settle) + d_safe;
}

}  // namespace alley
