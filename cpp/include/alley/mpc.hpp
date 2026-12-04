// 샘플링 MPC 속도 지령 (sim.py 의 MpcCtrl 과 같은 식).
// 예측 K 단계(h 초 간격), 두 구간 상수 가속도 후보 13 x 13 = 169개를 모두 전개해 비용이 가장 작은 것을 고른다.
//   J = w_v Σ(v - v_cruise)^2 + w_a Σa^2 + w_j K (a0 - a_prev)^2 + 1e3 Σmin(g,0)^2 + 1e3 K min(g_term,0)^2
//   g      = d + v_o t - s - v_ego (latency + tau) - (d_safe + margin + sigma_k sd)
//   g_term = g_K - v_K^2 / (2 d_max)
// 첫 가속도를 이전 지령에 누적해 보낸다. 파라미터는 모두 시작값(가정)이다.
#pragma once
#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <utility>

namespace alley {

struct MpcParams {
    double v_cruise = 1.0, a_max = 0.8, d_max = 1.5;
    double d_safe = 1.0, margin = 0.4, sigma_k = 2.0;
    double w_v = 1.0, w_a = 0.2, w_j = 0.5;
    double latency = 0.15, tau = 0.3;   // 로봇 응답 지연 / 1차 지연 [s] (실측 필요)
    int horizon = 20;
    double h = 0.2;
};

// 통로 안 가장 가까운 장애물 하나. d: 앞면 거리 [m], v_rel: 상대속도(+ = 멀어짐) [m/s], var: 거리 분산 [m^2]
struct MpcObstacle {
    double d = 0, v_rel = 0, var = 0;
};

class MpcSpeedController {
public:
    explicit MpcSpeedController(MpcParams p = {}) : p_(p) {}

    // obs == nullptr 이면 장애물 없음. 반환: 속도 지령 [m/s]
    double step(const MpcObstacle* obs, double v_ego, double dt) {
        if (!(dt > 0)) return u_;
        constexpr int N = 13;
        const int K = p_.horizon, sw = K / 3;
        const double lo = -p_.d_max, step_a = (p_.a_max - lo) / (N - 1);
        double best = std::numeric_limits<double>::infinity(), best_a = 0.0;
        for (int i = 0; i < N; ++i)          // 뒤 구간 가속도
            for (int j = 0; j < N; ++j) {    // 앞 구간 가속도
                const double a1 = lo + step_a * j, a2 = lo + step_a * i;
                const double cost = evaluate(a1, a2, sw, obs, v_ego);
                if (cost < best) { best = cost; best_a = a1; }
            }
        const double u_old = u_;
        u_ = std::clamp(u_old + best_a * dt, 0.0, p_.v_cruise);
        a_prev_ = (u_ - u_old) / dt;         // 실제로 나간 변화량(0 으로 잘린 가속을 기억하면 정지에서 못 떠난다)
        return u_;
    }

    double speed() const { return u_; }
    const MpcParams& params() const { return p_; }

private:
    double evaluate(double a1, double a2, int sw, const MpcObstacle* obs, double v_ego) const {
        const int K = p_.horizon;
        const double h = p_.h;
        double v_o = 0, base = 0;
        if (obs) {
            v_o = std::min(obs->v_rel + v_ego, 0.0);   // 멀어지는 장애물도 멈출 수 있다고 가정
            base = obs->d - v_ego * (p_.latency + p_.tau)
                   - (p_.d_safe + p_.margin + p_.sigma_k * std::sqrt(std::max(obs->var, 0.0)));
        }
        double cum = 0, v = v_ego, s = 0, cost = 0, gap = 0;
        for (int k = 0; k < K; ++k) {
            cum += (k < sw ? a1 : a2) * h;
            const double v_new = std::clamp(v_ego + cum, 0.0, p_.v_cruise * 1.05);
            const double a_eff = (v_new - v) / h;
            v = v_new;
            s += v * h;
            cost += p_.w_v * (v - p_.v_cruise) * (v - p_.v_cruise) + p_.w_a * a_eff * a_eff;
            if (obs) {
                gap = base + v_o * h * (k + 1) - s;
                const double viol = std::min(gap, 0.0);
                cost += 1e3 * viol * viol;
            }
        }
        cost += p_.w_j * (a1 - a_prev_) * (a1 - a_prev_) * K;
        if (obs) {
            const double term = std::min(gap - v * v / (2 * p_.d_max), 0.0);
            cost += 1e3 * term * term * K;
        }
        return cost;
    }

    MpcParams p_;
    double u_{0.0}, a_prev_{0.0};
};

// 로봇 속도를 받을 수 없을 때 쓰는 추정: 로봇이 지령을 (지연 + 1차 지연 + 가감속 한계로) 따른다고 가정.
// 실제 오도메트리가 연결되면 이 추정 대신 그 값을 MPC 에 넣어야 한다.
class CommandedEgoModel {
public:
    explicit CommandedEgoModel(MpcParams p = {}) : p_(p) {}

    double step(double cmd, double dt) {
        if (!(dt > 0)) return v_;
        t_ += dt;
        queue_.push_back({t_, cmd});
        while (!queue_.empty() && queue_.front().first <= t_ - p_.latency + 1e-9) {
            applied_ = queue_.front().second;
            queue_.pop_front();
        }
        const double a = std::clamp((applied_ - v_) / std::max(p_.tau, 1e-3), -p_.d_max, p_.a_max);
        v_ = std::max(0.0, v_ + a * dt);
        return v_;
    }

    double speed() const { return v_; }

private:
    MpcParams p_;
    std::deque<std::pair<double, double>> queue_;
    double t_{0}, applied_{0}, v_{0};
};

}  // namespace alley
