// 등속(CV) 칼만 필터. 상태 [x, y, vx, vy], 측정 [x, y].
// 프로세스/측정 잡음이 x, y에 대해 동일(등방)하므로 축별 2x2 필터 두 개로 정확히 동일하게 계산된다.
#pragma once
#include <array>
#include <cmath>

namespace alley {

class Kalman1D {
public:
    Kalman1D(double z0, double meas_std, double accel_std, double init_vel_std)
        : p_(z0), v_(0.0), R_(meas_std * meas_std), q_(accel_std * accel_std) {
        P_ = {meas_std * meas_std, 0.0, 0.0, init_vel_std * init_vel_std};  // [pp, pv, vp, vv]
    }

    void predict(double dt) {
        p_ += v_ * dt;
        const double dt2 = dt * dt;
        // P = F P F^T + Q,  F = [[1,dt],[0,1]],  Q = q * [[dt^4/4, dt^3/2],[dt^3/2, dt^2]]
        const double pp = P_[0] + dt * (P_[1] + P_[2]) + dt2 * P_[3] + q_ * dt2 * dt2 / 4.0;
        const double pv = P_[1] + dt * P_[3] + q_ * dt2 * dt / 2.0;
        const double vp = P_[2] + dt * P_[3] + q_ * dt2 * dt / 2.0;
        const double vv = P_[3] + q_ * dt2;
        P_ = {pp, pv, vp, vv};
    }

    double innovation(double z) const { return z - p_; }
    double innovationVar() const { return P_[0] + R_; }

    void update(double z) {
        const double S = innovationVar();
        const double kp = P_[0] / S, kv = P_[2] / S;
        const double y = z - p_;
        p_ += kp * y;
        v_ += kv * y;
        // P = (I - K H) P
        const double pp = (1 - kp) * P_[0], pv = (1 - kp) * P_[1];
        const double vp = P_[2] - kv * P_[0], vv = P_[3] - kv * P_[1];
        P_ = {pp, pv, vp, vv};
    }

    double pos() const { return p_; }
    double vel() const { return v_; }
    double posVar() const { return P_[0]; }

private:
    double p_, v_, R_, q_;
    std::array<double, 4> P_;
};

struct Vec2 {
    double x{0}, y{0};
};

class CVKalman {
public:
    explicit CVKalman(Vec2 z0, double meas_std = 0.30, double accel_std = 1.5, double init_vel_std = 3.0)
        : fx_(z0.x, meas_std, accel_std, init_vel_std), fy_(z0.y, meas_std, accel_std, init_vel_std) {}

    void predict(double dt) { fx_.predict(dt); fy_.predict(dt); }
    void update(Vec2 z) { fx_.update(z.x); fy_.update(z.y); }

    // 데이터 연관(gating)용 마할라노비스 거리^2. 2자유도 χ² 99% = 9.21
    double mahalanobis2(Vec2 z) const {
        const double ex = fx_.innovation(z.x), ey = fy_.innovation(z.y);
        return ex * ex / fx_.innovationVar() + ey * ey / fy_.innovationVar();
    }

    Vec2 pos() const { return {fx_.pos(), fy_.pos()}; }
    Vec2 vel() const { return {fx_.vel(), fy_.vel()}; }
    double varX() const { return fx_.posVar(); }

private:
    Kalman1D fx_, fy_;
};

}  // namespace alley
