// TTC 기반 속도 지령: 구간별 목표속도 + 가감속 제한.
//   TTC >= ttc_free            : v_cruise
//   ttc_stop < TTC < ttc_free  : 선형 감속
//   TTC <= ttc_stop            : 0
#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace alley {

class SpeedController {
public:
    SpeedController(double v_cruise = 1.0, double ttc_free = 6.0, double ttc_stop = 1.5,
                    double a_max = 0.8, double d_max = 1.5)
        : v_cruise_(v_cruise), ttc_free_(ttc_free), ttc_stop_(ttc_stop), a_max_(a_max), d_max_(d_max) {
        if (!(0 < ttc_stop && ttc_stop < ttc_free)) throw std::invalid_argument("0 < ttc_stop < ttc_free");
    }

    double target(double ttc) const {
        if (std::isinf(ttc) || ttc >= ttc_free_) return v_cruise_;
        if (ttc <= ttc_stop_) return 0.0;
        return v_cruise_ * (ttc - ttc_stop_) / (ttc_free_ - ttc_stop_);
    }

    double step(double ttc, double dt) {
        const double dv = target(ttc) - v_;
        v_ += dv > 0 ? std::min(dv, a_max_ * dt) : std::max(dv, -d_max_ * dt);
        return v_;
    }

    double speed() const { return v_; }
    double decelLimit() const { return d_max_; }

private:
    double v_cruise_, ttc_free_, ttc_stop_, a_max_, d_max_;
    double v_{0.0};
};

}  // namespace alley
