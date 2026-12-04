// 다중 객체 추적: 예측 -> 최근접 연관(마할라노비스 gating) -> 갱신 -> 신규/소멸 관리. SDK 비의존.
#pragma once
#include <algorithm>
#include <vector>
#include "cluster.hpp"
#include "kalman.hpp"

namespace alley {

struct Track {
    int id;
    CVKalman kf;
    int misses{0};
    int age{1};  // 갱신된 횟수 (신규=1)
    double front_x{0};  // 마지막으로 연관된 클러스터의 가장 가까운(전방) 점의 x [m]
    double width{0};    // 좌우 폭 [m], 지수 평균 (0.9 이전 + 0.1 새 값)
    Track(int id_, Vec2 z, double meas_std, double accel_std) : id(id_), kf(z, meas_std, accel_std) {}
};

class Tracker {
public:
    Tracker(double meas_std = 0.30, double accel_std = 1.5, double gate_chi2 = 9.21,
            int confirm_age = 3, int max_miss = 5)
        : meas_std_(meas_std), accel_std_(accel_std), gate_(gate_chi2),
          confirm_age_(confirm_age), max_miss_(max_miss) {}

    // dt<=0 이거나 비정상(>=1s)이면 예측을 생략한다(첫 프레임, 로그 공백).
    void step(const std::vector<Cluster>& clusters, double dt) {
        if (dt > 0 && dt < 1.0) for (auto& t : tracks_) t.kf.predict(dt);
        std::vector<char> used(clusters.size(), 0);
        for (auto& t : tracks_) {
            int best = -1;
            double bd = gate_;
            for (size_t i = 0; i < clusters.size(); ++i) {
                if (used[i]) continue;
                const double d2 = t.kf.mahalanobis2(clusters[i].centroid);
                if (d2 < bd) { bd = d2; best = static_cast<int>(i); }
            }
            if (best >= 0) {
                t.kf.update(clusters[best].centroid);
                t.front_x = clusters[best].min_x;
                t.width = 0.9 * t.width + 0.1 * (clusters[best].max_y - clusters[best].min_y);
                used[best] = 1; t.misses = 0; ++t.age;
            }
            else ++t.misses;
        }
        for (size_t i = 0; i < clusters.size(); ++i)
            if (!used[i]) {
                tracks_.emplace_back(next_id_++, clusters[i].centroid, meas_std_, accel_std_);
                tracks_.back().front_x = clusters[i].min_x;
                tracks_.back().width = clusters[i].max_y - clusters[i].min_y;
            }
        tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
                                     [this](const Track& t) { return t.misses > max_miss_; }),
                      tracks_.end());
    }

    const std::vector<Track>& tracks() const { return tracks_; }
    bool confirmed(const Track& t) const { return t.age >= confirm_age_ && t.misses == 0; }

private:
    double meas_std_, accel_std_, gate_;
    int confirm_age_, max_miss_;
    int next_id_{1};
    std::vector<Track> tracks_;
};

}  // namespace alley
