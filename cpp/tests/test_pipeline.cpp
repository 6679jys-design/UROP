// 합성 데이터 검증: 접근 차량 + 잡음 측정 -> 칼만 -> TTC -> 속도 지령 (Python test_pipeline.py와 동일 시나리오)
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include "alley/cluster.hpp"
#include "alley/kalman.hpp"
#include "alley/mpc.hpp"
#include "alley/speed_controller.hpp"
#include "alley/tracker.hpp"
#include "alley/ttc.hpp"

using namespace alley;

#define CHECK(cond) do { if (!(cond)) { std::printf("FAIL line %d: %s\n", __LINE__, #cond); return 1; } } while (0)

int main() {
    // TTC
    CHECK(std::abs(computeTtc({20, 0}, {-5, 0}, {0, 0}, 0.0) - 4.0) < 1e-9);
    CHECK(std::isinf(computeTtc({20, 0}, {5, 0})));
    CHECK(std::isinf(computeTtc({20, 0}, {0, 0})));
    // ROI 식 (1): T_req = 0.2+0.3+4/1+1 = 5.5, L = 3*5.5+2 = 18.5
    CHECK(std::abs(roiLength(3, 0.2, 0.3, 4, 1, 1, 2) - 18.5) < 1e-9);

    // 칼만 + 속도 제어
    std::mt19937 rng(0);
    std::normal_distribution<double> noise(0.0, 0.25);
    const double dt = 0.1, true_v = -4.0;
    Vec2 pos{30.0, 0.5};
    CVKalman* kf = nullptr;
    SpeedController ctrl;
    std::vector<double> v_hist;
    double ttc = kInf;
    for (int k = 0; k < 60; ++k) {
        pos.x += true_v * dt;
        const Vec2 z{pos.x + noise(rng), pos.y + noise(rng)};
        if (!kf) {
            kf = new CVKalman(z);
        } else {
            kf->predict(dt);
            CHECK(kf->mahalanobis2(z) < 9.21 * 3);
            kf->update(z);
        }
        ttc = computeTtc(kf->pos(), kf->vel(), {0, 0}, 1.0);
        v_hist.push_back(ctrl.step(ttc, dt));
    }
    CHECK(std::abs(kf->vel().x - true_v) < 0.5);
    CHECK(v_hist.back() < v_hist[5] || v_hist.back() == 0.0);
    for (size_t i = 1; i < v_hist.size(); ++i) CHECK(std::abs(v_hist[i] - v_hist[i - 1]) <= ctrl.decelLimit() * dt + 1e-9);
    std::printf("est vel=(%.2f, %.2f) last TTC=%.2fs v_cmd=%.2f\n", kf->vel().x, kf->vel().y, ttc, v_hist.back());
    delete kf;

    // MPC: 장애물이 없으면 순항 속도에 도달, 5 m 앞 정지 장애물 앞에서는 d_safe 이상을 두고 정지
    {
        MpcParams p;
        MpcSpeedController mpc(p);
        CommandedEgoModel ego(p);
        const double h = 0.04;
        for (int k = 0; k < 150; ++k) ego.step(mpc.step(nullptr, ego.speed(), h), h);
        CHECK(std::abs(ego.speed() - p.v_cruise) < 0.05);
        double d = 5.0, prev = mpc.speed();
        for (int k = 0; k < 500; ++k) {
            const double v = ego.speed();
            const MpcObstacle o{d, -v, 0.01};
            const double u = mpc.step(&o, v, h);
            CHECK(std::abs(u - prev) <= p.d_max * h + 1e-9);
            prev = u;
            d -= ego.step(u, h) * h;
        }
        std::printf("mpc stop gap=%.2f m, v=%.2f\n", d, ego.speed());
        CHECK(ego.speed() < 0.05);
        CHECK(d >= p.d_safe);
    }

    // 종류 판정
    CHECK(classifyObstacle({5, -1.0, 0, 0.5}, 1.0) == ObstacleClass::Person);
    CHECK(classifyObstacle({5, -1.0, 0, 1.5}, 1.0) == ObstacleClass::Static);
    CHECK(classifyObstacle({5, -3.0, 0, 1.5}, 1.0) == ObstacleClass::Car);

    // 정책 MPC 폐루프(25 Hz): 순항에 도달하고, 6 m 앞 정지 보행자 앞에서 1.5 m 이상 두고 정지
    {
        MpcParams p;
        PolicyMpcSpeedController c(p);
        CommandedEgoModel ego(p);
        const double h = 0.04;
        auto tick = [&](const MpcObstacle* o) {
            const double v = ego.speed();
            c.elapsed(h);
            return ego.step(c.step(o, v, h), h);
        };
        for (int k = 0; k < 150; ++k) tick(nullptr);
        CHECK(std::abs(ego.speed() - p.v_cruise) < 0.05);
        double d = 6.0;
        for (int k = 0; k < 600; ++k) {
            const MpcObstacle o{d, -ego.speed(), 0.01, 0.5};
            d -= tick(&o) * h;
        }
        std::printf("policy mpc stop gap=%.2f m, v=%.2f\n", d, ego.speed());
        CHECK(ego.speed() < 0.05);
        CHECK(d >= 1.5);
    }

    // 클러스터링: 두 덩어리 + 외톨이
    std::vector<Vec2> pts;
    for (int i = 0; i < 20; ++i) pts.push_back({10.0 + 0.1 * (i % 5), 1.0 + 0.1 * (i / 5)});
    for (int i = 0; i < 20; ++i) pts.push_back({20.0 + 0.1 * (i % 5), -1.0 + 0.1 * (i / 5)});
    pts.push_back({50, 50});
    auto cl = euclideanCluster(pts, 0.5, 8);
    CHECK(cl.size() == 2);

    // 트래커: 두 물체(하나는 -3 m/s 접근, 하나는 정지)를 따라가며 속도를 추정하고 ID를 유지하는지
    {
        Tracker tr(0.15, 1.5);
        std::mt19937 r2(1);
        std::normal_distribution<double> nz(0.0, 0.1);
        auto mk = [](double cx, double cy) {
            Cluster c;
            c.centroid = {cx, cy};
            c.min_x = cx - .2; c.max_x = cx + .2; c.min_y = cy - .2; c.max_y = cy + .2; c.count = 20;
            return c;
        };
        for (int k = 0; k < 40; ++k) {
            const double xm = 25.0 - 3.0 * 0.04 * k;
            tr.step({mk(xm + nz(r2), 1.0 + nz(r2)), mk(12.0 + nz(r2), -1.5 + nz(r2))}, k ? 0.04 : 0.0);
        }
        int n_conf = 0, id_moving = -1;
        double v_move = 0, v_still = 1e9;
        for (const auto& t : tr.tracks()) {
            if (!tr.confirmed(t)) continue;
            ++n_conf;
            if (t.kf.pos().y > 0) { v_move = t.kf.vel().x; id_moving = t.id; } else { v_still = t.kf.vel().x; }
        }
        CHECK(n_conf == 2);
        CHECK(std::abs(v_move - (-3.0)) < 0.6);
        CHECK(std::abs(v_still) < 0.6);
        CHECK(id_moving <= 2);  // ID 교체 없이 처음 두 트랙 유지
    }

    std::printf("OK\n");
    return 0;
}
