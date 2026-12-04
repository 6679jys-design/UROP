// 지면 평면 z = a*x + b*y + c (센서 좌표). RANSAC + 최소제곱 재맞춤.
#pragma once
#include <array>
#include <cmath>
#include <random>
#include <vector>

namespace alley {

struct Plane { double a{0}, b{0}, c{0}; int inliers{0}; bool ok{false}; double at(double x, double y) const { return a * x + b * y + c; } };

// c_lo/c_hi: 허용하는 지면 높이(센서 좌표 z절편) 범위, a_lim: 허용하는 경사(|a|,|b|) 상한. 벗어난 가설은 버린다.
inline Plane fitGround(const std::vector<std::array<float, 3>>& pts, const Plane& prev, double thr, std::mt19937& rng,
                       double c_lo, double c_hi, double a_lim) {
    Plane out = prev; out.ok = false; out.inliers = 0;
    const int n = static_cast<int>(pts.size());
    if (n < 200) return out;
    std::uniform_int_distribution<int> pick(0, n - 1);
    int best_in = 0; Plane best;
    for (int it = 0; it < 150; ++it) {
        const auto &p1 = pts[pick(rng)], &p2 = pts[pick(rng)], &p3 = pts[pick(rng)];
        const double ux = p2[0] - p1[0], uy = p2[1] - p1[1], uz = p2[2] - p1[2];
        const double vx = p3[0] - p1[0], vy = p3[1] - p1[1], vz = p3[2] - p1[2];
        const double nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
        if (std::fabs(nz) < 1e-6) continue;
        Plane c; c.a = -nx / nz; c.b = -ny / nz; c.c = p1[2] - c.a * p1[0] - c.b * p1[1];
        if (std::fabs(c.a) > a_lim || std::fabs(c.b) > a_lim) continue;  // 경사 상한 밖은 지면이 아님
        if (c.c < c_lo || c.c > c_hi) continue;                          // 장착 높이에서 너무 먼 평면은 벽/계단에 맞춘 것
        int cnt = 0;
        for (const auto& q : pts) if (std::fabs(q[2] - c.at(q[0], q[1])) < thr) ++cnt;
        if (cnt > best_in) { best_in = cnt; best = c; }
    }
    if (best_in < 150 || best_in < n / 4) return out;   // 후보 점의 1/4 이상이 평면 위에 있어야 신뢰
    // 인라이어로 최소제곱 재맞춤 (정규방정식 3x3, 크라메르 공식)
    double sxx = 0, sxy = 0, sx = 0, syy = 0, sy = 0, s1 = 0, sxz = 0, syz = 0, sz = 0;
    for (const auto& q : pts) {
        if (std::fabs(q[2] - best.at(q[0], q[1])) >= thr) continue;
        sxx += q[0] * q[0]; sxy += q[0] * q[1]; sx += q[0]; syy += q[1] * q[1]; sy += q[1]; s1 += 1;
        sxz += q[0] * q[2]; syz += q[1] * q[2]; sz += q[2];
    }
    auto det3 = [](double a, double b, double c, double d, double e, double f, double g, double h, double i) {
        return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    };
    const double D = det3(sxx, sxy, sx, sxy, syy, sy, sx, sy, s1);
    if (std::fabs(D) > 1e-9) {
        best.a = det3(sxz, sxy, sx, syz, syy, sy, sz, sy, s1) / D;
        best.b = det3(sxx, sxz, sx, sxy, syz, sy, sx, sz, s1) / D;
        best.c = det3(sxx, sxy, sxz, sxy, syy, syz, sx, sy, sz) / D;
    }
    best.inliers = best_in; best.ok = true;
    return best;
}

}  // namespace alley
