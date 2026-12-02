// 간단한 유클리드 클러스터링 (격자 해시 + BFS, XY 평면). 포인트 수천 개 수준을 가정.
#pragma once
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>
#include "kalman.hpp"

namespace alley {

struct Cluster {
    Vec2 centroid;
    double min_x, min_y, max_x, max_y;
    int count;
};

inline std::vector<Cluster> euclideanCluster(const std::vector<Vec2>& pts, double radius = 0.5,
                                             int min_points = 8) {
    auto key = [](int cx, int cy) { return (static_cast<int64_t>(cx) << 32) ^ static_cast<uint32_t>(cy); };
    std::unordered_map<int64_t, std::vector<int>> grid;
    std::vector<int> cx(pts.size()), cy(pts.size());
    for (size_t i = 0; i < pts.size(); ++i) {
        cx[i] = static_cast<int>(std::floor(pts[i].x / radius));
        cy[i] = static_cast<int>(std::floor(pts[i].y / radius));
        grid[key(cx[i], cy[i])].push_back(static_cast<int>(i));
    }
    std::vector<char> seen(pts.size(), 0);
    std::vector<Cluster> out;
    const double r2 = radius * radius;
    for (size_t s = 0; s < pts.size(); ++s) {
        if (seen[s]) continue;
        std::vector<int> stack{static_cast<int>(s)};
        seen[s] = 1;
        Cluster c{{0, 0}, 1e9, 1e9, -1e9, -1e9, 0};
        while (!stack.empty()) {
            const int i = stack.back();
            stack.pop_back();
            c.centroid.x += pts[i].x; c.centroid.y += pts[i].y; ++c.count;
            c.min_x = std::min(c.min_x, pts[i].x); c.max_x = std::max(c.max_x, pts[i].x);
            c.min_y = std::min(c.min_y, pts[i].y); c.max_y = std::max(c.max_y, pts[i].y);
            for (int dx = -1; dx <= 1; ++dx)
                for (int dy = -1; dy <= 1; ++dy) {
                    auto it = grid.find(key(cx[i] + dx, cy[i] + dy));
                    if (it == grid.end()) continue;
                    for (int j : it->second) {
                        if (seen[j]) continue;
                        const double ex = pts[j].x - pts[i].x, ey = pts[j].y - pts[i].y;
                        if (ex * ex + ey * ey <= r2) { seen[j] = 1; stack.push_back(j); }
                    }
                }
        }
        if (c.count >= min_points) {
            c.centroid.x /= c.count; c.centroid.y /= c.count;
            out.push_back(c);
        }
    }
    return out;
}

}  // namespace alley
