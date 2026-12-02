// 라이다 원본 로그(udp_NNN.bin) 오프라인 재생 -> ROI -> 클러스터링 -> 칼만 추적 -> TTC -> CSV
// 로그 형식(lidar/meta.json의 format 항목): [int64 host_ns][uint32 len][UDP payload] 반복
// 사용: replay <lidar_dir> <out_dir> [max_scans=N] [skip_scans=N] [sensor_h=0.43] [x_max=30] [y_half=3]
//                                   [ground_margin=0.15] [z_max=2.0] [eps=0.5] [min_pts=8]
//                                   [meas_std=0.3] [accel_std=1.5] [d_safe=1.0]
// 좌표: x 전방, y 좌측, z 상방, 센서 원점. 지면은 z = -sensor_h 로 가정(session.json의 mounting).
// 속도/TTC는 센서(=로봇) 좌표계의 '상대' 값이다. 로봇 속도는 별도 입력으로 합친다(후속 단계).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include <scala_decoder_sdk/scala_point_conversion_sdk.h>
#include <scala_decoder_sdk/scala_socket_ethernet_sdk.h>

#include "alley/cluster.hpp"
#include "alley/tracker.hpp"
#include "alley/ttc.hpp"

using namespace alley;
namespace sdk = scala_decoder_sdk;

// 로봇 몸체 좌표 속도(ego.csv: host_ns, v_fwd, v_left, yaw_rate). 시간 선형 보간.
struct EgoSample { double vx{0}, vy{0}, w{0}; };
struct Ego {
    std::vector<double> t, vx, vy, w;
    bool ok() const { return !t.empty(); }
    bool load(const std::string& path) {
        std::ifstream f(path);
        std::string line;
        if (!f || !std::getline(f, line)) return false;  // 헤더
        while (std::getline(f, line)) {
            long long ns; double a, b, c;
            if (std::sscanf(line.c_str(), "%lld,%lf,%lf,%lf", &ns, &a, &b, &c) == 4) {
                t.push_back(ns * 1e-9); vx.push_back(a); vy.push_back(b); w.push_back(c);
            }
        }
        return ok();
    }
    EgoSample at(double ts) const {
        if (!ok()) return {};
        if (ts <= t.front()) return {vx.front(), vy.front(), w.front()};
        if (ts >= t.back()) return {vx.back(), vy.back(), w.back()};
        const size_t i = std::upper_bound(t.begin(), t.end(), ts) - t.begin();
        const double r = (ts - t[i - 1]) / (t[i] - t[i - 1]);
        return {vx[i - 1] + r * (vx[i] - vx[i - 1]), vy[i - 1] + r * (vy[i] - vy[i - 1]), w[i - 1] + r * (w[i] - w[i - 1])};
    }
};

// 로봇 위치(lidar_poses.csv: scan, host_ns, x, y, yaw_deg, ...). 시간 선형 보간.
struct PoseTrack {
    std::vector<double> t, x, y, yaw;  // yaw [rad]
    bool ok() const { return !t.empty(); }
    bool load(const std::string& path) {
        std::ifstream f(path);
        std::string line;
        if (!f || !std::getline(f, line)) return false;
        while (std::getline(f, line)) {
            long long ns; double a, b, c;
            if (std::sscanf(line.c_str(), "%*d,%lld,%lf,%lf,%lf", &ns, &a, &b, &c) == 4) {
                t.push_back(ns * 1e-9); x.push_back(a); y.push_back(b); yaw.push_back(c * 3.14159265358979323846 / 180.0);
            }
        }
        return ok();
    }
    bool at(double ts, double& px, double& py, double& pyaw) const {
        if (!ok() || ts < t.front() - 0.1 || ts > t.back() + 0.1) return false;
        const size_t i = std::min<size_t>(std::upper_bound(t.begin(), t.end(), ts) - t.begin(), t.size() - 1);
        const size_t j = i == 0 ? 0 : i - 1;
        const double r = (t[i] > t[j]) ? std::clamp((ts - t[j]) / (t[i] - t[j]), 0.0, 1.0) : 0.0;
        px = x[j] + r * (x[i] - x[j]); py = y[j] + r * (y[i] - y[j]);
        double dy = yaw[i] - yaw[j];
        while (dy > 3.14159265358979) dy -= 2 * 3.14159265358979;
        while (dy < -3.14159265358979) dy += 2 * 3.14159265358979;
        pyaw = yaw[j] + r * dy;
        return true;
    }
};
struct Cell { int cx{0}, cy{0}; uint32_t n{0}; float zmax{-1e9f}; };

// 지면 평면 z = a*x + b*y + c (센서 좌표). RANSAC + 최소제곱 재맞춤.
struct Plane { double a{0}, b{0}, c{0}; int inliers{0}; bool ok{false}; double at(double x, double y) const { return a * x + b * y + c; } };

// c_lo/c_hi: 허용하는 지면 높이(센서 좌표 z절편) 범위, a_lim: 허용하는 경사(|a|,|b|) 상한. 벗어난 가설은 버린다.
static Plane fitGround(const std::vector<std::array<float, 3>>& pts, const Plane& prev, double thr, std::mt19937& rng,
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

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage: replay <lidar_dir> <out_dir> [ego=ego.csv] [key=value ...]\n"; return 2; }
    const std::string dir = argv[1], out = argv[2];
    std::map<std::string, double> kv;
    std::string ego_path, poses_path, map_path;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        const auto p = a.find('=');
        if (p == std::string::npos) continue;
        const std::string key = a.substr(0, p), val = a.substr(p + 1);
        if (key == "ego") ego_path = val;
        else if (key == "poses") poses_path = val;
        else if (key == "map_out") map_path = val;
        else kv[key] = std::atof(val.c_str());
    }
    auto P = [&](const char* k, double d) { auto it = kv.find(k); return it == kv.end() ? d : it->second; };
    const uint64_t max_scans = static_cast<uint64_t>(P("max_scans", 0)), skip_scans = static_cast<uint64_t>(P("skip_scans", 0));
    const double sensor_h = P("sensor_h", 0.43), x_max = P("x_max", 30.0), y_half = P("y_half", 3.0);
    const double z_min = -sensor_h + P("ground_margin", 0.15), z_max = P("z_max", 2.0);
    const double eps = P("eps", 0.5), d_safe = P("d_safe", 1.0);
    const int min_pts = static_cast<int>(P("min_pts", 8));
    const long long dump_at = static_cast<long long>(P("dump_at", -1));  // 기록한 스캔 순번(0부터)의 원본 점을 dump_scan.csv로 저장
    const int d_min_pts = static_cast<int>(P("d_min_pts", 10));
    const double corr_half = P("corr_half", 0.8);        // 전방 통로 반폭 [m] (로봇 폭 + 여유)
    const double v_move = P("v_move", 0.5);              // 절대 속력이 이 값을 넘으면 이동 물체
    const int move_age = static_cast<int>(P("move_age", 10));  // 이동 판정에 필요한 최소 추적 횟수
    Ego ego;
    if (!ego_path.empty() && !ego.load(ego_path)) { std::cerr << "cannot read ego file " << ego_path << "\n"; return 1; }
    std::cerr << (ego.ok() ? "ego speed: loaded " + std::to_string(ego.t.size()) + " rows\n"
                           : std::string("ego speed: none (모든 물체를 이동으로 처리)\n"));
    const uint8_t bad_flags = static_cast<uint8_t>(sdk::ScanPointFlag::Ground) | static_cast<uint8_t>(sdk::ScanPointFlag::Noise) |
                              static_cast<uint8_t>(sdk::ScanPointFlag::Dirt) | static_cast<uint8_t>(sdk::ScanPointFlag::ClutterOrRain);

    // 누적 지도: 로봇 위치로 점을 월드 좌표에 모아 2D 격자(셀당 점 수, 최대 높이)로 저장
    PoseTrack poses;
    if (!poses_path.empty() && !poses.load(poses_path)) { std::cerr << "cannot read poses file " << poses_path << "\n"; return 1; }
    const double map_cell = P("map_cell", 0.25), map_range = P("map_range", 25.0);
    const double map_zmin = P("map_zmin", 0.2), map_zmax = P("map_zmax", 2.5);  // 지면 평면 위 높이 범위 [m]
    const double h_min = P("ground_margin", 0.15), h_max = P("h_max", 2.0);        // ROI: 지면 평면 위 높이 범위 [m]
    const double gnd_band = P("gnd_band", 0.3);       // 직전 평면 위아래 후보 점 범위 [m]
    const double gnd_alpha = P("gnd_alpha", 0.3);     // 평면 갱신 속도 (작을수록 부드러움)
    const double gnd_c_tol = P("gnd_c_tol", 0.12);    // 지면 높이가 장착 높이에서 벗어날 수 있는 한계 [m]
    const double gnd_a_lim = P("gnd_a_lim", 0.25);    // 경사 상한 (tan) ~14도
    Plane gp; gp.c = -sensor_h;                                                   // 처음엔 평평한 지면 가정
    bool gp_ok = false; int gp_inl = 0;
    std::mt19937 rng(12345);
    const size_t map_step = static_cast<size_t>(std::max(1.0, P("map_step", 1)));
    std::unordered_map<int64_t, Cell> grid;

    std::filesystem::create_directories(out);
    std::ofstream fs(out + "/scans.csv"), ft(out + "/tracks.csv");
    if (!fs || !ft) { std::cerr << "cannot open outputs in " << out << "\n"; return 1; }
    fs << "scan,host_ns,t_s,dt_s,n_pts_all,n_pts_roi,n_clusters,n_tracks,n_moving,min_ttc_rel_s,min_ttc_dyn_s,ego_vx,ego_vy,ego_w,d_fwd_m,n_corr,gnd_a,gnd_b,gnd_c,gnd_inl,gnd_ok\n";
    ft << "scan,host_ns,t_s,track_id,age,x_m,y_m,vx_rel,vy_rel,vx_abs,vy_abs,speed_abs,moving,front_x_m,ttc_rel_s,ttc_dyn_s\n";

    sdk::ScalaSocketEthernet sock(sdk::PointCloudType::Scala2Double);
    Tracker tracker(P("meas_std", 0.30), P("accel_std", 1.5));
    uint64_t scans = 0, emitted = 0;
    int64_t t0_ns = -1, prev_host_ns = -1;
    int64_t prev_sensor_us = -1;
    bool stop = false;

    for (int fi = 0; !stop; ++fi) {
        char name[32];
        std::snprintf(name, sizeof name, "/udp_%03d.bin", fi);
        FILE* f = std::fopen((dir + name).c_str(), "rb");
        if (!f) { if (fi == 0) { std::cerr << "no udp_000.bin in " << dir << "\n"; return 1; } break; }
        std::cerr << "reading " << dir << name << "\n";
        {   // 파일 맨 앞의 매직 헤더 "RAWLOG1\n"(8바이트)가 있으면 건너뛴다. 없으면 처음으로 되돌린다.
            char magic[8];
            if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "RAWLOG1\n", 8) != 0) std::fseek(f, 0, SEEK_SET);
        }
        std::vector<sdk::byte_t> buf;
        while (!stop) {
            int64_t ns; uint32_t len;
            if (std::fread(&ns, 8, 1, f) != 1 || std::fread(&len, 4, 1, f) != 1) break;
            if (len == 0 || len > 65535) { std::cerr << "bad record length " << len << "\n"; break; }
            buf.resize(len);
            if (std::fread(buf.data(), 1, len, f) != len) break;
            sock.addByteStream(std::make_shared<const std::vector<sdk::byte_t>>(buf));
            while (auto pkg = sock.getNewestCompleteScalaPackage(true)) {
                if (++scans <= skip_scans) continue;
                if (t0_ns < 0) t0_ns = ns;
                const double dt_host = prev_host_ns < 0 ? 0.0 : (ns - prev_host_ns) * 1e-9;
                const double dt_sens = prev_sensor_us < 0 ? 0.0 : (static_cast<int64_t>(pkg->scanTime) - prev_sensor_us) * 1e-6;
                prev_host_ns = ns; prev_sensor_us = static_cast<int64_t>(pkg->scanTime);
                // 센서 시계가 호스트 시계와 어긋나지 않을 때만 센서 dt 사용, 아니면 호스트 dt
                const double dt = (dt_sens > 0.005 && dt_sens < 0.2 && std::fabs(dt_sens - dt_host) < 0.05) ? dt_sens : dt_host;

                // 지면 평면 추정: 직전 평면 근처(band) 점만 후보로 -> 오르막을 따라간다. 부드럽게 갱신(EMA).
                {
                    std::vector<std::array<float, 3>> cand;
                    for (const auto& p : pkg->points) {
                        if (!(p.distance > 0.0f)) continue;
                        const auto c = sdk::getCartesianPoint(p);
                        if (c.x < 1.0f || c.x > 9.0f || std::fabs(c.y) > 2.5f) continue;
                        if (std::fabs(c.z - gp.at(c.x, c.y)) > gnd_band) continue;
                        cand.push_back({c.x, c.y, c.z});
                    }
                    if (cand.size() > 3000) {   // 계산량 제한: 무작위 부분집합
                        std::shuffle(cand.begin(), cand.end(), rng);
                        cand.resize(3000);
                    }
                    const Plane f = fitGround(cand, gp, 0.06, rng, -sensor_h - gnd_c_tol, -sensor_h + gnd_c_tol, gnd_a_lim);
                    gp_ok = f.ok; gp_inl = f.inliers;
                    if (f.ok) { gp.a += gnd_alpha * (f.a - gp.a); gp.b += gnd_alpha * (f.b - gp.b); gp.c += gnd_alpha * (f.c - gp.c); }
                }
                if (dump_at >= 0 && static_cast<long long>(emitted) == dump_at) {   // 이 스캔의 원본 점 전부 저장
                    std::ofstream fd(out + "/dump_scan.csv");
                    fd << "host_ns,x,y,z,distance,layer,echo,flag\n";
                    for (const auto& p : pkg->points) {
                        const auto c = sdk::getCartesianPoint(p);
                        fd << ns << ',' << c.x << ',' << c.y << ',' << c.z << ',' << p.distance << ',' << int(p.layer) << ','
                           << int(p.echo) << ',' << int(p.scanPointflag) << '\n';
                    }
                }
                if (!map_path.empty() && poses.ok() && (emitted % map_step) == 0) {
                    double px, py, pyaw;
                    if (poses.at(ns * 1e-9, px, py, pyaw)) {
                        const double c = std::cos(pyaw), s = std::sin(pyaw);
                        for (const auto& p : pkg->points) {
                            if (!(p.distance > 0.0f) || p.distance > map_range) continue;
                            const auto q = sdk::getCartesianPoint(p);
                            const double qh = q.z - gp.at(q.x, q.y);        // 지면 평면 위 높이
                            if (qh < map_zmin || qh > map_zmax) continue;
                            const double wx = px + c * q.x - s * q.y, wy = py + s * q.x + c * q.y;
                            const int cxi = static_cast<int>(std::floor(wx / map_cell)), cyi = static_cast<int>(std::floor(wy / map_cell));
                            Cell& cell = grid[(static_cast<int64_t>(cxi) << 32) ^ static_cast<uint32_t>(cyi)];
                            if (cell.n == 0) { cell.cx = cxi; cell.cy = cyi; }
                            ++cell.n;
                            cell.zmax = std::max(cell.zmax, q.z);
                        }
                    }
                }
                std::vector<Vec2> pts;
                for (const auto& p : pkg->points) {
                    if (p.scanPointflag & bad_flags) continue;
                    if (!(p.distance > 0.0f)) continue;
                    const auto c = sdk::getCartesianPoint(p);
                    if (c.x < 0.5f || c.x > x_max || std::fabs(c.y) > y_half) continue;
                    const double hgt = c.z - gp.at(c.x, c.y);            // 지면 평면 위 높이
                    if (hgt < h_min || hgt > h_max) continue;
                    pts.push_back({c.x, c.y});
                }
                const auto clusters = euclideanCluster(pts, eps, min_pts);
                tracker.step(clusters, dt);

                // 전방 통로(|y| < corr_half) 안에서 가장 가까운 물체까지의 거리: 5% 분위수(튀는 점에 강건)
                double d_fwd = -1.0;
                size_t n_corr = 0;
                {
                    std::vector<double> xs;
                    for (const auto& q : pts) if (std::fabs(q.y) < corr_half && q.x >= 1.0) xs.push_back(q.x);  // 1 m 안쪽은 로봇 몸체 근처라 제외
                    n_corr = xs.size();
                    std::sort(xs.begin(), xs.end());
                    // 0.5 m 구간에 점이 d_min_pts개 이상 모인 가장 가까운 곳 = 장애물 (흩어진 잡음점 무시)
                    for (size_t i = 0, j = 0; i < xs.size(); ++i) {
                        if (j < i) j = i;
                        while (j < xs.size() && xs[j] <= xs[i] + 0.5) ++j;
                        if (j - i >= static_cast<size_t>(d_min_pts)) { d_fwd = xs[i]; break; }
                    }
                }

                const double t = (ns - t0_ns) * 1e-9;
                const EgoSample e = ego.at(ns * 1e-9);
                double min_ttc_rel = kInf, min_ttc_dyn = kInf;
                size_t n_conf = 0, n_moving = 0;
                auto neg = [](double v) { return std::isinf(v) ? -1.0 : v; };  // 해당 없음은 -1
                for (const auto& tr : tracker.tracks()) {
                    if (!tracker.confirmed(tr)) continue;
                    ++n_conf;
                    const Vec2 p = tr.kf.pos(), v = tr.kf.vel();
                    // 절대 속도 = 상대 속도 + 로봇 속도 + 회전 보정 (정지 물체는 로봇 좌표계에서 -v_ego - w x p 로 보인다)
                    const double vax = v.x + e.vx - e.w * p.y, vay = v.y + e.vy + e.w * p.x;
                    const double sp = std::hypot(vax, vay);
                    const bool moving = !ego.ok() || (tr.age >= move_age && sp > v_move);
                    n_moving += moving;
                    const double ttc_rel = computeTtc(p, v, {0, 0}, d_safe);   // 중심점 기준, 정지 물체 포함
                    // 이동 물체만, 가장 가까운 점 기준 종방향 접근 시간
                    const double ttc_dyn = (moving && v.x < -0.1 && tr.front_x > d_safe) ? (tr.front_x - d_safe) / (-v.x) : kInf;
                    min_ttc_rel = std::min(min_ttc_rel, ttc_rel);
                    min_ttc_dyn = std::min(min_ttc_dyn, ttc_dyn);
                    ft << pkg->scanNumber << ',' << ns << ',' << t << ',' << tr.id << ',' << tr.age << ',' << p.x << ',' << p.y
                       << ',' << v.x << ',' << v.y << ',' << vax << ',' << vay << ',' << sp << ',' << moving << ',' << tr.front_x
                       << ',' << neg(ttc_rel) << ',' << neg(ttc_dyn) << '\n';
                }
                fs << pkg->scanNumber << ',' << ns << ',' << t << ',' << dt << ',' << pkg->points.size() << ',' << pts.size()
                   << ',' << clusters.size() << ',' << n_conf << ',' << n_moving << ',' << neg(min_ttc_rel) << ','
                   << neg(min_ttc_dyn) << ',' << e.vx << ',' << e.vy << ',' << e.w << ',' << d_fwd << ',' << n_corr << ',' << gp.a << ',' << gp.b << ',' << gp.c << ',' << gp_inl << ',' << gp_ok << '\n';
                if (++emitted % 2000 == 0) std::cerr << "  scans " << emitted << "  t=" << t << "s\n";
                if (max_scans && emitted >= max_scans) { stop = true; break; }
            }
        }
        std::fclose(f);
    }
    if (!map_path.empty()) {
        std::ofstream fm(map_path);
        fm << "x_m,y_m,count,zmax_m\n";
        for (const auto& it : grid)
            fm << (it.second.cx + 0.5) * map_cell << ',' << (it.second.cy + 0.5) * map_cell << ',' << it.second.n << ',' << it.second.zmax << '\n';
        std::cerr << "map cells: " << grid.size() << " -> " << map_path << "\n";
    }
    std::cerr << "decoded scans: " << scans << ", written: " << emitted << "\n";
    return 0;
}
