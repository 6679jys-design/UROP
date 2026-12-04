// SCALA Gen2 포인트클라우드 수신 -> 통로 필터 -> 클러스터링 -> 칼만 추적 -> 종류 판정 + 지연 보상 MPC -> 속도 지령 (TTC 는 로그용)
// 종류는 폭과 절대속도로만 판정한다. 통로 폭이 1.6 m 라 비스듬히 걸친 차량은 좁게 보여 '사람'이 될 수 있다.
// 속도 지령은 화면/CSV 로만 나가고 로봇에는 보내지 않는다. 로봇 속도 입력이 없으므로 지령을 따른다고 가정한 추정값을 쓴다
// -> 수동 주행처럼 로봇이 지령대로 움직이지 않으면 장애물의 절대속도가 틀린다.
// 인자는 SDK 예제와 동일: [패킷수] [호스트포트] [호스트IP] [센서포트] [센서IP] [Unicast|멀티캐스트IP] [타입]
//
// 가정(실차 확인 필요):
//  - SDK의 ScalaPoint는 센서 좌표계. x=전방, y=좌측, z=상방 으로 가정 (getCartesianPoint 정의 기준).
//  - 마운트 각도/위치(mountYaw/Pitch/Roll/Position)는 아직 적용하지 않음 -> 센서 좌표계 = 로봇 좌표계로 간주.
//  - 아래 ROI/클러스터/속도 파라미터는 임의의 시작값.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>
#include <vector>

#include <scala_decoder_sdk/scala_decoder_parsing_sdk.h>
#include <scala_decoder_sdk/scala_point_conversion_sdk.h>
#include <scala_decoder_sdk/scala_socket_ethernet_sdk.h>

#include "alley/cluster.hpp"
#include "alley/kalman.hpp"
#include "alley/mpc.hpp"
#include "alley/tracker.hpp"
#include "alley/ttc.hpp"

using namespace alley;
namespace sdk = scala_decoder_sdk;

int main(int argc, char** argv) {
    auto args = sdk::parsePositionalArgs(argc, argv);
    if (!args) { std::cerr << "ERROR: Failed to parse arguments\n"; return EXIT_FAILURE; }
    sdk::summarizePositionalArgs(*args, &std::cout);

    // ---- 파라미터 (임의 시작값) ----
    const double roi_len = 30.0;       // 전방 탐지 길이 [m]  (추후 roiLength()로 가변화)
    const double roi_half_w = 0.8;     // 전방 통로 반폭 [m] (벽을 장애물로 보지 않도록)
    const double z_min = -0.2, z_max = 2.0;  // 높이 범위 [m] (지면 제거 보조)
    const double d_safe = 1.0;
    const uint8_t bad_flags = static_cast<uint8_t>(sdk::ScanPointFlag::Ground) |
                              static_cast<uint8_t>(sdk::ScanPointFlag::Noise) |
                              static_cast<uint8_t>(sdk::ScanPointFlag::Dirt) |
                              static_cast<uint8_t>(sdk::ScanPointFlag::ClutterOrRain);

    // ---- 로그 파일: logs\alley_YYYYmmdd_HHMMSS.csv (실행한 폴더 기준) ----
    std::ofstream log;
    uint64_t log_scans = 0;
    {
        std::filesystem::create_directories("logs");
        const std::time_t now = std::time(nullptr);
        char stamp[32];
        std::strftime(stamp, sizeof stamp, "%Y%m%d_%H%M%S", std::localtime(&now));
        const std::string path = std::string("logs/alley_") + stamp + ".csv";
        log.open(path);
        if (log) {
            log << "scan,scan_time_us,dt_s,n_pts,n_clusters,track_id,x_m,y_m,vx_mps,vy_mps,speed_mps,ttc_s,min_ttc_s,v_cmd_mps,v_ego_est_mps,obs_d_m,obs_class,obs_width_m,v_limit_mps\n";
            std::cout << "Logging to " << path << "\n";
        } else {
            std::cerr << "WARNING: cannot open log file " << path << "\n";
        }
    }

    MpcParams mpc_params;              // 값은 alley/mpc.hpp 의 시작값
    mpc_params.d_safe = d_safe;
    PolicyMpcSpeedController ctrl(mpc_params);   // 종류별 안전거리/속도 상한은 mpc.hpp 의 policyFor()
    CommandedEgoModel ego(mpc_params);
    Tracker tracker;
    uint64_t prev_time_us = 0;

    try {
        sdk::ScalaSocketEthernet sock(args->type);
        std::string mc;
        if (args->ipMulticast != "Unicast" && args->ipMulticast != "unicast") mc = args->ipMulticast;

        std::thread th(&sdk::ScalaSocketEthernet::listenOnPort, &sock, args->portHost, args->ipHost,
                       static_cast<uint64_t>(args->numPacketsToRead), nullptr, mc);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (!sock.isRunning())
            std::cerr << "ERROR: listenOnPort not running. Check IP settings, or packet count (0 = unlimited)\n";

        while (sock.isRunning()) {
            auto pkg = sock.getNewestCompleteScalaPackage(true);
            if (!pkg) { std::this_thread::sleep_for(std::chrono::milliseconds(5)); continue; }

            const double dt = prev_time_us ? (pkg->scanTime - prev_time_us) * 1e-6 : 0.0;
            prev_time_us = pkg->scanTime;

            // 1) ROI 필터
            std::vector<Vec2> pts;
            for (const auto& p : pkg->points) {
                if (p.scanPointflag & bad_flags) continue;
                const auto c = sdk::getCartesianPoint(p);
                if (c.x < 0.5f || c.x > roi_len || std::fabs(c.y) > roi_half_w) continue;
                if (c.z < z_min || c.z > z_max) continue;
                pts.push_back({c.x, c.y});
            }
            // 2) 클러스터링
            const auto clusters = euclideanCluster(pts, 0.5, 8);

            // 3) 추적 (tracker.hpp)
            tracker.step(clusters, dt);
            const auto& tracks = tracker.tracks();

            // 4) 가장 가까운 확정 트랙(age >= 3) -> MPC 속도 지령. TTC 는 비교용으로 계속 기록
            const double step_dt = (dt > 0 && dt < 1.0) ? std::min(dt, 0.2) : 0.0;
            double min_ttc = kInf;
            MpcObstacle nearest;
            bool has_obs = false;
            struct Row { int id; Vec2 p, v; double ttc; };
            std::vector<Row> rows;
            for (const auto& t : tracks) {
                if (t.age < 3) continue;
                const double ttc = computeTtc(t.kf.pos(), t.kf.vel(), {0, 0}, d_safe);
                min_ttc = std::min(min_ttc, ttc);
                rows.push_back({t.id, t.kf.pos(), t.kf.vel(), ttc});
                // 앞면 거리. 이번 스캔에 놓친 트랙은 마지막 앞면에서 추정 속도만큼 옮긴다
                const double d = t.front_x + t.kf.vel().x * t.misses * step_dt;
                if (!has_obs || d < nearest.d) { nearest = {d, t.kf.vel().x, t.kf.varX(), t.width}; has_obs = true; }
            }
            const double v_ego = ego.speed();
            ctrl.elapsed(step_dt);   // 직전 지령이 유지된 시간
            const double v_cmd = ctrl.step(has_obs ? &nearest : nullptr, v_ego, step_dt);
            ego.step(v_cmd, step_dt);

            // 5) CSV 로깅: 스캔마다 확정 트랙별 1행 (트랙이 없으면 track_id=-1 한 행으로 시간축 유지)
            if (log) {
                auto num = [](double v) { return std::isinf(v) ? std::string("inf") : std::to_string(v); };
                if (rows.empty()) rows.push_back({-1, {0, 0}, {0, 0}, kInf});
                for (const auto& r : rows) {
                    log << pkg->scanNumber << ',' << pkg->scanTime << ',' << dt << ',' << pts.size() << ','
                        << clusters.size() << ',' << r.id << ',' << r.p.x << ',' << r.p.y << ',' << r.v.x << ','
                        << r.v.y << ',' << std::hypot(r.v.x, r.v.y) << ',' << num(r.ttc) << ',' << num(min_ttc)
                        << ',' << v_cmd << ',' << v_ego << ',' << (has_obs ? nearest.d : -1.0)
                        << ',' << className(ctrl.obstacleClass()) << ',' << (has_obs ? nearest.width : -1.0)
                        << ',' << ctrl.speedLimit() << '\n';
                }
                if (++log_scans % 50 == 0) log.flush();
            }

            std::printf("scan %u  pts=%zu clusters=%zu tracks=%zu  minTTC=%s%.2f  v_cmd=%.2f m/s\n",
                        pkg->scanNumber, pts.size(), clusters.size(), tracks.size(),
                        std::isinf(min_ttc) ? "inf" : "", std::isinf(min_ttc) ? 0.0 : min_ttc, v_cmd);
        }
        sock.stopListening(0.5);
        if (th.joinable()) th.join();
    } catch (const std::runtime_error& e) {
        std::cerr << e.what() << "\n";
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
