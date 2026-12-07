// SCALA Gen2 -> 전방 통로 클러스터 -> Python(rt_live.py)으로 UDP 전달. 추적/융합/제어는 Python 이 한다.
//
// 실시간: lidar_bridge [SDK 위치 인자: 패킷수 호스트포트 호스트IP 센서포트 센서IP 멀티캐스트IP 타입] [out=127.0.0.1:47001]
//   (라이다를 받는 프로그램은 하나만 실행할 것. 기록 프로그램과 동시에 돌리면 데이터그램이 나뉘어 스캔이 깨진다.)
// 로그 재생: lidar_bridge replay <lidar_dir> <clusters.csv>
// 공통 선택 인자: sensor_h=0.43 x_min=0.5 x_max=30 y_half=0.8
//   scan=127.0.0.1:47002  (선택) 전체 스캔도 보낸다: 위치 추정(지도 매칭)·단기 경로 계획용. 없으면 예전과 똑같이 동작.
//                         재생 모드에서는 scan=<파일.bin> 이면 같은 내용을 파일에 쓴다 (레코드 = uint32 길이 + 데이터).
//   scan_range=40 scan_voxel=0.1   전체 스캔의 최대 거리 [m], 2D 격자 크기 [m]
//
// UDP 한 개 = 스캔 한 개: 첫 줄 "L <host_ns> <gnd_ok>", 다음 줄부터 "front_x y_center width n_points"
// 전체 스캔 UDP 한 개 = 스캔 한 개 (바이너리, little-endian):
//   "S2"(2) gnd_ok(u8) 0(u8) host_ns(i64) n(u32) 다음 n 개 × [x_cm(i16) y_cm(i16) h_cm(i16)]
//   센서 좌표(x 앞, y 왼쪽), h = 추정 지면 평면 위 높이. 지면 위 0.15~2.0 m, Ground/Noise/Dirt/Clutter 표시 점 제외,
//   scan_voxel 격자마다 한 점 (가장 낮은 점). 최대 10,000 점(넘으면 고르게 줄임) → 한 데이터그램 60 kB 이하.
#ifndef NOMINMAX
#define NOMINMAX            // windows.h 의 min/max 매크로가 std::min/max 를 깨뜨리지 않도록
#endif
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <scala_decoder_sdk/scala_decoder_parsing_sdk.h>
#include <scala_decoder_sdk/scala_point_conversion_sdk.h>
#include <scala_decoder_sdk/scala_socket_ethernet_sdk.h>

#include "alley/cluster.hpp"
#include "alley/ground.hpp"

using namespace alley;
namespace sdk = scala_decoder_sdk;

namespace {

struct Params {
    double sensor_h = 0.43, x_min = 0.5, x_max = 30.0, y_half = 0.8, scan_range = 40.0, scan_voxel = 0.1;
    double hilo_dist = 0.0;      // 0 이하: 전체 사용(기존). >0: distance < hilo_dist 는 HI 만, >= hilo_dist 는 LO(또는 HI+LO)
    bool hilo_far_lo = true;     // true: 원거리 LO 만, false: 원거리 HI+LO 둘 다
};

struct ScanPt { int16_t x, y, h; };

// 스캔 하나 -> 지면 평면 갱신 -> 통로 안(지면 위 0.15~2.0 m) 점 -> 클러스터 (replay_main.cpp 와 같은 값)
class Extractor {
public:
    explicit Extractor(Params p) : p_(p) { gp_.c = -p.sensor_h; }

    void setHiLo(double dist, bool far_lo) {
        p_.hilo_dist = dist > 0.0 ? dist : 0.0;
        p_.hilo_far_lo = far_lo;
    }

    template <class Pt>
    bool passHiLo(const Pt& q) const {
        if (p_.hilo_dist <= 0.0) return true;
        const bool is_hi = (q.scanPointflag & static_cast<uint8_t>(sdk::ScanPointFlag::HighThreshold)) != 0;
        if (q.distance < p_.hilo_dist) return is_hi;
        return p_.hilo_far_lo ? !is_hi : true;
    }

    template <class Pkg>
    std::vector<Cluster> run(const Pkg& pkg) {
        std::vector<std::array<float, 3>> cand;
        for (const auto& q : pkg.points) {
            if (!(q.distance > 0.0f)) continue;
            const auto c = sdk::getCartesianPoint(q);
            if (c.x < 1.0f || c.x > 9.0f || std::fabs(c.y) > 2.5f) continue;
            if (std::fabs(c.z - gp_.at(c.x, c.y)) > 0.3) continue;
            cand.push_back({c.x, c.y, c.z});
        }
        if (cand.size() > 3000) { std::shuffle(cand.begin(), cand.end(), rng_); cand.resize(3000); }
        const Plane f = fitGround(cand, gp_, 0.06, rng_, -p_.sensor_h - 0.12, -p_.sensor_h + 0.12, 0.25);
        ok_ = f.ok;
        if (f.ok) { gp_.a += 0.3 * (f.a - gp_.a); gp_.b += 0.3 * (f.b - gp_.b); gp_.c += 0.3 * (f.c - gp_.c); }

        const uint8_t bad = static_cast<uint8_t>(sdk::ScanPointFlag::Ground) | static_cast<uint8_t>(sdk::ScanPointFlag::Noise) |
                            static_cast<uint8_t>(sdk::ScanPointFlag::Dirt) | static_cast<uint8_t>(sdk::ScanPointFlag::ClutterOrRain);
        std::vector<Vec2> pts;
        for (const auto& q : pkg.points) {
            if ((q.scanPointflag & bad) || !(q.distance > 0.0f)) continue;
            if (!passHiLo(q)) continue;
            const auto c = sdk::getCartesianPoint(q);
            if (c.x < p_.x_min || c.x > p_.x_max || std::fabs(c.y) > p_.y_half) continue;
            const double h = c.z - gp_.at(c.x, c.y);
            if (h < 0.15 || h > 2.0) continue;
            pts.push_back({c.x, c.y});
        }
        return euclideanCluster(pts, 0.5, 8);
    }

    // run() 직후에 부른다: 같은 지면 평면으로 전체 스캔(지면 위 0.15~2.0 m)을 2D 격자로 줄여 돌려준다
    template <class Pkg>
    std::vector<ScanPt> scan(const Pkg& pkg) const {
        const uint8_t bad = static_cast<uint8_t>(sdk::ScanPointFlag::Ground) | static_cast<uint8_t>(sdk::ScanPointFlag::Noise) |
                            static_cast<uint8_t>(sdk::ScanPointFlag::Dirt) | static_cast<uint8_t>(sdk::ScanPointFlag::ClutterOrRain);
        std::unordered_map<int64_t, ScanPt> cell;
        const double r2 = p_.scan_range * p_.scan_range, v = p_.scan_voxel;
        for (const auto& q : pkg.points) {
            if ((q.scanPointflag & bad) || !(q.distance > 0.0f)) continue;
            if (!passHiLo(q)) continue;
            const auto c = sdk::getCartesianPoint(q);
            if (c.x * c.x + c.y * c.y > r2) continue;
            const double h = c.z - gp_.at(c.x, c.y);
            if (h < 0.15 || h > 2.0) continue;
            const int64_t k = (static_cast<int64_t>(std::floor(c.x / v)) << 32) ^ static_cast<uint32_t>(std::floor(c.y / v));
            const ScanPt sp{static_cast<int16_t>(std::lround(c.x * 100)), static_cast<int16_t>(std::lround(c.y * 100)),
                            static_cast<int16_t>(std::lround(h * 100))};
            auto it = cell.find(k);
            if (it == cell.end()) cell.emplace(k, sp);
            else if (sp.h < it->second.h) it->second = sp;
        }
        std::vector<ScanPt> out;
        out.reserve(cell.size());
        for (const auto& kv : cell) out.push_back(kv.second);
        if (out.size() > 10000) {                       // 고르게 줄인다 (한 데이터그램 크기 제한)
            std::vector<ScanPt> sub;
            const double step = static_cast<double>(out.size()) / 10000.0;
            for (double i = 0; i < out.size() && sub.size() < 10000; i += step) sub.push_back(out[static_cast<size_t>(i)]);
            out.swap(sub);
        }
        return out;
    }

    bool groundOk() const { return ok_; }

private:
    Params p_;
    Plane gp_;
    bool ok_{false};
    std::mt19937 rng_{12345};
};

std::string packScan(int64_t ns, bool ok, const std::vector<ScanPt>& pts) {
    std::string b(16 + pts.size() * 6, '\0');
    b[0] = 'S'; b[1] = '2'; b[2] = static_cast<char>(ok ? 1 : 0); b[3] = 0;
    std::memcpy(&b[4], &ns, 8);
    const uint32_t n = static_cast<uint32_t>(pts.size());
    std::memcpy(&b[12], &n, 4);
    for (size_t i = 0; i < pts.size(); ++i) std::memcpy(&b[16 + i * 6], &pts[i], 6);   // ScanPt = int16 x3, 패딩 없음
    return b;
}

int64_t hostNs() {   // Python time.time_ns() 와 같은 기준 (UTC epoch)
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

int replayLog(const std::string& dir, const std::string& out, const Params& prm, const std::string& scan_out) {
    std::ofstream fo(out);
    if (!fo) { std::cerr << "cannot write " << out << "\n"; return 1; }
    std::ofstream fs;
    if (!scan_out.empty()) {
        fs.open(scan_out, std::ios::binary);
        if (!fs) { std::cerr << "cannot write " << scan_out << "\n"; return 1; }
    }
    fo << "host_ns,gnd_ok,front_x,y,width,n\n";
    sdk::ScalaSocketEthernet sock(sdk::PointCloudType::Scala2Double);
    Extractor ex(prm);
    size_t scans = 0;
    for (int fi = 0;; ++fi) {
        char name[32];
        std::snprintf(name, sizeof name, "/udp_%03d.bin", fi);
        std::ifstream f(dir + name, std::ios::binary);
        if (!f) { if (fi == 0) { std::cerr << "no udp_000.bin in " << dir << "\n"; return 1; } break; }
        char magic[8];
        if (!f.read(magic, 8) || std::memcmp(magic, "RAWLOG1\n", 8) != 0) { f.clear(); f.seekg(0); }
        std::vector<sdk::byte_t> buf;
        while (true) {
            int64_t ns; uint32_t len;
            if (!f.read(reinterpret_cast<char*>(&ns), 8) || !f.read(reinterpret_cast<char*>(&len), 4)) break;
            if (len == 0 || len > 65535) break;
            buf.resize(len);
            if (!f.read(reinterpret_cast<char*>(buf.data()), len)) break;
            sock.addByteStream(std::make_shared<const std::vector<sdk::byte_t>>(buf));
            while (auto pkg = sock.getNewestCompleteScalaPackage(true)) {
                const auto cl = ex.run(*pkg);
                ++scans;
                if (fs) {
                    const std::string d = packScan(ns, ex.groundOk(), ex.scan(*pkg));
                    const uint32_t len = static_cast<uint32_t>(d.size());
                    fs.write(reinterpret_cast<const char*>(&len), 4);
                    fs.write(d.data(), len);
                }
                if (cl.empty()) fo << ns << ',' << ex.groundOk() << ",,,,0\n";   // 물체가 없는 스캔도 시각을 남긴다
                for (const auto& c : cl)
                    fo << ns << ',' << ex.groundOk() << ',' << c.min_x << ',' << c.centroid.y << ',' << (c.max_y - c.min_y) << ',' << c.count << '\n';
            }
        }
    }
    std::cerr << "scans: " << scans << " -> " << out << "\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    Params prm;
    std::string dest = "127.0.0.1:47001", scan_dest, ctrl_bind = "127.0.0.1:47003";
    std::vector<char*> positional{argv[0]};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto eq = a.find('=');
        if (eq == std::string::npos) { positional.push_back(argv[i]); continue; }
        const std::string k = a.substr(0, eq), v = a.substr(eq + 1);
        if (k == "out") dest = v;
        else if (k == "sensor_h") prm.sensor_h = std::stod(v);
        else if (k == "x_min") prm.x_min = std::stod(v);
        else if (k == "x_max") prm.x_max = std::stod(v);
        else if (k == "y_half") prm.y_half = std::stod(v);
        else if (k == "scan") scan_dest = v;
        else if (k == "scan_range") prm.scan_range = std::stod(v);
        else if (k == "scan_voxel") prm.scan_voxel = std::stod(v);
        else if (k == "hilo_dist") prm.hilo_dist = std::stod(v);
        else if (k == "hilo_far") prm.hilo_far_lo = (v != "both");
        else if (k == "ctrl") ctrl_bind = v;
        else { std::cerr << "unknown option " << k << "\n"; return 2; }
    }
    if (positional.size() >= 2 && std::string(positional[1]) == "replay") {
        if (positional.size() != 4) { std::cerr << "usage: lidar_bridge replay <lidar_dir> <clusters.csv> [scan=<scans.bin>]\n"; return 2; }
        return replayLog(positional[2], positional[3], prm, scan_dest);
    }

    auto args = sdk::parsePositionalArgs(static_cast<int>(positional.size()), positional.data());
    if (!args) { std::cerr << "ERROR: Failed to parse arguments\n"; return 1; }
    sdk::summarizePositionalArgs(*args, &std::cout);

    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) { std::cerr << "WSAStartup failed\n"; return 1; }
    const auto colon = dest.rfind(':');
    sockaddr_in to{};
    to.sin_family = AF_INET;
    if (colon == std::string::npos || inet_pton(AF_INET, dest.substr(0, colon).c_str(), &to.sin_addr) != 1) {
        std::cerr << "bad out=host:port\n"; return 2;
    }
    to.sin_port = htons(static_cast<u_short>(std::stoi(dest.substr(colon + 1))));
    const SOCKET s = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    sockaddr_in to_scan{};
    const bool send_scan = !scan_dest.empty();
    if (send_scan) {
        const auto c2 = scan_dest.rfind(':');
        to_scan.sin_family = AF_INET;
        if (c2 == std::string::npos || inet_pton(AF_INET, scan_dest.substr(0, c2).c_str(), &to_scan.sin_addr) != 1) {
            std::cerr << "bad scan=host:port\n"; return 2;
        }
        to_scan.sin_port = htons(static_cast<u_short>(std::stoi(scan_dest.substr(c2 + 1))));
        int sb = 1 << 20;
        setsockopt(s, SOL_SOCKET, SO_SNDBUF, reinterpret_cast<const char*>(&sb), sizeof sb);
        std::cout << "full scan -> " << scan_dest << "\n";
    }
    SOCKET ctrl_s = INVALID_SOCKET;
    if (!ctrl_bind.empty() && ctrl_bind != "none") {
        const auto cc = ctrl_bind.rfind(':');
        sockaddr_in ca{};
        ca.sin_family = AF_INET;
        if (cc != std::string::npos && inet_pton(AF_INET, ctrl_bind.substr(0, cc).c_str(), &ca.sin_addr) == 1) {
            ca.sin_port = htons(static_cast<u_short>(std::stoi(ctrl_bind.substr(cc + 1))));
            ctrl_s = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
            if (bind(ctrl_s, reinterpret_cast<const sockaddr*>(&ca), sizeof ca) == 0) {
                u_long nb = 1;
                ioctlsocket(ctrl_s, FIONBIO, &nb);
                std::cout << "ctrl listen <- " << ctrl_bind << " (HILO <dist_m> <lo|both>)\n";
            } else {
                closesocket(ctrl_s);
                ctrl_s = INVALID_SOCKET;
            }
        }
    }
    std::cout << "hilo_dist=" << prm.hilo_dist << " m, far=" << (prm.hilo_far_lo ? "lo" : "both") << "\n";

    try {
        sdk::ScalaSocketEthernet sock(args->type);
        std::string mc;
        if (args->ipMulticast != "Unicast" && args->ipMulticast != "unicast") mc = args->ipMulticast;
        std::thread th(&sdk::ScalaSocketEthernet::listenOnPort, &sock, args->portHost, args->ipHost,
                       static_cast<uint64_t>(args->numPacketsToRead), nullptr, mc);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (!sock.isRunning()) std::cerr << "ERROR: listenOnPort not running. Check IP settings\n";
        Extractor ex(prm);
        size_t scans = 0;
        while (sock.isRunning()) {
            if (ctrl_s != INVALID_SOCKET) {
                char buf[256];
                while (true) {
                    const int n = recv(ctrl_s, buf, static_cast<int>(sizeof(buf) - 1), 0);
                    if (n <= 0) break;
                    buf[n] = '\0';
                    std::istringstream iss(buf);
                    std::string cmd, far_mode;
                    double dist = 0.0;
                    if (iss >> cmd && cmd == "HILO" && (iss >> dist)) {
                        if (!(iss >> far_mode)) far_mode = "lo";
                        const bool far_lo = (far_mode != "both");
                        ex.setHiLo(dist, far_lo);
                        std::printf("[ctrl] hilo_dist=%.2f m, far=%s\n", dist > 0.0 ? dist : 0.0, far_lo ? "lo" : "both");
                        std::fflush(stdout);
                    }
                }
            }
            auto pkg = sock.getNewestCompleteScalaPackage(true);
            if (!pkg) { std::this_thread::sleep_for(std::chrono::milliseconds(2)); continue; }
            const int64_t ns = hostNs();
            const auto cl = ex.run(*pkg);
            std::ostringstream m;
            m << "L " << ns << ' ' << ex.groundOk() << '\n';
            for (const auto& c : cl) m << c.min_x << ' ' << c.centroid.y << ' ' << (c.max_y - c.min_y) << ' ' << c.count << '\n';
            const std::string d = m.str();
            sendto(s, d.data(), static_cast<int>(d.size()), 0, reinterpret_cast<const sockaddr*>(&to), sizeof to);
            if (send_scan) {
                const std::string ds = packScan(ns, ex.groundOk(), ex.scan(*pkg));
                sendto(s, ds.data(), static_cast<int>(ds.size()), 0, reinterpret_cast<const sockaddr*>(&to_scan), sizeof to_scan);
            }
            if (++scans % 100 == 0) std::printf("scans %zu, clusters %zu\n", scans, cl.size());
        }
        sock.stopListening(0.5);
        if (th.joinable()) th.join();
    } catch (const std::runtime_error& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
    if (ctrl_s != INVALID_SOCKET) closesocket(ctrl_s);
    closesocket(s);
    WSACleanup();
    return 0;
}
