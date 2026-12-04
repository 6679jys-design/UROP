"""실차 실행: lidar_bridge(UDP) + D435(pyrealsense2) -> rt_fusion -> 속도 지령, 로그.

  1) 라이다 중계기:  cpp\\build\\lidar_bridge.exe <SDK 인자...>         (라이다 수신 프로그램은 이것 하나만)
  2) 이 프로그램:    python rt_live.py logs\\run1 --ego-port 47002 --send 127.0.0.1:47003

입력 (UDP, ASCII)
  --lidar-port  47001  lidar_bridge 가 보낸다
  --ego-port    47002  "v_ego"                       상위 제어기의 오도메트리 전진 속도 [m/s]
  --refuge-port 47004  "L_forward L_back t_man width" 경로 쪽 대피 정보 (없는 대피 공간은 inf)
출력 (--send 를 줄 때만)   "host_ns v_cmd reason"      v_cmd [m/s], 음수는 후진 (기본 설정에서는 안 나온다)

안전: --send 를 쓰려면 --ego-port 가 필요하다(추정 속도로 시험하려면 --allow-estimated-ego 를 명시).
      종료할 때 0 을 보낸다. 이 프로그램은 비상정지 장치가 아니다. 사람이 E-Stop 을 들고 시험할 것.
표시: 실행 중 글자를 치고 Enter 를 누르면 그 시각이 marks.csv 에 남는다 (실제 사건 시각 기록용)."""
import argparse
import math
import queue
import socket
import sys
import threading
import time

import numpy as np

from rt_fusion import FusionSpeed, RunLogger, load_config


def udp_in(port):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
    s.bind(("127.0.0.1", port))
    s.setblocking(False)
    return s


def drain(sock):
    while sock is not None:
        try:
            yield sock.recv(65535).decode("ascii", "replace")
        except BlockingIOError:
            return


def parse_lidar(text):
    lines = text.strip().split("\n")
    head = lines[0].split()
    if len(head) != 3 or head[0] != "L":
        raise ValueError("bad lidar packet")
    found = []
    for ln in lines[1:]:
        fx, y, w, n = ln.split()
        found.append((float(fx), float(y), float(w), int(n)))
    return int(head[1]), found


def depth_thread(q, stop):
    """D435 를 직접 연다. 이미 다른 프로그램(YOLO 인지 모듈)이 카메라를 쓰면 --no-depth 로 끄고,
    그 프로그램에서 FusionSpeed.on_depth_image() 를 부르도록 합칠 것."""
    import pyrealsense2 as rs
    pipe, conf = rs.pipeline(), rs.config()
    conf.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)
    prof = pipe.start(conf)
    scale = prof.get_device().first_depth_sensor().get_depth_scale()
    k = prof.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
    intr = dict(width=k.width, height=k.height, fx=k.fx, fy=k.fy, ppx=k.ppx, ppy=k.ppy)
    try:
        while not stop.is_set():
            d = pipe.wait_for_frames(1000).get_depth_frame()
            ns = time.time_ns()
            if d:
                item = (ns, np.asanyarray(d.get_data()).astype(np.float32) * scale, intr)
                if q.full():                       # 처리가 밀리면 오래된 프레임을 버린다
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        pass
                q.put(item)
    finally:
        pipe.stop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log_dir")
    ap.add_argument("--config")
    ap.add_argument("--lidar-port", type=int, default=47001)
    ap.add_argument("--ego-port", type=int)
    ap.add_argument("--refuge-port", type=int)
    ap.add_argument("--send", help="host:port 로 속도 지령 전송 (없으면 화면과 로그에만)")
    ap.add_argument("--allow-estimated-ego", action="store_true")
    ap.add_argument("--no-depth", action="store_true")
    a = ap.parse_args()
    if a.send and not a.ego_port and not a.allow_estimated_ego:
        sys.exit("--send 에는 --ego-port 가 필요하다 (추정 속도로 시험하려면 --allow-estimated-ego)")

    cfg = load_config(a.config)
    log = RunLogger(a.log_dir, cfg, info=dict(args=vars(a), started=time.strftime("%Y-%m-%d %H:%M:%S")))
    core = FusionSpeed(cfg, log)
    lidar = udp_in(a.lidar_port)
    ego = udp_in(a.ego_port) if a.ego_port else None
    refuge = udp_in(a.refuge_port) if a.refuge_port else None
    out_sock, dest = None, None
    if a.send:
        host, port = a.send.rsplit(":", 1)
        out_sock, dest = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), (host, int(port))

    stop, frames, marks = threading.Event(), queue.Queue(maxsize=2), queue.Queue()
    cam = None
    if not a.no_depth:
        cam = threading.Thread(target=depth_thread, args=(frames, stop), daemon=True); cam.start()

    def read_marks():
        for line in sys.stdin:
            marks.put((time.time_ns(), line.strip()))
    threading.Thread(target=read_marks, daemon=True).start()

    period, next_t = 1.0 / cfg["control_hz"], time.monotonic()
    v_ego, v_ego_t, shown, bad = None, 0.0, 0.0, 0
    require_ego = bool(a.ego_port)
    print("실행 중. 종료: Ctrl+C")
    try:
        while True:
            for text in drain(lidar):
                try:
                    core.on_lidar(*parse_lidar(text))
                except ValueError:
                    bad += 1
            for text in drain(ego):
                try:
                    v = float(text.split()[0])
                    if math.isfinite(v):
                        v_ego, v_ego_t = v, time.monotonic()
                except (ValueError, IndexError):
                    bad += 1
            for text in drain(refuge):
                try:
                    L, Lb, t_man, width = (float(x) for x in text.split()[:4])
                    core.on_refuge(time.time_ns(), L, Lb, t_man, width)
                except ValueError:
                    bad += 1
            while not frames.empty():
                core.on_depth_image(*frames.get())
            while not marks.empty():
                log.mark(*marks.get())
            now = time.monotonic()
            if now >= next_t:
                next_t = max(next_t + period, now)
                fresh = v_ego if v_ego is not None and now - v_ego_t <= cfg["ego_stale_s"] else None
                o = core.step(time.time_ns(), fresh, require_ego=require_ego)
                if out_sock:
                    out_sock.sendto(f"{o['host_ns']} {o['v_cmd']:.3f} {o['reason']}".encode("ascii"), dest)
                if now - shown >= 0.5:
                    shown = now
                    d = f"{o['obs_d']:.2f}" if o["obs_d"] != "" else "-"
                    print(f"v_cmd={o['v_cmd']:+.2f} {o['reason']:9s} {o['decision']:4s} class={o['obs_class'] or '-':6s} "
                          f"d={d:>6s} src={o['obs_src'] or '-':5s} ego={o['v_ego']:.2f}({o['ego_source']}) bad={bad}"
                          + ("  [depth 끊김: 카메라 스레드 종료]" if cam is not None and not cam.is_alive() else ""))
            time.sleep(0.003)
    except KeyboardInterrupt:
        pass
    finally:
        if out_sock:
            for _ in range(3):
                out_sock.sendto(f"{time.time_ns()} 0.000 shutdown".encode("ascii"), dest)
        stop.set()
        log.close()
        print("로그:", a.log_dir)


if __name__ == "__main__":
    main()
