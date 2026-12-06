"""2차원 추적 + 시야 밖 예측 시험 (합성 측정). 사용: python test_track2d.py
각 장면을 tracker=2d 와 tracker=1d(예전) 로 같이 돌려 차이를 출력한다."""
import math

from rt_fusion import FusionSpeed, load_config


def run(core, secs, objs, seen=lambda o, t: True, x_min=0.5, half=0.8):
    """objs(t) -> [(x, y, w)] (로봇 좌표, 로봇 이동 반영 전 지면 좌표). 로봇: 지령 -> 지연 -> 1차 지연 -> 가감속 한계.
    라이다 25 Hz 만 준다(통로 폭 half, 최소 거리 x_min 밖은 측정 없음 = 실차 중계기와 같은 거름). 반환: 제어 주기 기록."""
    cfg, dt = core.cfg, 0.01
    v, s, hist, lat, cmd = 0.0, 0.0, [], [0.0] * int(round(cfg["latency"] / dt)), 0.0
    for i in range(int(round(secs / dt))):
        t = i * dt
        ns = int(round(t * 1e9)) + 1
        found = []
        for o in objs(t):
            x, y, w = o[0] - s, o[1], o[2]
            if x_min <= x and abs(y) <= half and seen(o, t):
                found.append((x, y, w, 30))
        if i % 4 == 0:
            core.on_lidar(ns, found)
        if i % 3 == 0:
            core.on_depth(ns, [])
        if i % 10 == 0:
            out = core.step(ns, v)
            cmd = out["v_cmd"]
            out.update(t_sim=t, v=v, s=s)
            hist.append(out)
        lat.append(cmd); vc = lat.pop(0)
        v += max(-cfg["d_max"], min(cfg["a_max"], (vc - v) / cfg["tau"])) * dt
        s += v * dt
    return hist


def new(**kw):
    return FusionSpeed(dict(load_config(), **kw))


def both(name, fn):
    r2, r1 = fn(new(tracker="2d")), fn(new(tracker="1d"))
    print(f"{name}: 2d {r2[1]}  |  1d {r1[1]}")
    return r2[0], r1[0]


def scene_cv():
    """정지한 로봇 앞 사람이 비스듬히 걸을 때 위치/속도 수렴."""
    c = new()
    vx, vy = -0.8, 0.3
    run(c, 3.0, lambda t: [(5.0 + vx * t, -0.5 + vy * t, 0.5)], half=3.0)
    tr = max(c.trk["lidar"].confirmed(), key=lambda tr: tr.hits)
    ex, ey = tr.x[2] - vx, tr.x[3] - vy
    print("등속 보행 추정: vx=%.2f (참 %.2f), vy=%.2f (참 %.2f)" % (tr.x[2], vx, tr.x[3], vy))
    assert abs(ex) < 0.15 and abs(ey) < 0.15


def scene_lateral_exit(c):
    """로봇 앞 2.5 m 사람이 옆으로 걸어 나감(1 m/s) -> 통로 거름 밖으로 사라짐. 비켜 간 사람 때문에 계속 서 있으면 안 된다."""
    h = run(c, 8.0, lambda t: [(2.5 + 0.5 * 6, 0.0 if t < 4 else min(3.0, (t - 4) * 1.0), 0.5)])
    after = [o for o in h if o["t_sim"] >= 6.0]
    gone = next((o["t_sim"] for o in h if o["t_sim"] > 4 and o["obs_d"] == ""), None)
    return after[-1]["v_cmd"] > 0.1, f"장애물 해제 t={gone}, 끝 지령 {after[-1]['v_cmd']:.2f}"


def scene_blind(c):
    """사람이 정지한 로봇 쪽으로 걸어와 최소 거리(0.5 m) 안, 측정이 안 되는 곳에 선다. max_coast_s(3 s) 안에서는 출발하면 안 된다."""
    walk = lambda t: [(max(0.35, 3.0 - 0.6 * t), 0.0, 0.5)]
    h = run(c, 7.5, walk)
    t_gone = (3.0 - 0.5) / 0.6
    late = [o for o in h if t_gone + 1.0 <= o["t_sim"] <= t_gone + 2.8]
    ok = all(o["v_cmd"] == 0.0 for o in late)
    return ok, "사라진 뒤 1~2.8 s 최대 지령 %.2f, 이유 %s" % (max(o["v_cmd"] for o in late), sorted({o["reason"] for o in late}))


def scene_occlusion(c):
    """2 m 앞 정지 물체(폭 0.3) 뒤 5 m 에서 사람이 옆으로 지나감(0.5 m/s). 가려진 1.5 s 동안 트랙을 유지하고 같은 번호로 다시 잡는가."""
    box = (2.0, 0.0, 0.3)
    person = lambda t: (5.0, 0.7 - 0.5 * t, 0.5)
    hidden = lambda o, t: not (o[0] > 4 and abs(o[1]) < 0.375)        # 상자 그림자 (0.15 * 5 / 2)
    ids = []

    def objs(t):
        return [box, person(t)]
    h = run(c, 3.0, objs, seen=hidden)
    for tr in c.trk["lidar"].tracks:
        if tr.ok and tr.d > 4:
            ids.append(tr.id)
    born = [tr.id for tr in c.trk["lidar"].tracks if tr.d > 4]
    ok = len(ids) == 1 and min(born) == ids[0] and c.trk["lidar"].nid <= 3
    return ok, f"5 m 트랙 번호 {born}, 만든 트랙 수 {c.trk['lidar'].nid}"


def scene_lateral_entry(c):
    """옆(y=2 m, 통로 밖)에서 1.2 m/s 로 통로로 들어오는 사람. 통로에 들어오기 전에 장애물로 잡는가 (중계기 폭을 넓힌 경우)."""
    if hasattr(c.trk["lidar"], "p"):
        c.trk["lidar"].p["track_half"] = 3.0
    h = run(c, 3.0, lambda t: [(4.0, 2.0 - 1.2 * t, 0.5)], half=3.0)
    t_in = (2.0 - 0.8 - 0.25) / 1.2
    first = next((o["t_sim"] for o in h if o["obs_d"] != ""), None)
    return first is not None and first < t_in, f"장애물로 잡은 시각 {first}, 통로 진입 {t_in:.2f}"


def scene_side_static(c):
    """통로 밖(y=1.8 m)에 서 있는 사람 (중계기 폭을 넓힌 경우). 2d 는 무시하고 지나가야 한다."""
    if hasattr(c.trk["lidar"], "p"):
        c.trk["lidar"].p["track_half"] = 3.0
    h = run(c, 10.0, lambda t: [(4.0, 1.8, 0.5)], half=3.0)
    return max(o["s"] for o in h) > 4.0, "끝 위치 %.2f m (사람 x=4)" % h[-1]["s"]


def main():
    scene_cv()
    a, b = both("옆으로 비켜 감", scene_lateral_exit); assert a
    a, b = both("근접 사각지대", scene_blind); assert a
    a, b = both("가림 뒤 다시 잡기", scene_occlusion); assert a
    a, b = both("옆에서 들어옴", scene_lateral_entry); assert a
    a, b = both("통로 밖 정지 사람", scene_side_static); assert a
    print("OK")


if __name__ == "__main__":
    main()
