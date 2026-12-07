"""관심 판단(interest.py) + 콘텐츠 FSM(content_fsm.py) 시험. 합성 LiDAR 측정, 실차 속도 생성 코드(rt_fusion 2D 추적) 그대로 사용.
사용: python test_content.py"""
import math

from content_fsm import CODES, AdContent, ContentFSM
from rt_fusion import FusionSpeed, load_config


def run(secs, people, v_cruise=0.0, lidar_ok=lambda t: True, half=3.0):
    """people(t) -> [(x, y, w)] 지면 좌표(로봇 출발점 기준). 반환: 제어 주기별 기록."""
    cfg = dict(load_config(), v_cruise=v_cruise, track_half=half)
    core = FusionSpeed(cfg)
    ad = AdContent()
    dt, v, s, lat, cmd, hist = 0.01, 0.0, 0.0, [0.0] * 15, 0.0, []
    for i in range(int(round(secs / dt))):
        t = i * dt
        ns = int(round(t * 1e9)) + 1
        found = [(x - s, y, w, 30) for x, y, w in people(t) if 0.5 <= x - s and abs(y) <= half]
        if i % 4 == 0 and lidar_ok(t):
            core.on_lidar(ns, found)
        if i % 10 == 0:
            out = core.step(ns, v)
            cmd = out["v_cmd"]
            a = ad.step(t, core, v, core_out=out)
            hist.append(dict(a, t=t, v=v))
        lat.append(cmd); vc = lat.pop(0)
        v += max(-0.5, min(0.5, (vc - v) / 0.3)) * dt
        s += v * dt
    return hist


def states(h):
    seq = []
    for o in h:
        if not seq or seq[-1][1] != o["state"]:
            seq.append((round(o["t"], 1), o["state"], o["code"]))
    return seq


def walker(path):
    """path: [(t, x, y)] 꼭짓점 사이 직선 이동."""
    def f(t):
        for (t0, x0, y0), (t1, x1, y1) in zip(path, path[1:]):
            if t0 <= t <= t1:
                k = (t - t0) / max(t1 - t0, 1e-9)
                return [(x0 + (x1 - x0) * k, y0 + (y1 - y0) * k, 0.45)]
        return []
    return f


def main():
    # 1) FSM 단독: 코드와 우선순위
    f = ContentFSM()
    assert f.step(0.0)[0] == "000"
    assert f.step(1.2)[1] == "IDLE"
    assert f.step(1.3, "interested", alert=True)[1] == "ALERT" and f.code == CODES["ALERT"] == "110"
    print("FSM 단독 OK")

    # 2) 앞을 지나가는 사람 (2 m 앞, 1.2 m/s 로 옆으로) -> 상세 화면으로 가면 안 됨
    h = run(8, walker([(0, 2.0, 2.5), (4.2, 2.0, -2.5)]))
    seq = states(h)
    print("지나가는 사람:", seq)
    assert all(st not in ("ENGAGE",) for _, st, _ in seq)

    # 3) 다가와 멈춰서 보다가 떠나는 사람
    h = run(22, walker([(0, 6.0, 0.3), (4.5, 1.5, 0.3), (12.5, 1.5, 0.3), (15.0, 1.5, 3.2)]))
    seq = states(h)
    eng = [o for o in h if o["state"] == "ENGAGE"]
    print("멈춰서 봄:", seq)
    print("   ENGAGE 시작 때 머문 시간 %.1f s, 감속도 %s m/s^2" % (eng[0]["dwell"], eng[0]["decel"]))
    names = [st for _, st, _ in seq]
    assert names[:4] == ["BOOT", "IDLE", "ATTRACT", "ENGAGE"] and "OUTRO" in names and names[-1] == "IDLE", names
    assert 4.5 < eng[0]["t"] < 8.5

    # 4) 느려졌다(0.95 -> 0.4 m/s) 멈추지 않고 옆으로 가는 사람: 주목 유도까지만
    h = run(12, walker([(0, 6.0, -0.2), (4.0, 2.2, -0.2), (5.0, 1.8, -0.2), (7.5, 1.8, -3.2)]))
    seq = states(h)
    print("멈칫:", seq)
    assert "ENGAGE" not in [st for _, st, _ in seq]

    # 5) 로봇 주행 -> DRIVE, 센서 끊김 -> ALERT
    h = run(10, lambda t: [], v_cruise=0.5, lidar_ok=lambda t: t < 7.0)
    seq = states(h)
    print("주행/센서 끊김:", seq)
    names = [st for _, st, _ in seq]
    assert "DRIVE" in names and names[-1] == "ALERT"
    print("OK")


if __name__ == "__main__":
    main()
