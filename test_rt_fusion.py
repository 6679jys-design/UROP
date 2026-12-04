"""rt_fusion 의 폐루프/안전 동작 시험 (합성 측정). 사용: python test_rt_fusion.py"""
import math

from rt_fusion import FusionSpeed, load_config
from rt_live import parse_lidar


def drive(core, secs, obstacle=None, lidar=lambda t: True, depth=lambda t: True, ego_ok=True, t0=0, d0=None, v_obs=0.0,
          refuge=None, require_ego=False, width=0.5):
    """로봇 모델: 지령 -> 지연 -> 1차 지연 -> 가감속 한계. 25 Hz 라이다/30 Hz depth, 10 Hz 제어. 반환: 기록."""
    cfg, dt = core.cfg, 0.01
    v, s, hist, lat = drive.v, 0.0, [], [drive.v] * int(round(cfg["latency"] / dt))
    cmd = core.v_cmd
    for i in range(int(round(secs / dt))):
        t = t0 + i * dt
        ns = int(round(t * 1e9)) + 1
        d = None if d0 is None else d0 + v_obs * (i * dt) - s
        found = [] if d is None or d <= 0 else [(d, 0.0, width, 30)]
        if i % 4 == 0 and lidar(t):
            core.on_lidar(ns, found)
        if i % 3 == 0 and depth(t):
            core.on_depth(ns, [f for f in found if f[0] < 8])
        if i % 10 == 0:
            if refuge:
                core.on_refuge(ns, *refuge)
            out = core.step(ns, v if ego_ok else None, require_ego=require_ego)
            cmd = out["v_cmd"]
            out.update(gap=d, v=v)
            hist.append(out)
        lat.append(cmd); vc = lat.pop(0)
        a = max(-cfg["d_max"], min(cfg["a_max"], (vc - v) / cfg["tau"]))
        v = v + a * dt
        s += v * dt
    drive.v = v
    return hist


def new(**kw):
    cfg = dict(load_config(), **kw)
    drive.v = 0.0
    return FusionSpeed(cfg)


def main():
    c = new()
    h = drive(c, 8.0)
    assert abs(h[-1]["v"] - c.cfg["v_cruise"]) < 0.05, h[-1]
    print("순항 OK  v=%.2f" % h[-1]["v"])

    h = drive(c, 20.0, d0=8.0, t0=8.0)
    print("정지 장애물(보행자 폭) 최종 간격 %.2f m, v=%.2f" % (h[-1]["gap"], h[-1]["v"]))
    assert abs(h[-1]["v"]) < 0.05 and h[-1]["gap"] >= 1.0

    c = new()
    drive(c, 6.0)
    h = drive(c, 1.5, t0=6.0, d0=0.7 + c.cfg["v_cruise"])
    assert any(o["reason"] == "estop" and o["v_cmd"] == 0.0 for o in h)
    print("근접 비상 정지 OK")

    c = new()
    drive(c, 6.0)
    h = drive(c, 1.0, t0=6.0, lidar=lambda t: False, depth=lambda t: False)
    assert h[-1]["reason"] == "no_sensor" and h[-1]["v_cmd"] == 0.0
    print("두 센서 끊김 -> 정지 OK")

    for name, kw in (("라이다 고장", dict(lidar=lambda t: False)), ("depth 고장", dict(depth=lambda t: False))):
        c = new()
        h = drive(c, 25.0, d0=7.0, **kw)
        assert h[-1]["gap"] >= 1.0 and abs(h[-1]["v"]) < 0.05, (name, h[-1])
        print(f"{name} -> 남은 센서로 정지 OK, 간격 {h[-1]['gap']:.2f} m, src={h[-1]['obs_src']}")

    c = new()
    h = drive(c, 2.0, ego_ok=False, require_ego=True)
    assert h[-1]["reason"] == "no_ego" and h[-1]["v_cmd"] == 0.0
    print("로봇 속도 끊김 -> 정지 OK")

    c = new()
    drive(c, 6.0)
    h = drive(c, 3.0, t0=6.0, d0=28.0, v_obs=-1.5, width=1.5, refuge=(5.0, math.inf, 3.0, 0.0))
    ref = [o for o in h if o["reason"] == "refuge"]
    assert ref and all(o["v_cmd"] >= 0 for o in h), h[-1]
    print("대피 판단 호출 OK:", sorted({o["decision"] for o in ref}), "최대 지령 %.2f" % max(o["v_cmd"] for o in ref))

    assert parse_lidar("L 123 1\n2.5 0.1 0.4 12\n") == (123, [(2.5, 0.1, 0.4, 12)])
    print("OK")


if __name__ == "__main__":
    main()
