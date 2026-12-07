"""광고(화면)에 대한 보행자 관심 판단: 머문 시간(dwell)과 감속.

입력은 track2d.Tracker2D 의 트랙(로봇 좌표 위치 x, y 와 지면 기준 속도 vx, vy). 하반신만 보이는 센서(LiDAR 0.43 m,
D435 0.485 m)를 가정해 얼굴/시선은 쓰지 않고 움직임만 쓴다.

사람마다 매 주기
    r = |p|, 방위각 b = atan2(y, x) - 화면 방향
    관심 구역: r_min <= r <= r_max 이고 |b| <= half_angle  (화면 앞)
    지면 속력 v = |[vx, vy]|,  최근 slow_window 초의 최대 속력 v_peak
    머문 시간: 구역 안에서 v < v_stop 인 시간을 누적 (gap_s 이하의 짧은 끊김은 허용, 넘으면 0 으로)
    감속: 구역 안에서 v_peak >= v_walk 였다가 v <= slow_ratio * v_peak 가 됨 -> 감속 사건 (감속도 (v_peak - v) / (t - t_peak))
    접근 속도: 로봇 쪽으로 오는 상대 속도 성분 v_app = -(p . v_rel) / r
상태 (사람별)
    far      구역 밖
    passing  구역 안, 걷는 중
    slowing  구역 안에서 감속했거나 로봇 쪽으로 다가오는 중
    dwelling 구역 안에 멈춰 있음 (머문 시간 > 0)
    interested  머문 시간 >= dwell_interest, 또는 감속 뒤 머문 시간 >= dwell_after_slow
예측 중(coast) 트랙은 갱신하지 않고 값을 유지하며, forget_s 동안 안 보이면 지운다.
한계: 멈춰서 휴대폰을 보거나 누구를 기다리는 사람도 '머묾' 으로 잡힌다(하반신 움직임만으로는 구분 불가)."""
import math
from collections import deque

DEFAULT = dict(r_min=0.5, r_max=3.0, half_angle_deg=45.0, screen_deg=0.0,
               v_stop=0.25, v_walk=0.5, slow_ratio=0.5, slow_window=2.0, slow_memory=3.0, approach_v=0.2,
               dwell_interest=2.0, dwell_after_slow=1.0, gap_s=0.7, max_width=1.2, forget_s=2.0)
ORDER = {"far": 0, "passing": 1, "slowing": 2, "dwelling": 3, "interested": 4}


class Person:
    def __init__(self, tid, t):
        self.id, self.t, self.seen = tid, t, t
        self.hist = deque()                  # (t, 속력)
        self.dwell, self.t_still = 0.0, -1e9
        self.t_slow, self.decel = -1e9, 0.0
        self.r = self.b = self.v = self.v_app = 0.0
        self.in_zone, self.state = False, "far"


class InterestMonitor:
    def __init__(self, params=None):
        self.p = dict(DEFAULT, **(params or {}))
        self.people = {}

    def update(self, t, tracks, v_ego=0.0):
        """tracks: Track2D 목록 (확정된 것만 쓴다). 반환: summary()."""
        p = self.p
        half = math.radians(p["half_angle_deg"])
        for tr in tracks:
            if not tr.ok or (tr.w is not None and tr.w > p["max_width"]):
                continue                                         # 넓은 물체(차량 등)는 제외
            ps = self.people.get(tr.id)
            if ps is None:
                ps = self.people[tr.id] = Person(tr.id, t)
            if tr.coast:                                         # 예측 중: 값 유지
                continue
            dt = min(max(t - ps.t, 0.0), 0.3)
            ps.t, ps.seen = t, t
            x, y, vx, vy = (float(v) for v in tr.x)
            ps.r = math.hypot(x, y)
            ps.b = math.atan2(y, x) - math.radians(p["screen_deg"])
            ps.v = math.hypot(vx, vy)
            ps.v_app = -(x * (vx - v_ego) + y * vy) / max(ps.r, 1e-3)
            ps.in_zone = p["r_min"] <= ps.r <= p["r_max"] and abs(ps.b) <= half
            ps.hist.append((t, ps.v))
            while ps.hist and ps.hist[0][0] < t - p["slow_window"]:
                ps.hist.popleft()
            t_pk, v_pk = max(ps.hist, key=lambda h: h[1])
            if ps.in_zone and ps.v < p["v_stop"]:
                ps.dwell += dt
                ps.t_still = t
            elif t - ps.t_still > p["gap_s"]:
                ps.dwell = 0.0
            if ps.in_zone and v_pk >= p["v_walk"] and ps.v <= p["slow_ratio"] * v_pk:
                if t - ps.t_slow > p["slow_memory"]:
                    ps.decel = (v_pk - ps.v) / max(t - t_pk, 0.1)
                ps.t_slow = t
            ps.state = self._state(ps, t)
        for k in [k for k, ps in self.people.items() if t - ps.seen > p["forget_s"]]:
            del self.people[k]
        return self.summary()

    def _state(self, ps, t):
        p = self.p
        if not ps.in_zone:
            return "far"
        slowed = t - ps.t_slow <= p["slow_memory"]
        if ps.dwell >= p["dwell_interest"] or (slowed and ps.dwell >= p["dwell_after_slow"]):
            return "interested"
        if ps.dwell > 0:
            return "dwelling"
        if slowed or ps.v_app >= p["approach_v"]:
            return "slowing"
        return "passing"

    def summary(self):
        """가장 관심도가 높은(같으면 가까운) 사람과 구역 안 사람 수."""
        near = [ps for ps in self.people.values() if ps.in_zone]
        best = max(near, key=lambda ps: (ORDER[ps.state], -ps.r), default=None)
        return dict(n_zone=len(near), level=best.state if best else "none", id=best.id if best else "",
                    dwell=round(best.dwell, 2) if best else 0.0, speed=round(best.v, 2) if best else "",
                    decel=round(best.decel, 2) if best else "", r=round(best.r, 2) if best else "",
                    bearing_deg=round(math.degrees(best.b), 1) if best else "")
