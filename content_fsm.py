"""광고 콘텐츠 전환 FSM. 상태를 3비트 이진 코드로 낸다 (화면 프로그램/표시 장치가 이 코드로 화면을 고른다).

상태와 코드
    000 BOOT     켜짐 직후 / 입력 없음 (안전 기본값)
    001 IDLE     기본 광고 반복
    010 ATTRACT  주목 유도 (사람이 화면 앞에서 느려지거나 다가오거나 멈춤)
    011 ENGAGE   상세 콘텐츠 (관심 판정: 머문 시간 / 감속 뒤 머묾)
    100 OUTRO    마무리 화면 (관심 보인 사람이 떠남)
    101 DRIVE    주행 중 화면 (로봇이 움직이는 동안 전환 잠금)
    110 ALERT    정지/주의 화면 (비상 정지, 센서 끊김 등)
    111 (예비)
전이 (위에 있는 것이 우선)
    어느 상태든  alert                                   -> ALERT   (즉시)
    ALERT       alert 해제가 alert_exit_s 유지              -> IDLE
    어느 상태든  움직임이 drive_enter_s 유지 (ALERT 제외)     -> DRIVE   (즉시)
    DRIVE       정지가 drive_exit_s 유지                    -> IDLE
    BOOT        boot_s 경과                                -> IDLE
    IDLE        관심도 slowing / dwelling                  -> ATTRACT
                관심도 interested                          -> ENGAGE
    ATTRACT     interested                                 -> ENGAGE
                사람 없음/지나감이 attract_timeout 유지       -> IDLE
    ENGAGE      관심 보인 사람이 leave_s 동안 없음 (engage_min 이후) -> OUTRO
                engage_max 경과                            -> OUTRO
    OUTRO       interested                                 -> ENGAGE
                outro_s 경과                               -> IDLE
    ALERT/DRIVE 로 가는 것 말고는 한 화면을 min_show_s 이상 보여 준 뒤에만 바꾼다(깜빡임 방지).
관심도(level)는 interest.InterestMonitor.summary()["level"]: none / far / passing / slowing / dwelling / interested."""
import socket

CODES = {"BOOT": "000", "IDLE": "001", "ATTRACT": "010", "ENGAGE": "011",
         "OUTRO": "100", "DRIVE": "101", "ALERT": "110"}
DEFAULT = dict(boot_s=1.0, min_show_s=2.0, alert_exit_s=1.0, drive_enter_s=0.5, drive_exit_s=1.0,
               attract_timeout=2.0, engage_min=5.0, engage_max=60.0, leave_s=1.5, outro_s=3.0)
PRESENT = ("slowing", "dwelling", "interested")


class ContentFSM:
    def __init__(self, params=None, sink=None):
        self.p = dict(DEFAULT, **(params or {}))
        self.sink = sink                       # sink(code, state) : 상태가 바뀔 때 호출
        self.state, self.t_enter, self.t0 = "BOOT", None, None
        self.t_move = self.t_still = self.t_ok = self.t_absent = self.t_present = None
        self.reason = "boot"

    @property
    def code(self):
        return CODES[self.state]

    def _go(self, t, state, reason):
        if state != self.state:
            self.state, self.t_enter, self.reason = state, t, reason
            if self.sink:
                self.sink(self.code, state)
            return True
        return False

    @staticmethod
    def _since(t, t_mark):
        return 0.0 if t_mark is None else t - t_mark

    def step(self, t, level="none", moving=False, alert=False):
        """t [s], level: 관심도, moving: 로봇이 움직이는 중, alert: 정지/주의 상황. 반환: (코드, 상태, 바뀜)."""
        p = self.p
        if self.t0 is None:
            self.t0 = self.t_enter = t
        # 조건이 얼마나 이어졌는지
        keep = lambda mark, on: (t if mark is None else mark) if on else None
        present = level in PRESENT
        self.t_move = keep(self.t_move, moving)
        self.t_still = keep(self.t_still, not moving)
        self.t_ok = keep(self.t_ok, not alert)
        self.t_present = keep(self.t_present, present)
        self.t_absent = keep(self.t_absent, not present)
        shown = t - self.t_enter
        st, ch = self.state, False

        if alert:
            ch = self._go(t, "ALERT", "alert")
        elif st == "ALERT":
            if self._since(t, self.t_ok) >= p["alert_exit_s"]:
                ch = self._go(t, "IDLE", "alert cleared")
        elif self._since(t, self.t_move) >= p["drive_enter_s"]:
            ch = self._go(t, "DRIVE", "moving")
        elif st == "DRIVE":
            if self._since(t, self.t_still) >= p["drive_exit_s"]:
                ch = self._go(t, "IDLE", "stopped")
        elif st == "BOOT":
            if t - self.t0 >= p["boot_s"]:
                ch = self._go(t, "IDLE", "boot done")
        elif shown < p["min_show_s"]:
            pass
        elif st == "IDLE":
            if level == "interested":
                ch = self._go(t, "ENGAGE", "interested")
            elif present:
                ch = self._go(t, "ATTRACT", level)
        elif st == "ATTRACT":
            if level == "interested":
                ch = self._go(t, "ENGAGE", "interested")
            elif self._since(t, self.t_absent) >= p["attract_timeout"]:
                ch = self._go(t, "IDLE", "nobody")
        elif st == "ENGAGE":
            if shown >= p["engage_max"]:
                ch = self._go(t, "OUTRO", "engage max")
            elif shown >= p["engage_min"] and self._since(t, self.t_absent) >= p["leave_s"]:
                ch = self._go(t, "OUTRO", "left")
        elif st == "OUTRO":
            if level == "interested":
                ch = self._go(t, "ENGAGE", "interested again")
            elif shown >= p["outro_s"]:
                ch = self._go(t, "IDLE", "outro done")
        return self.code, self.state, ch


class UdpCodeSink:
    """바뀐 상태 코드를 UDP 로 보낸다 (예: 화면 프로그램이 127.0.0.1:47010 에서 '011\\n' 을 받음).
    주기적으로 다시 보내려면 resend() 를 부른다(받는 쪽이 늦게 켜져도 현재 화면을 알 수 있게)."""
    def __init__(self, host="127.0.0.1", port=47010):
        self.addr = (host, int(port))
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.last = "000"

    def __call__(self, code, state=""):
        self.last = code
        self.resend()

    def resend(self):
        try:
            self.sock.sendto((self.last + "\n").encode("ascii"), self.addr)
        except OSError:
            pass

    def close(self):
        self.sock.close()


class AdContent:
    """FusionSpeed(rt_fusion) 와 붙이는 묶음: 2D 트랙 -> 관심 판단 -> FSM -> 코드 (+ content.csv 기록).
    moving 은 전진/후진 속도만 본다. 제자리 회전(PIVOT)은 화면을 사람 쪽으로 돌리는 동작에 쓸 수 있으므로 '주행' 으로 보지 않는다
    (ROMO-B 는 바퀴가 제자리에서 한 바퀴 돌 수 있어 차체를 사람 쪽으로 돌릴 수 있다. 이 모듈은 돌릴 방향만 face_bearing_deg 로 알려 주고 로봇을 움직이지 않는다)."""
    ALERT_REASONS = ("no_sensor", "no_ego", "estop")

    def __init__(self, cfg=None, log_path=None, sink=None):
        from interest import InterestMonitor
        cfg = cfg or {}
        self.mon = InterestMonitor(cfg.get("interest"))
        self.fsm = ContentFSM(cfg.get("fsm"), sink=sink)
        self.sink, self.resend_s, self._t_resend = sink, float(cfg.get("resend_s", 1.0)), None
        self.v_move = float(cfg.get("v_move", 0.05))
        self.tracker = cfg.get("tracker", "fused")
        self._f = None
        if log_path:
            import csv
            self._f = open(log_path, "w", newline="", encoding="utf-8")
            self._w = csv.writer(self._f)
            self._w.writerow(["t", "code", "state", "reason", "level", "n_zone", "id", "dwell", "speed", "decel", "r",
                              "bearing_deg", "v_ego", "alert"])
        self.last = None

    def step(self, t, core, v_ego=0.0, extra_alert=False, core_out=None):
        """core: FusionSpeed (2D 추적). core_out: 그 주기의 core.step 결과(없으면 alert 판단에 쓰지 않음)."""
        trk = core.trk.get(self.tracker)
        tracks = getattr(trk, "tracks", []) if getattr(core, "mode2d", False) else []
        s = self.mon.update(t, tracks, v_ego or 0.0)
        alert = bool(extra_alert) or (core_out is not None and core_out.get("reason") in self.ALERT_REASONS)
        moving = v_ego is not None and abs(v_ego) > self.v_move
        code, state, changed = self.fsm.step(t, s["level"], moving, alert)
        # 바뀔 때 말고도 주기적으로 다시 보낸다: 표시 프로그램이 늦게 켜지거나 패킷이 빠져도 현재 화면을 맞춘다
        if hasattr(self.sink, "resend"):
            if changed or self._t_resend is None:
                self._t_resend = t
            elif t - self._t_resend >= self.resend_s:
                self.sink.resend(); self._t_resend = t
        self.last = dict(code=code, state=state, changed=changed, reason=self.fsm.reason, alert=alert,
                         face_bearing_deg=s["bearing_deg"] if state in ("ATTRACT", "ENGAGE") else "", **s)
        if self._f:
            self._w.writerow([round(t, 3), code, state, self.fsm.reason, s["level"], s["n_zone"], s["id"], s["dwell"],
                              s["speed"], s["decel"], s["r"], s["bearing_deg"], round(v_ego or 0.0, 3), int(alert)])
            if changed:
                self._f.flush()
        return self.last

    def close(self):
        if self._f:
            self._f.close()
