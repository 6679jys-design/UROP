"""LED 콘텐츠 표시 프로그램: 콘텐츠 FSM(content_fsm.py)이 UDP 로 보낸 3비트 상태 코드를 받아 해당 영상을 반복 재생한다.

  python content_player.py                       # 127.0.0.1:47010 에서 코드 받기, 창 표시
  python content_player.py --fullscreen          # 전체 화면 (LED 패널/모니터용)
  python content_player.py --png                 # 영상 대신 정지 화면(Panel_PNG)
  python content_player.py --demo 3              # UDP 없이 3 s 마다 상태를 차례로 보여 줌 (화면 확인용)

콘텐츠 폴더(--dir, 기본 content/): Windows_MP4/<코드>_*.mp4, Panel_PNG/<코드>_*.png. 파일 이름 앞 3자리가 상태 코드.
  같은 코드의 영상이 둘이면 '(2)' 없는 것을 쓰고, --alt 를 주면 '(2)' 를 쓴다.
보내는 쪽: 1204test config 의 "content_enabled": true, "content_udp_port": 47010 (FSM 이 바뀔 때와 1 s 마다 코드를 보냄).
  손으로 시험: python -c "import socket;socket.socket(2,2).sendto(b'011\\n',('127.0.0.1',47010))"
키: 0~6 = 해당 상태로 바꾸기(시험용), f = 전체 화면 전환, q / Esc = 종료.
--stale 초 동안 코드가 안 오면 BOOT(000) 화면으로 돌아간다(보내는 쪽이 꺼졌을 때). 0 이면 끔."""
import argparse
import glob
import os
import socket
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CODES = {"000": "BOOT", "001": "IDLE", "010": "ATTRACT", "011": "ENGAGE", "100": "OUTRO", "101": "DRIVE", "110": "ALERT"}
ORDER = list(CODES)


def pick_media(folder, png=False, alt=False):
    """코드 -> 파일 경로. 없는 코드는 빠진다."""
    sub, ext = ("Panel_PNG", "png") if png else ("Windows_MP4", "mp4")
    out = {}
    for code in CODES:
        files = sorted(glob.glob(os.path.join(folder, sub, code + "_*." + ext)))
        if not files:
            continue
        alts = [f for f in files if "(2)" in os.path.basename(f)]
        mains = [f for f in files if f not in alts]
        out[code] = (alts or mains)[0] if alt else (mains or alts)[0]
    return out


class CodeReceiver:
    """UDP 로 오는 '011\\n' 같은 코드를 받는다. poll() 은 기다리지 않고, 쌓인 것 중 마지막 올바른 코드를 돌려준다."""
    def __init__(self, host="127.0.0.1", port=47010):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((host, int(port)))
        self.sock.setblocking(False)
        self.t_last = None

    def poll(self):
        code = None
        while True:
            try:
                data, _ = self.sock.recvfrom(64)
            except (BlockingIOError, OSError):
                break
            s = data.decode("ascii", "ignore").strip()
            if s in CODES:
                code, self.t_last = s, time.monotonic()
        return code

    def close(self):
        self.sock.close()


class Media:
    """영상(반복) 또는 정지 화면 하나."""
    def __init__(self, path):
        import cv2
        self.cv2, self.path = cv2, path
        self.still = path.lower().endswith(".png")
        if self.still:
            self.img = cv2.imread(path, cv2.IMREAD_COLOR)
            self.fps = 10.0
        else:
            self.cap = cv2.VideoCapture(path)
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 24.0
        self.frame = None

    def next(self):
        if self.still:
            return self.img
        ok, f = self.cap.read()
        if not ok:                                  # 끝나면 처음부터
            self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, 0)
            ok, f = self.cap.read()
        if ok:
            self.frame = f
        return self.frame

    def close(self):
        if not self.still:
            self.cap.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=47010)
    ap.add_argument("--dir", default=os.path.join(HERE, "content"))
    ap.add_argument("--png", action="store_true", help="영상 대신 정지 화면")
    ap.add_argument("--alt", action="store_true", help="'(2)' 영상 사용")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--height", type=int, default=690, help="창 높이 [px] (폭은 비율 유지)")
    ap.add_argument("--stale", type=float, default=3.0, help="코드가 이 시간 [s] 동안 안 오면 BOOT. 0=끔")
    ap.add_argument("--demo", type=float, default=0.0, help="UDP 없이 이 간격 [s] 으로 상태를 차례로 표시")
    ap.add_argument("--start", default="000", help="처음 화면 코드")
    a = ap.parse_args()

    import cv2
    media = pick_media(a.dir, a.png, a.alt)
    missing = [c for c in CODES if c not in media]
    if not media:
        sys.exit("콘텐츠가 없다: " + a.dir)
    if missing:
        print("[주의] 콘텐츠 없는 코드:", ", ".join(missing), "(그 코드는 이전 화면 유지)")
    for c in CODES:
        if c in media:
            print(f"  {c} {CODES[c]:8s} {os.path.relpath(media[c], a.dir)}")

    rx = None if a.demo > 0 else CodeReceiver(a.host, a.port)
    if rx:
        print(f"UDP {a.host}:{a.port} 에서 코드 대기")
    win = "ROMOMO content"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    full = a.fullscreen
    if full:
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    cur, m, t0 = None, None, time.monotonic()

    def show(code, why):
        nonlocal cur, m
        if code == cur or code not in media:
            return
        if m:
            m.close()
        cur, m = code, Media(media[code])
        print(f"{time.strftime('%H:%M:%S')}  {code} {CODES[code]}  ({why})", flush=True)

    show(a.start if a.start in media else next(iter(media)), "start")
    sized = False
    try:
        while True:
            t = time.monotonic()
            if rx:
                c = rx.poll()
                if c:
                    show(c, "udp")
                elif a.stale > 0 and rx.t_last is not None and t - rx.t_last > a.stale and cur != "000":
                    show("000", "no code %.0f s" % a.stale)
                    rx.t_last = None                    # 다시 코드가 올 때까지 BOOT 유지
            else:
                show(ORDER[int((t - t0) // a.demo) % len(ORDER)], "demo")
            f = m.next()
            if f is not None:
                if not sized and not full:
                    h = a.height
                    cv2.resizeWindow(win, int(round(h * f.shape[1] / f.shape[0])), h)
                    sized = True
                if m.still:                              # 작은 도트 이미지는 계단 모양 그대로 키운다
                    h = a.height
                    f = cv2.resize(f, (int(round(h * f.shape[1] / f.shape[0])), h), interpolation=cv2.INTER_NEAREST)
                cv2.imshow(win, f)
            k = cv2.waitKey(max(1, int(1000 / m.fps))) & 0xFF
            if k in (ord("q"), 27):
                break
            if ord("0") <= k <= ord("6"):
                show(ORDER[k - ord("0")], "key")
            elif k == ord("f"):
                full = not full
                cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if full else cv2.WINDOW_NORMAL)
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if m:
            m.close()
        if rx:
            rx.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
