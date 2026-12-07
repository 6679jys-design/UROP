"""content_player 시험 (창 없이): 콘텐츠 파일 고르기, FSM 의 UDP 코드 수신, 주기적 재전송.
사용: python test_content_player.py"""
import os
import time

from content_fsm import CODES, UdpCodeSink, AdContent
from content_player import CodeReceiver, pick_media

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = 47911


def main():
    folder = os.path.join(HERE, "content")
    mp4, png, alt = pick_media(folder), pick_media(folder, png=True), pick_media(folder, alt=True)
    assert set(mp4) == set(png) == set(CODES.values()), (mp4, png)
    assert "(2)" not in mp4["101"] and "(2)" in alt["101"] and "(2)" in alt["110"]
    assert alt["011"] == mp4["011"]                      # (2) 없는 코드는 그대로
    print("콘텐츠 7개 OK:", ", ".join(os.path.basename(mp4[c]) for c in sorted(mp4)))

    rx = CodeReceiver(port=PORT)
    sink = UdpCodeSink(port=PORT)
    sink("011"); sink("garbage"); time.sleep(0.05)
    assert rx.poll() == "011"                            # 잘못된 코드는 무시하고 마지막 올바른 코드
    sink.sock.sendto(b"111\n", ("127.0.0.1", PORT)); time.sleep(0.05)
    assert rx.poll() is None                             # 예비 코드 111 은 무시

    # AdContent: 상태가 안 바뀌어도 1 s 마다 다시 보냄
    class Core:
        mode2d, trk = True, {"fused": type("T", (), {"tracks": []})()}
    ad = AdContent(sink=sink)
    got = []
    for i in range(35):                                  # 3.5 s, 0.1 s 주기
        ad.step(i * 0.1, Core(), 0.0)
        time.sleep(0.002)
        c = rx.poll()
        if c:
            got.append((round(i * 0.1, 1), c))
    print("받은 코드:", got)
    assert got[0][1] == "001" and len(got) >= 3          # BOOT->IDLE 전환 + 재전송
    rx.close(); sink.close()
    print("OK")


if __name__ == "__main__":
    main()
