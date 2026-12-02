"""실제 경로 위 미션 시뮬레이션: 로그의 경로(lidar_poses.csv)를 길로 쓰고, 그 위에 장애물 사건(정지 차량, 마주 오는 사람,
느린 보행자, 마주 오는 차, 갑자기 나타난 사람, 걷다 멈춘 사람)을 놓아 종류별 속도 정책이 만든 속도를 본다.

사용: python mission_demo.py <lidar_poses.csv> [out_dir=mission_out] [seed=1]
출력: mission_overview.png, mission_events.png, mission_events.gif, mission_summary.csv, mission_summary.txt
센서는 시뮬레이션(로그 기반 잡음), 경로 모양만 실제 로그다. 장애물과 정책 값은 모두 가정이다."""
import csv
import math
import os
import sys
from collections import Counter
from dataclasses import replace

import numpy as np

import sim

# ---- 팔레트(dataviz 기본 팔레트): 속도=파랑, 속도 상한=주황, 간격=청록. 장애물 종류는 색이 아니라 모양과 글자로 구분.
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e3e2dd", "#fcfcfb"
C_V, C_REF, C_GAP = "#2a78d6", "#eb6834", "#1baf7a"
EVENTS = [  # (이름, 한글 설명, 장애물)
    ("정지 차량", "주차된 차(정지)", lambda: sim.Obstacle(70.0, 0.0, kind="car", width=1.8, clear_wait=4.0)),
    ("마주 오는 사람", "마주 오는 보행자", lambda: sim.Obstacle(30.0, -1.0, trig_s=150, kind="person", width=0.5, yield_gap=2.0)),
    ("느린 보행자", "같은 방향 느린 보행자", lambda: sim.Obstacle(6.0, 0.4, trig_s=250, kind="person", width=0.5, life=45)),
    ("마주 오는 차", "마주 오는 차량", lambda: sim.Obstacle(40.0, -2.5, trig_s=350, kind="car", width=1.8, refuge_ok=True)),
    ("갑자기 나타남", "바로 앞에 나타난 사람", lambda: sim.Obstacle(4.0, 0.0, trig_s=450, kind="person", width=0.5, life=8)),
    ("걷다 멈춤", "걷다 멈춘 사람", lambda: sim.Obstacle(25.0, -1.0, trig_s=550, kind="person", width=0.5, stop_at=565.0, life=25)),
]
KO = {"static": "정지 물체", "person": "사람", "car": "차량"}


def load_route(path):
    P = np.genfromtxt(path, delimiter=",", names=True)
    x, y = P["x"], P["y"]
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    g = np.arange(0, s[-1], 1.0)
    return g, np.interp(g, s, x), np.interp(g, s, y), s[-1]


def run_mission(poses, seed, ctrl):
    g, xg, yg, L = load_route(poses)
    cfg = replace(sim.Cfg(), ctrl=ctrl, sensor="fused", measure_width=True, goal=L - 1.0, t_max=2000.0)
    obs = [e[2]() for e in EVENTS]
    tr = []
    res = sim.run(cfg, obstacles=obs, seed=seed, trace=tr)
    return cfg, res, tr, (g, xg, yg, L)


def event_windows(tr):
    """사건 i 가 30 m 이내에 있었던 구간의 trace 인덱스."""
    out = {}
    for k, r in enumerate(tr):
        for (i, kind, so, w) in r["obs"]:
            if 0 < so - r["s"] < 30: out.setdefault(i, []).append(k)
    return out


def summarize(tr, win, cfg):
    rows = []
    for i, (name, desc, _) in enumerate(EVENTS):
        ks = win.get(i, [])
        if not ks: rows.append(dict(event=name, note="감지 안 됨")); continue
        seg = [tr[k] for k in range(ks[0], ks[-1] + 1)]
        ob = [(o[2] - r["s"]) for r in seg for o in r["obs"] if o[0] == i]
        cc = Counter(r["cls"] for r in seg if r["cls"]).most_common(1)
        cls = cc[0][0] if cc else "-"
        vmin = min(r["v"] for r in seg); vmax = max(r["v"] for r in seg)
        stopped = sum(1 for r in seg if r["v"] < 0.05) * 0.1
        dur = seg[-1]["t"] - seg[0]["t"]
        dist = seg[-1]["s"] - seg[0]["s"]
        gaps = [r["gap"] for r in seg if r["gap"] is not None]
        rows.append(dict(event=name, cls=KO.get(cls, cls), d_safe=max(r["d_safe"] for r in seg), v_ref_min=min(r["v_ref"] for r in seg),
                         v_min=vmin, v_max=vmax, stopped_s=stopped, min_gap=min(gaps) if gaps else float("nan"),
                         delay_s=dur - dist / cfg.v_cruise, t0=seg[0]["t"], t1=seg[-1]["t"]))
    return rows


# ------------------------------------------------------------------ 그림
def style(ax):
    ax.set_facecolor(SURF)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=8); ax.grid(True, color=GRID, lw=0.6)


def font():
    import matplotlib
    from matplotlib import font_manager as fm
    for n in ("Malgun Gothic", "NanumGothic", "AppleGothic"):
        if any(f.name == n for f in fm.fontManager.ttflist): matplotlib.rcParams["font.family"] = n; break
    matplotlib.rcParams["axes.unicode_minus"] = False


def fig_overview(tr, route, rows, cfg, out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    font()
    g, xg, yg, L = route
    s = np.array([r["s"] for r in tr]); v = np.array([r["v"] for r in tr]); vr = np.array([r["v_ref"] for r in tr])
    fig = plt.figure(figsize=(14, 6.6), facecolor=SURF)
    gs = fig.add_gridspec(1, 2, width_ratios=[0.8, 2.0], wspace=0.18)
    a1, a2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    # 지도: 경로를 속도로 칠한다 (단일 색상 명도 = 크기)
    vs = np.interp(g, s, v)
    pts = np.stack([xg, yg], 1)[:, None, :]; segs = np.concatenate([pts[:-1], pts[1:]], 1)
    lc = LineCollection(segs, array=vs[:-1], cmap="Blues", norm=plt.Normalize(0, 1.0), linewidths=5)
    a1.add_collection(lc); a1.set_xlim(xg.min() - 12, xg.max() + 12); a1.set_ylim(yg.min() - 12, yg.max() + 12)
    a1.set_aspect("equal"); a1.set_facecolor(SURF); a1.axis("off")
    a1.plot(xg[0], yg[0], "o", color=INK, ms=7); a1.annotate("출발", (xg[0], yg[0]), (6, 8), textcoords="offset points", fontsize=9, color=INK)
    a1.plot(xg[-1], yg[-1], "s", color=INK, ms=7); a1.annotate("도착", (xg[-1], yg[-1]), (6, -14), textcoords="offset points", fontsize=9, color=INK)
    trig = [70, 150, 250, 350, 450, 550]
    for i, (name, _, _) in enumerate(EVENTS):
        k = int(np.searchsorted(g, trig[i])); a1.plot(xg[k], yg[k], "o", mfc=SURF, mec=INK, ms=14, mew=1.4, zorder=5)
        a1.text(xg[k], yg[k], str(i + 1), ha="center", va="center", fontsize=8.5, color=INK, zorder=6, fontweight="bold")
    cb = fig.colorbar(lc, ax=a1, orientation="horizontal", fraction=0.035, pad=0.02); cb.set_label("로봇 속도 [m/s]", color=INK2, fontsize=9); cb.ax.tick_params(labelsize=8, colors=INK2)
    a1.set_title("실제 경로 (색 = 속도, 번호 = 사건)", loc="left", fontsize=11, color=INK)
    # 속도 대 거리
    style(a2)
    a2.plot(s, vr, color=C_REF, lw=1.6, ls="--", label="속도 상한 v_ref (종류별 정책)")
    a2.plot(s, v, color=C_V, lw=2.0, label="실제 속도")
    for i, r in enumerate(rows):
        if "t0" not in r: continue
        ks = [k for k, q in enumerate(tr) if r["t0"] <= q["t"] <= r["t1"]]
        s0_, s1_ = tr[ks[0]]["s"], tr[ks[-1]]["s"]
        a2.axvspan(s0_ - 0.5, s1_ + 0.5, color=GRID, alpha=0.9, lw=0)
        a2.text((s0_ + s1_) / 2, 1.2, f"{i+1}", ha="center", fontsize=9, color=INK, fontweight="bold")
        a2.text((s0_ + s1_) / 2, 1.12, r["cls"], ha="center", fontsize=8, color=INK2)
    a2.set_ylim(0, 1.3); a2.set_xlim(0, L); a2.set_xlabel("경로 거리 [m]", color=INK2, fontsize=9); a2.set_ylabel("속도 [m/s]", color=INK2, fontsize=9)
    a2.legend(loc="lower left", fontsize=8.5, frameon=False, ncol=2)
    a2.set_title("평상시 1.0 m/s, 사건 구간(회색)에서 종류별로 줄이거나 정지", loc="left", fontsize=11, color=INK)
    fig.savefig(out, dpi=115, facecolor=SURF, bbox_inches="tight"); plt.close(fig)


def fig_events(tr, win, rows, cfg, out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    font()
    fig, axes = plt.subplots(4, 3, figsize=(14, 11.5), facecolor=SURF, gridspec_kw=dict(height_ratios=[1, 0.6, 1, 0.6], hspace=0.55, wspace=0.22))
    for i, (name, desc, _) in enumerate(EVENTS):
        r = rows[i]; ax_v = axes[(i // 3) * 2][i % 3]; ax_g = axes[(i // 3) * 2 + 1][i % 3]
        for ax in (ax_v, ax_g): style(ax)
        if "t0" not in r: continue
        ks = win[i]; k0, k1 = max(0, ks[0] - 20), min(len(tr) - 1, ks[-1] + 40)
        seg = tr[k0:k1 + 1]; t = np.array([q["t"] for q in seg]) - seg[0]["t"]
        ax_v.plot(t, [q["v_ref"] for q in seg], color=C_REF, lw=1.6, ls="--", label="속도 상한")
        ax_v.plot(t, [q["v"] for q in seg], color=C_V, lw=2.0, label="실제 속도")
        ax_v.set_ylim(0, 1.15); ax_v.set_ylabel("속도 [m/s]", color=INK2, fontsize=8)
        ax_v.set_title(f"{i+1}. {name}  →  종류 판정: {r['cls']}", loc="left", fontsize=10, color=INK)
        txt = f"안전거리 {r['d_safe']:.1f} m   최저속도 {r['v_min']:.2f}   정지 {r['stopped_s']:.1f} s\n최소 간격 {r['min_gap']:.1f} m   지연 {r['delay_s']:.1f} s"
        ax_v.text(0.98, 0.97, txt, transform=ax_v.transAxes, ha="right", va="top", fontsize=7.8, color=INK2,
                  bbox=dict(boxstyle="round,pad=0.3", fc=SURF, ec=GRID))
        gp = np.array([q["gap"] if q["gap"] is not None else np.nan for q in seg], float)
        gp[gp > 30] = np.nan
        ax_g.plot(t, gp, color=C_GAP, lw=1.8, label="실제 간격")
        ax_g.plot(t, [q["d_safe"] if q["cls"] else np.nan for q in seg], color=INK2, lw=1.0, ls=":", label="목표 안전거리")
        ax_g.set_ylim(0, 10); ax_g.set_ylabel("간격 [m]", color=INK2, fontsize=8)
        if i // 3 == 1 or True: ax_g.set_xlabel("시간 [s]", color=INK2, fontsize=8)
        if i == 0:
            ax_v.legend(loc="lower right", fontsize=7.5, frameon=False); ax_g.legend(loc="upper right", fontsize=7.5, frameon=False)
    fig.suptitle("사건별 속도 정책: 위 = 속도와 상한, 아래 = 장애물과의 실제 간격과 목표 안전거리", x=0.01, ha="left", fontsize=12, color=INK)
    fig.savefig(out, dpi=100, facecolor=SURF, bbox_inches="tight"); plt.close(fig)


def gif_events(tr, win, rows, route, cfg, out, step=4):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle
    from PIL import Image
    import io
    font()
    g, xg, yg, L = route
    frames = []
    for i, (name, desc, _) in enumerate(EVENTS):
        if i not in win: continue
        ks = win[i]; k0, k1 = max(0, ks[0] - 20), min(len(tr) - 1, ks[-1] + 30)
        k1 = min(k1, k0 + 260)                      # 한 사건 최대 26 s
        for k in range(k0, k1 + 1, step):
            q = tr[k]
            fig = plt.figure(figsize=(7.2, 5.0), facecolor=SURF)
            gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1], width_ratios=[3.2, 1], hspace=0.45, wspace=0.12)
            ax = fig.add_subplot(gs[0, :]); at = fig.add_subplot(gs[1, 0]); am = fig.add_subplot(gs[1, 1])
            # 위에서 본 길 (직선 도로, 로봇 중심 30 m 창). 비율은 맞추지 않는다(사람/로봇이 보이도록 크게 그림)
            ax.set_xlim(q["s"] - 4, q["s"] + 26); ax.set_ylim(-1.8, 1.8); ax.set_facecolor("#efeee9")
            ax.axhline(1.5, color=MUTED, lw=2.0); ax.axhline(-1.5, color=MUTED, lw=2.0); ax.set_yticks([])
            ax.tick_params(labelsize=7, colors=INK2)
            for sp in ax.spines.values(): sp.set_visible(False)
            refuge = any(o[1] == "car" for o in q["obs"]) and q["v"] < 0.3 and any(0 < o[2] - q["s"] < 14 for o in q["obs"] if o[1] == "car")
            ry = -0.85 if refuge else 0.0
            ax.add_patch(Rectangle((q["s"] - 0.8, ry - 0.45), 1.6, 0.9, fc=C_V, ec=INK, lw=1.2, zorder=5))
            ax.text(q["s"], ry + 0.62, "로봇" + (" (대피)" if refuge else ""), ha="center", fontsize=8, color=INK)
            for (j, kind, so, w) in q["obs"]:
                if kind == "person":
                    ax.scatter([so + 0.3], [0.0], s=260, c="#9a9993", edgecolors=INK, linewidths=1.2, zorder=4)
                    ax.text(so + 0.3, 0.55, "사람", ha="center", fontsize=8, color=INK)
                else:
                    ax.add_patch(Rectangle((so, -0.75), 4.0, 1.5, fc="#bdbcb6", ec=INK, lw=1.2, hatch="//" if abs(so - 70) < 6 else None, zorder=4))
                    ax.text(so + 2.0, 0.95, "차량", ha="center", fontsize=8, color=INK)
            ax.set_title(f"{i+1}. {name}   |   {KO.get(q['cls'], '장애물 없음') if q['cls'] else '장애물 없음 → 평상시'}", loc="left", fontsize=10, color=INK)
            # 속도 추적
            style(at)
            lo = max(0, k0); seg = tr[lo:k + 1]
            tt = np.array([x["t"] for x in tr[lo:k1 + 1]]) - tr[lo]["t"]
            at.plot(tt, [x["v_ref"] for x in tr[lo:k1 + 1]], color=C_REF, lw=1.2, ls="--", label="상한")
            at.plot(tt[:len(seg)], [x["v"] for x in seg], color=C_V, lw=2.0, label="속도")
            at.set_ylim(0, 1.15); at.set_xlim(0, tt[-1]); at.set_xlabel("시간 [s]", fontsize=7.5, color=INK2); at.set_ylabel("m/s", fontsize=7.5, color=INK2)
            at.legend(loc="lower left", fontsize=7, frameon=False, ncol=2)
            # 계기
            am.axis("off")
            state = {"free": "평상시", "slow": "감속", "stop": "정지"}.get(q["state"], q["state"])
            am.text(0.0, 0.92, f"속도 {q['v']:.2f} m/s", fontsize=10, color=INK, va="top", fontweight="bold")
            am.text(0.0, 0.66, f"상한 {q['v_ref']:.2f} m/s", fontsize=8.5, color=INK2, va="top")
            am.text(0.0, 0.46, f"안전거리 {q['d_safe']:.1f} m", fontsize=8.5, color=INK2, va="top")
            am.text(0.0, 0.26, f"상태: {state}", fontsize=8.5, color=INK, va="top")
            am.text(0.0, 0.06, f"간격 {q['gap']:.1f} m" if q["gap"] is not None and q["gap"] < 30 else "간격 -", fontsize=8.5, color=INK2, va="top")
            buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=90, facecolor=SURF); plt.close(fig); buf.seek(0)
            frames.append(Image.open(buf).convert("RGB"))
    pal = frames[0].quantize(colors=64, method=Image.Quantize.MEDIANCUT)          # 모든 프레임이 같은 팔레트를 쓰게 해 색이 깨지지 않게 한다
    qf = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    qf[0].save(out, save_all=True, append_images=qf[1:], duration=100, loop=0, disposal=1)
    print("gif frames", len(frames))


def main(poses, out_dir="mission_out", seed=1):
    os.makedirs(out_dir, exist_ok=True)
    cfg, res, tr, route = run_mission(poses, seed, "mpc_cls")
    print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in res.items()})
    win = event_windows(tr)
    rows = summarize(tr, win, cfg)
    cfg0, res0, tr0, _ = run_mission(poses, seed, "mpc_dc")             # 비교: 종류를 모르는 정책(d_safe 1.0, 상한 없음)
    rows0 = summarize(tr0, event_windows(tr0), cfg0)
    print("baseline", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in res0.items()})
    keys = ["event", "cls", "d_safe", "v_ref_min", "v_min", "v_max", "stopped_s", "min_gap", "delay_s"]
    with open(os.path.join(out_dir, "mission_summary.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow(["policy"] + keys)
        for tag, rs in (("종류별 정책(mpc_cls)", rows), ("종류 무시(mpc_dc)", rows0)):
            for r in rs: w.writerow([tag] + [round(r.get(k, float("nan")), 2) if isinstance(r.get(k), float) else r.get(k, "") for k in keys])
    lines = []
    for tag, rs, rr in (("종류별 정책(mpc_cls)", rows, res), ("종류 무시(mpc_dc)", rows0, res0)):
        lines.append(f"[{tag}] 충돌={rr['collided']} 완주={rr['done']} 소요 {rr['time']:.0f} s 평균속도 {rr['mean_v']:.2f} m/s")
        lines.append(f"{'사건':10s}{'판정':8s}{'안전거리':>8s}{'상한최소':>8s}{'최저속도':>8s}{'정지[s]':>8s}{'최소간격':>8s}{'지연[s]':>8s}")
        for r in rs:
            if "cls" in r: lines.append(f"{r['event']:10s}{r['cls']:8s}{r['d_safe']:8.1f}{r['v_ref_min']:8.2f}{r['v_min']:8.2f}{r['stopped_s']:8.1f}{r['min_gap']:8.1f}{r['delay_s']:8.1f}")
            else: lines.append(f"{r['event']:10s}{r.get('note','')}")
        lines.append("")
    open(os.path.join(out_dir, "mission_summary.txt"), "w", encoding="utf-8").write("\n".join(lines)); print("\n".join(lines))
    fig_overview(tr, route, rows, cfg, os.path.join(out_dir, "mission_overview.png"))
    fig_events(tr, win, rows, cfg, os.path.join(out_dir, "mission_events.png"))
    gif_events(tr, win, rows, route, cfg, os.path.join(out_dir, "mission_events.gif"))
    np.save(os.path.join(out_dir, "trace.npy"), np.array(tr, dtype=object), allow_pickle=True)


if __name__ == "__main__":
    a = dict(s.split("=") for s in sys.argv[3:])
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "mission_out", int(a.get("seed", 1)))
