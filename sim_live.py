"""시뮬레이터를 보면서 조절하는 창. 슬라이더를 움직이면 바로 다시 돌려서 그래프를 갱신한다.
사용: python sim_live.py            (창이 열림)
      python sim_live.py --png x.png  (창 없이 한 장만 저장: 동작 확인용)
조절 가능: 시나리오 / 제어기 / 센서 라디오 버튼, 잡음, 결측, 오검출, 지연, 안전 여유 슬라이더, 난수 시드.
코드 자체를 고치고 싶으면 sim.py 의 Cfg(기본값)와 Tracker/MpcCtrl 를 수정한 뒤 이 창을 다시 열면 된다."""
import sys
from dataclasses import replace

import matplotlib

if "--png" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons, Slider

from sim import SCENARIOS, Cfg, run

SLIDERS = [  # (Cfg 필드, 라벨, 최소, 최대, 간격)
    ("noise_scale", "noise x", 0.5, 5.0, 0.5),
    ("depth_dropout", "depth drop", 0.0, 0.95, 0.05),
    ("lidar_dropout", "lidar drop", 0.0, 0.95, 0.05),
    ("false_pos", "false pos", 0.0, 0.5, 0.05),
    ("latency", "latency [s]", 0.0, 0.8, 0.05),
    ("margin", "MPC margin [m]", 0.0, 1.0, 0.1),
    ("d_safe", "d_safe [m]", 0.5, 2.0, 0.1),
    ("seed", "seed", 0, 30, 1),
]


def main():
    state = dict(sc="oncoming", ctrl="mpc", sensor="fused")
    fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(3, 2, width_ratios=[3, 1], left=0.06, right=0.98, top=0.95, bottom=0.08, hspace=0.25, wspace=0.12)
    ax = [fig.add_subplot(gs[i, 0]) for i in range(3)]
    ax_side = fig.add_subplot(gs[:, 1]); ax_side.axis("off")
    # 컨트롤 영역
    rb_sc = RadioButtons(fig.add_axes([0.80, 0.70, 0.17, 0.22]), list(SCENARIOS), active=list(SCENARIOS).index(state["sc"]))
    rb_ct = RadioButtons(fig.add_axes([0.80, 0.60, 0.08, 0.09]), ["mpc", "ttc"], active=0)
    rb_se = RadioButtons(fig.add_axes([0.89, 0.58, 0.08, 0.11]), ["fused", "lidar", "depth"], active=0)
    sl = {}
    for i, (key, lab, lo, hi, st) in enumerate(SLIDERS):
        a = fig.add_axes([0.83, 0.54 - i * 0.045, 0.14, 0.022])
        sl[key] = Slider(a, lab, lo, hi, valinit=getattr(Cfg(), key, 1) if key != "seed" else 1, valstep=st)
    txt = fig.text(0.80, 0.02, "",fontsize=10, family="monospace", va="bottom")

    def redraw(_=None):
        kw = {k: (int(s.val) if k == "seed" else float(s.val)) for k, s in sl.items()}
        seed = kw.pop("seed")
        cfg = replace(Cfg(), ctrl=state["ctrl"], sensor=state["sensor"], **kw)
        res, h = run(cfg, state["sc"], seed=seed, log=True)
        for a in ax: a.clear()
        ax[0].plot(h[:, 0], h[:, 3], label="true gap"); ax[0].plot(h[:, 0], h[:, 4], label="track gap", alpha=.7)
        ax[0].axhline(cfg.d_safe, color="r", ls="--", lw=.8); ax[0].set_ylim(0, 12); ax[0].set_ylabel("gap [m]"); ax[0].legend(loc="upper right")
        ax[1].plot(h[:, 0], h[:, 2], label="robot v"); ax[1].plot(h[:, 0], h[:, 8], label="cmd", alpha=.6)
        ax[1].plot(h[:, 0], h[:, 5], label="track v_rel", alpha=.6); ax[1].set_ylabel("speed [m/s]"); ax[1].legend(loc="upper right")
        ax[2].plot(h[:, 0], h[:, 6]); ax[2].set_ylim(0, 15); ax[2].set_ylabel("TTC [s]"); ax[2].set_xlabel("t [s]")
        ax[0].set_title(f"{state['sc']} / {state['ctrl']} / {state['sensor']}")
        txt.set_text(f"done      {res['done']}\ntime      {res['time']:.1f} s\ncollided  {res['collided']}\n"
                     f"min gap   {res['min_gap']:.2f} m\nviolated  {res['violated']}\nmean v    {res['mean_v']:.2f} m/s\nrms jerk  {res['rms_jerk']:.2f}")
        fig.canvas.draw_idle()

    def pick(key):
        def f(v): state[key] = v; redraw()
        return f
    rb_sc.on_clicked(pick("sc")); rb_ct.on_clicked(pick("ctrl")); rb_se.on_clicked(pick("sensor"))
    for s in sl.values(): s.on_changed(redraw)
    redraw()
    if "--png" in sys.argv:
        fig.savefig(sys.argv[sys.argv.index("--png") + 1], dpi=100)
    else:
        plt.show()


if __name__ == "__main__":
    main()
