"""실제 로그에서 시뮬레이터 파라미터(Cfg)의 근거값을 뽑는다. (정답이 아니라 '로그에서 추정한 값'이다)

입력: lidar scans.csv(replay 출력), depth_clear.csv(depth_clearance.py 출력), ego.csv, 전체 tracks.csv
사용: python calibrate_params.py <scans.csv> <depth_clear.csv> <ego.csv> <full_tracks.csv> [report.txt]

추정 항목
 A. 두 센서 전방 거리 차이 분포 (같은 시각에 둘 다 유효한 쌍): 거리 구간별 편향/강건 표준편차
 B. 센서별 시간 잡음: 연속 구간에서 2차 다항식 국소 적합 잔차(한 점이 제거하는 레버리지 보정) -> 거리 구간별 강건 표준편차
 C. 결측: 한 센서가 유효한 (depth 최대거리 이내) 시각에 다른 센서가 못 본 비율
 D. 오검출 상한: 라이다 트랙 중 아주 짧게 살았다 사라진 트랙 비율/발생률
 E. 로봇 가감속: ego 속도의 미분 분포 (0.5 s 평활)
"""
import sys

import numpy as np

LIDAR_SIG = lambda d: 0.06 + 0.004 * d          # 현재 Cfg
DEPTH_SIG = lambda d: 0.03 + 0.0037 * d * d


def robust_sigma(x):
    x = np.asarray(x, float)
    return 1.4826 * np.median(np.abs(x - np.median(x))) if x.size else float("nan")


def local_quad_residual(t, d, w=9):
    """연속 구간 안에서 창 w 의 2차 적합 중앙 잔차를 (1-h)^0.5 로 나눠 표준편차 추정치로 만든다."""
    n = len(d); res, dd = [], []
    half = w // 2
    for i in range(half, n - half):
        sl = slice(i - half, i + half + 1)
        tt = t[sl] - t[i]
        X = np.stack([np.ones(w), tt, tt ** 2], 1)
        H = X @ np.linalg.solve(X.T @ X, X.T)
        r = d[sl] - H @ d[sl]
        h = H[half, half]
        res.append(r[half] / np.sqrt(1 - h)); dd.append(d[i])
    return np.array(dd), np.array(res)


def segments(t, d, max_dt, max_jump):
    idx = np.nonzero((np.diff(t) > max_dt) | (np.abs(np.diff(d)) > max_jump))[0] + 1
    return np.split(np.arange(len(d)), idx)


def temporal_noise(t, d, max_dt, label):
    D, R = [], []
    for seg in segments(t, d, max_dt, 0.5):
        if len(seg) < 15: continue
        dd, rr = local_quad_residual(t[seg], d[seg]); D.append(dd); R.append(rr)
    D, R = np.concatenate(D), np.concatenate(R)
    out = []
    for lo, hi in [(1.5, 3), (3, 5), (5, 8), (8, 12)]:
        m = (D >= lo) & (D < hi)
        if m.sum() >= 30: out.append(((lo + hi) / 2, robust_sigma(R[m]), int(m.sum())))
    return out


def main(scans_csv, depth_csv, ego_csv, tracks_csv, report="calib_report.txt"):
    L = np.genfromtxt(scans_csv, delimiter=",", names=True)
    C = np.genfromtxt(depth_csv, delimiter=",", names=True)
    E = np.genfromtxt(ego_csv, delimiter=",", names=True)
    t0 = L["host_ns"][0]
    tl = (L["host_ns"] - t0) * 1e-9; dl = L["d_fwd_m"]
    tc = (C["host_ns"] - t0) * 1e-9; dc = C["d_cam_m"]
    lines = []
    P = lambda s="": (print(s), lines.append(s))
    P(f"[구간] 라이다 {len(tl)} 스캔 ({tl[-1]:.1f} s, {len(tl)/tl[-1]:.1f} Hz), depth {len(tc)} 프레임 ({tc[-1]:.1f} s)")

    # ---- B: 센서별 시간 잡음
    P("\n[B] 시간 잡음(국소 2차 적합 잔차의 강건 표준편차)  현재 Cfg 와 비교")
    vl, vc = dl > 0, dc > 0
    for name, tt, dd, mask, sig, dtmax in (("라이다", tl, dl, vl, LIDAR_SIG, 0.12), ("depth", tc, dc, vc, DEPTH_SIG, 0.12)):
        P(f"  {name}   거리[m]   추정 σ[m]   Cfg σ[m]   표본")
        rows = temporal_noise(tt[mask], dd[mask], dtmax, name)
        for dm, s, n in rows:
            P(f"           {dm:5.1f}     {s:7.3f}     {sig(dm):7.3f}   {n:5d}")
        if len(rows) >= 2:
            x = np.array([r[0] for r in rows]); y = np.array([r[1] for r in rows])
            if name == "라이다":
                A = np.stack([np.ones_like(x), x], 1)
            else:
                A = np.stack([np.ones_like(x), x ** 2], 1)
            sol = np.linalg.lstsq(A, y, rcond=None)[0]
            P(f"  -> {name} 선형/제곱 적합: σ = {sol[0]:.3f} + {sol[1]:.4f} * {'d' if name=='라이다' else 'd^2'}")

    # ---- A: 두 센서 거리 차이
    P("\n[A] 같은 시각(20 ms 이내) 두 센서 전방 거리 차이 (라이다 - depth)")
    j = np.searchsorted(tl, tc); j = np.clip(j, 1, len(tl) - 1)
    j = np.where(np.abs(tl[j - 1] - tc) < np.abs(tl[j] - tc), j - 1, j)
    ok = (np.abs(tl[j] - tc) < 0.02) & (dc > 0) & (dl[j] > 0) & (dc < 8)
    diff = dl[j][ok] - dc[ok]; dm = 0.5 * (dl[j][ok] + dc[ok])
    P(f"  쌍 {ok.sum()}개, 전체 중앙값 {np.median(diff):+.3f} m, 강건 σ {robust_sigma(diff):.3f} m")
    P("  거리[m]   편향(중앙값)  강건 σ   모델 sqrt(σL²+σC²)   표본")
    for lo, hi in [(1.5, 3), (3, 5), (5, 8)]:
        m = (dm >= lo) & (dm < hi)
        if m.sum() >= 20:
            c = (lo + hi) / 2
            P(f"  {lo:.1f}-{hi:.0f}     {np.median(diff[m]):+7.3f}      {robust_sigma(diff[m]):6.3f}    {np.hypot(LIDAR_SIG(c), DEPTH_SIG(c)):6.3f}        {m.sum():5d}")

    # ---- C: 결측
    P("\n[C] 결측(상대 센서가 8 m 이내에서 유효할 때)")
    # depth 가 못 본 비율: 같은 시각 라이다가 8 m 이내 유효
    jl = np.searchsorted(tc, tl); jl = np.clip(jl, 1, len(tc) - 1)
    jl = np.where(np.abs(tc[jl - 1] - tl) < np.abs(tc[jl] - tl), jl - 1, jl)
    near = (np.abs(tc[jl] - tl) < 0.02) & (dl > 0) & (dl < 8)
    P(f"  라이다 유효 & 8 m 이내 {near.sum()}회 중 depth 무효 {np.mean(dc[jl][near] <= 0)*100:.1f}%")
    pair = (np.abs(tl[j] - tc) < 0.02) & (dc > 0) & (dc < 8)
    P(f"  depth 유효 & 8 m 이내 {pair.sum()}회 중 라이다 무효 {np.mean(dl[j][pair] <= 0)*100:.1f}%")
    P(f"  전 구간 유효 비율: 라이다 {np.mean(dl > 0)*100:.1f}%, depth {np.mean(dc > 0)*100:.1f}%  (장애물 없음과 구분 안 됨)")

    # ---- D: 오검출 상한
    P("\n[D] 오검출 상한 (라이다 트랙, 전체 로그)")
    T = np.genfromtxt(tracks_csv, delimiter=",", names=True)
    ids, inv = np.unique(T["track_id"], return_inverse=True)
    mx_age = np.zeros(len(ids)); np.maximum.at(mx_age, inv, T["age"])
    nscans = int(L["scan"][-1]) if False else None
    full_scans = int(T["scan"].max() - T["scan"].min() + 1)
    short = mx_age < 5
    P(f"  트랙 {len(ids)}개, 최대 age<5 스캔(0.2 s 미만) {short.sum()}개 ({short.mean()*100:.1f}%)  -> 스캔당 발생률 상한 {short.sum()/full_scans:.3f}")
    P(f"  최대 age<10 스캔(0.4 s 미만) {np.sum(mx_age<10)}개 -> 스캔당 {np.sum(mx_age<10)/full_scans:.3f}")
    P("  (진짜 물체가 잠깐 보인 경우도 포함하므로 오검출률의 '상한'. Cfg false_pos 는 스캔당 확률)")

    # ---- E: 로봇 가감속
    P("\n[E] 로봇 속도/가감속 (ego.csv, 0.5 s 평활 후 미분)")
    te = (E["host_ns"] - E["host_ns"][0]) * 1e-9; ve = E["v_fwd_mps"]
    k = 12
    vs = np.convolve(ve, np.ones(k) / k, mode="same")
    a = np.gradient(vs, te)
    mv = np.abs(vs) > 0.05
    P(f"  전방 속도: 중앙값 {np.median(vs[mv]):.2f}, p95 {np.percentile(vs,95):.2f}, 최대 {vs.max():.2f} m/s, 정지 비율 {np.mean(~mv)*100:.0f}%")
    P(f"  가속도: p1 {np.percentile(a,1):+.2f}, p99 {np.percentile(a,99):+.2f}, p0.1 {np.percentile(a,0.1):+.2f}, p99.9 {np.percentile(a,99.9):+.2f} m/s^2")
    P("  (포즈로 만든 속도라 평활되어 있고, 사람이 운전한 값이라 로봇의 한계가 아니라 '사용된 범위'이다)")
    open(report, "w", encoding="utf-8").write("\n".join(lines))
    print(f"\nsaved {report}")


if __name__ == "__main__":
    main(*sys.argv[1:5], *(sys.argv[5:6]))
