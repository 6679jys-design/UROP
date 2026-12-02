"""지면 평면 추정 (depth 쪽). 라이다 replay_main.cpp 의 fitGround 와 같은 방식.
평면: z = a*x + b*y + c  (로봇 좌표: x 전방, y 좌측, z 상방, 카메라 기준 높이)
직전 평면 근처(band)의 가까운 점만 후보로 써서 오르막을 따라가고, RANSAC + 최소제곱으로 맞춘다."""
import numpy as np


def fit_ground(x, y, z, valid, prev, xr=(0.8, 8.0), yhalf=2.5, band=0.4, thr=0.06,
               iters=150, min_inl=150, alpha=0.5, seed=0):
    """x,y,z: 같은 모양의 배열. valid: 사용 가능한 점 마스크. prev: (a,b,c). 반환 (평면, 성공 여부, 인라이어 수)."""
    a0, b0, c0 = prev
    m = valid & (x > xr[0]) & (x < xr[1]) & (np.abs(y) < yhalf) & (np.abs(z - (a0 * x + b0 * y + c0)) < band)
    X, Y, Z = x[m], y[m], z[m]
    if X.size < 200:
        return prev, False, 0
    rng = np.random.default_rng(seed)
    if X.size > 3000:
        k = rng.choice(X.size, 3000, replace=False); X, Y, Z = X[k], Y[k], Z[k]
    tri = rng.integers(0, X.size, size=(iters, 3))
    p1 = np.stack([X[tri[:, 0]], Y[tri[:, 0]], Z[tri[:, 0]]], 1)
    u = np.stack([X[tri[:, 1]], Y[tri[:, 1]], Z[tri[:, 1]]], 1) - p1
    v = np.stack([X[tri[:, 2]], Y[tri[:, 2]], Z[tri[:, 2]]], 1) - p1
    n = np.cross(u, v)
    good = np.abs(n[:, 2]) > 1e-6
    n, p1 = n[good], p1[good]
    a = -n[:, 0] / n[:, 2]; b = -n[:, 1] / n[:, 2]; c = p1[:, 2] - a * p1[:, 0] - b * p1[:, 1]
    tilt = (np.abs(a) < 0.3) & (np.abs(b) < 0.3)                      # 약 17도 이하의 경사만 지면으로 인정
    a, b, c = a[tilt], b[tilt], c[tilt]
    if a.size == 0:
        return prev, False, 0
    resid = np.abs(Z[None, :] - (a[:, None] * X[None, :] + b[:, None] * Y[None, :] + c[:, None]))
    cnt = (resid < thr).sum(1)
    k = int(np.argmax(cnt))
    if cnt[k] < min_inl:
        return prev, False, int(cnt[k])
    inl = resid[k] < thr
    A = np.stack([X[inl], Y[inl], np.ones(inl.sum())], 1)
    sol = np.linalg.lstsq(A, Z[inl], rcond=None)[0]
    new = tuple(float(s) for s in sol)
    out = tuple(p + alpha * (q - p) for p, q in zip(prev, new))          # 부드럽게 갱신
    return out, True, int(cnt[k])
