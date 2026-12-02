function [res, h] = alley_sim(cfg, scenario, seed, dolog)
% 골목 속도 제어 시뮬레이터 (sim.py 의 MATLAB 이식, 툴박스 불필요).
%   res = alley_sim(default_cfg(), 'oncoming', 1)
%   [res,h] = alley_sim(cfg, 'popout', 1, true)   % h = [t s v true_gap track_gap track_v ttc a v_cmd]
% cfg 의 필드는 default_cfg() 참고. 난수 생성기가 numpy 와 달라 개별 실행은 sim.py 와 일치하지 않고,
% 반복 평균(통계)이 비슷해야 한다.
if nargin < 4, dolog = false; end
rng(seed);
obs = make_scenario(scenario);
if strcmp(cfg.sensor, 'fused'), srcset = [1 2]; elseif strcmp(cfg.sensor, 'lidar'), srcset = 1; else, srcset = 2; end
tracks = struct('id', {}, 't', {}, 'd', {}, 'v', {}, 'P', {}, 'last', {}, 'times', {}, 'ok', {});
nid = 0; tl = 0; tc = 0;
% MPC 후보
K = cfg.horizon; ng = 13;
g1 = linspace(-cfg.ctrl_d_max, cfg.ctrl_a_max, ng);
[A1, A2] = meshgrid(g1, g1); A1 = A1(:); A2 = A2(:);
sw = floor(K / 3);
acc = [repmat(A1, 1, sw), repmat(A2, 1, K - sw)];
a_prev_mpc = 0; sc_v = 0;
s_r = 0; v_r = 0; v_cmd = 0;
lat = zeros(1, max(1, round(cfg.latency / cfg.dt)));
t = 0; next_ctrl = 0;
min_gap = inf; collided = false; a_prev = 0; jerk2 = 0; nj = 0; v_sum = 0; nv = 0; t_done = NaN; ttc_est = inf;
hist = []; step = 0;
while t < cfg.t_max
    % ---- 장애물 갱신
    gaps = []; true_gap = inf;
    for i = 1:numel(obs)
        o = obs(i);
        if o.rel && ~o.started && t >= o.t_in, o.s = s_r + o.s0; o.started = true; end
        if ~o.rel && ~o.started, o.started = true; end
        if o.started
            if ~isnan(o.stop_at) && ((o.v < 0 && o.s <= o.stop_at) || (o.v > 0 && o.s >= o.stop_at)), o.vcur = 0; end
            o.s = o.s + o.vcur * cfg.dt;
        end
        g = o.s - s_r;
        act = (t >= o.t_in) && (t < o.t_out) && ~(~isnan(o.yield_t) && t >= o.yield_t);
        if act && o.started && g > 0
            if ~isnan(o.yield_gap) && g < o.yield_gap && isnan(o.yield_t), o.yield_t = t + o.yield_delay; end
            gaps(end+1) = g; %#ok<AGROW>
            true_gap = min(true_gap, g);
        end
        obs(i) = o;
    end
    % ---- 센서 (행: [src z sigma], src 1=라이다 2=depth)
    meas = zeros(0, 3);
    if t >= tl
        tl = tl + 1 / cfg.lidar_hz;
        for g = gaps
            if g < cfg.lidar_range && rand > cfg.lidar_dropout
                s = (cfg.L0 + cfg.L1 * g) * cfg.noise_scale; meas(end+1, :) = [1, g + randn * s, s]; %#ok<AGROW>
            end
        end
        if rand < cfg.false_pos
            z = 2 + 10 * rand; meas(end+1, :) = [1, z, (cfg.L0 + cfg.L1 * z) * cfg.noise_scale]; %#ok<AGROW>
        end
    end
    if t >= tc
        tc = tc + 1 / cfg.depth_hz;
        if rand > cfg.depth_dropout
            for g = gaps
                if g > 0.4 && g < cfg.depth_range
                    s = (cfg.C0 + cfg.C1 * g^2) * cfg.noise_scale; meas(end+1, :) = [2, g + randn * s, s]; %#ok<AGROW>
                end
            end
            if rand < cfg.false_pos
                z = 1 + 6 * rand; meas(end+1, :) = [2, z, (cfg.C0 + cfg.C1 * z^2) * cfg.noise_scale]; %#ok<AGROW>
            end
        end
    end
    % ---- 트래커 (매 스텝 예측/삭제)
    for i = 1:numel(tracks), tracks(i) = trk_predict(tracks(i), t, cfg.qa); end
    for m = 1:size(meas, 1)
        if ~ismember(meas(m, 1), srcset), continue; end
        z = meas(m, 2); s = meas(m, 3); best = 0; bd = cfg.gate;
        for i = 1:numel(tracks)
            S = tracks(i).P(1, 1) + s^2; y = z - tracks(i).d; m2 = y^2 / S;
            if m2 < bd && abs(y) < cfg.gate_abs, best = i; bd = m2; end
        end
        if best == 0
            nid = nid + 1;
            tracks(end+1) = struct('id', nid, 't', t, 'd', z, 'v', 0, 'P', [s^2 0; 0 4], 'last', t, 'times', t, 'ok', false); %#ok<AGROW>
        else
            tr = tracks(best); S = tr.P(1, 1) + s^2; y = z - tr.d; Kg = tr.P(:, 1) / S;
            x = [tr.d; tr.v] + Kg * y; tr.d = x(1); tr.v = x(2); tr.P = tr.P - Kg * tr.P(1, :);
            tr.last = t; tr.times = [tr.times(t - tr.times <= cfg.confirm_win), t];
            if numel(tr.times) >= cfg.confirm_hits, tr.ok = true; end
            tracks(best) = tr;
        end
    end
    keep = false(1, numel(tracks));
    for i = 1:numel(tracks), keep(i) = (t - tracks(i).last < cfg.max_miss_s) && tracks(i).P(1, 1) < cfg.max_sd^2; end
    tracks = tracks(keep);
    near = [];
    for i = 1:numel(tracks)
        if tracks(i).ok && tracks(i).d > 0 && (isempty(near) || tracks(i).d < near.d), near = tracks(i); end
    end
    % ---- 제어
    if t >= next_ctrl
        next_ctrl = next_ctrl + 1 / cfg.ctrl_hz; dtc = 1 / cfg.ctrl_hz;
        v0 = v_r + randn * cfg.ego_noise;
        if strcmp(cfg.ctrl, 'mpc')
            [v_cmd, ttc_est, a_prev_mpc] = mpc_cmd(cfg, near, v0, acc, a_prev_mpc, dtc);
        else
            if isempty(near), ttc_est = inf; else, ttc_est = ttc_of(near.d, near.v, cfg.d_safe); end
            if isinf(ttc_est) || ttc_est >= cfg.ttc_free, tgt = cfg.v_cruise;
            elseif ttc_est <= cfg.ttc_stop, tgt = 0;
            else, tgt = cfg.v_cruise * (ttc_est - cfg.ttc_stop) / (cfg.ttc_free - cfg.ttc_stop); end
            dv = tgt - v0;
            if dv > 0, dv = min(dv, cfg.ctrl_a_max * dtc); else, dv = max(dv, -cfg.ctrl_d_max * dtc); end
            v_cmd = v0 + dv;
        end
    end
    % ---- 플랜트: 지연 -> 1차 지연 -> 가감속 한계
    vc = lat(1); lat = [lat(2:end), v_cmd];
    a = (vc - v_r) / max(cfg.tau, 1e-3); a = min(max(a, -cfg.d_max), cfg.a_max);
    v_r = max(0, v_r + a * cfg.dt); s_r = s_r + v_r * cfg.dt;
    if nj > 0, jerk2 = jerk2 + ((a - a_prev) / cfg.dt)^2; end
    nj = nj + 1; a_prev = a; v_sum = v_sum + v_r; nv = nv + 1;
    if isfinite(true_gap)
        min_gap = min(min_gap, true_gap);
        if true_gap <= 0.3, collided = true; end
    end
    if dolog && mod(step, 5) == 0
        if isempty(near), nd = NaN; nv_ = NaN; else, nd = near.d; nv_ = near.v; end
        tg = true_gap; if ~isfinite(tg), tg = NaN; end
        te = ttc_est; if ~isfinite(te), te = NaN; end
        hist(end+1, :) = [t, s_r, v_r, tg, nd, nv_, te, a, v_cmd]; %#ok<AGROW>
    end
    step = step + 1;
    if s_r >= cfg.goal, t_done = t; break; end
    t = t + cfg.dt;
end
res.done = ~isnan(t_done); if res.done, res.time = t_done; else, res.time = cfg.t_max; end
res.collided = collided; res.violated = min_gap < cfg.d_safe;
if isfinite(min_gap), res.min_gap = min_gap; else, res.min_gap = NaN; end
res.mean_v = v_sum / nv; res.rms_jerk = sqrt(jerk2 / max(nj - 1, 1));
h = hist;
end

% ======================================================================== 도우미
function tr = trk_predict(tr, t, qa)
dt = t - tr.t;
if dt <= 0, return; end
F = [1 dt; 0 1]; Q = qa^2 * [dt^4/4 dt^3/2; dt^3/2 dt^2];
x = F * [tr.d; tr.v]; tr.d = x(1); tr.v = x(2); tr.P = F * tr.P * F' + Q; tr.t = t;
end

function t = ttc_of(d, v, d_safe)
if v < -0.05 && d > d_safe, t = (d - d_safe) / -v;
elseif d <= d_safe, t = 0;
else, t = inf; end
end

function [v_cmd, ttc, a0] = mpc_cmd(cfg, tr, v0, acc, a_prev, dtc)
K = cfg.horizon; hd = cfg.h_dt; N = size(acc, 1);
v = min(max(v0 + cumsum(acc, 2) * hd, 0), cfg.v_cruise * 1.05);
aeff = diff([v0 * ones(N, 1), v], 1, 2) / hd;
s = cumsum(v, 2) * hd;
cost = cfg.w_v * sum((v - cfg.v_cruise).^2, 2) + cfg.w_a * sum(aeff.^2, 2) + cfg.w_j * (acc(:, 1) - a_prev).^2 * K;
ttc = inf;
if ~isempty(tr)
    sd = sqrt(max(tr.P(1, 1), 0)); vo = tr.v + v0;
    if cfg.worst_case_stop && vo > 0, vo = 0; end
    tt = hd * (1:K); lag = v0 * (cfg.latency + cfg.tau);
    gap = tr.d + vo * tt - s - lag - (cfg.d_safe + cfg.margin + cfg.sigma_k * sd);
    cost = cost + 1e3 * sum(min(gap, 0).^2, 2);
    brake = v(:, end).^2 / (2 * cfg.ctrl_d_max);
    term = gap(:, end) - brake;
    cost = cost + 1e3 * min(term, 0).^2 * K;
    ttc = ttc_of(tr.d, tr.v, cfg.d_safe);
end
[~, k] = min(cost); a0 = acc(k, 1);
v_cmd = min(max(v0 + a0 * dtc, 0), cfg.v_cruise);
end

function obs = make_scenario(name)
o = @(s0, v, t_in, t_out, stop_at, yield_gap, rel) struct('s0', s0, 'v', v, 't_in', t_in, 't_out', t_out, ...
    'stop_at', stop_at, 'yield_gap', yield_gap, 'yield_delay', 0.5, 'rel', rel, ...
    's', s0, 'yield_t', NaN, 'started', false, 'vcur', v);
switch name
    case 'static',   obs = o(15, 0, 0, 25, NaN, NaN, false);
    case 'oncoming', obs = o(32, -1, 0, 1e9, NaN, 2, false);
    case 'lead',     obs = o(7, 0.4, 0, 45, NaN, NaN, false);
    case 'popout',   obs = o(4, 0, 8, 14, NaN, NaN, true);
    case 'stopper',  obs = o(32, -1.2, 0, 30, 17, NaN, false);
    case 'two',      obs = [o(12, 0, 0, 15, NaN, NaN, false), o(30, -0.8, 0, 1e9, NaN, 2, false)];
    otherwise, error('unknown scenario %s', name);
end
end
