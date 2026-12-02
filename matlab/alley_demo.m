function alley_demo(scenario, ctrl, sensor, seed)
% 한 번 돌려 거리/속도/TTC 그래프를 그린다.  alley_demo('oncoming','mpc','fused',1)
if nargin < 1, scenario = 'oncoming'; end
if nargin < 2, ctrl = 'mpc'; end
if nargin < 3, sensor = 'fused'; end
if nargin < 4, seed = 1; end
cfg = default_cfg(); cfg.ctrl = ctrl; cfg.sensor = sensor;
[res, h] = alley_sim(cfg, scenario, seed, true);
fprintf('%s %s %s done=%d time=%.1f collided=%d min_gap=%.2f mean_v=%.2f jerk=%.2f\n', scenario, ctrl, sensor, ...
    res.done, res.time, res.collided, res.min_gap, res.mean_v, res.rms_jerk);
figure('Position', [100 100 800 700]);
subplot(3, 1, 1); plot(h(:, 1), h(:, 4), h(:, 1), h(:, 5)); yline(cfg.d_safe, 'r--'); ylim([0 12]); ylabel('gap [m]'); legend('true gap', 'track gap');
title(sprintf('%s / %s / %s', scenario, ctrl, sensor));
subplot(3, 1, 2); plot(h(:, 1), h(:, 3), h(:, 1), h(:, 9), h(:, 1), h(:, 6)); ylabel('speed [m/s]'); legend('robot v', 'cmd', 'track v\_rel');
subplot(3, 1, 3); plot(h(:, 1), h(:, 7)); ylim([0 15]); ylabel('TTC [s]'); xlabel('t [s]');
end
