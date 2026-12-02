function T = alley_sweep(nseeds)
% 시나리오 x 제어기 x 센서 x 난수 반복 평균.  T = alley_sweep(8)
if nargin < 1, nseeds = 8; end
scs = {'static', 'oncoming', 'lead', 'popout', 'stopper', 'two'};
rows = {};
for si = 1:numel(scs)
    for c = {'ttc', 'mpc'}
        for s = {'lidar', 'depth', 'fused'}
            cfg = default_cfg(); cfg.ctrl = c{1}; cfg.sensor = s{1};
            R = arrayfun(@(k) alley_sim(cfg, scs{si}, k), 1:nseeds);
            rows(end+1, :) = {scs{si}, c{1}, s{1}, mean([R.collided]), mean([R.violated]), mean([R.done]), ...
                mean([R.time]), mean([R.min_gap], 'omitnan'), mean([R.rms_jerk])}; %#ok<AGROW>
            fprintf('%-9s %s %-6s coll %.2f viol %.2f done %.2f time %5.1f gap %.2f jerk %.2f\n', rows{end, :});
        end
    end
end
T = cell2table(rows, 'VariableNames', {'scenario', 'ctrl', 'sensor', 'collision', 'violation', 'done', 'time', 'min_gap', 'rms_jerk'});
writetable(T, 'sweep_matlab.csv');
end
