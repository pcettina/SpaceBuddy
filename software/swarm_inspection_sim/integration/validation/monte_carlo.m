function results = run_monte_carlo(n_runs, scenario_params)
% RUN_MONTE_CARLO  Monte Carlo validation over dispersed initial conditions.
%
%   results = run_monte_carlo(n_runs, scenario_params)
%
%   Runs n_runs simulations with randomized ICs, comms dropouts, and
%   thruster degradation. Computes docking success rate and RMS errors.
%
%   Inputs:
%       n_runs          : number of Monte Carlo runs
%       scenario_params : struct with fields:
%           .init_pos       : 1x3 nominal initial position [m]
%           .init_vel       : 1x3 nominal initial velocity [m/s]
%           .pos_sigma      : position dispersion std [m]
%           .vel_sigma      : velocity dispersion std [m/s]
%           .xe_mass        : nominal xenon mass [kg]
%           .sim_func       : function handle @(params) -> [success, range, lat]
%
%   Output:
%       results : struct with fields:
%           .success      : n_runs x 1 logical
%           .final_range  : n_runs x 1 double [m]
%           .lat_error    : n_runs x 1 double [m]

    results = struct( ...
        'success',     zeros(n_runs, 1), ...
        'final_range', zeros(n_runs, 1), ...
        'lat_error',   zeros(n_runs, 1));

    % Use parfor if Parallel Computing Toolbox is available
    parfor i = 1:n_runs
        % Disperse initial conditions
        p = scenario_params;
        p.init_pos = p.init_pos + randn(1, 3) * p.pos_sigma;
        p.init_vel = p.init_vel + randn(1, 3) * p.vel_sigma;
        p.xe_mass  = p.xe_mass * (1 + randn * 0.05);

        % Random comms dropout (10% probability)
        p.dropout = rand < 0.1;

        % Run single simulation
        [success, rng, lat] = p.sim_func(p);
        results.success(i)     = success;
        results.final_range(i) = rng;
        results.lat_error(i)   = lat;
    end

    % Summary statistics
    fprintf('=== Monte Carlo Results (%d runs) ===\n', n_runs);
    fprintf('Success rate:       %.1f%%\n', 100 * mean(results.success));
    fprintf('Mean final range:   %.3f m\n', mean(results.final_range));
    fprintf('RMS lateral error:  %.3f m\n', rms(results.lat_error));
    fprintf('Worst-case range:   %.3f m\n', max(results.final_range));
    fprintf('Worst-case lateral: %.3f m\n', max(results.lat_error));
end
