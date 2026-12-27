function result = demo_target_centering(varargin)
% DEMO_TARGET_CENTERING  MATLAB closed-loop target rendezvous demo.
%
%   result = demo_target_centering()
%   result = demo_target_centering('duration_s', 30, 'dt', 0.02)
%
%   Single-drone rendezvous scenario matching the Python
%   run_single_drone(...) in demo_target_centering.py:
%     - 9.96 kg drone, inertia diag([0.083, 0.079, 0.118])
%     - Starts at (8, 5, 3) with a 90 deg roll about body X
%     - Tracks a standoff point 3 m from the target along the LOS
%     - Controller: position PD + quaternion PD + saturation
%
%   Mirrors the Python closed-loop sim exactly so you can compare numerics
%   side by side. Both should converge to ~1 mm position and ~0 deg
%   attitude by the end of a 30 s run.
%
%   Name-Value options (all optional):
%       'duration_s' (default 30.0)
%       'dt'         (default 0.02)
%       'mass_kg'    (default 9.96)
%       'inertia'    (default diag([0.083 0.079 0.118]))
%       'initial_pos' (default [8; 5; 3])
%       'target_pos' (default [0; 0; 0])
%       'standoff_radius' (default 3.0)
%       'pos_kp' (default 0.6)
%       'att_kp' (default 0.6)
%       'force_max_N' (default 1.3)
%       'torque_max_Nm' (default 0.09)
%       'plot' (default true)
%
%   Output: struct with fields
%       .t            (1xN time vector)
%       .pos          (Nx3 drone position history)
%       .quat         (Nx4 drone quaternion history, scalar-first)
%       .vel, .omega
%       .pos_err      (Nx1 tracking error magnitude)
%       .att_err_deg  (Nx1 attitude error in degrees)
%       .target       (3x1)

    % --- Parse options ---
    p = inputParser;
    addParameter(p, 'duration_s', 30.0);
    addParameter(p, 'dt', 0.02);
    addParameter(p, 'mass_kg', 9.96);
    addParameter(p, 'inertia', diag([0.083, 0.079, 0.118]));
    addParameter(p, 'initial_pos', [8; 5; 3]);
    addParameter(p, 'target_pos', [0; 0; 0]);
    addParameter(p, 'standoff_radius', 3.0);
    addParameter(p, 'pos_kp', 0.6);
    addParameter(p, 'att_kp', 0.6);
    addParameter(p, 'force_max_N', 1.3);
    addParameter(p, 'torque_max_Nm', 0.09);
    addParameter(p, 'plot', true);
    parse(p, varargin{:});
    opt = p.Results;

    % --- Derived gains (near-critical damping, same 0.9 factor as Python) ---
    pos_kd = 2.0 * sqrt(opt.pos_kp * opt.mass_kg) * 0.9;
    Ibar = mean(diag(opt.inertia));
    att_kd = 2.0 * sqrt(opt.att_kp * Ibar) * 0.9;

    % --- Initial state ---
    % State layout: [pos(3); quat(4); vel(3); omega(3)] = 13x1
    state = zeros(13, 1);
    state(1:3) = opt.initial_pos;
    % 90 deg roll about body +X, matching the Python demo's initial condition
    state(4:7) = [cos(pi/4); sin(pi/4); 0; 0];
    % vel and omega start at zero

    target = opt.target_pos;
    n_steps = floor(opt.duration_s / opt.dt) + 1;

    % --- Allocate history ---
    t_hist       = zeros(n_steps, 1);
    pos_hist     = zeros(n_steps, 3);
    quat_hist    = zeros(n_steps, 4);
    vel_hist     = zeros(n_steps, 3);
    omega_hist   = zeros(n_steps, 3);
    pos_err_hist = zeros(n_steps, 1);
    att_err_hist = zeros(n_steps, 1);

    % --- Closed-loop simulation ---
    for k = 1:n_steps
        t = (k - 1) * opt.dt;

        pos = state(1:3);
        q   = state(4:7);
        vel = state(8:10);
        w   = state(11:13);

        % Log current state
        t_hist(k)     = t;
        pos_hist(k,:) = pos';
        quat_hist(k,:) = q';
        vel_hist(k,:) = vel';
        omega_hist(k,:) = w';

        % Desired standoff point along the LOS
        los = target - pos;
        dist = norm(los);
        if dist > 1e-6
            los_dir = los / dist;
            pos_desired = target - los_dir * opt.standoff_radius;
        else
            pos_desired = pos;
        end
        q_desired = look_at_quaternion(pos, target);

        % Errors
        pos_err_hist(k) = norm(pos_desired - pos);
        q_err_vec = quat_error_body(q, q_desired);
        att_err_hist(k) = 2.0 * acos(min(1.0, abs(q_err_vec(1))));

        % Controllers
        f_world  = position_pd_force(pos, vel, pos_desired, [0;0;0], ...
                                     opt.pos_kp, pos_kd, opt.force_max_N);
        tau_body = quat_pd_torque(q, q_desired, w, [0;0;0], ...
                                  opt.att_kp, att_kd, opt.torque_max_Nm);

        % Integrate physics one RK4 step
        state = rigid_body_step(state, f_world, tau_body, opt.dt, opt.mass_kg, opt.inertia);
    end

    % --- Pack result ---
    result = struct( ...
        't', t_hist, ...
        'pos', pos_hist, ...
        'quat', quat_hist, ...
        'vel', vel_hist, ...
        'omega', omega_hist, ...
        'pos_err', pos_err_hist, ...
        'att_err_deg', rad2deg(att_err_hist), ...
        'target', target, ...
        'standoff_radius', opt.standoff_radius);

    fprintf('[demo_target_centering] Final position error: %.4f m\n', result.pos_err(end));
    fprintf('[demo_target_centering] Final attitude error: %.4f deg\n', result.att_err_deg(end));

    % --- Plot ---
    if opt.plot
        plot_result(result);
    end
end


function plot_result(result)
% PLOT_RESULT  3D trajectory + error convergence in native MATLAB.

    fig = figure('Position', [100 100 1100 500], 'Color', 'w');

    % 3D trajectory
    subplot(1, 2, 1);
    plot3(result.pos(:,1), result.pos(:,2), result.pos(:,3), ...
          'Color', [0.11, 0.62, 0.55], 'LineWidth', 1.5);
    hold on;
    scatter3(result.target(1), result.target(2), result.target(3), ...
             90, 'k', 'x', 'LineWidth', 2);
    scatter3(result.pos(1,1),   result.pos(1,2),   result.pos(1,3),   50, 'filled', 'MarkerFaceColor', [0.89, 0.49, 0.23]);
    scatter3(result.pos(end,1), result.pos(end,2), result.pos(end,3), 50, 'filled', 'MarkerFaceColor', [0.36, 0.55, 0.84]);
    grid off; box off;
    xlabel('X [m]'); ylabel('Y [m]'); zlabel('Z [m]');
    title('Single-drone rendezvous (MATLAB closed loop)');
    legend({'trajectory', 'target', 'start', 'end'}, 'Location', 'best', 'Box', 'off');
    axis equal;

    % Convergence curves
    subplot(1, 2, 2);
    yyaxis left;
    plot(result.t, result.pos_err, 'LineWidth', 1.5, 'Color', [0.11, 0.62, 0.55]);
    ylabel('position error [m]');
    yyaxis right;
    plot(result.t, result.att_err_deg, 'LineWidth', 1.5, 'Color', [0.89, 0.49, 0.23]);
    ylabel('attitude error [deg]');
    xlabel('time [s]');
    title('Error convergence');
    box off;
end
