function f_world = position_pd_force(pos, vel, pos_desired, vel_desired, kp, kd, force_max)
% POSITION_PD_FORCE  World-frame PD translational controller.
%
%   f_world = position_pd_force(pos, vel, pos_desired, vel_desired, kp, kd, force_max)
%
%   Classic second-order PD:
%       F = kp * (pos_desired - pos) + kd * (vel_desired - vel)
%
%   With mass m, the closed-loop dynamics are a damped harmonic oscillator
%   with natural frequency omega_n = sqrt(kp / m) and damping ratio
%   zeta = kd / (2 * sqrt(kp * m)). Pick kd = 2 * sqrt(kp * m) for critical
%   damping.
%
%   Inputs:
%       pos          : 3x1 current position (world frame, m)
%       vel          : 3x1 current velocity (world frame, m/s)
%       pos_desired  : 3x1 target position
%       vel_desired  : 3x1 target velocity (pass zeros for a static target)
%       kp, kd       : scalars
%       force_max    : scalar magnitude saturation (N). Pass 0 to disable.
%
%   Output:
%       f_world : 3x1 world-frame force command (N)

    e_pos = pos_desired - pos;
    e_vel = vel_desired - vel;
    f_world = kp * e_pos + kd * e_vel;

    if force_max > 0
        mag = norm(f_world);
        if mag > force_max
            f_world = f_world * (force_max / mag);
        end
    end
end
