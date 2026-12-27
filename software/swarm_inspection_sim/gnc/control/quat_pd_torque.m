function tau_body = quat_pd_torque(q_current, q_desired, omega_body, omega_ref, kp, kd, torque_max)
% QUAT_PD_TORQUE  Quaternion PD attitude controller producing body-frame torque.
%
%   tau_body = quat_pd_torque(q_current, q_desired, omega_body, omega_ref, kp, kd, torque_max)
%
%   Control law (body frame):
%       tau = kp * q_err.vec - kd * (omega_body - omega_ref)
%
%   where q_err = q_current^(-1) * q_desired is the SHORTEST-ARC BODY-FRAME
%   error quaternion. This sign convention must match the Python
%   QuaternionPDController and the firmware sb_attitude_pd exactly or the
%   simulation, the MATLAB port, and the physical model will disagree.
%
%   Inputs:
%       q_current  : 4x1 scalar-first body quaternion [w; x; y; z]
%       q_desired  : 4x1 target body quaternion
%       omega_body : 3x1 current body-frame angular velocity (rad/s)
%       omega_ref  : 3x1 desired body-frame angular velocity (usually zeros)
%       kp         : scalar proportional gain
%       kd         : scalar derivative gain
%                    Pick kd = 2*sqrt(kp*Ibar) for critical damping on a
%                    diagonal inertia with mean Ibar.
%       torque_max : scalar per-axis saturation [N.m]. Pass 0 to disable.
%
%   Output:
%       tau_body : 3x1 body-frame torque command [N.m]

    q_err = quat_error_body(q_current, q_desired);
    e_omega = omega_body - omega_ref;

    tau_body = kp * q_err(2:4) - kd * e_omega;

    if torque_max > 0
        tau_body = max(min(tau_body, torque_max), -torque_max);
    end
end
