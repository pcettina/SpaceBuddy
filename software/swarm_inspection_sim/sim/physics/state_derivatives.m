function dydt = state_derivatives(state, forces_world, torques_body, mass, I, I_inv)
% STATE_DERIVATIVES  dy/dt for the 13-element rigid body state vector.
%
%   dydt = state_derivatives(state, forces_world, torques_body, mass, I, I_inv)
%
%   State layout (column vector, 13x1):
%       state(1:3)   pos     position in world frame [m]
%       state(4:7)   quat    orientation quaternion (scalar-first)
%       state(8:10)  vel     linear velocity in world frame [m/s]
%       state(11:13) omega   angular velocity in body frame [rad/s]
%
%   Derivatives:
%       pos_dot   = vel
%       quat_dot  = 0.5 * quat * [0; omega_body]      (Hamilton)
%       vel_dot   = F_world / mass
%       omega_dot = I^(-1) * (tau_body - omega x (I * omega))
%
%   Matches the Python _state_derivatives in rigid_body_dynamics.py so the
%   MATLAB RK4 produces the same trajectories as the Python sim up to
%   numerical precision.
%
%   Inputs:
%       state        : 13x1
%       forces_world : 3x1 net world-frame force [N]
%       torques_body : 3x1 net body-frame torque [N.m]
%       mass         : scalar drone mass [kg]
%       I            : 3x3 body inertia tensor [kg.m^2]
%       I_inv        : 3x3 inverse inertia (precomputed for speed)
%
%   Output:
%       dydt : 13x1 time derivative of the state

    q = state(4:7);
    vel = state(8:10);
    w = state(11:13);

    a = forces_world / mass;
    alpha = I_inv * (torques_body - cross(w, I * w));

    omega_quat = [0; w(1); w(2); w(3)];
    q_dot = 0.5 * quat_mult(q, omega_quat);

    dydt = [vel; q_dot; a; alpha];
end
