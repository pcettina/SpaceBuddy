function state_new = rigid_body_step(state, forces_world, torques_body, dt, mass, I)
% RIGID_BODY_STEP  Advance 13-element rigid body state by one RK4 step.
%
%   state_new = rigid_body_step(state, forces_world, torques_body, dt, mass, I)
%
%   Classical fourth-order Runge-Kutta integration of the 6-DOF rigid body
%   equations of motion, using state_derivatives as the RHS. Forces and
%   torques are held constant over the step (zero-order hold, standard for
%   discrete-time control). The quaternion is renormalized at the end of
%   each step to keep it on the unit sphere.
%
%   Matches the Python _step_rk4 in rigid_body_dynamics.py, so running the
%   same scenario in MATLAB and in Python should give identical trajectories
%   up to floating point.
%
%   Inputs:
%       state        : 13x1 [pos(3); quat(4); vel(3); omega(3)]
%       forces_world : 3x1 world-frame force command [N]
%       torques_body : 3x1 body-frame torque command [N.m]
%       dt           : scalar time step [s]
%       mass         : scalar drone mass [kg]
%       I            : 3x3 body inertia tensor [kg.m^2]
%   Output:
%       state_new    : 13x1 updated state (quaternion renormalized)

    I_inv = inv(I);

    k1 = state_derivatives(state,                   forces_world, torques_body, mass, I, I_inv);
    k2 = state_derivatives(state + 0.5*dt*k1,       forces_world, torques_body, mass, I, I_inv);
    k3 = state_derivatives(state + 0.5*dt*k2,       forces_world, torques_body, mass, I, I_inv);
    k4 = state_derivatives(state + dt*k3,           forces_world, torques_body, mass, I, I_inv);

    state_new = state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4);

    % Renormalize quaternion
    q = state_new(4:7);
    state_new(4:7) = q / norm(q);
end
