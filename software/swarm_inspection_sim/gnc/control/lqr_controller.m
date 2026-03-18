function wrench = lqr_control(state, state_ref, K)
% LQR_CONTROL  Compute 6-DOF wrench using precomputed LQR gain matrix.
%
%   wrench = lqr_control(state, state_ref, K)
%
%   Inputs:
%       state     : 13x1 — [pos(3); quat(4); vel(3); omega(3)]
%       state_ref : 13x1 — desired state (same layout)
%       K         : 6x12 — LQR gain matrix (precomputed offline)
%
%   Output:
%       wrench : 6x1 — [Fx; Fy; Fz; Tx; Ty; Tz]
%
%   Notes:
%       Attitude error uses quaternion error (vector part only) for the
%       linearized error state, giving a 12-element error vector.

    % Position and velocity errors
    e_pos   = state(1:3)   - state_ref(1:3);
    e_vel   = state(8:10)  - state_ref(8:10);

    % Quaternion error: q_err = q_ref^{-1} * q
    e_quat  = quat_error(state(4:7), state_ref(4:7));

    % Angular velocity error
    e_omega = state(11:13) - state_ref(11:13);

    % 12x1 linearized error state
    error = [e_pos; e_quat(2:4); e_vel; e_omega];

    % LQR control law
    wrench = -K * error;
end


function q_err = quat_error(q, q_ref)
% QUAT_ERROR  Compute quaternion error q_ref^{-1} * q.
%
%   For unit quaternions, inverse = conjugate.

    q_ref_conj = [q_ref(1); -q_ref(2:4)];
    q_err = quat_mult(q_ref_conj, q);

    % Ensure shortest path (positive scalar part)
    if q_err(1) < 0
        q_err = -q_err;
    end
end


function q = quat_mult(q1, q2)
% QUAT_MULT  Hamilton product (scalar-first convention).

    w1 = q1(1); x1 = q1(2); y1 = q1(3); z1 = q1(4);
    w2 = q2(1); x2 = q2(2); y2 = q2(3); z2 = q2(4);

    q = [w1*w2 - x1*x2 - y1*y2 - z1*z2;
         w1*x2 + x1*w2 + y1*z2 - z1*y2;
         w1*y2 - x1*z2 + y1*w2 + z1*x2;
         w1*z2 + x1*y2 - y1*x2 + z1*w2];
end
