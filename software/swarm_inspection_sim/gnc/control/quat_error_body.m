function q_err = quat_error_body(q_current, q_desired)
% QUAT_ERROR_BODY  Shortest-arc body-frame error quaternion.
%
%   q_err = quat_error_body(q_current, q_desired)
%
%   Returns q_current^(-1) * q_desired, negated if the scalar part is
%   negative so the vector part always points along the shorter rotation
%   path. The vector part is expressed in the BODY frame, which is what a
%   body-frame torque controller needs.
%
%   This is the same convention as:
%     - sb_quat_error in hardware/firmware/spacebuddy_demo/sb_quaternion.h
%     - quat_error in software/swarm_inspection_sim/gnc/control/attitude_controller.py
%
%   Do NOT use q_desired * q_current^(-1) (world-frame form) here. It looks
%   like the same math but gives the wrong torque axis whenever the body
%   frame is not aligned with the world frame, and sends the controller
%   into a limit-cycle spin. See test_closed_loop_body_frame_regression in
%   the Python test suite for the regression guard.
%
%   Inputs:
%       q_current : 4x1 current body quaternion [w; x; y; z]
%       q_desired : 4x1 desired body quaternion
%   Output:
%       q_err     : 4x1 body-frame error quaternion

    q_err = quat_mult(quat_conjugate(q_current), q_desired);

    if q_err(1) < 0
        q_err = -q_err;
    end
end
