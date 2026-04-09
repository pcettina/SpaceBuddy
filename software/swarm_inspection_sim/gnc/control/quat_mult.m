function q = quat_mult(q1, q2)
% QUAT_MULT  Hamilton product of two scalar-first quaternions.
%
%   q = quat_mult(q1, q2)
%
%   Inputs:
%       q1, q2 : 4x1 scalar-first quaternions [w; x; y; z]
%
%   Output:
%       q : 4x1 Hamilton product q1 * q2
%
%   Matches the Python convention in
%   software/swarm_inspection_sim/sim/physics/rigid_body_dynamics.py::_quat_mult
%   and the firmware convention in sb_quaternion.h::sb_quat_mult. The
%   simulation, firmware, and MATLAB port must all agree on this operation
%   or the closed-loop numerics will diverge.

    w1 = q1(1);  x1 = q1(2);  y1 = q1(3);  z1 = q1(4);
    w2 = q2(1);  x2 = q2(2);  y2 = q2(3);  z2 = q2(4);

    q = [w1*w2 - x1*x2 - y1*y2 - z1*z2;
         w1*x2 + x1*w2 + y1*z2 - z1*y2;
         w1*y2 - x1*z2 + y1*w2 + z1*x2;
         w1*z2 + x1*y2 - y1*x2 + z1*w2];
end
