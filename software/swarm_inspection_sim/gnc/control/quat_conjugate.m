function qc = quat_conjugate(q)
% QUAT_CONJUGATE  Conjugate of a scalar-first quaternion.
%
%   qc = quat_conjugate(q)
%
%   For a unit quaternion, the conjugate is also the inverse.
%
%   Input:
%       q  : 4x1 scalar-first quaternion [w; x; y; z]
%   Output:
%       qc : 4x1 [w; -x; -y; -z]

    qc = [q(1); -q(2); -q(3); -q(4)];
end
