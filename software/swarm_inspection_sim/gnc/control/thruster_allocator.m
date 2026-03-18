function u = allocate_thrust(wrench_desired, B, u_min, u_max)
% ALLOCATE_THRUST  Map desired 6-DOF wrench to individual thruster commands.
%
%   u = allocate_thrust(wrench_desired, B, u_min, u_max)
%
%   Inputs:
%       wrench_desired : 6x1 vector [Fx; Fy; Fz; Tx; Ty; Tz] (N, N·m)
%       B              : 6xN effectiveness matrix (precomputed from geometry)
%       u_min          : scalar — minimum thrust per thruster (N)
%       u_max          : scalar — maximum thrust per thruster (N)
%
%   Output:
%       u : Nx1 thruster commands (N)
%
%   Method: unconstrained pseudoinverse, then constrained QP refinement.

    N = size(B, 2);

    % --- Unconstrained pseudoinverse solution ---
    u_unconstrained = pinv(B) * wrench_desired;

    % --- Constrained via quadratic programming ---
    H = 2 * (B' * B);
    f = -2 * B' * wrench_desired;

    lb = u_min * ones(N, 1);
    ub = u_max * ones(N, 1);

    options = optimoptions('quadprog', 'Display', 'off');
    [u, ~, exitflag] = quadprog(H, f, [], [], [], [], lb, ub, ...
                                 u_unconstrained, options);

    if exitflag < 1
        % Fall back to clamped pseudoinverse if QP fails
        u = max(min(u_unconstrained, ub), lb);
        fprintf('[WARN] QP failed (exitflag=%d), using clamped pinv.\n', exitflag);
    end
end


function B = build_effectiveness_matrix(thruster_positions, thruster_directions)
% BUILD_EFFECTIVENESS_MATRIX  Compute 6xN thruster configuration matrix.
%
%   B = build_effectiveness_matrix(thruster_positions, thruster_directions)
%
%   Inputs:
%       thruster_positions  : Nx3 matrix of thruster locations (body frame, m)
%       thruster_directions : Nx3 matrix of unit thrust direction vectors
%
%   Output:
%       B : 6xN effectiveness matrix mapping thruster forces to body wrench

    N = size(thruster_positions, 1);
    B = zeros(6, N);

    for i = 1:N
        r = thruster_positions(i, :)';
        d = thruster_directions(i, :)';
        B(1:3, i) = d;                   % force contribution
        B(4:6, i) = cross(r, d);         % torque contribution
    end
end
