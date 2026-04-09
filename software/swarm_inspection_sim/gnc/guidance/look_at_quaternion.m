function q = look_at_quaternion(pos, target, up_hint)
% LOOK_AT_QUATERNION  Quaternion aligning body +X with the LOS to target.
%
%   q = look_at_quaternion(pos, target)
%   q = look_at_quaternion(pos, target, up_hint)
%
%   Body axis convention matches the Python sim and firmware:
%       +X : forward (primary sensor bore, must point at the target)
%       +Y : right
%       +Z : up (roll reference, biased toward up_hint, defaults to world +Z)
%
%   Inputs:
%       pos     : 3x1 current drone position (world frame, m)
%       target  : 3x1 target position (world frame, m)
%       up_hint : 3x1, optional. Preferred world-frame up. Defaults to +Z.
%                 If LOS is parallel to up_hint, world +Y is used as fallback.
%
%   Output:
%       q : 4x1 scalar-first quaternion [w; x; y; z], unit norm

    if nargin < 3 || isempty(up_hint)
        up_hint = [0; 0; 1];
    end

    los = target - pos;
    dist = norm(los);
    if dist < 1e-9
        q = [1; 0; 0; 0];
        return;
    end

    x_axis = los / dist;  % forward

    y_axis = cross(up_hint, x_axis);
    y_norm = norm(y_axis);
    if y_norm < 1e-6
        up_alt = [0; 1; 0];
        y_axis = cross(up_alt, x_axis);
        y_norm = norm(y_axis);
    end
    y_axis = y_axis / y_norm;

    z_axis = cross(x_axis, y_axis);

    R = [x_axis, y_axis, z_axis];   % columns are body axes in world frame

    % Rotation matrix -> scalar-first quaternion (Shepperd)
    tr = R(1,1) + R(2,2) + R(3,3);
    if tr > 0
        S = sqrt(tr + 1.0) * 2.0;
        w = 0.25 * S;
        x = (R(3,2) - R(2,3)) / S;
        y = (R(1,3) - R(3,1)) / S;
        z = (R(2,1) - R(1,2)) / S;
    elseif (R(1,1) > R(2,2)) && (R(1,1) > R(3,3))
        S = sqrt(1.0 + R(1,1) - R(2,2) - R(3,3)) * 2.0;
        w = (R(3,2) - R(2,3)) / S;
        x = 0.25 * S;
        y = (R(1,2) + R(2,1)) / S;
        z = (R(1,3) + R(3,1)) / S;
    elseif R(2,2) > R(3,3)
        S = sqrt(1.0 + R(2,2) - R(1,1) - R(3,3)) * 2.0;
        w = (R(1,3) - R(3,1)) / S;
        x = (R(1,2) + R(2,1)) / S;
        y = 0.25 * S;
        z = (R(2,3) + R(3,2)) / S;
    else
        S = sqrt(1.0 + R(3,3) - R(1,1) - R(2,2)) * 2.0;
        w = (R(2,1) - R(1,2)) / S;
        x = (R(1,3) + R(3,1)) / S;
        y = (R(2,3) + R(3,2)) / S;
        z = 0.25 * S;
    end
    q = [w; x; y; z];
    q = q / norm(q);
end
