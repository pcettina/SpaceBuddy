function slot = ring_slot(target, slot_id, n_slots, radius, plane_normal, phase_offset_rad)
% RING_SLOT  Geometric slot for one drone on a ring around a target.
%
%   slot = ring_slot(target, slot_id, n_slots, radius)
%   slot = ring_slot(target, slot_id, n_slots, radius, plane_normal)
%   slot = ring_slot(target, slot_id, n_slots, radius, plane_normal, phase_offset_rad)
%
%   Drones are equally spaced on a circle of the given radius in a plane
%   normal to plane_normal (default world +Z). Each slot contains both
%   the world-frame position and the look-at quaternion that points body
%   +X at the target from the slot position.
%
%   Inputs:
%       target           : 3x1 target position (world, m)
%       slot_id          : 0-indexed integer slot id
%       n_slots          : total number of slots on the ring
%       radius           : ring radius (m)
%       plane_normal     : 3x1 orbit plane normal. Defaults to [0; 0; 1].
%       phase_offset_rad : scalar phase offset. Useful for rolling the ring
%                          around the target over time.
%
%   Output:
%       slot : struct with fields
%                .id          (integer)
%                .angle_rad   (scalar)
%                .position    (3x1 world frame)
%                .look_quat   (4x1 scalar-first, body +X at target)
%                .radius      (scalar)

    if nargin < 5 || isempty(plane_normal)
        plane_normal = [0; 0; 1];
    end
    if nargin < 6 || isempty(phase_offset_rad)
        phase_offset_rad = 0;
    end

    plane_normal = plane_normal / norm(plane_normal);

    % Build two orthonormal vectors spanning the orbit plane.
    seed = [1; 0; 0];
    if abs(dot(seed, plane_normal)) > 0.99
        seed = [0; 1; 0];
    end
    u = cross(plane_normal, seed);
    u = u / norm(u);
    v = cross(plane_normal, u);

    angle = phase_offset_rad + 2 * pi * slot_id / n_slots;
    offset = radius * (cos(angle) * u + sin(angle) * v);
    pos = target + offset;
    q_look = look_at_quaternion(pos, target);

    slot = struct( ...
        'id', slot_id, ...
        'angle_rad', angle, ...
        'position', pos, ...
        'look_quat', q_look, ...
        'radius', radius);
end
