"""Target-centering guidance laws.

Given a target position in the world frame, these helpers produce the
desired attitude (look-at quaternion) and desired position (ring slot
offset) for a drone that should center on the target.

Body axis convention
--------------------
    +X : forward (primary sensor bore, must point at the target)
    +Y : right
    +Z : up (roll reference, biased toward the supplied up_hint)

Exports
-------
- rotation_matrix_to_quaternion(R)
- look_at_quaternion(pos, target, up_hint)
- ring_slot(target, slot_id, n_slots, radius, ...)
- TargetOrbitSlot  (dataclass)
"""

import logging
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


def rotation_matrix_to_quaternion(R: NDArray) -> NDArray:
    """Convert a 3x3 rotation matrix to a scalar-first quaternion.

    Uses Shepperd's branching algorithm for numerical stability across all
    quadrants of the rotation group. The returned quaternion is unit-norm
    and uses the convention matching _quat_mult in rigid_body_dynamics.
    """
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        S = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / S
        x = 0.25 * S
        y = (R[0, 1] + R[1, 0]) / S
        z = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / S
        x = (R[0, 1] + R[1, 0]) / S
        y = 0.25 * S
        z = (R[1, 2] + R[2, 1]) / S
    else:
        S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / S
        x = (R[0, 2] + R[2, 0]) / S
        y = (R[1, 2] + R[2, 1]) / S
        z = 0.25 * S
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def look_at_quaternion(
    pos: NDArray,
    target: NDArray,
    up_hint: NDArray | None = None,
) -> NDArray:
    """Quaternion that aligns body +X with the line of sight to the target.

    Parameters
    ----------
    pos : (3,) current drone position [m]
    target : (3,) target position [m]
    up_hint : (3,), optional
        Preferred world-frame up direction. Defaults to world +Z. If the LOS
        is (nearly) parallel to up_hint, world +Y is used as a fallback.

    Returns
    -------
    q : (4,) scalar-first quaternion [w, x, y, z], unit norm
    """
    if up_hint is None:
        up_hint = np.array([0.0, 0.0, 1.0])

    los = np.asarray(target, dtype=float) - np.asarray(pos, dtype=float)
    dist = float(np.linalg.norm(los))
    if dist < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0])

    x_axis = los / dist

    y_axis = np.cross(up_hint, x_axis)
    y_norm = float(np.linalg.norm(y_axis))
    if y_norm < 1e-6:
        up_alt = np.array([0.0, 1.0, 0.0])
        y_axis = np.cross(up_alt, x_axis)
        y_norm = float(np.linalg.norm(y_axis))
    y_axis = y_axis / y_norm

    z_axis = np.cross(x_axis, y_axis)

    R = np.column_stack([x_axis, y_axis, z_axis])
    return rotation_matrix_to_quaternion(R)


@dataclass
class TargetOrbitSlot:
    """Geometric description of a single drone slot on an orbit ring.

    Attributes
    ----------
    slot_id : int
    angle_rad : float
        Angular position on the ring [rad], measured CCW from the +u direction
    position : (3,) ndarray
        Desired world-frame position [m]
    look_quat : (4,) ndarray
        Desired world-frame attitude quaternion (body +X faces the target)
    radius : float
        Ring radius [m]
    """
    slot_id: int
    angle_rad: float
    position: NDArray = field(default_factory=lambda: np.zeros(3))
    look_quat: NDArray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    radius: float = 0.0


def ring_slot(
    target: NDArray,
    slot_id: int,
    n_slots: int,
    radius: float,
    plane_normal: NDArray | None = None,
    phase_offset_rad: float = 0.0,
    up_hint: NDArray | None = None,
) -> TargetOrbitSlot:
    """Desired (position, look_quat) for drone `slot_id` on a ring around target.

    Drones are equally spaced on a circle of the given radius in a plane
    normal to `plane_normal` (default world +Z). Each slot's look_quat points
    body +X from the slot position at the target.
    """
    target = np.asarray(target, dtype=float)
    if plane_normal is None:
        plane_normal = np.array([0.0, 0.0, 1.0])
    plane_normal = plane_normal / np.linalg.norm(plane_normal)

    # Build two orthonormal vectors spanning the orbit plane.
    seed = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(seed, plane_normal))) > 0.99:
        seed = np.array([0.0, 1.0, 0.0])
    u = np.cross(plane_normal, seed)
    u = u / np.linalg.norm(u)
    v = np.cross(plane_normal, u)

    angle = phase_offset_rad + 2.0 * np.pi * slot_id / n_slots
    offset = radius * (np.cos(angle) * u + np.sin(angle) * v)
    pos = target + offset
    q_look = look_at_quaternion(pos, target, up_hint=up_hint)

    return TargetOrbitSlot(
        slot_id=slot_id,
        angle_rad=angle,
        position=pos,
        look_quat=q_look,
        radius=radius,
    )
