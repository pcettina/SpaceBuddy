"""Thrust allocation: map body-frame wrench to per-thruster magnitudes.

The 6-DOF control stack produces a commanded wrench w = [Fx, Fy, Fz, Tx, Ty, Tz]
in the body frame. The physical drone has N unidirectional thrusters whose
effectiveness matrix B (6×N) was built by sim.propulsion.thruster_layout.
ThrusterLayout already ships this matrix with `wrench = B @ u` convention,
matching the MATLAB thruster_allocator.m reference.

This module solves the allocation inverse problem:

    find u in R^N  minimizing  ||B u - w||^2
    subject to      0 <= u_i <= u_max_i      for all i

Notes
-----
- The system is underdetermined (6 eq, N=12 unknowns) when unconstrained. The
  bound-constrained least-squares solver (`scipy.optimize.lsq_linear`) picks
  the minimum-residual feasible u, which is also minimum-norm when the
  constraints don't bite.
- When saturation binds, the achieved wrench is B @ u and will deviate from
  w. Callers should compare achieved vs commanded to know when authority is
  lost (graceful degradation).
- Unidirectional thrusters can't pull, so u_i >= 0 is hard. If the closed-loop
  controller asks for a wrench that requires negative thrust, the solver
  projects onto the feasible cone and accepts the residual.
"""

import logging
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import lsq_linear

logger = logging.getLogger(__name__)


# Quaternion rotation helpers -------------------------------------------------


def quaternion_to_rotation_matrix(q: NDArray) -> NDArray:
    """Scalar-first quaternion [w, x, y, z] to 3x3 rotation matrix R.

    R transforms body-frame vectors to world-frame vectors: v_world = R @ v_body.
    Inverse (world to body) is R.T since R is orthogonal.
    """
    w, x, y, z = q[0], q[1], q[2], q[3]
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def rotate_world_to_body(vec_world: NDArray, q: NDArray) -> NDArray:
    """Rotate a 3-vector from the world frame into the body frame."""
    R = quaternion_to_rotation_matrix(q)
    return R.T @ np.asarray(vec_world, dtype=float)


def rotate_body_to_world(vec_body: NDArray, q: NDArray) -> NDArray:
    """Rotate a 3-vector from the body frame into the world frame."""
    R = quaternion_to_rotation_matrix(q)
    return R @ np.asarray(vec_body, dtype=float)


# Allocator -------------------------------------------------------------------


@dataclass
class AllocationResult:
    u: NDArray                  # (N,) per-thruster magnitudes [N]
    wrench_achieved: NDArray    # (6,) achieved body-frame wrench
    wrench_residual: NDArray    # (6,) commanded minus achieved
    saturated: bool             # True if any thruster is at its upper bound


class ThrustAllocator:
    """Bound-constrained minimum-residual thrust allocator.

    Parameters
    ----------
    B : (6, N) effectiveness matrix from ThrusterLayout.compute().B
    u_max : float or (N,)
        Maximum thrust per thruster [N]. Scalar broadcasts to all thrusters.
    method : {"bvls", "trf"}
        Passed through to scipy.optimize.lsq_linear. "bvls" (bounded variable
        least squares) is the active-set solver and is faster for small N
        like N=12.
    """

    def __init__(
        self,
        B: NDArray,
        u_max: float | NDArray = 0.5,
        method: str = "bvls",
    ) -> None:
        self.B = np.asarray(B, dtype=float)
        if self.B.shape[0] != 6:
            raise ValueError(f"B must have 6 rows (wrench dimension), got {self.B.shape}")
        self.n_thrusters = self.B.shape[1]

        u_max_arr = (
            np.full(self.n_thrusters, float(u_max))
            if np.isscalar(u_max)
            else np.asarray(u_max, dtype=float)
        )
        if u_max_arr.shape != (self.n_thrusters,):
            raise ValueError(f"u_max must be scalar or length {self.n_thrusters}")
        self.u_max = u_max_arr
        self.u_min = np.zeros(self.n_thrusters)  # unidirectional thrusters
        self.method = method

    def allocate(self, wrench_body: NDArray) -> AllocationResult:
        """Solve the bound-constrained least-squares allocation.

        Parameters
        ----------
        wrench_body : (6,) commanded body-frame wrench [Fx, Fy, Fz, Tx, Ty, Tz]

        Returns
        -------
        AllocationResult
        """
        w = np.asarray(wrench_body, dtype=float)
        if w.shape != (6,):
            raise ValueError(f"wrench must be a 6-vector, got {w.shape}")

        result = lsq_linear(
            self.B,
            w,
            bounds=(self.u_min, self.u_max),
            method=self.method,
            lsmr_tol="auto",
        )
        u = result.x
        achieved = self.B @ u
        residual = w - achieved
        # "Saturated" if any thruster is within 1 mN of its upper bound
        saturated = bool(np.any(u >= self.u_max - 1e-3))
        return AllocationResult(
            u=u,
            wrench_achieved=achieved,
            wrench_residual=residual,
            saturated=saturated,
        )


# Convenience wrapper for the closed-loop policy ------------------------------


def apply_allocation(
    f_world: NDArray,
    tau_body: NDArray,
    q: NDArray,
    allocator: ThrustAllocator,
) -> tuple[NDArray, NDArray, NDArray, bool]:
    """Convert (world force, body torque, attitude) -> realized wrench + u.

    The PD policy speaks world-frame forces and body-frame torques. The
    allocator wants both in the body frame. After allocation, the realized
    body-frame force is rotated back to the world frame so it can be
    passed straight into RigidBody6DOF.step which expects world-frame forces.

    Returns
    -------
    f_world_realized : (3,) realized world-frame force
    tau_body_realized : (3,) realized body-frame torque
    u : (N,) per-thruster magnitudes
    saturated : bool
    """
    f_body = rotate_world_to_body(f_world, q)
    wrench = np.concatenate([f_body, tau_body])
    result = allocator.allocate(wrench)
    f_body_realized = result.wrench_achieved[0:3]
    tau_body_realized = result.wrench_achieved[3:6]
    f_world_realized = rotate_body_to_world(f_body_realized, q)
    return f_world_realized, tau_body_realized, result.u, result.saturated
