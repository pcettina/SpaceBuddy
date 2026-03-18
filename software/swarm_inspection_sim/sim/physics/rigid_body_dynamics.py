"""6-DOF rigid body dynamics with quaternion kinematics.

State vector layout: [x, y, z, qw, qx, qy, qz, vx, vy, vz, wx, wy, wz]
  - pos (0:3)   : position in world frame [m]
  - quat (3:7)  : orientation quaternion (scalar-first: w, x, y, z)
  - vel (7:10)  : linear velocity in world frame [m/s]
  - omega (10:13): angular velocity in body frame [rad/s]
"""

import logging

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


class RigidBody6DOF:
    """6-DOF rigid body with Euler integration (RK4 upgrade path)."""

    def __init__(self, mass: float, inertia_tensor: NDArray) -> None:
        self.mass = mass                          # kg
        self.I = np.asarray(inertia_tensor)       # 3x3
        self.I_inv = np.linalg.inv(self.I)

        # State: pos(3), quat(4), vel(3), omega(3) = 13 elements
        self.state = np.zeros(13)
        self.state[3] = 1.0  # quaternion w = 1 (identity rotation)

    def step(
        self,
        forces: NDArray,
        torques: NDArray,
        dt: float,
    ) -> NDArray:
        """Advance state by one timestep using symplectic Euler integration.

        Parameters
        ----------
        forces : (3,) array — net force in world frame [N]
        torques : (3,) array — net torque in body frame [N·m]
        dt : float — timestep [s]

        Returns
        -------
        state : (13,) array — updated state vector (copy)
        """
        pos = self.state[0:3]
        q = self.state[3:7]
        vel = self.state[7:10]
        w = self.state[10:13]

        # Linear dynamics: F = m·a
        a = forces / self.mass

        # Angular dynamics: Euler's rotation equation
        # I·alpha = torques - omega x (I·omega)
        alpha = self.I_inv @ (torques - np.cross(w, self.I @ w))

        # Quaternion kinematics: q_dot = 0.5 * q ⊗ [0, omega]
        omega_quat = np.array([0.0, w[0], w[1], w[2]])
        q_dot = 0.5 * _quat_mult(q, omega_quat)

        # Integrate
        self.state[0:3] += vel * dt
        self.state[3:7] += q_dot * dt
        self.state[3:7] /= np.linalg.norm(self.state[3:7])  # renormalize
        self.state[7:10] += a * dt
        self.state[10:13] += alpha * dt

        return self.state.copy()

    def reset(self, state: NDArray | None = None) -> None:
        """Reset to a given state or default (origin, identity rotation, at rest)."""
        if state is not None:
            self.state = np.array(state, dtype=float)
        else:
            self.state = np.zeros(13)
            self.state[3] = 1.0


def _quat_mult(q1: NDArray, q2: NDArray) -> NDArray:
    """Hamilton product of two quaternions (scalar-first convention)."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])
