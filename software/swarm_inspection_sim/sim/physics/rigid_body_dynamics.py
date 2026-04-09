"""6-DOF rigid body dynamics with quaternion kinematics.

State vector layout: [x, y, z, qw, qx, qy, qz, vx, vy, vz, wx, wy, wz]
  - pos (0:3)   : position in world frame [m]
  - quat (3:7)  : orientation quaternion (scalar-first: w, x, y, z)
  - vel (7:10)  : linear velocity in world frame [m/s]
  - omega (10:13): angular velocity in body frame [rad/s]

Two integrators are available, selected via the `integrator` constructor
argument:

  "rk4"   (default) Classical fourth-order Runge-Kutta. Exact for any
          polynomial trajectory of degree <= 4 (so it nails constant-force
          motion to machine precision). Costs 4 derivative evaluations per
          step but is dramatically more accurate than forward Euler at the
          same dt for nonlinear and gyroscopic dynamics.

  "euler" Forward Euler. One derivative evaluation per step. Kept for
          backward compatibility and for benchmarking against RK4. Linear
          in error: halving dt halves the error per step.
"""

import logging

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


_VALID_INTEGRATORS = ("rk4", "euler")


class RigidBody6DOF:
    """6-DOF rigid body with selectable integrator (RK4 or Euler)."""

    def __init__(
        self,
        mass: float,
        inertia_tensor: NDArray,
        integrator: str = "rk4",
    ) -> None:
        if integrator not in _VALID_INTEGRATORS:
            raise ValueError(
                f"integrator must be one of {_VALID_INTEGRATORS}, got {integrator!r}"
            )
        self.mass = mass                          # kg
        self.I = np.asarray(inertia_tensor)       # 3x3
        self.I_inv = np.linalg.inv(self.I)
        self.integrator = integrator

        # State: pos(3), quat(4), vel(3), omega(3) = 13 elements
        self.state = np.zeros(13)
        self.state[3] = 1.0  # quaternion w = 1 (identity rotation)

    def step(
        self,
        forces: NDArray,
        torques: NDArray,
        dt: float,
    ) -> NDArray:
        """Advance state by one timestep.

        Parameters
        ----------
        forces : (3,) array — net force in world frame [N]
        torques : (3,) array — net torque in body frame [N·m]
        dt : float — timestep [s]

        Returns
        -------
        state : (13,) array — updated state vector (copy)
        """
        if self.integrator == "rk4":
            return self._step_rk4(forces, torques, dt)
        return self._step_euler(forces, torques, dt)

    # ------------------------------------------------------------------
    # Derivative function (used by both integrators)
    # ------------------------------------------------------------------

    def _state_derivatives(
        self,
        state: NDArray,
        forces: NDArray,
        torques: NDArray,
    ) -> NDArray:
        """Return dy/dt for the 13-element state vector.

        Forces are in the world frame; torques in the body frame. The control
        is treated as a zero-order hold over the integration step, so forces
        and torques do not depend on the intermediate states inside RK4.
        """
        q = state[3:7]
        vel = state[7:10]
        w = state[10:13]

        a = forces / self.mass
        alpha = self.I_inv @ (torques - np.cross(w, self.I @ w))

        omega_quat = np.array([0.0, w[0], w[1], w[2]])
        q_dot = 0.5 * _quat_mult(q, omega_quat)

        dydt = np.empty(13)
        dydt[0:3] = vel
        dydt[3:7] = q_dot
        dydt[7:10] = a
        dydt[10:13] = alpha
        return dydt

    # ------------------------------------------------------------------
    # Integrators
    # ------------------------------------------------------------------

    def _step_euler(
        self, forces: NDArray, torques: NDArray, dt: float
    ) -> NDArray:
        """Forward Euler step. One derivative evaluation."""
        dydt = self._state_derivatives(self.state, forces, torques)
        self.state = self.state + dt * dydt
        self.state[3:7] /= np.linalg.norm(self.state[3:7])
        return self.state.copy()

    def _step_rk4(
        self, forces: NDArray, torques: NDArray, dt: float
    ) -> NDArray:
        """Classical RK4 step. Four derivative evaluations.

        For our state, the derivatives at the midpoint and endpoint use the
        intermediate state values (positions, quats, vels, omegas advanced
        from y by k1, k2, k3 respectively), but the forces and torques are
        held constant — that is the standard ZOH control assumption and is
        what makes the integration consistent with a discrete-time controller.
        """
        y = self.state
        k1 = self._state_derivatives(y, forces, torques)
        k2 = self._state_derivatives(y + 0.5 * dt * k1, forces, torques)
        k3 = self._state_derivatives(y + 0.5 * dt * k2, forces, torques)
        k4 = self._state_derivatives(y + dt * k3, forces, torques)
        self.state = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        self.state[3:7] /= np.linalg.norm(self.state[3:7])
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
