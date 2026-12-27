"""Quaternion-based PD attitude controller.

Classic spacecraft attitude control law using body-frame quaternion error:

    tau_body = kp * q_err.vec - kd * (omega - omega_ref)

where q_err = q_current* ⊗ q_desired is the **body-frame** error quaternion
(Markley & Crassidis, 2014). Its vector part is the rotation axis that takes
the body from its current orientation to the desired one, expressed in body
coordinates — which is what we need because tau is applied in the body frame
and omega is read in the body frame.

Using the world-frame error (q_desired ⊗ q_current*) instead produces a
silent bug: the controller works when the rotation axis happens to coincide
with a shared body/world axis but drives into a limit-cycle spin otherwise.

When q_err.w < 0 the error quaternion is negated to enforce the shortest-arc
rotation (a quaternion and its negative represent the same physical attitude,
so the sign must be chosen consistently or the controller rotates the long
way around).

Conventions match sim.physics.rigid_body_dynamics:
  - Scalar-first quaternions [w, x, y, z]
  - Body-frame angular velocity
  - Torques returned in the body frame
"""

import logging

import numpy as np
from numpy.typing import NDArray

from swarm_inspection_sim.sim.physics.rigid_body_dynamics import _quat_mult

logger = logging.getLogger(__name__)


def quat_conjugate(q: NDArray) -> NDArray:
    """Conjugate of a scalar-first quaternion [w, x, y, z]."""
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_error(q_current: NDArray, q_desired: NDArray) -> NDArray:
    """Shortest-arc **body-frame** error quaternion.

    Returns the Hamilton product q_current* ⊗ q_desired, negated if the
    scalar part is negative so the vector part always points along the
    shorter rotation path. The vector part is expressed in the body frame,
    which is what a body-frame torque controller needs.
    """
    q_err = _quat_mult(quat_conjugate(q_current), q_desired)
    if q_err[0] < 0.0:
        q_err = -q_err
    return q_err


class QuaternionPDController:
    """PD attitude controller producing body-frame torques.

    Parameters
    ----------
    kp : float
        Proportional gain on the error quaternion vector part.
        Higher values yield a stiffer response.
    kd : float
        Derivative gain on the angular rate error.
        Pick kd ≈ 2 * sqrt(kp * I) for critical damping on a diagonal inertia.
    torque_max : float or None
        Per-axis torque saturation [N·m]. None disables saturation.
    """

    def __init__(
        self,
        kp: float = 4.0,
        kd: float = 2.0,
        torque_max: float | None = None,
    ) -> None:
        self.kp = float(kp)
        self.kd = float(kd)
        self.torque_max = torque_max

    def compute_torque(
        self,
        q_current: NDArray,
        q_desired: NDArray,
        omega_body: NDArray,
        omega_desired_body: NDArray | None = None,
    ) -> NDArray:
        """Return body-frame torque command [N·m]."""
        q_err = quat_error(q_current, q_desired)
        omega_ref = np.zeros(3) if omega_desired_body is None else omega_desired_body
        e_omega = omega_body - omega_ref

        tau = self.kp * q_err[1:4] - self.kd * e_omega

        if self.torque_max is not None:
            tau = np.clip(tau, -self.torque_max, self.torque_max)
        return tau
