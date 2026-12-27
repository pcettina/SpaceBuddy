"""World-frame PD position controller for station-keeping and rendezvous.

The control law is the classic second-order PD:

    F = kp * (pos_desired - pos) + kd * (vel_desired - vel)

With mass m, the closed-loop dynamics under this law are a damped harmonic
oscillator with natural frequency omega_n = sqrt(kp / m) and damping ratio
zeta = kd / (2 * sqrt(kp * m)). For critical damping pick kd = 2 * sqrt(kp * m).

The controller outputs a force vector in the world frame. The caller is
responsible for mapping that force to thruster commands (see sim.propulsion
for thrust allocation).
"""

import logging

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


class PositionPDController:
    """PD translational position controller.

    Parameters
    ----------
    kp : float
        Proportional gain [N/m]
    kd : float
        Derivative gain [N·s/m]. For critical damping pick kd = 2 * sqrt(kp * m)
    force_max : float or None
        Saturation on |F| (vector magnitude, not per-axis). None disables saturation.
    """

    def __init__(
        self,
        kp: float = 2.0,
        kd: float = 4.0,
        force_max: float | None = None,
    ) -> None:
        self.kp = float(kp)
        self.kd = float(kd)
        self.force_max = force_max

    def compute_force(
        self,
        pos: NDArray,
        vel: NDArray,
        pos_desired: NDArray,
        vel_desired: NDArray | None = None,
    ) -> NDArray:
        """Return world-frame force command [N]."""
        if vel_desired is None:
            vel_desired = np.zeros(3)
        e_pos = pos_desired - pos
        e_vel = vel_desired - vel
        f = self.kp * e_pos + self.kd * e_vel

        if self.force_max is not None:
            mag = float(np.linalg.norm(f))
            if mag > self.force_max:
                f = f * (self.force_max / mag)
        return f
