"""Formation keeping controller with distributed consensus.

Each drone tracks an offset from a virtual formation center.
The center is agreed upon via a gossip-based consensus protocol.
"""

import logging

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


class FormationController:
    """PD controller for maintaining formation offset."""

    def __init__(
        self,
        drone_id: int,
        formation_offsets: dict[int, NDArray],
        k_p: float = 0.5,
        k_d: float = 0.3,
    ) -> None:
        self.id = drone_id
        self.offsets = formation_offsets  # {drone_id: offset_3d}
        self.k_p = k_p
        self.k_d = k_d

    def compute_command(
        self,
        my_pose: NDArray,
        formation_center: NDArray,
        my_vel: NDArray,
        neighbor_states: dict[int, NDArray] | None = None,
    ) -> NDArray:
        """Compute force command to maintain formation.

        Parameters
        ----------
        my_pose : (3,) or (13,) — current position (first 3 elements used)
        formation_center : (3,) — agreed formation center
        my_vel : (3,) — current velocity
        neighbor_states : unused for PD, available for consensus extensions

        Returns
        -------
        cmd : (3,) — force command in world frame
        """
        desired_pos = formation_center + self.offsets[self.id]
        e_pos = desired_pos - my_pose[:3]
        e_vel = -my_vel

        cmd = self.k_p * e_pos + self.k_d * e_vel
        return cmd


class ConsensusFormationCenter:
    """Distributed average consensus for formation center agreement."""

    def __init__(
        self,
        drone_id: int,
        n_drones: int,
        alpha: float = 0.3,
    ) -> None:
        self.id = drone_id
        self.n = n_drones
        self.alpha = alpha  # consensus step size
        self.estimate = np.zeros(3)

    def update(self, neighbor_estimates: dict[int, NDArray]) -> NDArray:
        """Update center estimate using neighbor gossip.

        Parameters
        ----------
        neighbor_estimates : {drone_id: (3,) estimate}

        Returns
        -------
        estimate : (3,) — updated formation center estimate
        """
        if not neighbor_estimates:
            return self.estimate.copy()

        avg = np.mean(list(neighbor_estimates.values()), axis=0)
        self.estimate += self.alpha * (avg - self.estimate)
        return self.estimate.copy()
