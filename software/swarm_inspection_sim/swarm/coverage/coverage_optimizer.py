"""Coverage sector assignment via the Hungarian algorithm.

Assigns viewing sectors to drones to maximize target coverage,
minimizing total angular slew cost. Re-solves when the swarm
topology changes (drone added/removed).
"""

import logging

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

logger = logging.getLogger(__name__)


class CoverageOptimizer:
    """Assign drones to inspection sectors using optimal matching."""

    def __init__(self, n_sectors: int) -> None:
        self.n_sectors = n_sectors

    def assign(
        self,
        drone_poses: list[NDArray],
        sector_centers: list[NDArray],
    ) -> dict[int, int]:
        """Solve drone-to-sector assignment minimizing total angular cost.

        Parameters
        ----------
        drone_poses : list of (6,) or (3,) arrays — [x,y,z, dx,dy,dz]
            Position (first 3) and pointing direction (next 3) per drone.
            If only 3 elements, pointing is assumed along +x body axis.
        sector_centers : list of (3,) arrays — world positions of sectors

        Returns
        -------
        assignment : dict mapping drone_id -> sector_id
        """
        n_drones = len(drone_poses)
        n_sectors = len(sector_centers)
        cost = np.zeros((n_drones, n_sectors))

        for i, pose in enumerate(drone_poses):
            pos = pose[:3]
            # Pointing direction: use elements 3:6 if available, else +x
            if len(pose) >= 6:
                pointing = pose[3:6]
                norm = np.linalg.norm(pointing)
                if norm > 1e-9:
                    pointing = pointing / norm
                else:
                    pointing = np.array([1.0, 0.0, 0.0])
            else:
                pointing = np.array([1.0, 0.0, 0.0])

            for j, sector in enumerate(sector_centers):
                vec = sector - pos
                dist = np.linalg.norm(vec)
                if dist > 1e-9:
                    vec = vec / dist
                    cost[i, j] = np.arccos(np.clip(np.dot(pointing, vec), -1, 1))
                else:
                    cost[i, j] = 0.0

        row_ind, col_ind = linear_sum_assignment(cost)
        assignment = dict(zip(row_ind.tolist(), col_ind.tolist()))

        logger.info(
            "Coverage assignment: %d drones -> %d sectors, total cost=%.2f rad",
            n_drones, n_sectors, cost[row_ind, col_ind].sum(),
        )
        return assignment
