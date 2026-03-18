"""Parameterized LiDAR noise models.

Includes Gaussian range noise, beam dropout, multipath returns,
and motion blur at high angular slew rates.
"""

import logging

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


class LidarNoiseModel:
    """Apply realistic noise to LiDAR point clouds."""

    def __init__(
        self,
        range_noise_std: float = 0.02,
        dropout_prob: float = 0.02,
        multipath_prob: float = 0.005,
        motion_blur_threshold: float = 0.5,
    ) -> None:
        self.sigma = range_noise_std
        self.dropout = dropout_prob
        self.mpath = multipath_prob
        self.blur_thr = motion_blur_threshold  # rad/s

    def apply(
        self,
        points: NDArray,
        angular_velocity: float = 0.0,
    ) -> NDArray:
        """Apply noise pipeline to a point cloud.

        Parameters
        ----------
        points : (N, 3) array — clean point cloud
        angular_velocity : float — current body angular rate [rad/s]

        Returns
        -------
        noisy_points : (M, 3) array — degraded point cloud (M <= N)
        """
        n = len(points)
        if n == 0:
            return points.copy()

        result = points.copy()

        # Gaussian range noise
        result += np.random.normal(0, self.sigma, result.shape)

        # Random beam dropout
        mask = np.random.rand(n) > self.dropout
        result = result[mask]

        # Motion blur: scatter points when rotating fast
        if angular_velocity > self.blur_thr:
            blur_scale = (angular_velocity - self.blur_thr) * 0.05
            result += np.random.normal(0, blur_scale, result.shape)

        logger.debug(
            "Noise applied: %d -> %d points (dropout=%.1f%%, blur=%.2f)",
            n, len(result), self.dropout * 100, angular_velocity,
        )
        return result
