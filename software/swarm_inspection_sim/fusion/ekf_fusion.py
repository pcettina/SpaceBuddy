"""Extended Kalman Filter for multi-drone pose fusion.

Fuses pose estimates from multiple drones, weighting each
by its individual estimate covariance.

State vector: [x, y, z, qw, qx, qy, qz, vx, vy, vz, wx, wy, wz] (13)
Measurement:  [x, y, z, qx, qy, qz] (6)
"""

import logging

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


class MultiDroneEKF:
    """Extended Kalman Filter fusing multi-drone pose measurements."""

    def __init__(
        self,
        state_dim: int = 13,
        Q_scale: float = 1e-4,
        R_scale: float = 1e-2,
    ) -> None:
        self.n = state_dim

        # State and covariance
        self.x = np.zeros(state_dim)
        self.x[3] = 1.0  # quaternion w = 1
        self.P = np.eye(state_dim) * 0.1

        # Noise matrices
        self.Q = np.eye(state_dim) * Q_scale   # process noise
        self.R = np.eye(6) * R_scale            # measurement noise

    def predict(self, dt: float) -> None:
        """Constant-velocity prediction step."""
        F = np.eye(self.n)
        F[0:3, 7:10] = np.eye(3) * dt  # position += velocity * dt

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.Q

        # Renormalize quaternion
        q_norm = np.linalg.norm(self.x[3:7])
        if q_norm > 1e-9:
            self.x[3:7] /= q_norm

        logger.debug("EKF predict: t+=%.4f", dt)

    def update(
        self,
        pose_measurement_6dof: NDArray,
        drone_confidence: float = 1.0,
    ) -> NDArray:
        """Kalman update with a 6-DOF pose measurement.

        Parameters
        ----------
        pose_measurement_6dof : (6,) — [x, y, z, qx, qy, qz]
        drone_confidence : float — 0..1 confidence scaling factor

        Returns
        -------
        state : (13,) — updated state estimate
        """
        # Observation matrix: maps state to measurement
        H = np.zeros((6, self.n))
        H[0:3, 0:3] = np.eye(3)   # position
        H[3:6, 4:7] = np.eye(3)   # quaternion vector part (qx, qy, qz)

        # Scale measurement noise by confidence
        R_scaled = self.R / max(drone_confidence, 1e-6)

        z = pose_measurement_6dof
        y = z - H @ self.x               # innovation
        S = H @ self.P @ H.T + R_scaled  # innovation covariance
        K = self.P @ H.T @ np.linalg.inv(S)  # Kalman gain

        self.x = self.x + K @ y
        self.P = (np.eye(self.n) - K @ H) @ self.P

        # Renormalize quaternion
        q_norm = np.linalg.norm(self.x[3:7])
        if q_norm > 1e-9:
            self.x[3:7] /= q_norm

        logger.debug("EKF update: conf=%.2f", drone_confidence)
        return self.x.copy()

    def get_state(self) -> NDArray:
        """Return current state estimate."""
        return self.x.copy()

    def get_covariance(self) -> NDArray:
        """Return current state covariance."""
        return self.P.copy()
