"""Ray-cast LiDAR simulator using Open3D.

Loads a spacecraft mesh, casts rays from the drone pose,
and returns noisy point clouds for perception algorithm testing.
"""

import logging

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

try:
    import open3d as o3d
    HAS_OPEN3D = True
except ImportError:
    HAS_OPEN3D = False
    logger.warning("Open3D not installed — LidarSimulator unavailable")


class LidarSimulator:
    """Simulated scanning LiDAR using Open3D ray-casting."""

    def __init__(
        self,
        mesh_path: str,
        angular_res_deg: float = 0.1,
        fov_deg: float = 120.0,
        max_range: float = 100.0,
        noise_std: float = 0.02,
    ) -> None:
        if not HAS_OPEN3D:
            raise RuntimeError("Open3D is required for LidarSimulator")

        mesh = o3d.io.read_triangle_mesh(mesh_path)
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(
            o3d.t.geometry.TriangleMesh.from_legacy(mesh))

        self.res = np.deg2rad(angular_res_deg)
        self.fov = np.deg2rad(fov_deg)
        self.r_max = max_range
        self.noise = noise_std

        logger.info(
            "LiDAR initialized: FOV=%.0f°, res=%.2f°, range=%.0fm",
            fov_deg, angular_res_deg, max_range,
        )

    def scan(self, drone_pose_4x4: NDArray) -> NDArray:
        """Cast rays from drone pose and return hit points.

        Parameters
        ----------
        drone_pose_4x4 : (4, 4) array — drone pose in world frame

        Returns
        -------
        points : (N, 3) array — hit points in world frame
        """
        # Build ray directions in sensor frame
        angles = np.arange(-self.fov / 2, self.fov / 2, self.res)
        az, el = np.meshgrid(angles, angles)
        dirs = np.stack([
            np.cos(el) * np.cos(az),
            np.cos(el) * np.sin(az),
            np.sin(el),
        ], axis=-1).reshape(-1, 3)

        # Transform to world frame
        R = drone_pose_4x4[:3, :3]
        t = drone_pose_4x4[:3, 3]
        origins = np.tile(t, (len(dirs), 1))
        dirs_world = (R @ dirs.T).T

        rays = o3d.core.Tensor(
            np.hstack([origins, dirs_world]).astype(np.float32),
            dtype=o3d.core.Dtype.Float32,
        )
        hits = self.scene.cast_rays(rays)

        depths = hits['t_hit'].numpy()
        valid = depths < self.r_max
        pts = origins[valid] + depths[valid, None] * dirs_world[valid]

        # Add Gaussian range noise
        pts += np.random.normal(0, self.noise, pts.shape)

        logger.debug("LiDAR scan: %d rays, %d hits", len(dirs), len(pts))
        return pts
