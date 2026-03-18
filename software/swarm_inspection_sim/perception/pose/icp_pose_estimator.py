"""Iterative Closest Point (ICP) pose estimator.

Aligns incoming LiDAR scans to a reference spacecraft model
and returns the 6-DOF relative pose transformation.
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
    logger.warning("Open3D not installed — ICPPoseEstimator unavailable")


class ICPPoseEstimator:
    """Point-to-plane ICP registration against a reference mesh."""

    def __init__(
        self,
        reference_mesh_path: str,
        voxel_size: float = 0.05,
        max_iterations: int = 50,
    ) -> None:
        if not HAS_OPEN3D:
            raise RuntimeError("Open3D is required for ICPPoseEstimator")

        mesh = o3d.io.read_triangle_mesh(reference_mesh_path)
        self.ref_pcd = mesh.sample_points_uniformly(50000)
        self.ref_pcd = self.ref_pcd.voxel_down_sample(voxel_size)
        self.ref_pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=voxel_size * 2, max_nn=30))

        self.voxel = voxel_size
        self.max_iter = max_iterations
        self.T_est = np.eye(4)  # running pose estimate

        logger.info(
            "ICP estimator initialized: %d ref points, voxel=%.3fm",
            len(self.ref_pcd.points), voxel_size,
        )

    def estimate(
        self,
        scan_points_nx3: NDArray,
    ) -> tuple[NDArray, float, float]:
        """Register a scan against the reference model.

        Parameters
        ----------
        scan_points_nx3 : (N, 3) array — incoming LiDAR scan

        Returns
        -------
        T : (4, 4) array — estimated transformation (scan -> reference)
        fitness : float — fraction of inlier correspondences
        rmse : float — inlier root mean square error
        """
        scan = o3d.geometry.PointCloud()
        scan.points = o3d.utility.Vector3dVector(scan_points_nx3)
        scan = scan.voxel_down_sample(self.voxel)

        result = o3d.pipelines.registration.registration_icp(
            scan,
            self.ref_pcd,
            max_correspondence_distance=self.voxel * 2,
            init=self.T_est,
            estimation_method=(
                o3d.pipelines.registration
                .TransformationEstimationPointToPlane()
            ),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(
                max_iteration=self.max_iter),
        )

        self.T_est = result.transformation
        fitness = result.fitness
        rmse = result.inlier_rmse

        logger.info("ICP: fitness=%.3f, RMSE=%.4f", fitness, rmse)
        return self.T_est.copy(), fitness, rmse
