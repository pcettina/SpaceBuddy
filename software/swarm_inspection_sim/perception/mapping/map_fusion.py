"""Multi-drone point cloud fusion into a unified 3D map.

Transforms and merges scans from multiple drones using known poses,
then outputs a voxelized occupancy map with surface normals.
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
    logger.warning("Open3D not installed — MultiDroneMapFusion unavailable")


class MultiDroneMapFusion:
    """Fuse point clouds from multiple drones into a global map."""

    def __init__(self, voxel_size: float = 0.05) -> None:
        if not HAS_OPEN3D:
            raise RuntimeError("Open3D is required for MultiDroneMapFusion")

        self.voxel = voxel_size
        self.global_map = o3d.geometry.PointCloud()

    def add_scan(
        self,
        points_nx3: NDArray,
        drone_pose_4x4: NDArray,
    ) -> None:
        """Add a scan to the global map, transformed by drone pose."""
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points_nx3)
        pcd.transform(drone_pose_4x4)
        self.global_map += pcd
        logger.debug(
            "Added %d points, global map now %d points",
            len(points_nx3), len(self.global_map.points),
        )

    def get_map(self, downsample: bool = True) -> "o3d.geometry.PointCloud":
        """Return the fused map, optionally voxel-downsampled."""
        if downsample:
            return self.global_map.voxel_down_sample(self.voxel)
        return self.global_map

    def compute_surface_normals(self) -> "o3d.geometry.PointCloud":
        """Estimate surface normals on the fused map."""
        m = self.get_map()
        m.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=self.voxel * 2, max_nn=30))
        logger.info("Normals estimated for %d map points", len(m.points))
        return m

    def reset(self) -> None:
        """Clear the global map."""
        self.global_map = o3d.geometry.PointCloud()
