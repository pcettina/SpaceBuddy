"""Tests for LiDAR sensor (P3) and perception (P4) modules."""

import numpy as np
import pytest

from swarm_inspection_sim.sim.sensors.lidar_noise_model import LidarNoiseModel


# ─── LiDAR Noise Model ───────────────────────────────────────────────────────

class TestLidarNoiseModel:
    """Tests for the parameterized LiDAR noise model."""

    def test_output_shape_preserved(self, random_point_cloud):
        """Noise model output should have same number of columns (3)."""
        model = LidarNoiseModel(dropout_prob=0.0)
        result = model.apply(random_point_cloud)
        assert result.shape[1] == 3

    def test_dropout_reduces_points(self, random_point_cloud):
        """Dropout should reduce point count on average."""
        model = LidarNoiseModel(dropout_prob=0.5, range_noise_std=0.0)
        rng = np.random.default_rng(42)
        np.random.seed(42)
        result = model.apply(random_point_cloud)
        assert len(result) < len(random_point_cloud)

    def test_zero_noise_preserves_points(self):
        """With all noise disabled, points should be unchanged."""
        pts = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        model = LidarNoiseModel(
            range_noise_std=0.0, dropout_prob=0.0,
            multipath_prob=0.0, motion_blur_threshold=999.0,
        )
        result = model.apply(pts, angular_velocity=0.0)
        np.testing.assert_array_equal(result, pts)

    def test_empty_input(self):
        """Empty point cloud should return empty array."""
        model = LidarNoiseModel()
        result = model.apply(np.empty((0, 3)))
        assert len(result) == 0

    def test_noise_adds_variance(self, random_point_cloud):
        """Range noise should increase the variance of the point positions."""
        model = LidarNoiseModel(
            range_noise_std=1.0, dropout_prob=0.0,
            motion_blur_threshold=999.0,
        )
        np.random.seed(123)
        result = model.apply(random_point_cloud)
        # The noised points should differ from the originals
        diff = np.linalg.norm(result - random_point_cloud, axis=1)
        assert np.mean(diff) > 0.1

    def test_motion_blur_below_threshold(self, random_point_cloud):
        """Below blur threshold, motion blur should not apply."""
        model = LidarNoiseModel(
            range_noise_std=0.0, dropout_prob=0.0,
            motion_blur_threshold=1.0,
        )
        result = model.apply(random_point_cloud, angular_velocity=0.5)
        np.testing.assert_array_equal(result, random_point_cloud)

    def test_motion_blur_above_threshold(self, random_point_cloud):
        """Above blur threshold, points should be scattered."""
        model = LidarNoiseModel(
            range_noise_std=0.0, dropout_prob=0.0,
            motion_blur_threshold=0.1,
        )
        np.random.seed(42)
        result = model.apply(random_point_cloud, angular_velocity=5.0)
        diff = np.linalg.norm(result - random_point_cloud, axis=1)
        assert np.mean(diff) > 0.01


# ─── ICP Pose Estimator (requires Open3D) ────────────────────────────────────

try:
    import open3d as o3d
    HAS_OPEN3D = True
except ImportError:
    HAS_OPEN3D = False


@pytest.mark.skipif(not HAS_OPEN3D, reason="Open3D not installed")
class TestICPPoseEstimator:
    """Tests for ICP registration (require Open3D + mesh file)."""

    @pytest.fixture
    def simple_mesh_path(self, tmp_path):
        """Create a simple box mesh for testing."""
        mesh = o3d.geometry.TriangleMesh.create_box(1.0, 1.0, 1.0)
        path = tmp_path / "test_box.obj"
        o3d.io.write_triangle_mesh(str(path), mesh)
        return str(path)

    def test_identity_registration(self, simple_mesh_path):
        """ICP of a cloud against its own model should yield near-identity."""
        from swarm_inspection_sim.perception.pose.icp_pose_estimator import (
            ICPPoseEstimator,
        )
        estimator = ICPPoseEstimator(simple_mesh_path, voxel_size=0.05)

        # Sample points from the same mesh
        mesh = o3d.io.read_triangle_mesh(simple_mesh_path)
        pcd = mesh.sample_points_uniformly(5000)
        points = np.asarray(pcd.points)

        T, fitness, rmse = estimator.estimate(points)
        assert fitness > 0.5
        # Transform should be close to identity
        np.testing.assert_array_almost_equal(T, np.eye(4), decimal=1)

    def test_fitness_metric_range(self, simple_mesh_path):
        """Fitness should be between 0 and 1."""
        from swarm_inspection_sim.perception.pose.icp_pose_estimator import (
            ICPPoseEstimator,
        )
        estimator = ICPPoseEstimator(simple_mesh_path, voxel_size=0.05)
        mesh = o3d.io.read_triangle_mesh(simple_mesh_path)
        pcd = mesh.sample_points_uniformly(5000)
        _, fitness, _ = estimator.estimate(np.asarray(pcd.points))
        assert 0.0 <= fitness <= 1.0
