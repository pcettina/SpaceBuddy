"""Tests for thrust allocation and the quaternion rotation helpers."""

import numpy as np
import pytest

from swarm_inspection_sim.gnc.control.thrust_allocation import (
    AllocationResult,
    ThrustAllocator,
    apply_allocation,
    quaternion_to_rotation_matrix,
    rotate_body_to_world,
    rotate_world_to_body,
)
from swarm_inspection_sim.sim.propulsion.thruster_layout import ThrusterLayout


# Quaternion / rotation helpers ------------------------------------------------


class TestQuaternionRotationHelpers:
    def test_identity_quaternion_is_identity_matrix(self):
        R = quaternion_to_rotation_matrix(np.array([1.0, 0.0, 0.0, 0.0]))
        np.testing.assert_allclose(R, np.eye(3), atol=1e-12)

    def test_90_yaw_rotates_x_to_y(self):
        # 90 deg yaw about Z: q = [cos(45), 0, 0, sin(45)]
        q = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])
        R = quaternion_to_rotation_matrix(q)
        x_body = np.array([1.0, 0.0, 0.0])
        x_world = R @ x_body
        np.testing.assert_allclose(x_world, [0.0, 1.0, 0.0], atol=1e-12)

    def test_rotation_matrix_is_orthogonal(self):
        rng = np.random.default_rng(0)
        for _ in range(10):
            q = rng.normal(size=4)
            q = q / np.linalg.norm(q)
            R = quaternion_to_rotation_matrix(q)
            np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-10)

    def test_world_to_body_is_inverse_of_body_to_world(self):
        rng = np.random.default_rng(2)
        for _ in range(10):
            q = rng.normal(size=4)
            q = q / np.linalg.norm(q)
            v = rng.normal(size=3)
            v_body = rotate_world_to_body(v, q)
            v_world_back = rotate_body_to_world(v_body, q)
            np.testing.assert_allclose(v_world_back, v, atol=1e-10)


# Thrust allocator -------------------------------------------------------------


@pytest.fixture
def arch_angel_B():
    """Effectiveness matrix for the default 12-thruster dual-ring layout."""
    layout = ThrusterLayout().compute()
    return layout.B, layout.max_thrust_N


class TestThrustAllocator:
    def test_zero_wrench_zero_thrust(self, arch_angel_B):
        B, u_max = arch_angel_B
        allocator = ThrustAllocator(B=B, u_max=u_max)
        result = allocator.allocate(np.zeros(6))
        np.testing.assert_allclose(result.u, 0.0, atol=1e-9)
        np.testing.assert_allclose(result.wrench_achieved, 0.0, atol=1e-9)

    def test_feasible_wrench_is_recovered(self, arch_angel_B):
        """A wrench achievable by a convex combination of thrusters should be delivered exactly."""
        B, u_max = arch_angel_B
        allocator = ThrustAllocator(B=B, u_max=u_max)
        # Pick a small +Z body torque the layout can produce
        commanded = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.1])
        result = allocator.allocate(commanded)
        err = float(np.linalg.norm(result.wrench_achieved - commanded))
        assert err < 1e-6, f"Feasible wrench not recovered, residual {err}"
        assert not result.saturated

    def test_saturation_detected(self, arch_angel_B):
        """Asking for an impossibly large wrench should trigger saturation."""
        B, u_max = arch_angel_B
        allocator = ThrustAllocator(B=B, u_max=u_max)
        # Ask for 100 N of +X force; max achievable is ~6 thrusters * 0.5 N = 3 N
        commanded = np.array([100.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        result = allocator.allocate(commanded)
        assert result.saturated
        # Achieved force should be bounded by total thrust authority
        assert np.linalg.norm(result.wrench_achieved[0:3]) <= 0.5 * 12 + 1e-6

    def test_nonnegative_thrusts(self, arch_angel_B):
        """All thrust magnitudes must be nonnegative (unidirectional thrusters)."""
        rng = np.random.default_rng(4)
        B, u_max = arch_angel_B
        allocator = ThrustAllocator(B=B, u_max=u_max)
        for _ in range(20):
            commanded = rng.normal(size=6)
            result = allocator.allocate(commanded)
            assert np.all(result.u >= -1e-9), f"Got negative thrust: {result.u.min()}"

    def test_thrusts_within_upper_bound(self, arch_angel_B):
        B, u_max = arch_angel_B
        allocator = ThrustAllocator(B=B, u_max=u_max)
        commanded = np.array([50.0, 50.0, 0.0, 0.0, 0.0, 0.0])
        result = allocator.allocate(commanded)
        assert np.all(result.u <= u_max + 1e-9)

    def test_invalid_B_shape_raises(self):
        with pytest.raises(ValueError):
            ThrustAllocator(B=np.zeros((5, 12)))

    def test_invalid_wrench_shape_raises(self, arch_angel_B):
        B, u_max = arch_angel_B
        allocator = ThrustAllocator(B=B, u_max=u_max)
        with pytest.raises(ValueError):
            allocator.allocate(np.zeros(5))


# apply_allocation wrapper -----------------------------------------------------


class TestApplyAllocation:
    def test_identity_attitude_passes_force_through(self, arch_angel_B):
        """With identity attitude, world and body frames agree."""
        B, u_max = arch_angel_B
        allocator = ThrustAllocator(B=B, u_max=u_max)
        q_identity = np.array([1.0, 0.0, 0.0, 0.0])
        f_world = np.array([0.2, 0.0, 0.0])  # small, feasible
        tau_body = np.zeros(3)
        f_world_r, tau_body_r, u, sat = apply_allocation(
            f_world, tau_body, q_identity, allocator
        )
        # Achieved body-frame force should match the world-frame command
        # to within the allocator's residual (small for a feasible request)
        assert np.linalg.norm(f_world_r - f_world) < 5e-2

    def test_rotated_attitude_preserves_world_force(self, arch_angel_B):
        """A world-frame +X force should remain +X regardless of body attitude."""
        B, u_max = arch_angel_B
        allocator = ThrustAllocator(B=B, u_max=u_max)
        # 90 deg yaw: body X points along world Y
        q = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])
        f_world = np.array([0.3, 0.0, 0.0])
        tau_body = np.zeros(3)
        f_world_r, _, _, _ = apply_allocation(f_world, tau_body, q, allocator)
        # The realized world force should still point along +X, not +Y
        assert f_world_r[0] > 0.25
        assert abs(f_world_r[1]) < 0.05
