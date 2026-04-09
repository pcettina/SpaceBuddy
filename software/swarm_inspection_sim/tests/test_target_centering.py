"""Tests for target-centering GNC and swarm ring formation."""

import numpy as np
import pytest

from swarm_inspection_sim.gnc.control.attitude_controller import (
    QuaternionPDController,
    quat_conjugate,
    quat_error,
)
from swarm_inspection_sim.gnc.control.position_controller import PositionPDController
from swarm_inspection_sim.gnc.guidance.target_centering import (
    look_at_quaternion,
    ring_slot,
    rotation_matrix_to_quaternion,
)
from swarm_inspection_sim.sim.physics.rigid_body_dynamics import (
    RigidBody6DOF,
    _quat_mult,
)
from swarm_inspection_sim.swarm.formation.target_orbit import TargetOrbitFormation


def rotate_vector_by_quat(v: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Rotate a 3-vector by a scalar-first quaternion (q * v * q*)."""
    qv = np.array([0.0, v[0], v[1], v[2]])
    q_conj = quat_conjugate(q)
    result = _quat_mult(_quat_mult(q, qv), q_conj)
    return result[1:]


# Rotation matrix to quaternion ------------------------------------------------


class TestRotationMatrixToQuaternion:
    def test_identity(self):
        q = rotation_matrix_to_quaternion(np.eye(3))
        assert abs(q[0] - 1.0) < 1e-10
        assert np.allclose(q[1:], 0.0, atol=1e-10)

    def test_unit_norm_on_random_rotations(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            axis = rng.normal(size=3)
            axis = axis / np.linalg.norm(axis)
            angle = rng.uniform(0.0, np.pi)
            K = np.array([
                [0.0, -axis[2], axis[1]],
                [axis[2], 0.0, -axis[0]],
                [-axis[1], axis[0], 0.0],
            ])
            R = np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)
            q = rotation_matrix_to_quaternion(R)
            assert abs(np.linalg.norm(q) - 1.0) < 1e-9


# Look-at quaternion -----------------------------------------------------------


class TestLookAtQuaternion:
    def test_unit_norm(self):
        q = look_at_quaternion(np.array([1.0, 2.0, 3.0]), np.array([5.0, 5.0, 5.0]))
        assert abs(np.linalg.norm(q) - 1.0) < 1e-9

    def test_body_x_aligns_with_straight_los(self):
        pos = np.array([0.0, 0.0, 0.0])
        target = np.array([5.0, 0.0, 0.0])
        q = look_at_quaternion(pos, target)
        body_x_world = rotate_vector_by_quat(np.array([1.0, 0.0, 0.0]), q)
        np.testing.assert_allclose(body_x_world, [1.0, 0.0, 0.0], atol=1e-9)

    def test_body_x_aligns_with_offset_los(self):
        pos = np.array([0.0, 0.0, 0.0])
        target = np.array([1.0, 1.0, 0.0])
        q = look_at_quaternion(pos, target)
        body_x_world = rotate_vector_by_quat(np.array([1.0, 0.0, 0.0]), q)
        expected = target / np.linalg.norm(target)
        np.testing.assert_allclose(body_x_world, expected, atol=1e-9)

    def test_body_x_aligns_with_oblique_los(self):
        rng = np.random.default_rng(1)
        for _ in range(10):
            pos = rng.normal(size=3)
            target = pos + rng.normal(size=3) * 5.0
            q = look_at_quaternion(pos, target)
            body_x_world = rotate_vector_by_quat(np.array([1.0, 0.0, 0.0]), q)
            expected = (target - pos) / np.linalg.norm(target - pos)
            np.testing.assert_allclose(body_x_world, expected, atol=1e-9)

    def test_identity_when_coincident(self):
        q = look_at_quaternion(np.zeros(3), np.zeros(3))
        assert abs(q[0] - 1.0) < 1e-9


# Quaternion PD attitude controller --------------------------------------------


class TestQuaternionPDController:
    def test_zero_error_zero_torque(self):
        ctrl = QuaternionPDController(kp=2.0, kd=1.0)
        q = np.array([1.0, 0.0, 0.0, 0.0])
        tau = ctrl.compute_torque(q, q, np.zeros(3))
        np.testing.assert_allclose(tau, 0.0, atol=1e-12)

    def test_torque_saturation(self):
        ctrl = QuaternionPDController(kp=100.0, kd=10.0, torque_max=0.5)
        q_current = np.array([1.0, 0.0, 0.0, 0.0])
        q_desired = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])
        tau = ctrl.compute_torque(q_current, q_desired, np.zeros(3))
        assert np.all(np.abs(tau) <= 0.5 + 1e-12)

    def test_closed_loop_converges_from_yaw_offset(self):
        """Body with a 90 deg yaw offset converges to identity."""
        body = RigidBody6DOF(mass=1.0, inertia_tensor=np.eye(3))
        body.state[3:7] = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])
        ctrl = QuaternionPDController(kp=4.0, kd=3.0)
        q_desired = np.array([1.0, 0.0, 0.0, 0.0])
        dt = 0.005
        for _ in range(4000):  # 20 s of sim time
            tau = ctrl.compute_torque(body.state[3:7], q_desired, body.state[10:13])
            body.step(forces=np.zeros(3), torques=tau, dt=dt)
        q_err = quat_error(body.state[3:7], q_desired)
        angle = 2.0 * float(np.arccos(np.clip(abs(q_err[0]), 0.0, 1.0)))
        assert angle < np.deg2rad(2.0), f"Final attitude error {np.degrees(angle):.3f} deg too large"

    def test_closed_loop_body_frame_regression(self):
        """Body rolled 90 deg about body X, target = 90 deg yaw about world Z.

        Regression guard for the body-frame vs world-frame error bug.
        In this configuration body Z is NOT aligned with world Z, so the
        two conventions compute different torque axes. Only the body-frame
        convention converges; the world-frame convention enters a limit
        cycle spin because the torque direction is expressed in the wrong
        frame. If this test fails, check that quat_error uses
        q_current* ⊗ q_desired, NOT q_desired ⊗ q_current*.
        """
        body = RigidBody6DOF(mass=1.0, inertia_tensor=np.diag([2.0, 2.0, 1.5]))
        body.state[3:7] = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0])  # 90 roll about body X
        q_desired = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])  # 90 yaw about world Z
        ctrl = QuaternionPDController(kp=6.0, kd=5.0)
        dt = 0.005
        for _ in range(4000):  # 20 s
            tau = ctrl.compute_torque(body.state[3:7], q_desired, body.state[10:13])
            body.step(forces=np.zeros(3), torques=tau, dt=dt)
        q_err = quat_error(body.state[3:7], q_desired)
        angle = 2.0 * float(np.arccos(np.clip(abs(q_err[0]), 0.0, 1.0)))
        omega_mag = float(np.linalg.norm(body.state[10:13]))
        assert angle < np.deg2rad(2.0), (
            f"Final attitude error {np.degrees(angle):.3f} deg too large "
            f"(body/world frame mismatch suspected)"
        )
        assert omega_mag < 0.05, (
            f"Angular velocity {omega_mag:.3f} rad/s should be near zero "
            f"at convergence; if high, the controller is in a limit cycle"
        )


# Position PD controller -------------------------------------------------------


class TestPositionPDController:
    def test_zero_error_zero_force(self):
        ctrl = PositionPDController(kp=2.0, kd=4.0)
        p = np.array([1.0, 2.0, 3.0])
        f = ctrl.compute_force(p, np.zeros(3), p)
        np.testing.assert_allclose(f, 0.0, atol=1e-12)

    def test_force_saturation(self):
        ctrl = PositionPDController(kp=100.0, kd=0.0, force_max=5.0)
        f = ctrl.compute_force(np.zeros(3), np.zeros(3), np.array([10.0, 0.0, 0.0]))
        assert np.linalg.norm(f) <= 5.0 + 1e-12

    def test_closed_loop_converges(self):
        body = RigidBody6DOF(mass=1.0, inertia_tensor=np.eye(3))
        body.state[0:3] = np.array([5.0, -3.0, 2.0])
        ctrl = PositionPDController(kp=2.0, kd=3.0)
        target = np.array([0.0, 0.0, 0.0])
        dt = 0.005
        for _ in range(4000):  # 20 s
            f = ctrl.compute_force(body.state[0:3], body.state[7:10], target)
            body.step(forces=f, torques=np.zeros(3), dt=dt)
        err = float(np.linalg.norm(body.state[0:3] - target))
        assert err < 0.05, f"Position error {err:.4f} m too large"


# Target orbit formation -------------------------------------------------------


class TestTargetOrbitFormation:
    def test_slots_on_ring_equal_radius(self):
        formation = TargetOrbitFormation(n_drones=5, radius=6.0)
        slots = formation.all_slots(np.zeros(3))
        for s in slots:
            assert abs(np.linalg.norm(s.position) - 6.0) < 1e-9

    def test_slots_are_distinct(self):
        formation = TargetOrbitFormation(n_drones=6, radius=4.0)
        slots = formation.all_slots(np.array([1.0, 2.0, 3.0]))
        positions = np.array([s.position for s in slots])
        for i in range(len(positions)):
            for j in range(i + 1, len(positions)):
                assert np.linalg.norm(positions[i] - positions[j]) > 1e-6

    def test_ring_lies_in_z_plane_with_default_normal(self):
        formation = TargetOrbitFormation(n_drones=6, radius=5.0)
        slots = formation.all_slots(np.array([1.0, 2.0, 3.0]))
        for s in slots:
            assert abs(s.position[2] - 3.0) < 1e-9

    def test_look_quats_point_body_x_at_target(self):
        formation = TargetOrbitFormation(n_drones=4, radius=8.0)
        target = np.zeros(3)
        slots = formation.all_slots(target)
        for s in slots:
            body_x_world = rotate_vector_by_quat(np.array([1.0, 0.0, 0.0]), s.look_quat)
            expected = (target - s.position) / np.linalg.norm(target - s.position)
            np.testing.assert_allclose(body_x_world, expected, atol=1e-9)

    def test_custom_plane_normal(self):
        """Ring in a plane whose normal is +X should have zero X variance."""
        formation = TargetOrbitFormation(
            n_drones=4,
            radius=3.0,
            plane_normal=np.array([1.0, 0.0, 0.0]),
        )
        slots = formation.all_slots(np.zeros(3))
        xs = np.array([s.position[0] for s in slots])
        np.testing.assert_allclose(xs, 0.0, atol=1e-9)
