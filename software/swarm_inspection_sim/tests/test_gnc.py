"""Tests for GNC foundation (P1) and propulsion (P2) modules."""

import numpy as np
import pytest

from swarm_inspection_sim.sim.physics.rigid_body_dynamics import (
    RigidBody6DOF,
    _quat_mult,
)
from swarm_inspection_sim.sim.propulsion.propellant_budget import PropellantBudget


# ─── Rigid Body Dynamics ─────────────────────────────────────────────────────

class TestRigidBody6DOF:
    """Tests for 6-DOF rigid body dynamics."""

    def test_zero_force_preserves_position(self):
        """Zero forces and torques on a body at rest should not move it."""
        body = RigidBody6DOF(mass=10.0, inertia_tensor=np.eye(3))
        state_before = body.state.copy()
        body.step(forces=np.zeros(3), torques=np.zeros(3), dt=0.1)
        np.testing.assert_array_almost_equal(body.state, state_before)

    def test_constant_velocity_integration(self):
        """A body with initial velocity and no forces should translate linearly."""
        body = RigidBody6DOF(mass=1.0, inertia_tensor=np.eye(3))
        body.state[7:10] = [1.0, 0.0, 0.0]  # vx = 1 m/s
        dt = 0.01
        for _ in range(100):
            body.step(forces=np.zeros(3), torques=np.zeros(3), dt=dt)
        # After 1s at 1 m/s, x ≈ 1.0
        assert abs(body.state[0] - 1.0) < 1e-6

    def test_quaternion_remains_normalized(self):
        """Quaternion norm should stay at 1.0 after integration with torque."""
        body = RigidBody6DOF(mass=1.0, inertia_tensor=np.eye(3))
        for _ in range(500):
            body.step(
                forces=np.zeros(3),
                torques=np.array([0.1, -0.05, 0.02]),
                dt=0.01,
            )
        q_norm = np.linalg.norm(body.state[3:7])
        assert abs(q_norm - 1.0) < 1e-10

    def test_force_produces_acceleration(self):
        """A net force should accelerate the body: a = F/m."""
        mass = 5.0
        body = RigidBody6DOF(mass=mass, inertia_tensor=np.eye(3))
        F = np.array([10.0, 0.0, 0.0])
        body.step(forces=F, torques=np.zeros(3), dt=1.0)
        expected_vx = 10.0 / mass  # 2.0 m/s
        assert abs(body.state[7] - expected_vx) < 1e-10

    def test_torque_produces_angular_acceleration(self):
        """A net torque should produce angular velocity change."""
        I = np.diag([2.0, 2.0, 1.0])
        body = RigidBody6DOF(mass=1.0, inertia_tensor=I)
        T = np.array([0.0, 0.0, 1.0])  # torque about z
        body.step(forces=np.zeros(3), torques=T, dt=1.0)
        # alpha_z = Tz / Izz = 1.0 / 1.0 = 1.0 rad/s^2
        assert abs(body.state[12] - 1.0) < 1e-10

    def test_reset_to_default(self):
        """Reset should return body to origin with identity orientation."""
        body = RigidBody6DOF(mass=1.0, inertia_tensor=np.eye(3))
        body.step(forces=np.ones(3), torques=np.ones(3), dt=1.0)
        body.reset()
        expected = np.zeros(13)
        expected[3] = 1.0
        np.testing.assert_array_equal(body.state, expected)

    def test_reset_to_custom_state(self):
        """Reset with a custom state should set that state."""
        body = RigidBody6DOF(mass=1.0, inertia_tensor=np.eye(3))
        custom = np.arange(13, dtype=float)
        body.reset(custom)
        np.testing.assert_array_equal(body.state, custom)


class TestQuaternionMultiply:
    """Tests for quaternion Hamilton product."""

    def test_identity_product(self):
        """q * identity = q."""
        q = np.array([0.5, 0.5, 0.5, 0.5])
        identity = np.array([1.0, 0.0, 0.0, 0.0])
        result = _quat_mult(q, identity)
        np.testing.assert_array_almost_equal(result, q)

    def test_inverse_product(self):
        """q * q_conjugate = identity (for unit quaternions)."""
        q = np.array([0.5, 0.5, 0.5, 0.5])
        q_conj = np.array([0.5, -0.5, -0.5, -0.5])
        result = _quat_mult(q, q_conj)
        np.testing.assert_array_almost_equal(result, [1, 0, 0, 0], decimal=10)


# ─── Propellant Budget ────────────────────────────────────────────────────────

class TestPropellantBudget:
    """Tests for the xenon propellant budget tracker."""

    def test_initial_delta_v_positive(self):
        """With propellant remaining, delta-V should be positive."""
        budget = PropellantBudget(n_thrusters=4, xe_mass_kg=1.0, isp_s=2150)
        dv = budget.delta_v_remaining(dry_mass_kg=20.0)
        assert dv > 0

    def test_consumption_reduces_mass(self):
        """Consuming propellant should decrease remaining mass."""
        budget = PropellantBudget(n_thrusters=4, xe_mass_kg=1.0)
        initial = budget.total_remaining_kg()
        budget.consume(thruster_id=0, mdot=0.001, dt=1.0)
        assert budget.total_remaining_kg() < initial

    def test_consumption_cannot_go_negative(self):
        """Propellant mass should never go below zero."""
        budget = PropellantBudget(n_thrusters=1, xe_mass_kg=0.001)
        budget.consume(thruster_id=0, mdot=1.0, dt=10.0)
        assert budget.xe[0] >= 0.0

    def test_delta_v_zero_when_empty(self):
        """Delta-V should be zero when no propellant remains."""
        budget = PropellantBudget(n_thrusters=1, xe_mass_kg=0.001)
        budget.consume(thruster_id=0, mdot=1.0, dt=10.0)
        dv = budget.delta_v_remaining(dry_mass_kg=20.0)
        assert dv == 0.0

    def test_equal_distribution(self):
        """Initial propellant should be equally distributed."""
        budget = PropellantBudget(n_thrusters=4, xe_mass_kg=2.0)
        for x in budget.xe:
            assert abs(x - 0.5) < 1e-10

    def test_report_returns_dict(self):
        """Report should return a dict with per-thruster data."""
        budget = PropellantBudget(n_thrusters=4, xe_mass_kg=1.0)
        report = budget.report()
        assert isinstance(report, dict)
        assert len(report) == 4

    def test_tsiolkovsky_equation(self):
        """Verify delta-V against hand-calculated Tsiolkovsky value."""
        isp = 2150.0
        g0 = 9.80665
        dry = 20.0
        xe = 1.0
        expected_dv = isp * g0 * np.log((dry + xe) / dry)

        budget = PropellantBudget(n_thrusters=1, xe_mass_kg=xe, isp_s=isp)
        dv = budget.delta_v_remaining(dry_mass_kg=dry)
        assert abs(dv - expected_dv) < 1e-6
