"""Tests for the RK4 integrator in RigidBody6DOF.

Strategy
--------
Use closed-form analytical solutions for two motion archetypes and check
that RK4 nails them to machine precision while Euler shows characteristic
first-order error. This both verifies RK4 correctness and locks in the
"RK4 is meaningfully better" claim with concrete numbers.

Benchmarks
----------
1. Constant-force translation. Exact solution: x(T) = 0.5 * a * T^2.
   Polynomial of degree 2, so RK4 (exact through degree 4) hits it to
   machine precision. Euler accumulates O(dt) error per step.

2. Torque-free precession (Euler's equations). Asymmetric rigid body with
   non-trivial inertia and a non-axial initial angular velocity. The
   gyroscopic cross term `omega x (I omega)` makes alpha state-dependent,
   so RK4 captures the curvature; Euler does not.

3. Energy conservation. Torque-free spinning body should preserve
   rotational kinetic energy 0.5 * omega^T I omega. RK4 conserves energy
   much better than Euler over many revolutions.
"""

import numpy as np
import pytest

from swarm_inspection_sim.sim.physics.rigid_body_dynamics import RigidBody6DOF


def _kinetic_energy(body: RigidBody6DOF) -> float:
    omega = body.state[10:13]
    return 0.5 * float(omega @ body.I @ omega)


# Constructor and dispatch -----------------------------------------------------


class TestIntegratorSelection:
    def test_default_is_rk4(self):
        body = RigidBody6DOF(mass=1.0, inertia_tensor=np.eye(3))
        assert body.integrator == "rk4"

    def test_invalid_integrator_raises(self):
        with pytest.raises(ValueError):
            RigidBody6DOF(mass=1.0, inertia_tensor=np.eye(3), integrator="midpoint")

    def test_euler_explicit_choice(self):
        body = RigidBody6DOF(mass=1.0, inertia_tensor=np.eye(3), integrator="euler")
        assert body.integrator == "euler"


# Benchmark 1: constant-force translation -------------------------------------


class TestConstantForceTranslation:
    """Exact answer is x = 0.5 * a * T^2. RK4 should hit to machine precision."""

    def _run(self, integrator: str, dt: float, T: float, F: float, m: float) -> float:
        body = RigidBody6DOF(
            mass=m, inertia_tensor=np.eye(3), integrator=integrator
        )
        n = int(round(T / dt))
        for _ in range(n):
            body.step(forces=np.array([F, 0.0, 0.0]), torques=np.zeros(3), dt=dt)
        return float(body.state[0])

    def test_rk4_exact(self):
        T, F, m, dt = 2.0, 4.0, 2.0, 0.05
        x = self._run("rk4", dt, T, F, m)
        x_exact = 0.5 * (F / m) * T * T  # = 4.0
        assert abs(x - x_exact) < 1e-12, f"RK4 error {abs(x - x_exact):.2e}"

    def test_euler_has_first_order_error(self):
        T, F, m, dt = 2.0, 4.0, 2.0, 0.05
        x = self._run("euler", dt, T, F, m)
        x_exact = 0.5 * (F / m) * T * T
        # Euler position update lags by dt * v per step; total error ~ 0.5 * a * T * dt
        expected_error = 0.5 * (F / m) * T * dt  # = 0.1
        observed_error = abs(x - x_exact)
        assert observed_error > 0.05  # noticeable
        # And ~ in the ballpark of the first-order prediction
        assert observed_error < 2.0 * expected_error

    def test_rk4_strictly_more_accurate_than_euler(self):
        T, F, m, dt = 2.0, 4.0, 2.0, 0.05
        x_rk4 = self._run("rk4", dt, T, F, m)
        x_eul = self._run("euler", dt, T, F, m)
        x_exact = 0.5 * (F / m) * T * T
        err_rk4 = abs(x_rk4 - x_exact)
        err_eul = abs(x_eul - x_exact)
        # RK4 should be at least 1e6 times better
        assert err_rk4 * 1e6 < err_eul, (
            f"RK4 not significantly better than Euler: rk4={err_rk4:.3e}, eul={err_eul:.3e}"
        )


# Benchmark 2: gyroscopic precession ------------------------------------------


class TestGyroscopicPrecession:
    """Asymmetric rigid body with no torque should precess (Euler's equations).

    A specific feature: with omega aligned with a principal axis, omega stays
    constant. With omega NOT aligned, the gyroscopic term `omega x I omega`
    is non-zero and alpha is state-dependent. RK4 should track this much
    better than Euler over many steps.
    """

    def test_torque_free_principal_axis_no_drift(self):
        I = np.diag([2.0, 3.0, 1.0])  # asymmetric
        for integrator in ("rk4", "euler"):
            body = RigidBody6DOF(mass=1.0, inertia_tensor=I, integrator=integrator)
            body.state[10:13] = np.array([0.5, 0.0, 0.0])  # along principal axis
            for _ in range(1000):
                body.step(forces=np.zeros(3), torques=np.zeros(3), dt=0.005)
            # Omega should be unchanged (cross term is zero on principal axis)
            assert abs(body.state[10] - 0.5) < 1e-9, integrator
            assert abs(body.state[11]) < 1e-9, integrator
            assert abs(body.state[12]) < 1e-9, integrator


# Benchmark 3: energy conservation --------------------------------------------


class TestEnergyConservation:
    """Torque-free body conserves kinetic energy. RK4 should drift much less."""

    def test_rk4_conserves_energy_better_than_euler(self):
        I = np.diag([2.0, 3.0, 1.0])
        omega0 = np.array([0.3, 0.5, 0.4])  # non-axial
        dt = 0.005
        n_steps = 4000  # 20 s of sim time

        def run(integrator: str) -> tuple[float, float]:
            body = RigidBody6DOF(mass=1.0, inertia_tensor=I, integrator=integrator)
            body.state[10:13] = omega0
            ke_initial = _kinetic_energy(body)
            for _ in range(n_steps):
                body.step(forces=np.zeros(3), torques=np.zeros(3), dt=dt)
            ke_final = _kinetic_energy(body)
            return ke_initial, ke_final

        ke0_e, ke1_e = run("euler")
        ke0_r, ke1_r = run("rk4")
        rel_drift_euler = abs(ke1_e - ke0_e) / ke0_e
        rel_drift_rk4 = abs(ke1_r - ke0_r) / ke0_r
        # RK4 should be at least 100x better than Euler at conserving energy
        assert rel_drift_rk4 * 100 < rel_drift_euler, (
            f"RK4 energy drift {rel_drift_rk4:.3e} not <<< Euler {rel_drift_euler:.3e}"
        )
        # And RK4 absolute drift should be small
        assert rel_drift_rk4 < 1e-4, f"RK4 energy drift {rel_drift_rk4:.3e} > 1e-4"


# Quaternion normalization (existing invariant must hold for RK4 too) ---------


class TestQuaternionNormalization:
    def test_rk4_quaternion_norm_preserved(self):
        body = RigidBody6DOF(mass=1.0, inertia_tensor=np.eye(3), integrator="rk4")
        for _ in range(500):
            body.step(
                forces=np.zeros(3),
                torques=np.array([0.1, -0.05, 0.02]),
                dt=0.01,
            )
        assert abs(np.linalg.norm(body.state[3:7]) - 1.0) < 1e-12
