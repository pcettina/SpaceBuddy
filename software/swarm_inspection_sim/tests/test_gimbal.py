"""Tests for gimbal model and gimbaled thruster layout.

Covers:
  - GimbalModel dynamics, rate limiting, angle clamping
  - GimbaledThrusterLayout B matrix rank, direction computation
  - Augmented Jacobian rank for full 6-DOF controllability
  - Singularity detection at extreme gimbal angles
"""

import numpy as np
import pytest

from swarm_inspection_sim.sim.propulsion.gimbal_model import GimbalModel, GimbalState
from swarm_inspection_sim.sim.propulsion.gimbal_thermal import ThermalNode
from swarm_inspection_sim.sim.propulsion.thruster_layout import GimbaledThrusterLayout


# ======================================================================
# GimbalModel tests
# ======================================================================

class TestGimbalModel:
    """Tests for GimbalModel dynamics."""

    def test_init_defaults(self):
        gm = GimbalModel(n_gimbals=4)
        assert gm.n == 4
        assert gm.angles_rad.shape == (4, 2)
        np.testing.assert_array_equal(gm.angles_rad, 0.0)

    def test_set_commands_shape_check(self):
        gm = GimbalModel(n_gimbals=4)
        with pytest.raises(ValueError, match="shape"):
            gm.set_commands(np.zeros((3, 2)))

    def test_commands_clamped_to_range(self):
        gm = GimbalModel({"gimbal_range_deg": 10.0}, n_gimbals=2)
        gm.set_commands(np.array([[20.0, -20.0], [5.0, -5.0]]))
        # Commands should be internally clamped; step toward them
        for _ in range(500):
            gm.step(0.01)
        angles = gm.angles_deg
        assert np.all(np.abs(angles) <= 10.0 + 1e-6)

    def test_step_moves_toward_command(self):
        gm = GimbalModel({"gimbal_slew_rate_deg_s": 100.0}, n_gimbals=1)
        gm.set_commands(np.array([[10.0, 0.0]]))
        gm.step(0.01)
        assert gm.angles_deg[0, 0] > 0.0, "Gimbal should move toward command"

    def test_rate_limiting(self):
        gm = GimbalModel(
            {"gimbal_slew_rate_deg_s": 5.0, "gimbal_time_constant_s": 0.001},
            n_gimbals=1,
        )
        gm.set_commands(np.array([[18.0, 0.0]]))
        gm.step(1.0)
        # At 5 deg/s for 1 second, should move at most 5 degrees
        assert gm.angles_deg[0, 0] <= 5.0 + 0.1

    def test_reset(self):
        gm = GimbalModel(n_gimbals=2)
        gm.set_commands(np.array([[10.0, 10.0], [5.0, 5.0]]))
        for _ in range(100):
            gm.step(0.01)
        assert np.any(gm.angles_rad != 0.0)
        gm.reset()
        np.testing.assert_array_equal(gm.angles_rad, 0.0)

    def test_get_state_returns_snapshot(self):
        gm = GimbalModel(n_gimbals=2)
        state = gm.get_state()
        assert isinstance(state, GimbalState)
        assert state.angles_deg.shape == (2, 2)
        assert state.at_limit.shape == (2, 2)
        assert state.at_limit.dtype == bool

    def test_converges_to_command(self):
        gm = GimbalModel(
            {"gimbal_slew_rate_deg_s": 50.0, "gimbal_time_constant_s": 0.05},
            n_gimbals=1,
        )
        target = np.array([[8.0, -5.0]])
        gm.set_commands(target)
        for _ in range(500):
            gm.step(0.01)
        np.testing.assert_allclose(gm.angles_deg, target, atol=0.1)

    def test_condition_metric_well_conditioned(self):
        gm = GimbalModel(n_gimbals=4)
        # Build a full-rank 6x4 matrix for testing
        B = np.random.randn(6, 4)
        B = B / np.linalg.norm(B, axis=0)
        metric = gm.condition_metric(B)
        assert 0.0 < metric <= 1.0

    def test_condition_metric_singular(self):
        gm = GimbalModel(n_gimbals=4)
        # Rank-deficient B
        B = np.zeros((6, 4))
        B[0, :] = 1.0  # All columns identical in force direction
        metric = gm.condition_metric(B)
        assert metric < 0.01


# ======================================================================
# GimbaledThrusterLayout tests
# ======================================================================

class TestGimbaledThrusterLayout:
    """Tests for the gimbaled thruster layout and B matrix computation."""

    def test_default_init(self):
        layout = GimbaledThrusterLayout()
        result = layout.compute()
        assert result.n_thrusters == 4
        assert result.positions.shape == (4, 3)
        assert result.B.shape == (6, 4)

    def test_nominal_directions_are_unit_vectors(self):
        layout = GimbaledThrusterLayout()
        result = layout.compute()
        norms = np.linalg.norm(result.nominal_directions, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-10)

    def test_current_directions_are_unit_vectors(self):
        layout = GimbaledThrusterLayout()
        angles = np.random.uniform(-0.2, 0.2, (4, 2))
        result = layout.compute(angles)
        norms = np.linalg.norm(result.current_directions, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-10)

    def test_zero_gimbal_matches_nominal(self):
        layout = GimbaledThrusterLayout()
        result = layout.compute(np.zeros((4, 2)))
        np.testing.assert_allclose(
            result.current_directions,
            result.nominal_directions,
            atol=1e-10,
        )

    def test_B_rank_at_home(self):
        layout = GimbaledThrusterLayout()
        result = layout.compute()
        # 4 thrusters can achieve at most rank 4 in 6x4 B
        # But the augmented system (with gimbal DOF) achieves rank 6
        assert result.B_rank >= 3, (
            f"B rank at home should be >= 3, got {result.B_rank}"
        )

    def test_gimbal_changes_direction(self):
        layout = GimbaledThrusterLayout()
        result_home = layout.compute(np.zeros((4, 2)))
        angles = np.array([[0.1, 0.1], [0, 0], [0, 0], [0, 0]])
        result_gimbaled = layout.compute(angles)
        # Thruster 0 direction should have changed
        diff = np.linalg.norm(
            result_gimbaled.current_directions[0]
            - result_home.current_directions[0]
        )
        assert diff > 0.01, "Gimbal should change thrust direction"

    def test_augmented_jacobian_rank_6(self):
        """The 6x12 augmented Jacobian should be rank 6 at generic configs."""
        layout = GimbaledThrusterLayout()
        angles = np.array([[0.05, 0.03], [-0.02, 0.04], [0.01, -0.05], [-0.03, 0.02]])
        thrusts = np.array([0.3, 0.3, 0.3, 0.3])
        J = layout.compute_augmented_jacobian(angles, thrusts)
        assert J.shape == (6, 12)
        rank = np.linalg.matrix_rank(J, tol=1e-6)
        assert rank == 6, (
            f"Augmented Jacobian should be rank 6, got {rank}"
        )

    def test_augmented_jacobian_rank_at_home(self):
        """Even at home (zero angles), the Jacobian should be rank 6
        as long as thrust magnitudes are nonzero."""
        layout = GimbaledThrusterLayout()
        angles = np.zeros((4, 2))
        thrusts = np.array([0.5, 0.5, 0.5, 0.5])
        J = layout.compute_augmented_jacobian(angles, thrusts)
        rank = np.linalg.matrix_rank(J, tol=1e-6)
        assert rank == 6, (
            f"Augmented Jacobian at home should be rank 6, got {rank}"
        )

    def test_positions_on_bus_surface(self):
        layout = GimbaledThrusterLayout()
        result = layout.compute()
        for i in range(4):
            r_xy = np.sqrt(result.positions[i, 0]**2 + result.positions[i, 1]**2)
            np.testing.assert_allclose(r_xy, layout.bus_r, atol=1e-10)
            assert abs(result.positions[i, 2]) == pytest.approx(
                layout.bus_h / 2.0, abs=1e-10
            )

    def test_B_condition_positive_at_home(self):
        layout = GimbaledThrusterLayout()
        result = layout.compute()
        assert result.B_condition > 0.0

    def test_labels_match_count(self):
        layout = GimbaledThrusterLayout()
        result = layout.compute()
        assert len(result.labels) == 4

    def test_custom_config(self):
        cfg = {
            "bus_radius_m": 0.20,
            "bus_height_m": 0.15,
            "nominal_cant_elevation_deg": 25.0,
            "max_thrust_N": 1.0,
        }
        layout = GimbaledThrusterLayout(cfg)
        result = layout.compute()
        assert result.bus_radius_m == 0.20
        assert result.max_thrust_N == 1.0

    def test_wrong_angles_shape_raises(self):
        layout = GimbaledThrusterLayout()
        with pytest.raises(ValueError, match="gimbal_angles_rad"):
            layout.compute(np.zeros((3, 2)))


# ======================================================================
# Integration: GimbalModel + GimbaledThrusterLayout
# ======================================================================

class TestGimbalIntegration:
    """Test gimbal model driving the layout computation."""

    def test_model_drives_layout(self):
        gm = GimbalModel(
            {"gimbal_slew_rate_deg_s": 50.0, "gimbal_time_constant_s": 0.05},
            n_gimbals=4,
        )
        layout = GimbaledThrusterLayout()

        # Command gimbals to a non-trivial configuration
        gm.set_commands(np.array([[5, -3], [0, 2], [-4, 1], [3, -2]]))
        for _ in range(200):
            gm.step(0.01)

        result = layout.compute(gm.angles_rad)
        assert result.B.shape == (6, 4)
        # Directions should differ from nominal
        diff = np.linalg.norm(
            result.current_directions - result.nominal_directions, axis=1
        )
        assert np.any(diff > 0.01)

    def test_full_simulation_loop(self):
        """Simulate a few seconds of gimbal dynamics and verify B stays valid."""
        gm = GimbalModel(n_gimbals=4)
        layout = GimbaledThrusterLayout()
        dt = 0.01

        # Slowly sweep gimbal commands
        for step in range(100):
            angle = 10.0 * np.sin(step * dt * 2 * np.pi * 0.5)
            cmd = np.array([[angle, 0], [0, angle], [-angle, 0], [0, -angle]])
            gm.set_commands(cmd)
            gm.step(dt)

            result = layout.compute(gm.angles_rad)
            # B should always have reasonable rank
            assert result.B_rank >= 3
            # Directions should always be unit vectors
            norms = np.linalg.norm(result.current_directions, axis=1)
            np.testing.assert_allclose(norms, 1.0, atol=1e-10)


# ======================================================================
# Regressions: timestep dependence and freezing
# ======================================================================

class TestGimbalTimestepIndependence:
    """The answer must not depend on how finely time is divided."""

    @staticmethod
    def _run(dt, duration, command=5.0, **config):
        gm = GimbalModel(config or None, n_gimbals=1)
        gm.set_commands(np.array([[command, 0.0]]))
        for _ in range(round(duration / dt)):
            gm.step(dt)
        return gm

    @pytest.mark.parametrize("dt", [0.05, 0.01, 0.005, 0.002, 0.001, 0.0001])
    def test_settles_within_deadband_plus_half_step(self, dt):
        gm = self._run(dt, 3.0)
        # 0.04 deg friction deadband + half of a 0.02 deg piezo step
        assert abs(gm.angles_deg[0, 0] - 5.0) <= 0.05 + 1e-9

    @pytest.mark.parametrize("duration", [0.2, 0.45, 0.6, 1.0])
    def test_same_path_for_any_timestep(self, duration):
        fine = self._run(0.001, duration).angles_deg[0, 0]
        for dt in (0.05, 0.01, 0.005):
            # At most one step apart, from rounding at a grid edge
            assert abs(self._run(dt, duration).angles_deg[0, 0] - fine) <= 0.02 + 1e-9

    def test_matches_hand_solution(self):
        # 10 deg/s until 1 deg remains (0.4 s), then exp(-t / 0.1 s)
        gm = self._run(0.001, 0.5)
        expected = 5.0 - np.exp(-1.0)
        assert gm.angles_deg[0, 0] == pytest.approx(expected, abs=0.011)

    def test_output_sits_on_the_piezo_grid(self):
        gm = self._run(0.001, 0.3337)
        steps = gm.angles_deg[0, 0] / 0.02
        assert steps == pytest.approx(round(steps), abs=1e-6)


class TestGimbalThermal:
    """The mechanism must survive orbits, not freeze in seconds."""

    def test_still_moves_after_three_orbits(self):
        gm = GimbalModel(n_gimbals=1)
        for _ in range(3 * 540):
            gm.step(10.0)
            assert gm.get_state().slew_derate_factor[0] == 1.0
        gm.set_commands(np.array([[10.0, 0.0]]))
        for _ in range(300):
            gm.step(0.01)
        assert gm.angles_deg[0, 0] == pytest.approx(10.0, abs=0.05 + 1e-9)

    def test_radiated_heat_is_a_quarter_of_slope_times_temperature(self):
        # Q = a T^4 and k = 4 a T^3, so Q = k T / 4 = 0.05 * 293.15 / 4
        node = ThermalNode({"radiative_cooling_W_per_K": 0.05})
        assert node.radiated_W(20.0) == pytest.approx(3.664, abs=0.001)
        slope = node.radiated_W(20.5) - node.radiated_W(19.5)
        assert slope == pytest.approx(0.05, rel=1e-4)

    def test_equilibrium_balances_heat_flows(self):
        cfg = {"eclipse_fraction": 0.0, "sunlit_flux_W": 1.5}
        node = ThermalNode(cfg)
        for _ in range(2000):
            node.step(0.0, 100.0)
        T = node.temps_C[0]
        assert 1.5 == pytest.approx(node.radiated_W(T) + 0.1 * (T - 20.0), abs=1e-6)

    def test_isolated_mechanism_still_reports_cold(self):
        """With no mount path it does get too cold, and must say so."""
        gm = GimbalModel({"mount_conductance_W_per_K": 0.0}, n_gimbals=1)
        for _ in range(3 * 540):
            gm.step(10.0)
        state = gm.get_state()
        assert state.temperatures_C[0] < -20.0
        assert state.slew_derate_factor[0] < 1.0
