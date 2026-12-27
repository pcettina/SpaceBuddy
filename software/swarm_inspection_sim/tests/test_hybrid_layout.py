"""Tests for the vehicle's 8 fixed + 4 gimbaled thruster layout."""

import numpy as np
import pytest

from swarm_inspection_sim.integration.hardware_export import load_unified_config
from swarm_inspection_sim.integration.vehicle import DEFAULT_CONFIG
from swarm_inspection_sim.sim.propulsion.propellant_budget import PropellantBudget
from swarm_inspection_sim.sim.propulsion.thruster_layout import (
    GimbaledThrusterLayout,
    HybridThrusterLayout,
    ThrusterLayout,
    wrench_authority,
)


@pytest.fixture(scope="module")
def cfg():
    return load_unified_config(DEFAULT_CONFIG)


@pytest.fixture(scope="module")
def layout(cfg):
    return cfg.build_thruster_layout().compute()


class TestSignConvention:
    @pytest.mark.parametrize("build", [ThrusterLayout, GimbaledThrusterLayout])
    def test_drone_is_pushed_away_from_the_exhaust(self, build):
        r = build().compute()
        exhaust = r.directions if build is ThrusterLayout else r.current_directions
        np.testing.assert_allclose(r.B[:3], -exhaust.T, atol=1e-12)

    def test_exhaust_leaves_the_bus(self, layout):
        assert np.all(np.sum(layout.positions * layout.directions, axis=1) > 0)


class TestHybridLayout:
    def test_twelve_thrusters_full_rank(self, layout):
        assert layout.n_thrusters == 12
        assert layout.B_rank == 6
        assert len(layout.upper_indices) == len(layout.lower_indices) == 6

    def test_controller_limits_fit_the_thrusters(self, cfg, layout):
        """force_max_N and torque_max_Nm must be deliverable in any direction."""
        a = wrench_authority(layout.B, layout.max_thrust_N)
        assert cfg.control["force_max_N"] <= a[:3].min()
        assert cfg.control["torque_max_Nm"] <= a[3:].min()

    def test_fixed_thrusters_alone_keep_six_axes(self, cfg):
        fixed = {**cfg.thruster_layout, "bus_radius_m": 0.15, "bus_height_m": 0.12,
                 "max_thrust_N": 0.5}
        r = HybridThrusterLayout(fixed).compute()
        assert r.n_thrusters == 8
        a = wrench_authority(r.B, 0.5)
        assert a[:3].min() > 0.8
        assert a[3:].min() > 0.09

    def test_no_two_gimbals_face_each_other(self, cfg):
        """Exhaust axes of any two gimbaled thrusters stay well apart."""
        g = cfg.build_gimbaled_layout().compute()
        for i in range(4):
            for j in range(i + 1, 4):
                s = np.linspace(0, 2, 200)[:, None]
                p = g.positions[i] + s * g.current_directions[i]
                q = g.positions[j] + s * g.current_directions[j]
                gap = np.linalg.norm(p[:, None] - q[None], axis=2).min()
                assert gap > 0.15


class TestGimbalAxes:
    @pytest.mark.parametrize("axis", [0, 1])
    def test_deflection_is_the_commanded_angle_at_every_azimuth(self, axis):
        angles = np.zeros((4, 2))
        angles[:, axis] = np.radians(18.0)
        r = GimbaledThrusterLayout().compute(angles)
        cosines = np.sum(r.nominal_directions * r.current_directions, axis=1)
        np.testing.assert_allclose(np.degrees(np.arccos(cosines)), 18.0, atol=1e-6)


def test_config_delta_v_matches_the_design(cfg):
    p = cfg.raw["propulsion"]
    budget = PropellantBudget(12, p["propellant_mass_kg"], p["isp_nominal_s"])
    assert budget.delta_v_remaining(cfg.drone["dry_mass_kg"]) == pytest.approx(14.5, abs=0.1)
