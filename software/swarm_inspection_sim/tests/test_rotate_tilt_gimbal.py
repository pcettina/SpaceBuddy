"""Tests for the rotate-and-tilt gimbal, mostly against hand calculations."""

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from swarm_inspection_sim.sim.propulsion.rotate_tilt_gimbal import (
    _DEFAULTS,
    _FlexMode,
    EccentricLinkage,
    RotateTiltGimbal,
    gravity_load_Nm,
    pointing_vector,
    rotation_rate_needed,
)

CONFIG = Path(__file__).parent.parent / "config" / "drone_config.yaml"


def direction(rotation_deg, tilt_deg):
    return pointing_vector(math.radians(rotation_deg), math.radians(tilt_deg))


def run(gimbal, seconds, dt=0.01, **kw):
    for _ in range(round(seconds / dt)):
        gimbal.step(dt, **kw)
    return gimbal.state()


class TestConfig:
    def test_yaml_block_matches_defaults(self):
        block = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["rotate_tilt_gimbal"]
        assert block == _DEFAULTS

    def test_unknown_key_rejected(self):
        with pytest.raises(ValueError, match="unknown"):
            RotateTiltGimbal({"tilt_rnage_deg": 10.0})

    def test_linkage_too_short_for_range_rejected(self):
        with pytest.raises(ValueError, match="cannot reach"):
            RotateTiltGimbal({"linkage_crank_m": 0.004})


class TestPointingGeometry:
    def test_vector_by_hand(self):
        # 12 deg tilt towards +y: sin 12 = 0.20791, cos 12 = 0.97815
        np.testing.assert_allclose(
            direction(90, 12), [0.0, 0.20791, 0.97815], atol=1e-5
        )

    def test_rotation_matrix_carries_payload_axis(self):
        g = RotateTiltGimbal({"tilt_backlash_deg": 0.0})
        g.set_angles(35, 9)
        run(g, 6)
        R = g.payload_rotation()
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(R[:, 2], g.pointing(), atol=1e-6)

    @pytest.mark.parametrize("tilt,expected", [
        (12, 4.81), (6, 9.57), (3, 19.11), (1, 57.30),
    ])
    def test_rotation_rate_for_one_degree_per_second_sideways(self, tilt, expected):
        rate = rotation_rate_needed(1.0, math.radians(tilt))
        assert rate == pytest.approx(expected, abs=0.01)

    def test_rate_formula_matches_finite_difference(self):
        t, da = math.radians(5), 1e-6
        moved = np.linalg.norm(pointing_vector(da, t) - pointing_vector(0, t))
        assert rotation_rate_needed(moved, t) == pytest.approx(da, rel=1e-6)


class TestLinkage:
    link = EccentricLinkage(0.025, 0.0065, 0.030)

    def test_level_at_zero_crank(self):
        assert self.link.tilt(0.0) == pytest.approx(0.0, abs=1e-12)

    def test_centre_ratio_is_crank_over_rocker(self):
        assert self.link.ratio(0.0) == pytest.approx(6.5 / 25.0, rel=1e-9)

    def test_link_length_is_constant(self):
        for crank in np.radians(np.linspace(-60, 48, 25)):
            t = self.link.tilt(crank)
            tip = np.array([0.025 * math.cos(t), 0.025 * math.sin(t)])
            pin = np.array([
                0.025 + 0.0065 * math.cos(crank), -0.030 + 0.0065 * math.sin(crank)
            ])
            assert np.linalg.norm(tip - pin) == pytest.approx(
                math.hypot(0.0065, 0.030), abs=1e-12
            )

    def test_inverse_round_trip(self):
        for tilt in np.radians(np.linspace(-12, 12, 49)):
            assert self.link.tilt(self.link.crank(tilt)) == pytest.approx(
                tilt, abs=1e-12
            )

    def test_ratio_matches_finite_difference(self):
        for crank in np.radians([-55, -20, 0, 20, 45]):
            d = 1e-6
            fd = (self.link.tilt(crank + d) - self.link.tilt(crank - d)) / (2 * d)
            assert self.link.ratio(crank) == pytest.approx(fd, rel=1e-6)


class TestPointingControl:
    @pytest.mark.parametrize("rot,tilt", [
        (0, 12), (90, 5), (180, 12), (-135, 1), (40, 0.1), (77, 0),
    ])
    def test_reaches_target(self, rot, tilt):
        g = RotateTiltGimbal()
        g.point_at(direction(rot, tilt))
        s = run(g, 12)
        # One encoder count on the crank and the rotation, plus half the play
        assert s.pointing_error_deg < 0.012
        assert s.target_reachable

    def test_passes_through_centre_without_turning_around(self):
        g = RotateTiltGimbal()
        g.set_angles(30, 6)
        run(g, 5)
        before = g.state().rotation_deg
        g.point_at(direction(210, 6))       # same line, other side
        s = run(g, 3)
        assert s.rotation_deg == pytest.approx(before, abs=0.05)
        assert s.tilt_deg == pytest.approx(-6, abs=0.02)

    def test_rotation_takes_the_short_way_round(self):
        g = RotateTiltGimbal()
        g.set_angles(170, 10)
        run(g, 20)
        g.point_at(direction(-170, 10))
        assert run(g, 5).rotation_deg == pytest.approx(190, abs=0.05)

    def test_cable_wrap_limit_is_respected(self):
        g = RotateTiltGimbal({"rotation_travel_deg": 180.0})
        for rot in range(0, 1080, 20):
            g.point_at(direction(rot, 10))
            assert abs(run(g, 1.0).rotation_deg) <= 180.01
        assert run(g, 40).pointing_error_deg < 0.012

    def test_beyond_range_goes_to_the_limit_and_says_so(self):
        g = RotateTiltGimbal()
        g.point_at(direction(0, 20))
        s = run(g, 4)
        assert not s.target_reachable
        assert s.tilt_deg == pytest.approx(12, abs=0.02)
        assert s.pointing_error_deg == pytest.approx(8, abs=0.02)

    @pytest.mark.parametrize("bad", [[0, 0, 0], [1, 0], [np.nan, 0, 1]])
    def test_bad_direction_rejected(self, bad):
        with pytest.raises(ValueError):
            RotateTiltGimbal().point_at(bad)

    def test_timestep_does_not_change_the_answer(self):
        results = []
        for dt in (0.0005, 0.001, 0.007, 0.01, 0.1):
            g = RotateTiltGimbal()
            g.point_at(direction(20, 9))
            s = run(g, 0.7, dt)
            assert s.time_s == pytest.approx(0.7)
            results.append((s.rotation_deg, s.tilt_deg, s.flex_deg[0]))
        for r in results[1:]:
            np.testing.assert_allclose(r, results[0], rtol=0, atol=1e-12)

    def test_rotation_travel_time_by_hand(self):
        # 90 deg at 10 deg/s: 8.9 s to the 1 deg knee, about 0.3 s to settle
        g = RotateTiltGimbal()
        g.set_angles(90, 0)
        assert run(g, 8.0).rotation_deg == pytest.approx(80, abs=0.3)
        assert run(g, 1.6).rotation_deg == pytest.approx(90, abs=0.03)

    def test_noise_is_repeatable_and_bounded(self):
        cfg = {"encoder_noise_deg": 0.01}
        errors = []
        for _ in range(2):
            g = RotateTiltGimbal(cfg, seed=3)
            g.point_at(direction(20, 9))
            errors.append(run(g, 6).pointing_error_deg)
        assert errors[0] == errors[1] < 0.05


class TestMotorLimits:
    def test_available_torque_by_hand(self):
        # (0.05 - 0.005) N m / 0.26 = 0.173 N m of tilt torque at centre
        g = RotateTiltGimbal()
        assert g.tilt_torque_available_Nm(0) == pytest.approx(0.1731, abs=1e-4)

    @pytest.mark.parametrize("fraction,moves", [(0.95, True), (1.05, False)])
    def test_stalls_exactly_where_the_hand_calculation_says(self, fraction, moves):
        g = RotateTiltGimbal()
        load = -fraction * g.tilt_torque_available_Nm(0)
        g.set_angles(0, 5)
        s = run(g, 4, tilt_load_Nm=load)
        assert s.stalled[1] is not moves
        assert s.tilt_deg == pytest.approx(5 if moves else 0, abs=0.02)

    def test_gravity_load(self):
        assert gravity_load_Nm(0.5, 0.05) == pytest.approx(0.245, abs=0.001)

    def test_cold_removes_torque(self):
        g = RotateTiltGimbal({"temp_nominal_C": -25.0, "mount_temp_C": -25.0})
        g.set_angles(20, 5)
        s = run(g, 2)
        assert s.torque_derate == 0.0
        assert s.stalled == (True, True)
        assert not s.within_rated_temp


class TestPlayAndFlex:
    def test_backlash_shows_up_as_direction_dependent_error(self):
        g = RotateTiltGimbal({
            "tilt_backlash_deg": 0.2, "encoder_resolution_deg": 0.0,
            "hold_deadband_deg": 1e-4,
        })
        g.set_angles(0, 5)
        run(g, 4)
        g.set_angles(0, 3)
        from_above = run(g, 4).tilt_deg
        g.set_angles(0, 1)
        run(g, 4)
        g.set_angles(0, 3)
        from_below = run(g, 4).tilt_deg
        assert from_above - from_below == pytest.approx(0.2, abs=0.001)

    def test_ring_down_rate(self):
        # Amplitude falls by exp(-zeta w t): 40 Hz, 1 % -> exp(-2.513) in 1 s
        mode = _FlexMode(40.0, 0.01, 1e-3)
        mode.x = 1.0
        x = []
        for _ in range(1100):
            mode.advance(0.0)
            x.append(mode.x)
        assert max(x[990:1025]) == pytest.approx(math.exp(-2.513), rel=0.05)

    @pytest.mark.parametrize("ratio", [0.25, 0.5, 2.0])
    def test_host_vibration_response_matches_textbook(self, ratio):
        # |x / a| = 1 / (w^2 sqrt((1 - r^2)^2 + (2 z r)^2))
        w, zeta, h = 2 * math.pi * 40.0, 0.05, 1e-4
        mode = _FlexMode(40.0, zeta, h)
        x = []
        for i in range(20000):
            mode.advance(math.sin(ratio * w * (i + 0.5) * h))
            x.append(mode.x)
        expected = 1 / (w**2 * math.hypot(1 - ratio**2, 2 * zeta * ratio))
        assert max(x[10000:]) == pytest.approx(expected, rel=0.01)

    def test_host_vibration_reaches_pointing(self):
        g = RotateTiltGimbal()
        peak = 0.0
        for i in range(2000):
            a = 10.0 * math.sin(2 * math.pi * 40.0 * i * 1e-3)
            g.step(1e-3, host_accel_rad_s2=(a, 0.0))
            peak = max(peak, g.state().pointing_error_deg)
        # Resonance after 2 s: a / (2 z w^2) (1 - exp(-z w t)) = 0.45 deg
        assert peak == pytest.approx(0.45, abs=0.02)


class TestHeat:
    def test_motor_heat_warms_it(self):
        idle, busy = RotateTiltGimbal(), RotateTiltGimbal()
        busy.set_angles(5000, 0)
        a, b = run(idle, 100, 0.1), run(busy, 100, 0.1)
        # 2 W for 100 s into 380 J/K, less a little lost to space and mount
        assert b.temperature_C - a.temperature_C == pytest.approx(0.52, abs=0.02)
