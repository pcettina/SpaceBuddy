"""Tests for collision avoidance and moving-target closed-loop sims."""

import numpy as np
import pytest

from swarm_inspection_sim.gnc.control.collision_avoidance import (
    min_pairwise_distance,
    repulsion_force,
)
from swarm_inspection_sim.integration.demo_target_centering import (
    orbiting_target,
    resolve_target,
    run_single_drone,
    run_swarm_ring,
    target_derivatives,
)


# Repulsion force primitive ----------------------------------------------------


class TestRepulsionForce:
    def test_no_neighbors_zero(self):
        f = repulsion_force(np.zeros(3), [], safety_radius=1.5, k_rep=10.0)
        np.testing.assert_allclose(f, 0.0, atol=1e-12)

    def test_outside_safety_zero(self):
        me = np.zeros(3)
        neighbors = [np.array([5.0, 0.0, 0.0])]
        f = repulsion_force(me, neighbors, safety_radius=1.5, k_rep=10.0)
        np.testing.assert_allclose(f, 0.0, atol=1e-12)

    def test_inside_safety_pushes_away(self):
        me = np.zeros(3)
        neighbors = [np.array([1.0, 0.0, 0.0])]  # 1 m away, inside 1.5 m
        f = repulsion_force(me, neighbors, safety_radius=1.5, k_rep=10.0)
        # Force should push me in the -X direction (away from neighbor at +X)
        assert f[0] < 0
        assert abs(f[1]) < 1e-12
        assert abs(f[2]) < 1e-12
        # Magnitude: k_rep * (1.5 - 1.0) = 10 * 0.5 = 5 N
        assert abs(np.linalg.norm(f) - 5.0) < 1e-12

    def test_symmetric_newton_third_law(self):
        """F_ij from i on j should equal -F_ji from j on i for same pair."""
        a = np.array([0.0, 0.0, 0.0])
        b = np.array([0.8, 0.0, 0.0])
        f_ab = repulsion_force(a, [b], safety_radius=1.5, k_rep=10.0)
        f_ba = repulsion_force(b, [a], safety_radius=1.5, k_rep=10.0)
        np.testing.assert_allclose(f_ab, -f_ba, atol=1e-12)

    def test_boundary_continuity(self):
        me = np.zeros(3)
        neighbor = np.array([1.5, 0.0, 0.0])  # exactly at boundary
        f_at = repulsion_force(me, [neighbor], safety_radius=1.5, k_rep=10.0)
        np.testing.assert_allclose(f_at, 0.0, atol=1e-12)
        # Just inside the boundary
        f_inside = repulsion_force(me, [np.array([1.499, 0.0, 0.0])], safety_radius=1.5, k_rep=10.0)
        assert np.linalg.norm(f_inside) < 0.02  # tiny


class TestMinPairwiseDistance:
    def test_single_drone_infinite(self):
        d = min_pairwise_distance(np.zeros((1, 3)))
        assert d == float("inf")

    def test_pair(self):
        positions = np.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]])
        d = min_pairwise_distance(positions)
        assert abs(d - 5.0) < 1e-12

    def test_finds_minimum(self):
        positions = np.array([
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],  # 5 m from 0, 5 m from 10
            [4.9, 0.0, 0.0],  # 0.1 m from index 2
        ])
        d = min_pairwise_distance(positions)
        assert abs(d - 0.1) < 1e-9


# Moving target ---------------------------------------------------------------


class TestResolveTarget:
    def test_static_array(self):
        t_out = resolve_target(np.array([1.0, 2.0, 3.0]), 5.0)
        np.testing.assert_allclose(t_out, [1.0, 2.0, 3.0])

    def test_callable(self):
        fn = lambda t: np.array([t, 2 * t, 0.0])
        t_out = resolve_target(fn, 3.0)
        np.testing.assert_allclose(t_out, [3.0, 6.0, 0.0])


class TestTargetDerivatives:
    def test_static_target_returns_zero_derivatives(self):
        p, v, a = target_derivatives(np.array([1.0, 2.0, 3.0]), 5.0, 0.01)
        np.testing.assert_allclose(p, [1.0, 2.0, 3.0])
        np.testing.assert_allclose(v, 0.0)
        np.testing.assert_allclose(a, 0.0)

    def test_orbiting_target_velocity_matches_analytical(self):
        omega = 0.5
        radius = 4.0
        fn = orbiting_target(np.zeros(3), radius=radius, omega_rad_s=omega)
        # Analytical: v(t) = R * omega * [-sin(omega*t), cos(omega*t), 0]
        for t in (0.0, 1.0, 3.5):
            _, vel, _ = target_derivatives(fn, t, 0.001)
            expected = radius * omega * np.array([-np.sin(omega * t), np.cos(omega * t), 0.0])
            np.testing.assert_allclose(vel, expected, atol=1e-4)

    def test_orbiting_target_acceleration_matches_analytical(self):
        omega = 0.5
        radius = 4.0
        fn = orbiting_target(np.zeros(3), radius=radius, omega_rad_s=omega)
        # Analytical: a(t) = -R * omega^2 * [cos(omega*t), sin(omega*t), 0]
        for t in (0.0, 1.0, 3.5):
            _, _, acc = target_derivatives(fn, t, 0.001)
            expected = -radius * omega ** 2 * np.array([np.cos(omega * t), np.sin(omega * t), 0.0])
            np.testing.assert_allclose(acc, expected, atol=1e-3)


class TestOrbitingTarget:
    def test_initial_position_on_ring(self):
        fn = orbiting_target(np.zeros(3), radius=5.0, omega_rad_s=0.1)
        p0 = fn(0.0)
        assert abs(np.linalg.norm(p0) - 5.0) < 1e-12

    def test_quarter_period_xy(self):
        omega = 0.5
        fn = orbiting_target(np.zeros(3), radius=4.0, omega_rad_s=omega, plane="xy")
        # At t such that omega*t = pi/2, position = (0, 4, 0)
        t = np.pi / 2 / omega
        p = fn(t)
        np.testing.assert_allclose(p, [0.0, 4.0, 0.0], atol=1e-10)

    def test_different_planes(self):
        fn_xz = orbiting_target(np.zeros(3), radius=2.0, omega_rad_s=1.0, plane="xz")
        p = fn_xz(0.0)
        np.testing.assert_allclose(p, [2.0, 0.0, 0.0], atol=1e-12)

        fn_yz = orbiting_target(np.zeros(3), radius=2.0, omega_rad_s=1.0, plane="yz")
        p = fn_yz(0.0)
        np.testing.assert_allclose(p, [0.0, 2.0, 0.0], atol=1e-12)

    def test_invalid_plane_raises(self):
        fn = orbiting_target(np.zeros(3), radius=1.0, omega_rad_s=1.0, plane="zq")
        with pytest.raises(ValueError):
            fn(0.0)


# Closed-loop integration tests -----------------------------------------------


class TestClosedLoopCollisionAvoidance:
    def test_swarm_respects_safety_radius(self):
        """Swarm converging to a tight ring should never violate safety_radius."""
        result = run_swarm_ring(
            n_drones=5,
            duration_s=25.0,
            dt=0.02,
            radius=3.0,            # tight ring forces close packing
            seed=3,
            collision_avoidance=True,
            safety_radius=1.2,
            k_rep=35.0,
        )
        min_sep = float(np.min(result["min_separation"]))
        # Allow a small penetration tolerance because forward Euler + linear
        # spring law are soft; they pay exponentially to stay outside the wall
        # but not hard-constrained. 10% penetration is the accepted bound.
        assert min_sep >= 0.9 * 1.2, f"Min separation {min_sep:.3f} m < 90% of safety radius"


class TestClosedLoopMovingTarget:
    def test_single_drone_tracks_orbit(self):
        """Drone should track a slow orbiting target with bounded steady-state error.

        With velocity AND acceleration feed-forward of the target's motion,
        the residual lag comes from the standoff geometry: the drone tracks a
        sphere around the target, so its setpoint moves as approximately
        (1 + standoff_radius / |target|) times the target velocity. Our
        feed-forward provides target_vel and target_acc directly without
        the geometric scale factor, so PD must compensate for the residual
        ~43% (= 1 - 1/1.75) of the centripetal acceleration.

        Concrete numerical bound for the default scenario:
            target orbit  R=4 m, omega=0.1 rad/s
            target_acc   = omega^2 * R = 0.04 m/s^2
            scale factor = 1 + 3/4 = 1.75
            uncompensated centripetal accel = 0.43 * 0.04 = 0.017 m/s^2
            uncompensated force = 9.96 kg * 0.017 = 0.17 N
            DC PD position error = 0.17 / 0.6 = 0.28 m
            second-order frequency response at omega/omega_n = 0.1/0.245 = 0.41,
              zeta = 0.9: |H| ~ 0.85, attenuates the disturbance to ~15%
              of DC, giving steady-state oscillation amplitude ~0.04 to 0.07 m

        So 0.10 m is a safe upper bound that catches regressions but tolerates
        the inherent geometric mismatch. To get below ~0.05 m we would need
        to scale target_vel and target_acc by the standoff scale factor, which
        is geometry-dependent.

        The run is judged after 30 s because the drone can only accelerate at
        1.3 N / 9.96 kg = 0.13 m/s^2, so the initial catch-up takes longer
        than the 60 s orbit's first third.
        """
        moving = orbiting_target(np.zeros(3), radius=4.0, omega_rad_s=0.1)
        result = run_single_drone(
            duration_s=60.0,
            dt=0.02,
            target=moving,
            initial_pos=np.array([10.0, 0.0, 4.0]),
        )
        t = result["t"]
        settled = result["pos_err"][t > 30.0]
        max_settled = float(np.max(settled))
        assert max_settled < 0.10, (
            f"Moving-target tracking error {max_settled:.4f} m > 0.10 m. "
            f"This is 7x larger than the analytical bound — likely a regression."
        )

    def test_target_path_recorded(self):
        """Target history should be an (n_steps, 3) array matching t_hist length."""
        fn = orbiting_target(np.zeros(3), radius=2.0, omega_rad_s=0.2)
        result = run_single_drone(duration_s=5.0, dt=0.05, target=fn)
        assert result["target"].shape == (result["t"].shape[0], 3)
