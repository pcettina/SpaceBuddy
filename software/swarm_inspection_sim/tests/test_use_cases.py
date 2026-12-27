"""Mission-level simulations: orbits, camera coverage, flight and leak search."""

from dataclasses import replace

import numpy as np
import pytest

from swarm_inspection_sim.integration.use_cases import missions
from swarm_inspection_sim.integration.use_cases.flight import G0, LEO, Drone, fly, sun_direction
from swarm_inspection_sim.integration.use_cases.guidance import (PathBuilder, cw_acceleration, cw_matrices,
                                                                 safety_ellipse)
from swarm_inspection_sim.integration.use_cases.leak_search import LeakMap, pressure
from swarm_inspection_sim.integration.use_cases.targets import Box, Camera, Coverage, boxes, cylinder


@pytest.fixture(scope="module")
def drone():
    return Drone.from_config()


@pytest.fixture(scope="module")
def wheeled(drone):
    return replace(drone, wheel_torque=0.002, wheel_momentum=0.03)


def test_coast_matches_numerical_integration():
    r, v = np.array([12.0, -30.0, 7.0]), np.array([0.01, 0.02, -0.015])
    rr, rv, vr, vv = cw_matrices(LEO, 1500.0)
    x, u, dt = r.copy(), v.copy(), 0.1
    for _ in range(15000):  # velocity Verlet with a predicted velocity
        a = cw_acceleration(LEO, x, u)
        x = x + u * dt + 0.5 * a * dt * dt
        u = u + 0.5 * (a + cw_acceleration(LEO, x, u + a * dt)) * dt
    np.testing.assert_allclose(rr @ r + rv @ v, x, atol=1e-3)
    np.testing.assert_allclose(vr @ r + vv @ v, u, atol=1e-6)


def test_coast_segment_arrives():
    path = PathBuilder(LEO, (0, 50, 0)).coast((10, 20, 5), 900, (0, 0, 0))
    np.testing.assert_allclose(path.here, (10, 20, 5), atol=1e-2)


def test_safety_ellipse_needs_no_thrust():
    t = np.linspace(0, 2 * np.pi / LEO, 200)
    r, v = safety_ellipse(LEO, 20, 20, t)
    np.testing.assert_allclose(r[0], r[-1], atol=1e-9)
    rr, rv, _, _ = cw_matrices(LEO, t[70])
    np.testing.assert_allclose(rr @ r[0] + rv @ v[0], r[70], atol=1e-9)
    assert np.linalg.norm(r, axis=1).min() >= 20 - 1e-9


def test_arc_keeps_radius_and_speed():
    path = PathBuilder(LEO, (8, 3, 0)).arc((0, 3, 0), (0, 1, 0), 2 * np.pi, 0.1).build()
    np.testing.assert_allclose(np.hypot(path.r[:, 0], path.r[:, 2]), 8, atol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(path.v, axis=1), 0.1, rtol=1e-3)
    np.testing.assert_allclose(path.look, np.tile([0, 3, 0], (len(path.r), 1)), atol=1e-9)


def test_camera_detail_and_hidden_faces():
    target = boxes([Box((0, 0, 0), (1, 1, 1)), Box((3, 0, 0), (1, 1, 1))], ["near", "far"], patch=0.25)
    coverage = Coverage(target, Camera(1920, 1080, 90), lamp_range=0)
    axes = np.array([[1.0, 0, 0], [0, 1, 0], [0, 0, 1]])
    sun = np.array([-1.0, 0, 0])
    coverage.look(np.array([-10.0, 0, 0]), axes, sun, False)
    facing = target.normals[:, 0] < -0.5
    near, far = target.names == "near", target.names == "far"
    assert coverage.fraction(0.011, facing & near) == 1
    assert coverage.fraction(0.009, facing & near) == 0
    assert coverage.fraction(1.0, facing & far) == 0  # behind the near box
    assert coverage.fraction(1.0, ~facing) == 0


def test_dark_patches_do_not_count():
    coverage = Coverage(cylinder(2, 4), Camera(1920, 1080, 90), lamp_range=3)
    axes = np.array([[-1.0, 0, 0], [0, -1, 0], [0, 0, 1]])
    coverage.look(np.array([10.0, 0, 0]), axes, None, False)
    assert coverage.fraction(1.0) == 0
    coverage.look(np.array([4.0, 0, 0]), axes, None, False)
    assert coverage.fraction(1.0) > 0


def test_eclipse_lasts_about_a_third_of_a_low_orbit():
    times = np.linspace(0, 2 * np.pi / LEO, 720, endpoint=False)
    dark = np.mean([sun_direction(LEO, t, 0, 0)[0] is None for t in times])
    assert 0.35 < dark < 0.42


def test_config_drone(drone):
    assert drone.mass == pytest.approx(9.96)
    assert drone.delta_v == pytest.approx(73 * G0 * np.log(9.96 / 9.76), rel=1e-6)
    assert drone.owner.max() == 11


def test_hold_stays_put(drone):
    flight = fly(drone, PathBuilder(LEO, (0, 0, 20)).hold(600, (0, 0, 0)).build(), up=(0, 1, 0))
    assert flight.path_error.max() < 1.5
    assert np.percentile(flight.pointing_deg, 95) < 2
    assert 0 < flight.gas_share < 0.1


def test_lap_gas_is_near_the_ideal(drone, wheeled):
    """One lap changes velocity by 2*pi*speed; pushing off-axis costs some extra."""
    path = PathBuilder(LEO, (10, 0, 0)).arc((0, 0, 0), (0, 1, 0), 2 * np.pi, 0.1).build()
    ideal = drone.mass * 2 * np.pi * 0.1 / (drone.isp * G0)
    used = fly(wheeled, path, up=(0, 1, 0)).gas_kg[-1]
    assert ideal < used < 2.2 * ideal


def test_wheels_save_gas_and_point_better(drone, wheeled):
    path = PathBuilder(LEO, (0, 0, 20)).hold(1200, (0, 0, 0)).build()
    without, with_wheels = fly(drone, path, up=(0, 1, 0)), fly(wheeled, path, up=(0, 1, 0))
    assert with_wheels.gas_kg[-1] < without.gas_kg[-1]
    assert np.percentile(with_wheels.pointing_deg, 95) < np.percentile(without.pointing_deg, 95)
    assert with_wheels.wheel_peak < 1


def test_same_seed_same_flight(drone):
    path = PathBuilder(LEO, (0, 0, 20)).hold(60, (0, 0, 0)).build()
    np.testing.assert_array_equal(fly(drone, path, up=(0, 1, 0), seed=3).r, fly(drone, path, up=(0, 1, 0), seed=3).r)


def test_dead_drone_below_the_target_drifts_away():
    assert missions.drift_risk(np.array([-50.0, 0, 0])) < 0.01
    assert missions.drift_risk(np.array([0, 0, 50.0])) > 0.1


def test_stuck_valve_speed_follows_thrust(drone):
    strong = missions.stuck_valve(drone)["speed_gained_m_s"]
    weak = missions.stuck_valve(replace(drone, thrust=0.1))["speed_gained_m_s"]
    assert strong == pytest.approx(0.5 * 1.5 / drone.mass, rel=0.35)
    assert weak < strong / 2


def test_leak_map_finds_the_leak_without_noise():
    hull = cylinder(2.2, 10, patch=0.4)
    leak = 123
    belief = LeakMap(hull)
    for a in np.linspace(0, 2 * np.pi, 40, endpoint=False):
        for y in (-3.0, 3.0):
            eye = np.array([9 * np.cos(a), y, 9 * np.sin(a)])
            belief.update(eye, float(pressure(hull.points[leak], hull.normals[leak], eye, 8.1e-7)))
    assert np.linalg.norm(hull.points[belief.best()] - hull.points[leak]) < 0.5


def test_self_check_returns_to_its_pod(drone):
    out, flights, _ = missions.satellite_self_check(drone)
    assert out["return_miss_m"] < 0.5
    assert out["return_speed_m_s"] < 0.05
    assert out["tank_share"] < 0.25


def test_three_drones_survey_faster(drone):
    one, _, _ = missions.station_survey(drone)
    three, _, _ = missions.station_survey(drone, drones=3)
    assert three["minutes"] < 0.5 * one["minutes"]
    assert three["tank_share"] < one["tank_share"]
