"""The inspection jobs. Each function flies one job and returns its results."""

import numpy as np

from swarm_inspection_sim.integration.use_cases.flight import GEO, LEO, Drone, fly
from swarm_inspection_sim.integration.use_cases.guidance import Path, PathBuilder, cw_matrices, safety_ellipse
from swarm_inspection_sim.integration.use_cases.leak_search import AMMONIA_100_LB_YR, LeakMap, reading
from swarm_inspection_sim.integration.use_cases.targets import Box, Coverage, boxes, cylinder

HULL_RADIUS, HULL_LENGTH = 2.2, 10.0  # a station module, long axis along the orbit
AXIS = (0, 1, 0)


def _summary(*flights) -> dict:
    return {
        "minutes": max(f.duration for f in flights) / 60,
        "gas_g": [1000 * float(f.gas_kg[-1]) for f in flights],
        "tank_share": max(f.gas_share for f in flights),
        "battery_share": max(f.battery_share for f in flights),
        "pointing_p95_deg": max(float(np.percentile(f.pointing_deg, 95)) for f in flights),
        "worst_path_error_m": max(float(f.path_error[f.t > 30].max()) for f in flights),
        "drones": len(flights),
    }


def satellite_self_check(drone: Drone, seed: int = 0):
    """A geostationary satellite releases the drone to look at its own stuck solar wing."""
    solids = [Box((0, 0, 0), (2.4, 2.4, 4.0)), Box((0, 0, 7.5), (2.4, 0.1, 10.0)),
              Box((0, 0.35, -2.9), (2.4, 0.5, 1.4))]
    target = boxes(solids, ["bus", "good wing", "stuck wing"], patch=0.25)
    hinge = np.array([0, 0.6, -2.4])
    pod, clear, close = (0, 1.7, 0.8), (0, 10.0, 0.8), (0, 4.6, -3.0)
    path = PathBuilder(GEO, pod).hold(20, (0, 0, 0.8)).line(clear, 0.06, (0, 0, 0.8))
    path.arc((0, 0, 0.8), (0, 0, 1), 2 * np.pi, 0.06)
    path.line(close, 0.05, hinge).hold(900, hinge).line(clear, 0.05, hinge)
    path.hold(120, (0, 0, 0.8)).line((0, 4.0, 0.8), 0.05, (0, 0, 0.8)).line(pod, 0.03, (0, 0, 0.8))
    coverage = Coverage(target, drone.camera)
    flight = fly(drone, path.build(), n=GEO, coverage=coverage, beta_deg=-20, sun_start_deg=-60, seed=seed)
    near = np.linalg.norm(target.points - hinge, axis=1) < 1.2
    near &= target.normals[:, 1] > 0.5  # the side the drone hovers over
    speed = flight.v[-1]
    miss = flight.r[-1] - np.array(pod)
    out = _summary(flight) | {
        "hinge_seen_at_1mm": coverage.fraction(1e-3, near),
        "satellite_seen_at_3mm": coverage.fraction(3e-3),
        "finest_hinge_mm": float(1000 * np.min(coverage.best[near])),
        "return_miss_m": float(np.hypot(miss[0], miss[2])), "return_speed_m_s": float(np.linalg.norm(speed)),
    }
    return out, [flight], coverage


def _survey_path(standoff: float, speed: float, rows, start: float, sweep: float, n: float) -> Path:
    radius = HULL_RADIUS + standoff
    first = np.array([radius * np.cos(start), rows[0], radius * np.sin(start)])
    path = PathBuilder(n, first)
    direction = 1
    for i, row in enumerate(rows):
        if i:
            path.line(path.here + np.array([0, row - path.here[1], 0]), speed,
                      (0, (row + rows[i - 1]) / 2, 0))
        path.arc((0, row, 0), AXIS, direction * sweep, speed)
        direction = -direction
    return path.build()


def station_survey(drone: Drone, drones: int = 1, standoff: float = 8.0, speed: float = 0.1,
                   rows=(-3.4, 0.0, 3.4), seed: int = 0):
    """Photograph the whole side wall of a station module in strips around it."""
    coverage = Coverage(cylinder(HULL_RADIUS, HULL_LENGTH), drone.camera)
    share = 2 * np.pi / drones
    flights = [fly(drone, _survey_path(standoff, speed, rows, k * share, share, LEO), up=AXIS,
                   coverage=coverage, sun_start_deg=-70, seed=seed + k) for k in range(drones)]
    out = _summary(*flights) | {
        "wall_seen_at_2mm": coverage.fraction(2e-3), "wall_seen_at_10mm": coverage.fraction(10e-3),
        "wall_seen_at_all": coverage.fraction(1.0),
    }
    return out, flights, coverage


def _near_module(r: np.ndarray, margin: float = 3.0) -> np.ndarray:
    return (np.hypot(r[:, 0], r[:, 2]) < HULL_RADIUS + margin) & (np.abs(r[:, 1]) < HULL_LENGTH / 2 + margin)


def drift_risk(start, n: float = LEO, hours: float = 3.0, trials: int = 4000, seed: int = 0,
               too_close=_near_module) -> float:
    """Share of cases where a dead drone drifts too close to the target.

    ``start`` is a holding position, or a (position, velocity) pair. The drone
    loses all thrust there with 5 cm and 5 mm/s of random error per axis. Too
    close is 3 m from the station module unless ``too_close`` says otherwise.
    """
    rng = np.random.default_rng(seed)
    r0, v0 = (start if isinstance(start, tuple) else (start, np.zeros(3)))
    r = np.asarray(r0, float) + 0.05 * rng.standard_normal((trials, 3))
    v = np.asarray(v0, float) + 0.005 * rng.standard_normal((trials, 3))
    hit = np.zeros(trials, bool)
    for t in np.arange(0, hours * 3600, 20.0):
        rr, rv, _, _ = cw_matrices(n, t)
        hit |= too_close(r @ rr.T + v @ rv.T)
    return float(hit.mean())


def docking_watch(drone: Drone, side=(0.0, 0.0, 50.0), seed: int = 0):
    """Hold beside the port and film a visitor closing from 150 m to contact."""
    minutes = 50
    path = PathBuilder(LEO, side).hold(minutes * 60, (0, 0, 0)).build()
    t = np.arange(len(path.r)) * path.dt
    distance = 150 * np.clip(1 - t / (minutes * 60), 0, 1) ** 1.6
    visitor = np.stack([0 * t, HULL_LENGTH / 2 + distance, 0 * t], axis=1)
    # Aim halfway between the port and the visitor so both stay in frame.
    path.look = visitor * 0.5 + np.array([0, HULL_LENGTH / 4, 0])
    flight = fly(drone, path, up=(1, 0, 0) if abs(side[2]) > abs(side[0]) else (0, 0, 1), seed=seed)
    out = _summary(flight) | {
        "drift_risk": drift_risk(np.array(side, float)),
        "detail_at_port_mm": 1000 * float(np.linalg.norm(np.array(side) - [0, 5, 0])) / drone.camera.focal_px,
    }
    return out, [flight], None


def tumbler_survey(drone: Drone, radial: float = 25.0, cross: float = 25.0, tumble_deg_s: float = 2.9,
                   seed: int = 0):
    """Circle a dead, tumbling 10 m satellite on a path that stays clear without thrust."""
    n = 1.0465e-3  # about 770 km up
    solids = [Box((0, 0, 0), (10.0, 2.8, 2.8)), Box((-3, 0, 9.4), (0.1, 5.0, 14.0))]
    target = boxes(solids, ["body", "wing"], patch=0.4)
    dt = 0.2
    t = np.arange(round(2 * np.pi / n / dt)) * dt
    r, v = safety_ellipse(n, radial, cross, t)
    path = Path(dt, r, v, np.zeros_like(r))
    tumble = np.radians(tumble_deg_s) * np.array([0.35, 0.25, 0.9]) / np.linalg.norm([0.35, 0.25, 0.9])
    coverage = Coverage(target, drone.camera)
    flight = fly(drone, path, n=n, coverage=coverage, tumble_rate=tumble, sun_start_deg=-90, beta_deg=30, seed=seed)
    reach = 16.6  # m, how far the wing tip sweeps
    match = 12.0  # hover radius to turn with the satellite's body
    accel = np.radians(tumble_deg_s) ** 2 * match
    out = _summary(flight) | {
        "seen_at_5mm": coverage.fraction(5e-3), "seen_at_30mm": coverage.fraction(30e-3),
        "closest_m": float(np.linalg.norm(flight.r, axis=1).min()),
        "drift_risk": drift_risk((r[0], v[0]), n=n, too_close=lambda p: np.linalg.norm(p, axis=1) < reach),
        "matching_spin_tank_minutes": drone.delta_v / accel / 60,
    }
    return out, [flight], coverage


def leak_hunt(drone: Drone, strength: float = AMMONIA_100_LB_YR, seed: int = 0):
    """Circle a module with a gas sensor, then close in on the leak and photograph it."""
    rng = np.random.default_rng(100 + seed)
    hull = cylinder(HULL_RADIUS, HULL_LENGTH, patch=0.25)
    leak = int(rng.integers(len(hull.points)))
    source, normal = hull.points[leak], hull.normals[leak]
    belief = LeakMap(hull)
    path = PathBuilder(LEO, (HULL_RADIUS + 8, -3.0, 0))
    path.arc((0, -3, 0), AXIS, 2 * np.pi, 0.1)
    path.line(path.here + np.array([0, 6, 0]), 0.1, (0, 0, 0))
    path.arc((0, 3, 0), AXIS, -2 * np.pi, 0.1)

    def listen(since: int) -> int:
        made = path.build().r
        for k in range(since, len(made), round(10 / path.dt)):
            belief.update(made[k], reading(rng, source, normal, made[k], strength))
        return len(made)

    done = listen(0)
    error_after_laps = float(np.linalg.norm(hull.points[belief.best()] - source))
    for standoff in (5.0, 3.5):
        for shift in (0.0, 1.2, -1.2):
            guess = belief.best()
            out_dir = hull.normals[guess]
            goal = hull.points[guess] + standoff * out_dir + np.array([0, shift, 0])
            here = path.here
            turn = np.arctan2(goal[2], goal[0]) - np.arctan2(here[2], here[0])
            turn = -((turn + np.pi) % (2 * np.pi) - np.pi)  # right-handed about +y runs z to x
            if abs(turn) > 0.02:
                path.arc((0, here[1], 0), AXIS, turn, 0.08)
            path.line(goal, 0.06, hull.points[guess]).hold(60, hull.points[guess])
            done = listen(done)
    guess = belief.best()
    path.hold(180, hull.points[guess])
    coverage = Coverage(hull, drone.camera)
    flight = fly(drone, path.build(), up=AXIS, coverage=coverage, sun_start_deg=-70, seed=seed)
    out = _summary(flight) | {
        "error_after_laps_m": error_after_laps,
        "final_error_m": float(np.linalg.norm(hull.points[guess] - source)),
        "leak_photo_mm": float(1000 * coverage.best[leak]),
    }
    return out, [flight], coverage


def heat_shield_pass(drone: Drone, standoff: float = 20.0, speed: float = 0.2, seed: int = 0):
    """Three passes along the shielded side of a 50 m stage, looking for missing tiles."""
    full = cylinder(4.5, 50.0, patch=0.6)
    keep = full.normals[:, 0] > 0
    full.points, full.normals, full.areas = full.points[keep], full.normals[keep], full.areas[keep]
    radius = 4.5 + standoff
    spots = [(radius * np.cos(a), radius * np.sin(a)) for a in np.radians([-50, 0, 50])]
    path = PathBuilder(LEO, (spots[0][0], -25, spots[0][1]))
    for i, (x, z) in enumerate(spots):
        end = 25.0 if i % 2 == 0 else -25.0
        if i:
            path.line((x, path.here[1], z), speed, (0, path.here[1], 0))
        t = np.arange(round(50 / speed / path.dt)) * path.dt
        y = path.here[1] + np.sign(end) * speed * t
        path.custom(np.stack([0 * t + x, y, 0 * t + z], 1), np.tile([0, np.sign(end) * speed, 0], (len(t), 1)),
                    np.stack([0 * t, y, 0 * t], 1))
    coverage = Coverage(full, drone.camera)
    flight = fly(drone, path.build(), up=AXIS, coverage=coverage, sun_start_deg=-40, seed=seed)
    out = _summary(flight) | {
        "seen_at_30mm": coverage.fraction(30e-3), "seen_at_4mm": coverage.fraction(4e-3),
    }
    return out, [flight], coverage


def stuck_valve(drone: Drone, seconds: float = 1.5, seed: int = 0) -> dict:
    """Worst speed gained when one thruster sticks open while hovering 3 m from a hull."""
    path = PathBuilder(LEO, (0, 0, HULL_RADIUS + 3)).hold(60, (0, 0, 0)).build()
    worst = 0.0
    for thruster in range(int(drone.owner.max()) + 1):
        flight = fly(drone, path, up=AXIS, stuck=(20.0, seconds, thruster), seed=seed, log_every=0.2)
        window = (flight.t > 20) & (flight.t < 20 + seconds + 0.5)
        worst = max(worst, float(np.linalg.norm(flight.v[window], axis=1).max()))
    return {"speed_gained_m_s": worst, "seconds_open": seconds}


JOBS = {
    "satellite self-check": satellite_self_check,
    "station module survey": station_survey,
    "docking watch": docking_watch,
    "tumbling satellite": tumbler_survey,
    "leak hunt": leak_hunt,
    "heat shield pass": heat_shield_pass,
}
