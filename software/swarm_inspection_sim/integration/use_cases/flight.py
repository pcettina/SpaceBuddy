"""Six-axis flight of one drone along a reference path.

Models: relative orbital motion, rigid-body rotation, on/off thrusters with a
shortest pulse, optional reaction wheels, gas and battery use, and navigation
error. Leaves out valve lag, tank cooling, exhaust hitting the target, flexible
parts and any planning around obstacles: paths must already be clear.
"""

from dataclasses import dataclass, field

import numpy as np
import yaml
from scipy.optimize import nnls

from swarm_inspection_sim.integration.hardware_export import load_unified_config
from swarm_inspection_sim.integration.use_cases.guidance import Path, cw_acceleration
from swarm_inspection_sim.integration.use_cases.targets import Camera, Coverage
from swarm_inspection_sim.integration.vehicle import DEFAULT_CONFIG

G0 = 9.80665
EARTH_RADIUS = 6.371e6
LEO = 1.1311e-3  # rad/s at 420 km
GEO = 7.2921e-5
NAV_STEP = 5.0  # s between position fixes
MAX_TURN_RATE = np.radians(1.5)


@dataclass(frozen=True)
class Drone:
    mass: float
    inertia: tuple[float, float, float]
    columns: np.ndarray  # 6 x k: force and torque of each thruster option at 1 N
    owner: np.ndarray  # thruster that each column belongs to
    thrust: float
    isp: float
    gas_kg: float
    battery_wh: float
    power_w: float
    camera: Camera
    wheel_torque: float = 0.0  # N·m per axis, 0 = no wheels
    wheel_momentum: float = 0.0  # N·m·s per axis
    min_pulse: float = 0.005  # s

    @property
    def delta_v(self) -> float:
        return self.isp * G0 * np.log(self.mass / (self.mass - self.gas_kg))

    @classmethod
    def from_config(cls, path=DEFAULT_CONFIG) -> "Drone":
        """The drone in drone_config.yaml, facing +X.

        Each gimbaled thruster is offered to the allocator centred and at its
        four corner angles, as if it swung there instantly. That flatters the
        gimbals a little.
        """
        raw = yaml.safe_load(open(path, encoding="utf-8"))
        layout = load_unified_config(path).build_thruster_layout()
        gimbals = raw["gimbal_thrusters"]["num_gimbaled"]
        swing = np.radians(raw["gimbal_thrusters"]["gimbal_range_deg"])
        centred = layout.compute().B
        columns, owner = [centred], list(range(centred.shape[1]))
        for pitch in (-swing, swing):
            for yaw in (-swing, swing):
                columns.append(layout.compute(np.tile([pitch, yaw], (gimbals, 1))).B[:, -gimbals:])
                owner += range(centred.shape[1] - gimbals, centred.shape[1])
        stereo = raw["sensor_suite"]["stereo_cameras"]
        return cls(
            mass=raw["drone"]["mass_kg"], inertia=tuple(raw["drone"]["inertia_kg_m2"]),
            columns=np.hstack(columns), owner=np.array(owner),
            thrust=raw["drone"]["thruster_max_force_N"], isp=raw["propulsion"]["isp_nominal_s"],
            gas_kg=raw["propulsion"]["propellant_mass_kg"], battery_wh=raw["use_cases"]["battery_Wh"],
            power_w=raw["sensor_suite"]["sensor_totals"]["total_power_W"],
            camera=Camera(*stereo["resolution_px"], stereo["fov_deg"]),
        )


@dataclass
class Flight:
    t: np.ndarray
    r: np.ndarray
    v: np.ndarray
    attitude: np.ndarray  # body-to-LVLH rotation matrices
    gas_kg: np.ndarray
    path_error: np.ndarray
    pointing_deg: np.ndarray
    drone: Drone
    pulses: int
    wheel_peak: float
    seen: list = field(default_factory=list)

    @property
    def duration(self) -> float:
        return float(self.t[-1])

    @property
    def gas_share(self) -> float:
        return float(self.gas_kg[-1] / self.drone.gas_kg)

    @property
    def battery_share(self) -> float:
        return self.duration / 3600 * self.drone.power_w / self.drone.battery_wh


def sun_direction(n: float, t: float, beta_deg: float, start_deg: float) -> tuple[np.ndarray | None, bool]:
    """Sun direction in LVLH (None in Earth's shadow) and whether Earth below is lit."""
    beta, u = np.radians(beta_deg), np.radians(start_deg) + n * t
    sun = np.array([np.cos(beta) * np.cos(u), -np.cos(beta) * np.sin(u), np.sin(beta)])
    orbit = (3.986004e14 / n**2) ** (1 / 3)
    shadow = sun[0] < 0 and orbit * np.sqrt(1 - sun[0] ** 2) < EARTH_RADIUS
    return (None if shadow else sun), bool(sun[0] > 0.1)


def _reference_attitude(path: Path, up) -> tuple[np.ndarray, np.ndarray]:
    forward = path.look - path.r
    forward = forward / np.linalg.norm(forward, axis=1)[:, None]
    left = np.cross(np.asarray(up, float), forward)
    left /= np.linalg.norm(left, axis=1)[:, None]
    attitude = np.stack([forward, left, np.cross(forward, left)], axis=2)
    step = np.einsum("nij,nkj->nik", np.roll(attitude, -1, axis=0), attitude)
    rate = 0.5 / path.dt * np.stack([step[:, 2, 1] - step[:, 1, 2], step[:, 0, 2] - step[:, 2, 0],
                                     step[:, 1, 0] - step[:, 0, 1]], axis=1)
    rate[-1] = 0
    rate[np.linalg.norm(rate, axis=1) > MAX_TURN_RATE] = 0  # a jump to a new target, not a turn to follow
    return attitude, rate


def _cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def _rotation(turn: np.ndarray) -> np.ndarray:
    angle = np.sqrt(turn @ turn)
    if angle < 1e-12:
        return np.eye(3)
    x, y, z = turn / angle
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def _rotation_error(have: np.ndarray, want: np.ndarray) -> np.ndarray:
    """Turn, in body axes, that takes ``have`` to ``want``."""
    e = have.T @ want
    axis = 0.5 * np.array([e[2, 1] - e[1, 2], e[0, 2] - e[2, 0], e[1, 0] - e[0, 1]])
    s, c = np.sqrt(axis @ axis), (np.trace(e) - 1) / 2
    if s < 1e-9:
        return axis if c > 0 else np.array([0, 0, np.pi])
    return axis * (np.arctan2(s, c) / s)


def fly(
    drone: Drone,
    path: Path,
    n: float = LEO,
    up=(0, 0, 1),
    coverage: Coverage | None = None,
    beta_deg: float = 20.0,
    sun_start_deg: float = 0.0,
    tumble_rate=None,
    seed: int = 0,
    deadband_deg: float = 0.5,
    drag_accel: float | None = None,
    stuck: tuple[float, float, int] | None = None,
    log_every: float = 5.0,
) -> Flight:
    """Fly ``path``. ``stuck`` = (start s, duration s, thruster) holds one valve open."""
    rng = np.random.default_rng(seed)
    dt, steps = path.dt, len(path.r)
    if drag_accel is None:  # difference in air drag between drone and target
        drag_accel = 1e-6 if n > 1.1e-3 else 0.0
    want_attitude, want_rate = _reference_attitude(path, up)
    jump = np.zeros(steps, bool)
    jump[1:] = np.linalg.norm(np.diff(path.v, axis=0), axis=1) > 0.003
    jump[0] = True

    # The real thrusters are 5% off in strength and push about 3 mm off line.
    count = drone.owner.max() + 1
    strength = 1 + 0.05 * rng.standard_normal(count)
    offset = 0.003 * rng.standard_normal((count, 3))
    real = drone.columns * strength[drone.owner]
    real[3:] += np.cross(offset[drone.owner], real[:3].T).T
    arm = 0.1  # weighs torque against force in the allocator
    weight = np.array([1, 1, 1, 1 / arm, 1 / arm, 1 / arm])
    solver = np.vstack([drone.columns * weight[:, None], np.full(drone.columns.shape[1], 1e-3)])
    owns = (drone.owner[None, :] == np.arange(count)[:, None]).astype(float)

    inertia = np.array(drone.inertia)
    wheels = drone.wheel_torque > 0
    r, v, attitude = path.r[0].copy(), np.zeros(3), want_attitude[0].copy()
    rate = attitude.T @ np.array([0, 0, n])
    spin, lean, unloading = np.zeros(3), np.zeros(3), False
    push = np.zeros(3)  # impulse still to deliver, LVLH
    gas, pulses, peak = 0.0, 0, 0.0
    nav_every, log_steps = round(NAV_STEP / dt), round(log_every / dt)
    fade = np.exp(-NAV_STEP / 60.0)
    r_noise, v_noise = rng.standard_normal(3), rng.standard_normal(3)
    seconds_to_target = 8.0
    log = []
    force_limit, torque_limit = 2 * drone.thrust, 0.12 * drone.thrust

    for k in range(steps):
        t = k * dt
        if k % nav_every == 0 or jump[k]:
            if k % nav_every == 0:
                kick = np.sqrt(1 - fade * fade)
                r_noise = fade * r_noise + kick * rng.standard_normal(3)
                v_noise = fade * v_noise + kick * rng.standard_normal(3)
            distance = np.linalg.norm(path.look[k] - r)
            sigma_v = min(max(3e-4 * distance, 1e-3), 3e-3)
            r_seen = r + min(max(0.01 * distance, 0.01), 0.05) * r_noise
            v_seen = v + sigma_v * v_noise
            change = path.v[k] - v_seen + (path.r[k] - r_seen) / 100.0
            if jump[k] or change @ change > (3 * sigma_v) ** 2:
                push = drone.mass * change

        error = _rotation_error(attitude, want_attitude[k]) + 3e-4 * rng.standard_normal(3)
        want = error / seconds_to_target
        size = np.sqrt(want @ want)
        if size > MAX_TURN_RATE:
            want *= MAX_TURN_RATE / size
        lvlh_rate = attitude.T @ np.array([0, 0, n])
        off = want + attitude.T @ want_rate[k] - (rate - lvlh_rate)

        torque, wheel = np.zeros(3), np.zeros(3)
        if wheels:
            lean = np.clip(lean + inertia * off * dt / 2.0, -0.01, 0.01)  # learns steady disturbances
            need = inertia * off + lean
            worst = np.abs(spin).max() / drone.wheel_momentum
            peak = max(peak, worst)
            unloading = worst > (0.1 if unloading else 0.6)
            if unloading:
                torque = -np.clip(spin / 5.0, -0.6 * drone.wheel_torque, 0.6 * drone.wheel_torque)
            wheel = np.clip(need - torque, -drone.wheel_torque, drone.wheel_torque)
            wheel[np.abs(spin - wheel * dt) > drone.wheel_momentum] = 0
            short = need - torque - wheel  # what the wheels can't supply, the thrusters do
            torque = torque + np.where(np.abs(short) > 0.2 * drone.wheel_torque,
                                       np.clip(short, -torque_limit, torque_limit), 0.0)
        else:
            limit = np.radians(deadband_deg) / seconds_to_target
            torque = np.where(np.abs(off) > limit, inertia * off / dt, 0.0)
            torque = np.clip(torque, -torque_limit, torque_limit)

        force = np.zeros(3)
        if push.any():
            force = attitude.T @ (push / dt)
            size = np.sqrt(force @ force)
            if size > force_limit:
                force *= force_limit / size

        real_force, real_torque = np.zeros(3), np.zeros(3)
        if force.any() or torque.any():
            wrench = np.concatenate([force, torque])
            share, _ = nnls(solver, np.append(wrench * weight, 0.0))
            load = owns @ share
            over = load.max() / drone.thrust
            if over > 1:
                share, load = share / over, load / over
            on_time = load / drone.thrust * dt
            fired = np.where(on_time < drone.min_pulse / 2, 0.0, np.maximum(on_time, drone.min_pulse))
            scale = np.divide(fired, on_time, out=np.zeros_like(fired), where=on_time > 0)
            share = share * scale[drone.owner]
            burn = share.sum()
            if burn > 0:
                out = real @ share
                real_force, real_torque = out[:3], out[3:]
                gas += burn * dt / (G0 * drone.isp)
                pulses += int((fired > 0).sum())
                push = push - attitude @ (drone.columns[:3] @ share) * dt
            if np.sqrt(push @ push) < drone.thrust * drone.min_pulse / 2:
                push = np.zeros(3)
        if stuck and stuck[0] <= t < stuck[0] + stuck[1]:
            real_force = real_force + real[:3, stuck[2]] * drone.thrust
            real_torque = real_torque + real[3:, stuck[2]] * drone.thrust
            gas += drone.thrust * dt / (G0 * drone.isp)

        if k % log_steps == 0 or k == steps - 1:
            log.append((t, r.copy(), v.copy(), attitude.copy(), gas, np.linalg.norm(r - path.r[k]),
                        np.degrees(np.sqrt(error @ error))))
            if coverage is not None:
                sun, earth = sun_direction(n, t, beta_deg, sun_start_deg)
                turned = None if tumble_rate is None else _rotation(np.asarray(tumble_rate) * t)
                coverage.look(r, attitude.T, sun, earth, turned)

        mass = drone.mass - gas
        accel = cw_acceleration(n, r, v) + attitude @ real_force / mass
        accel[1] -= drag_accel
        v = v + accel * dt
        r = r + v * dt
        zenith = attitude[0]
        gradient = 3 * n * n * _cross(zenith, inertia * zenith)
        rate = rate + dt / inertia * (real_torque + wheel + gradient - _cross(rate, inertia * rate + spin))
        spin = spin - wheel * dt
        attitude = attitude @ _rotation((rate - attitude.T @ np.array([0, 0, n])) * dt)
        if k % 500 == 0:
            u, _, w = np.linalg.svd(attitude)
            attitude = u @ w

    t, r, v, a, g, e, p = zip(*log)
    return Flight(np.array(t), np.array(r), np.array(v), np.array(a), np.array(g), np.array(e), np.array(p),
                  drone, pulses, peak)
