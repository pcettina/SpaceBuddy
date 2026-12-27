"""Rotate-and-tilt gimbal, following NASA MFS-TOPS-74 (US 10,351,265).

Mechanism
---------
Motor 1 sits on the base and spins a rotation plate.  Motor 2 rides on that
plate and turns an eccentric crank; a link carries the crank motion to an arm
fixed to the tilt plate, which tilts about a hinge.

    base -> [motor 1] -> rotation plate -> [motor 2 -> crank -> link] -> tilt plate

The payload axis in the base frame is therefore

    p = Rz(rotation) Ry(tilt) z = [sin(t) cos(a), sin(t) sin(a), cos(t)]

which differs from the pitch/yaw joint in ``gimbal_model.py`` in three ways:
  - near tilt = 0 a small sideways move needs a large rotation (rate ~ 1/sin t);
  - tilt speed and tilt torque depend on where the crank is;
  - the payload rolls about its own axis as the rotation plate turns.

What is published and what is assumed
-------------------------------------
Published by NASA: 360 deg rotation, 12 deg tilt, 0.02 deg accuracy, 0.5 kg
payload, 0-50 C, about 420 g with motors.  Everything else in ``_DEFAULTS``
(linkage lengths, torque, speed, friction, backlash, hinge stiffness, thermal
path) is an assumption to be replaced by CAD or bench values.

Not modelled: Coriolis and gyroscopic coupling between the axes, reaction on
the host, back-driving of a stalled motor (piezo motors are taken as
self-locking), wear, and hinge stiffness acting against the motor.

Usage
-----
    gimbal = RotateTiltGimbal()
    gimbal.point_at([0.1, 0.0, 1.0])
    for _ in range(200):
        gimbal.step(0.01)
    gimbal.state().pointing_error_deg
"""

import logging
import math
from dataclasses import dataclass

import numpy as np

from .gimbal_thermal import THERMAL_DEFAULTS, ThermalNode, derate_factor

log = logging.getLogger(__name__)

_DEFAULTS = {
    # --- Published by NASA for MFS-TOPS-74 ---
    "tilt_range_deg": 12.0,
    "encoder_resolution_deg": 0.02,
    "rated_temp_min_C": 0.0,
    "rated_temp_max_C": 50.0,
    # --- Assumed: travel ---
    "rotation_travel_deg": None,        # +/- limit for cable wrap; None = endless
    # --- Assumed: tilt linkage (m) ---
    "linkage_rocker_m": 0.025,          # hinge to link attachment
    "linkage_crank_m": 0.0065,          # motor 2 eccentricity
    "linkage_offset_m": 0.030,          # hinge line to motor 2 axis height
    # --- Assumed: motors, at the motor output ---
    "rotation_speed_deg_s": 10.0,
    "crank_speed_deg_s": 40.0,          # ~10 deg/s of tilt at centre
    "motor_accel_deg_s2": 400.0,        # drive ramp limit
    "motor_torque_Nm": 0.05,
    "motor_friction_Nm": 0.005,
    "motor_inertia_kg_m2": 2.0e-6,
    # --- Assumed: payload and moving stage inertia ---
    "rotation_inertia_kg_m2": 1.1e-3,
    "tilt_inertia_kg_m2": 2.1e-3,       # 0.5 kg, 0.1 m cube, 0.05 m off the hinge
    # --- Assumed: control ---
    "control_rate_hz": 100.0,
    "position_gain_per_s": 10.0,
    "hold_deadband_deg": 0.012,         # just over half an encoder count
    "encoder_noise_deg": 0.0,           # 1-sigma, before rounding
    # --- Assumed: compliance and play ---
    "tilt_backlash_deg": 0.01,          # total play at the tilt plate
    "hinge_mode_hz": 40.0,
    "hinge_damping_ratio": 0.01,
    # --- Heat (torque falls to zero at the limits) ---
    "motor_power_W": 2.0,               # each motor at full speed
    "temp_zero_torque_cold_C": -20.0,
    "temp_zero_torque_hot_C": 70.0,
    **THERMAL_DEFAULTS,
}

_PHYSICS_DT = 1.0e-3   # fixed inner step (s), so callers may use any dt


def pointing_vector(rotation_rad: float, tilt_rad: float) -> np.ndarray:
    """Payload axis in the base frame."""
    st = math.sin(tilt_rad)
    return np.array([
        st * math.cos(rotation_rad), st * math.sin(rotation_rad), math.cos(tilt_rad)
    ])


def rotation_rate_needed(cross_rate: float, tilt_rad: float) -> float:
    """Rotation rate for the payload axis to move sideways at ``cross_rate``.

    Same units in and out; infinite at zero tilt.
    """
    st = abs(math.sin(tilt_rad))
    return cross_rate / st if st > 0.0 else math.inf


class EccentricLinkage:
    """Planar four-bar from motor 2's crank angle to tilt angle.

    Hinge at the origin, rocker tip at (R, 0) when level, crank axis at (R, -H)
    with the crank level at angle 0.  The link length follows from closing the
    loop there.
    """

    def __init__(self, rocker_m: float, crank_m: float, offset_m: float) -> None:
        if min(rocker_m, crank_m, offset_m) <= 0:
            raise ValueError("linkage lengths must be > 0")
        self.R, self.e, self.H = rocker_m, crank_m, offset_m
        self.L = math.hypot(crank_m, offset_m)

    def _pin(self, crank: float) -> tuple[float, float]:
        return (
            self.R + self.e * math.cos(crank), -self.H + self.e * math.sin(crank)
        )

    def tilt(self, crank: float) -> float:
        """Tilt (rad) at a crank angle (rad)."""
        x, y = self._pin(crank)
        r2 = x * x + y * y
        c = (self.R**2 + r2 - self.L**2) / (2.0 * self.R * math.sqrt(r2))
        if abs(c) > 1.0:
            raise ValueError("linkage cannot close at this crank angle")
        return math.atan2(y, x) + math.acos(c)

    def crank(self, tilt: float) -> float:
        """Crank angle (rad) for a tilt (rad), on the branch through level."""
        dx = self.R * math.cos(tilt) - self.R
        dy = self.R * math.sin(tilt) + self.H
        d = math.hypot(dx, dy)
        c = (d * d + self.e**2 - self.L**2) / (2.0 * self.e * d)
        if abs(c) > 1.0:
            raise ValueError(
                f"linkage cannot reach a tilt of {math.degrees(tilt):.2f} deg"
            )
        return math.atan2(dy, dx) - math.acos(c)

    def ratio(self, crank: float) -> float:
        """d(tilt)/d(crank).  Torque on the crank is this times tilt torque."""
        t = self.tilt(crank)
        x, y = self._pin(crank)
        # Loop constraint |tip - pin|^2 = L^2, differentiated
        ux = self.R * math.cos(t) - x
        uy = self.R * math.sin(t) - y
        num = ux * -self.e * math.sin(crank) + uy * self.e * math.cos(crank)
        den = ux * -self.R * math.sin(t) + uy * self.R * math.cos(t)
        return num / den


class _Motor:
    """Speed-, torque- and ramp-limited self-locking motor with an encoder."""

    def __init__(self, cfg: dict, speed: float, rng: np.random.Generator) -> None:
        self.speed = speed
        self.accel = math.radians(float(cfg["motor_accel_deg_s2"]))
        self.torque = float(cfg["motor_torque_Nm"])
        self.friction = float(cfg["motor_friction_Nm"])
        self.gain = float(cfg["position_gain_per_s"])
        self.res = math.radians(float(cfg["encoder_resolution_deg"]))
        self.noise = math.radians(float(cfg["encoder_noise_deg"]))
        self.deadband = math.radians(float(cfg["hold_deadband_deg"]))
        self.rng = rng
        self.reset()

    def reset(self) -> None:
        self.angle = 0.0
        self.rate = 0.0
        self.rate_cmd = 0.0
        self.target = 0.0
        self.holding = True
        self.stalled = False

    def measure(self) -> float:
        a = self.angle
        if self.noise > 0:
            a += self.rng.normal(0.0, self.noise)
        return round(a / self.res) * self.res if self.res > 0 else a

    def control(self) -> None:
        """Position loop: choose the speed command for the next control tick."""
        error = self.target - self.measure()
        # Twice the deadband to start again, so noise does not cause chatter
        limit = self.deadband * (2.0 if self.holding else 1.0)
        self.holding = abs(error) <= limit
        self.rate_cmd = 0.0 if self.holding else max(
            -self.speed, min(self.speed, self.gain * error)
        )

    def advance(self, h: float, inertia: float, load: float, derate: float) -> float:
        """Integrate one physics step; ``load`` is torque on the motor (N m).

        Returns the angular acceleration actually achieved.
        """
        want = max(-self.accel, min(self.accel, (self.rate_cmd - self.rate) / h))
        direction = math.copysign(1.0, self.rate or self.rate_cmd)
        self.stalled = False
        if self.rate == 0.0 and self.rate_cmd == 0.0:
            return 0.0

        resist = self.friction * direction - load
        limit = self.torque * derate
        drive = max(-limit, min(limit, inertia * want + resist))
        got = (drive - resist) / inertia
        new = self.rate + got * h
        if self.rate == 0.0 and new * direction <= 0.0:
            new, self.stalled = 0.0, True      # cannot break away: stays locked
        elif self.rate * new < 0.0:
            new = 0.0                          # passes through a locked stop
        got = (new - self.rate) / h
        self.angle += 0.5 * (self.rate + new) * h
        self.rate = new
        return got


class _FlexMode:
    """Lightly damped mode x'' + 2 z w x' + w^2 x = -a, stepped exactly."""

    def __init__(self, freq_hz: float, zeta: float, h: float) -> None:
        if freq_hz <= 0 or not 0.0 <= zeta < 1.0:
            raise ValueError("hinge mode needs freq > 0 and 0 <= damping < 1")
        w = 2.0 * math.pi * freq_hz
        wd = w * math.sqrt(1.0 - zeta**2)
        k = math.exp(-zeta * w * h)
        c, s = math.cos(wd * h), math.sin(wd * h)
        self._w2 = w * w
        self._a11 = k * (c + zeta * w / wd * s)
        self._a12 = k * s / wd
        self._a21 = -k * self._w2 / wd * s
        self._a22 = k * (c - zeta * w / wd * s)
        self.reset()

    def reset(self) -> None:
        self.x = 0.0
        self.v = 0.0

    def advance(self, base_accel: float) -> None:
        rest = -base_accel / self._w2
        dx, v = self.x - rest, self.v
        self.x = rest + self._a11 * dx + self._a12 * v
        self.v = self._a21 * dx + self._a22 * v


@dataclass
class RotateTiltState:
    """Snapshot for logging and plots.  Angles in degrees."""

    time_s: float
    rotation_deg: float            # unwrapped
    tilt_deg: float                # signed; mechanism, without hinge flex
    crank_deg: float
    pointing: np.ndarray           # payload axis, including hinge flex
    pointing_error_deg: float      # angle to the requested direction
    flex_deg: tuple[float, float]  # (along tilt, across tilt)
    temperature_C: float
    within_rated_temp: bool
    torque_derate: float
    stalled: tuple[bool, bool]     # (rotation, tilt)
    target_reachable: bool


class RotateTiltGimbal:
    """Closed-loop rotate-and-tilt gimbal.

    Parameters
    ----------
    config : dict, optional
        Overrides for ``_DEFAULTS`` (the ``rotate_tilt_gimbal`` config block).
    seed : int
        Seed for encoder noise.
    """

    def __init__(self, config: dict | None = None, seed: int = 0) -> None:
        unknown = set(config or {}) - set(_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown rotate_tilt_gimbal keys: {sorted(unknown)}")
        cfg = {**_DEFAULTS, **(config or {})}
        self.cfg = cfg

        self.tilt_max = math.radians(float(cfg["tilt_range_deg"]))
        travel = cfg["rotation_travel_deg"]
        self.travel = math.inf if travel is None else math.radians(float(travel))
        if self.travel < math.pi / 2:
            raise ValueError("rotation_travel_deg must be at least 90")
        self.linkage = EccentricLinkage(
            float(cfg["linkage_rocker_m"]),
            float(cfg["linkage_crank_m"]),
            float(cfg["linkage_offset_m"]),
        )
        # Raises here if the linkage cannot cover the tilt range
        self.crank_limits = (
            self.linkage.crank(-self.tilt_max), self.linkage.crank(self.tilt_max)
        )

        rng = np.random.default_rng(seed)
        self._rot = _Motor(cfg, math.radians(float(cfg["rotation_speed_deg_s"])), rng)
        self._crank = _Motor(cfg, math.radians(float(cfg["crank_speed_deg_s"])), rng)
        self._J_motor = float(cfg["motor_inertia_kg_m2"])
        self._J_rot = float(cfg["rotation_inertia_kg_m2"]) + self._J_motor
        self._J_tilt = float(cfg["tilt_inertia_kg_m2"])
        self._half_play = math.radians(float(cfg["tilt_backlash_deg"])) / 2.0

        f, z = float(cfg["hinge_mode_hz"]), float(cfg["hinge_damping_ratio"])
        self._flex_tilt = _FlexMode(f, z, _PHYSICS_DT)
        self._flex_cross = _FlexMode(f, z, _PHYSICS_DT)

        self._ticks_per_control = max(
            1, round(1.0 / (float(cfg["control_rate_hz"]) * _PHYSICS_DT))
        )
        self._power = float(cfg["motor_power_W"])
        self._temps = tuple(float(cfg[k]) for k in (
            "temp_zero_torque_cold_C", "rated_temp_min_C",
            "rated_temp_max_C", "temp_zero_torque_hot_C",
        ))
        self._thermal = ThermalNode(cfg)
        self.reset()

        log.info(
            "RotateTiltGimbal: tilt +/-%.1f deg, crank %.1f..%.1f deg, hinge %.0f Hz",
            cfg["tilt_range_deg"], *map(math.degrees, self.crank_limits), f,
        )

    def reset(self) -> None:
        for part in (
            self._rot, self._crank, self._flex_tilt, self._flex_cross, self._thermal
        ):
            part.reset()
        self._tilt = 0.0
        self._ticks = 0
        self._pending = 0.0
        self._heat_J = 0.0
        self._derate = self._torque_derate()
        self._requested = np.array([0.0, 0.0, 1.0])
        self._reachable = True

    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------

    def point_at(self, direction: np.ndarray) -> None:
        """Point the payload axis along a base-frame direction.

        Directions beyond the tilt range go to the nearest reachable one and
        clear ``target_reachable``.
        """
        d = np.asarray(direction, dtype=float)
        norm = np.linalg.norm(d)
        if d.shape != (3,) or not np.isfinite(norm) or norm == 0.0:
            raise ValueError("direction must be a finite, non-zero 3-vector")
        d = d / norm
        self._requested = d
        off_axis = math.atan2(math.hypot(d[0], d[1]), d[2])
        self._reachable = off_axis <= self.tilt_max + 1e-9
        rotation, tilt = self._solve(d, min(off_axis, self.tilt_max))
        self._rot.target = rotation
        self._crank.target = self.linkage.crank(tilt)

    def set_angles(self, rotation_deg: float, tilt_deg: float) -> None:
        """Command the two joints directly (rotation is not wrapped)."""
        rotation = max(-self.travel, min(self.travel, math.radians(rotation_deg)))
        tilt = max(-self.tilt_max, min(self.tilt_max, math.radians(tilt_deg)))
        self._reachable = (
            abs(rotation - math.radians(rotation_deg)) < 1e-9
            and abs(tilt - math.radians(tilt_deg)) < 1e-9
        )
        self._requested = pointing_vector(
            math.radians(rotation_deg), math.radians(tilt_deg)
        )
        self._rot.target = rotation
        self._crank.target = self.linkage.crank(tilt)

    def _solve(self, d: np.ndarray, off_axis: float) -> tuple[float, float]:
        """Quickest (rotation, tilt) for a direction.

        Every direction has two: (a, t) and (a + 180 deg, -t).  At the centre
        rotation does not matter, so it stays where it is.
        """
        if off_axis < 1e-9:
            return self._rot.angle, 0.0
        now = self._rot.angle
        best, best_time = None, math.inf
        azimuth = math.atan2(d[1], d[0])
        for a, t in ((azimuth, off_axis), (azimuth + math.pi, -off_axis)):
            nearest = a + 2.0 * math.pi * round((now - a) / (2.0 * math.pi))
            for turn in (0, -1, 1):
                rot = nearest + 2.0 * math.pi * turn
                if abs(rot) > self.travel + 1e-9:
                    continue
                time = max(
                    abs(rot - now) / self._rot.speed,
                    abs(self.linkage.crank(t) - self._crank.angle)
                    / self._crank.speed,
                )
                if time < best_time:
                    best, best_time = (rot, t), time
        # A travel of +/-90 deg or more always leaves one of the two solutions
        assert best is not None
        return best

    # ------------------------------------------------------------------
    # Integration
    # ------------------------------------------------------------------

    def step(
        self,
        dt: float,
        host_accel_rad_s2: tuple[float, float] = (0.0, 0.0),
        tilt_load_Nm: float = 0.0,
    ) -> None:
        """Advance by dt seconds (any size; physics runs at a fixed 1 ms).

        Parameters
        ----------
        host_accel_rad_s2 : angular acceleration of the host structure
            (along tilt, across tilt), held constant over dt.
        tilt_load_Nm : external torque on the tilt plate, positive towards
            positive tilt.  See ``gravity_load_Nm`` for a bench test.
        """
        if dt < 0:
            raise ValueError("dt must be >= 0")
        self._pending += dt
        n = math.floor(self._pending / _PHYSICS_DT + 1e-6)
        self._pending -= n * _PHYSICS_DT
        for _ in range(n):
            self._tick(host_accel_rad_s2, tilt_load_Nm)

    def _tick(self, host_accel: tuple[float, float], tilt_load: float) -> None:
        h = _PHYSICS_DT
        if self._ticks % self._ticks_per_control == 0:
            if self._ticks:
                period = self._ticks_per_control * h
                self._thermal.step(self._heat_J / period, period)
                self._heat_J = 0.0
            self._derate = self._torque_derate()
            self._rot.control()
            self._crank.control()

        rot_accel = self._rot.advance(h, self._J_rot, 0.0, self._derate)

        ratio = self.linkage.ratio(self._crank.angle)
        crank_accel = self._crank.advance(
            h, self._J_motor + self._J_tilt * ratio**2, tilt_load * ratio, self._derate
        )
        lo, hi = self.crank_limits
        if not lo <= self._crank.angle <= hi:       # hard stop
            self._crank.angle = max(lo, min(hi, self._crank.angle))
            self._crank.rate = 0.0

        # Play: the plate moves only once the link has taken up the gap
        link = self.linkage.tilt(self._crank.angle)
        self._tilt = max(
            link - self._half_play, min(link + self._half_play, self._tilt)
        )

        self._flex_tilt.advance(ratio * crank_accel + host_accel[0])
        self._flex_cross.advance(
            math.sin(self._tilt) * rot_accel + host_accel[1]
        )
        self._heat_J += self._power * h * (
            abs(self._rot.rate) / self._rot.speed
            + abs(self._crank.rate) / self._crank.speed
        )
        self._ticks += 1

    def _torque_derate(self) -> float:
        return derate_factor(float(self._thermal.temps_C[0]), *self._temps)

    # ------------------------------------------------------------------
    # Outputs
    # ------------------------------------------------------------------

    @property
    def time_s(self) -> float:
        return self._ticks * _PHYSICS_DT

    def pointing(self) -> np.ndarray:
        """Payload axis in the base frame, including hinge flex."""
        axis = pointing_vector(self._rot.angle, self._tilt + self._flex_tilt.x)
        across = np.array([-math.sin(self._rot.angle), math.cos(self._rot.angle), 0.0])
        axis = axis + math.tan(self._flex_cross.x) * across
        return axis / np.linalg.norm(axis)

    def payload_rotation(self) -> np.ndarray:
        """Payload-to-base rotation Rz(rotation) Ry(tilt), without flex.

        The payload rolls with the rotation plate, so a camera image turns and
        any cable or feed line across the joint twists by the same angle.
        """
        ca, sa = math.cos(self._rot.angle), math.sin(self._rot.angle)
        ct, st = math.cos(self._tilt), math.sin(self._tilt)
        return np.array([
            [ca * ct, -sa, ca * st],
            [sa * ct, ca, sa * st],
            [-st, 0.0, ct],
        ])

    def state(self) -> RotateTiltState:
        p = self.pointing()
        error = math.atan2(
            float(np.linalg.norm(np.cross(p, self._requested))),
            float(p @ self._requested),
        )
        T = float(self._thermal.temps_C[0])
        return RotateTiltState(
            time_s=self.time_s,
            rotation_deg=math.degrees(self._rot.angle),
            tilt_deg=math.degrees(self._tilt),
            crank_deg=math.degrees(self._crank.angle),
            pointing=p,
            pointing_error_deg=math.degrees(error),
            flex_deg=(
                math.degrees(self._flex_tilt.x), math.degrees(self._flex_cross.x)
            ),
            temperature_C=T,
            within_rated_temp=self._temps[1] <= T <= self._temps[2],
            torque_derate=self._derate,
            stalled=(self._rot.stalled, self._crank.stalled),
            target_reachable=self._reachable,
        )

    def tilt_torque_available_Nm(self, tilt_deg: float) -> float:
        """Largest steady tilt load the motor can move at this tilt."""
        ratio = self.linkage.ratio(self.linkage.crank(math.radians(tilt_deg)))
        return (self._crank.torque * self._derate - self._crank.friction) / ratio


def gravity_load_Nm(
    mass_kg: float, offset_m: float, gravity_m_s2: float = 9.81
) -> float:
    """Worst-case tilt torque from a payload offset from the hinge (bench test)."""
    return mass_kg * gravity_m_s2 * offset_m
