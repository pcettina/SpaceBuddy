"""Gimbal mechanism dynamics model for gimbaled OmniWing thrusters.

Models the two-axis (pitch + yaw) Cardan gimbal with:
  - First-order rate-limited dynamics
  - Piezoelectric micro-step quantization (0.02 deg resolution)
  - Static friction deadband (stick-slip behaviour)
  - Cardan joint coupling and gimbal-lock proximity metric
  - Thermal model with LEO orbital cycling and slew-rate derating

The gimbal state is propagated each simulation timestep and used by
GimbaledThrusterLayout to compute the configuration-dependent B matrix.

Usage
-----
    cfg = {
        "gimbal_range_deg": 18.0,
        "gimbal_slew_rate_deg_s": 10.0,
        "gimbal_time_constant_s": 0.1,
    }
    gimbal = GimbalModel(cfg, n_gimbals=4)
    gimbal.set_commands(np.array([[5.0, -3.0], [0, 0], [10, 2], [-5, 8]]))
    gimbal.step(dt=0.01)
    angles = gimbal.angles_rad  # (4, 2) current gimbal angles
"""

import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

_DEFAULTS = {
    "gimbal_range_deg": 18.0,
    "gimbal_slew_rate_deg_s": 10.0,
    "gimbal_time_constant_s": 0.1,
    # Piezo micro-step resolution
    "piezo_step_resolution_deg": 0.02,
    # Static friction deadband — command error below this is ignored
    "friction_deadband_deg": 0.04,
    # Thermal model
    "thermal_enabled": True,
    "temp_nominal_C": 20.0,          # nominal operating temperature
    "temp_min_operating_C": -40.0,   # piezo lower limit
    "temp_max_operating_C": 80.0,    # piezo upper limit
    "temp_derate_start_cold_C": -20.0,   # slew rate starts dropping
    "temp_derate_start_hot_C": 60.0,     # slew rate starts dropping
    "thermal_mass_J_per_K": 5.0,    # gimbal mechanism thermal mass
    "power_dissipation_slew_W": 2.0,     # heat generated while slewing (per axis)
    "radiative_cooling_W_per_K": 0.05,   # Stefan-Boltzmann linearised at ~300K
    "orbit_period_s": 5400.0,       # ~90 min LEO orbit
    "eclipse_fraction": 0.35,       # fraction of orbit in shadow
    "sunlit_flux_W": 1.5,           # absorbed solar flux on mechanism
}


@dataclass
class GimbalState:
    """Snapshot of gimbal state for logging / visualization."""
    angles_deg: np.ndarray          # (N, 2) current angles in degrees
    rates_deg_s: np.ndarray         # (N, 2) current angular rates in deg/s
    commands_deg: np.ndarray        # (N, 2) commanded angles in degrees
    at_limit: np.ndarray            # (N, 2) bool — at range limit
    # Enhanced fields
    temperatures_C: np.ndarray      # (N,) per-gimbal temperature
    slew_derate_factor: np.ndarray  # (N,) 0..1 thermal derate on slew rate
    cardan_coupling: np.ndarray     # (N,) gimbal lock proximity 0..1 (1=lock)
    friction_held: np.ndarray       # (N, 2) bool — axis held by static friction


class GimbalModel:
    """Enhanced Cardan gimbal dynamics with piezo micro-stepping and thermal model.

    Each gimbal axis is modeled as:
        error = cmd - angle
        if |error| < friction_deadband: rate = 0  (static friction hold)
        else: desired_rate = error / tau
              rate = clip(desired_rate, -omega_max * derate, +omega_max * derate)
              delta = rate * dt
              delta = quantize(delta, step_resolution)   (piezo stepping)
        angle = clip(angle + delta, -range, +range)

    Cardan coupling:
        The cross-gimbal geometry means the effective yaw range shrinks as
        |pitch| increases:  yaw_effective_range = range * cos(pitch).
        At |pitch| = 90 deg the yaw and pitch axes align (gimbal lock).
        The coupling metric = 1 - cos(pitch) approaches 1 near lock.

    Thermal:
        Each gimbal mechanism has a lumped thermal node that heats from
        actuator power dissipation and orbital solar flux, and cools via
        radiation.  Slew rate derates linearly outside the nominal temp band.

    Heritage reference:
        NASA Rotary Tilting Gimbal (MFS-TOPS-74), US Patent 10,351,265.
        - Encoded piezoelectric motors, 360 deg rotation + 12 deg tilt
        - 0.02 deg resolution, ~420 g total, 0.5 kg payload capacity
        - 6-part gimbal assembly, flight-qualified vibration testing
        - Operating range 0-50 C (NASA spec; Arch Angel extends to -40/+80 C)
        The OmniWing gimbal adapts this heritage to a 2-DOF cross-gimbal
        (Cardan) configuration with +/-18 deg per axis for thrust vectoring,
        versus the RTG's 360 deg rotation + 12 deg tilt for CubeSat steering.

    Parameters
    ----------
    config : dict
        Gimbal parameters (see _DEFAULTS for keys).
    n_gimbals : int
        Number of 2-DOF gimbal units.
    """

    def __init__(self, config: dict | None = None, n_gimbals: int = 4) -> None:
        cfg = dict(_DEFAULTS)
        if config:
            cfg.update(config)

        self.n: int = n_gimbals
        self.range_rad: float = np.radians(float(cfg["gimbal_range_deg"]))
        self.omega_max: float = np.radians(float(cfg["gimbal_slew_rate_deg_s"]))
        self.tau: float = float(cfg["gimbal_time_constant_s"])

        if self.tau <= 0:
            raise ValueError(f"gimbal_time_constant_s must be > 0, got {self.tau}")
        if self.range_rad <= 0:
            raise ValueError("gimbal_range_deg must be > 0")

        # Piezo parameters
        self._step_res: float = np.radians(float(cfg["piezo_step_resolution_deg"]))
        self._deadband: float = np.radians(float(cfg["friction_deadband_deg"]))

        # Thermal parameters
        self._thermal_on: bool = bool(cfg["thermal_enabled"])
        self._T_nom: float = float(cfg["temp_nominal_C"])
        self._T_cold_derate: float = float(cfg["temp_derate_start_cold_C"])
        self._T_hot_derate: float = float(cfg["temp_derate_start_hot_C"])
        self._T_min: float = float(cfg["temp_min_operating_C"])
        self._T_max: float = float(cfg["temp_max_operating_C"])
        self._C_th: float = float(cfg["thermal_mass_J_per_K"])
        self._P_slew: float = float(cfg["power_dissipation_slew_W"])
        self._k_rad: float = float(cfg["radiative_cooling_W_per_K"])
        self._T_orbit: float = float(cfg["orbit_period_s"])
        self._eclipse_frac: float = float(cfg["eclipse_fraction"])
        self._Q_sun: float = float(cfg["sunlit_flux_W"])

        # State: (n_gimbals, 2) arrays — columns are [pitch, yaw]
        self._angles: np.ndarray = np.zeros((n_gimbals, 2))
        self._rates: np.ndarray = np.zeros((n_gimbals, 2))
        self._commands: np.ndarray = np.zeros((n_gimbals, 2))

        # Thermal state: (n_gimbals,) temperatures in Celsius
        self._temps: np.ndarray = np.full(n_gimbals, self._T_nom)

        # Friction hold tracking
        self._friction_held: np.ndarray = np.zeros((n_gimbals, 2), dtype=bool)

        # Cumulative mission time (for orbital thermal cycling)
        self._mission_t: float = 0.0

        log.info(
            "GimbalModel: %d units, range=+/-%.1f deg, omega_max=%.1f deg/s, "
            "tau=%.3f s, piezo_step=%.3f deg, deadband=%.3f deg, thermal=%s",
            n_gimbals,
            np.degrees(self.range_rad),
            np.degrees(self.omega_max),
            self.tau,
            np.degrees(self._step_res),
            np.degrees(self._deadband),
            "ON" if self._thermal_on else "OFF",
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def angles_rad(self) -> np.ndarray:
        """Current gimbal angles in radians, shape (N, 2)."""
        return self._angles.copy()

    @property
    def angles_deg(self) -> np.ndarray:
        """Current gimbal angles in degrees, shape (N, 2)."""
        return np.degrees(self._angles)

    @property
    def rates_rad_s(self) -> np.ndarray:
        """Current angular rates in rad/s, shape (N, 2)."""
        return self._rates.copy()

    @property
    def temperatures_C(self) -> np.ndarray:
        """Per-gimbal temperature in Celsius, shape (N,)."""
        return self._temps.copy()

    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------

    def set_commands(self, commands_deg: np.ndarray) -> None:
        """Set commanded gimbal angles (degrees)."""
        cmd = np.asarray(commands_deg, dtype=float)
        if cmd.shape != (self.n, 2):
            raise ValueError(
                f"commands_deg must be shape ({self.n}, 2), got {cmd.shape}"
            )
        cmd_rad = np.radians(cmd)
        self._commands = np.clip(cmd_rad, -self.range_rad, self.range_rad)

    def set_commands_rad(self, commands_rad: np.ndarray) -> None:
        """Set commanded gimbal angles (radians)."""
        cmd = np.asarray(commands_rad, dtype=float)
        if cmd.shape != (self.n, 2):
            raise ValueError(
                f"commands_rad must be shape ({self.n}, 2), got {cmd.shape}"
            )
        self._commands = np.clip(cmd, -self.range_rad, self.range_rad)

    # ------------------------------------------------------------------
    # Integration
    # ------------------------------------------------------------------

    def step(self, dt: float) -> None:
        """Advance gimbal state by dt seconds.

        Applies Cardan coupling, piezo micro-stepping, friction deadband,
        thermal derating, and rate/angle clamping.
        """
        # --- Cardan coupling: reduce effective yaw range with pitch ---
        for i in range(self.n):
            pitch = self._angles[i, 0]
            yaw_eff_range = self.range_rad * np.cos(pitch)
            self._commands[i, 1] = np.clip(
                self._commands[i, 1], -yaw_eff_range, yaw_eff_range
            )

        # --- Thermal derate factor per gimbal ---
        derate = self._compute_thermal_derate()

        # --- Per-axis dynamics ---
        error = self._commands - self._angles
        self._friction_held[:] = False

        for i in range(self.n):
            for ax in range(2):
                err = error[i, ax]

                # Static friction deadband
                if abs(err) < self._deadband:
                    self._rates[i, ax] = 0.0
                    self._friction_held[i, ax] = True
                    continue

                # First-order lag with rate limiting and thermal derate
                desired_rate = err / self.tau
                omega_lim = self.omega_max * derate[i]
                rate = np.clip(desired_rate, -omega_lim, omega_lim)

                # Piezo micro-step quantization
                raw_delta = rate * dt
                if self._step_res > 0 and abs(raw_delta) > 1e-12:
                    n_steps = round(raw_delta / self._step_res)
                    quantized_delta = n_steps * self._step_res
                else:
                    quantized_delta = raw_delta

                # Apply
                self._angles[i, ax] += quantized_delta
                self._rates[i, ax] = quantized_delta / dt if dt > 0 else 0.0

        # Angle clamping (hard stops)
        self._angles = np.clip(self._angles, -self.range_rad, self.range_rad)

        # --- Thermal state update ---
        if self._thermal_on:
            self._step_thermal(dt)

        self._mission_t += dt

    def reset(self) -> None:
        """Reset all gimbals to zero (home position)."""
        self._angles[:] = 0.0
        self._rates[:] = 0.0
        self._commands[:] = 0.0
        self._temps[:] = self._T_nom
        self._friction_held[:] = False
        self._mission_t = 0.0

    # ------------------------------------------------------------------
    # Thermal model
    # ------------------------------------------------------------------

    def _step_thermal(self, dt: float) -> None:
        """Lumped thermal node integration for each gimbal mechanism.

        dT/dt = (Q_actuator + Q_solar(t) - Q_radiation) / C_thermal

        Q_actuator = P_slew * (rate / omega_max)   (proportional to effort)
        Q_solar    = Q_sun during sunlit phase, 0 during eclipse
        Q_radiation = k_rad * (T - T_space),  T_space ~ -270 C (linearised)
        """
        T_space = -270.0  # deep space effective radiative sink

        # Solar flux — orbital cycling
        orbit_phase = (self._mission_t % self._T_orbit) / self._T_orbit
        in_sunlight = orbit_phase > self._eclipse_frac
        Q_solar = self._Q_sun if in_sunlight else 0.0

        for i in range(self.n):
            # Actuator dissipation proportional to slew effort
            effort = np.linalg.norm(self._rates[i]) / max(self.omega_max, 1e-12)
            effort = min(effort, 1.0)
            Q_actuator = self._P_slew * effort

            # Radiative cooling
            Q_rad = self._k_rad * (self._temps[i] - T_space)

            # Energy balance
            dT = (Q_actuator + Q_solar - Q_rad) / self._C_th * dt
            self._temps[i] += dT

            # Hard limits (mechanism shuts down outside operating range)
            self._temps[i] = np.clip(self._temps[i], self._T_min - 10, self._T_max + 10)

    def _compute_thermal_derate(self) -> np.ndarray:
        """Compute slew rate derate factor [0..1] per gimbal from temperature.

        Full rate in [T_cold_derate .. T_hot_derate].
        Linear ramp to 0 outside that band toward T_min / T_max.
        """
        if not self._thermal_on:
            return np.ones(self.n)

        derate = np.ones(self.n)
        for i in range(self.n):
            T = self._temps[i]
            if T < self._T_cold_derate:
                # Linear derate: 1.0 at T_cold_derate, 0.0 at T_min
                span = self._T_cold_derate - self._T_min
                if span > 0:
                    derate[i] = max(0.0, (T - self._T_min) / span)
                else:
                    derate[i] = 0.0
            elif T > self._T_hot_derate:
                # Linear derate: 1.0 at T_hot_derate, 0.0 at T_max
                span = self._T_max - self._T_hot_derate
                if span > 0:
                    derate[i] = max(0.0, (self._T_max - T) / span)
                else:
                    derate[i] = 0.0
        return derate

    # ------------------------------------------------------------------
    # Cardan coupling metrics
    # ------------------------------------------------------------------

    def cardan_lock_proximity(self) -> np.ndarray:
        """Gimbal lock proximity metric per gimbal, shape (N,).

        For a Cardan (cross-gimbal) joint, gimbal lock occurs when the
        pitch axis rotates 90 deg — the yaw axis aligns with the outer
        frame axis, losing one DOF.

        Metric = 1 - cos(pitch).  0 = no coupling, 1 = full lock.
        At the Arch Angel's +/-18 deg range, max value is ~0.049 (safe).
        """
        return 1.0 - np.cos(self._angles[:, 0])

    def effective_yaw_range_deg(self) -> np.ndarray:
        """Effective yaw range per gimbal after Cardan coupling, shape (N,).

        yaw_range_effective = range * cos(pitch)
        """
        return np.degrees(self.range_rad * np.cos(self._angles[:, 0]))

    # ------------------------------------------------------------------
    # Snapshot for logging
    # ------------------------------------------------------------------

    def get_state(self) -> GimbalState:
        """Return a snapshot of the current gimbal state."""
        return GimbalState(
            angles_deg=np.degrees(self._angles.copy()),
            rates_deg_s=np.degrees(self._rates.copy()),
            commands_deg=np.degrees(self._commands.copy()),
            at_limit=np.abs(self._angles) >= (self.range_rad - 1e-6),
            temperatures_C=self._temps.copy(),
            slew_derate_factor=self._compute_thermal_derate(),
            cardan_coupling=self.cardan_lock_proximity(),
            friction_held=self._friction_held.copy(),
        )

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def time_to_reach(self, target_deg: float) -> float:
        """Worst-case time (seconds) to slew from current angle to target."""
        max_error = np.radians(target_deg) + self.range_rad
        return float(max_error / self.omega_max)

    def condition_metric(self, B: np.ndarray) -> float:
        """Singularity proximity metric: sigma_min / sigma_max of B."""
        sv = np.linalg.svd(B, compute_uv=False)
        if sv[0] < 1e-12:
            return 0.0
        return float(sv[-1] / sv[0])
