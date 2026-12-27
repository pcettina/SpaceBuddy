"""Lumped thermal node shared by the gimbal mechanism models.

The mechanism is one temperature with four heat flows:

    C dT/dt = Q_motor + Q_sun(t) - Q_radiated(T) - G_mount (T - T_mount)

    Q_radiated = k / (4 T0^3) * (T_abs^4 - T_space^4)

``k`` is the radiative loss coefficient linearised about T0 (W/K), which is how
the config states it.  It describes the *slope* of the loss, so multiplying it
by the full 290 K drop to deep space overstates the loss about four times.

All temperatures at the interface are in Celsius.
"""

import math

import numpy as np

_KELVIN = 273.15
_T_SPACE_K = 2.7

# Aluminium-like mechanism: 0.42 kg (NASA MFS-TOPS-74) x ~900 J/(kg K).
THERMAL_DEFAULTS = {
    "temp_nominal_C": 20.0,              # initial temperature; also T0 for k
    "thermal_mass_J_per_K": 380.0,
    "radiative_cooling_W_per_K": 0.05,   # dQ/dT at temp_nominal_C
    "mount_conductance_W_per_K": 0.1,    # assumed; 0 = thermally isolated
    "mount_temp_C": 20.0,                # assumed host structure temperature
    "sunlit_flux_W": 1.5,                # absorbed solar heat on the mechanism
    "orbit_period_s": 5400.0,
    "eclipse_fraction": 0.35,            # orbit starts in eclipse
}


class ThermalNode:
    """One or more independent lumped nodes with orbital solar cycling."""

    def __init__(self, config: dict | None = None, n: int = 1) -> None:
        cfg = {**THERMAL_DEFAULTS, **(config or {})}
        self._T_init = float(cfg["temp_nominal_C"])
        self._C = float(cfg["thermal_mass_J_per_K"])
        self._k = float(cfg["radiative_cooling_W_per_K"])
        self._G = float(cfg["mount_conductance_W_per_K"])
        self._T_mount = float(cfg["mount_temp_C"])
        self._Q_sun = float(cfg["sunlit_flux_W"])
        self._period = float(cfg["orbit_period_s"])
        self._eclipse = float(cfg["eclipse_fraction"])
        if self._C <= 0:
            raise ValueError("thermal_mass_J_per_K must be > 0")
        if self._period <= 0:
            raise ValueError("orbit_period_s must be > 0")

        self._sigma_ea = self._k / (4.0 * (self._T_init + _KELVIN) ** 3)
        # Longest explicit step that stays accurate (C / total conductance / 20)
        slope = self._k + self._G
        self._dt_max = self._C / slope / 20.0 if slope > 0 else math.inf

        self.temps_C = np.full(n, self._T_init)
        self.time_s = 0.0

    def reset(self) -> None:
        self.temps_C[:] = self._T_init
        self.time_s = 0.0

    def in_sunlight(self) -> bool:
        return (self.time_s % self._period) / self._period >= self._eclipse

    def radiated_W(self, temps_C: np.ndarray) -> np.ndarray:
        """Heat radiated to deep space at the given temperature(s)."""
        T = np.asarray(temps_C, dtype=float) + _KELVIN
        return self._sigma_ea * (T**4 - _T_SPACE_K**4)

    def step(self, Q_motor_W: np.ndarray | float, dt: float) -> None:
        """Advance by dt with constant motor heat."""
        n_sub = max(1, math.ceil(dt / self._dt_max))
        h = dt / n_sub
        for _ in range(n_sub):
            Q = (
                Q_motor_W
                + (self._Q_sun if self.in_sunlight() else 0.0)
                - self.radiated_W(self.temps_C)
                - self._G * (self.temps_C - self._T_mount)
            )
            self.temps_C += Q / self._C * h
            self.time_s += h


def derate_factor(
    T: float, T_min: float, T_cold: float, T_hot: float, T_max: float
) -> float:
    """1 inside [T_cold, T_hot], falling linearly to 0 at T_min and T_max."""
    if T < T_cold:
        return max(0.0, (T - T_min) / (T_cold - T_min)) if T_cold > T_min else 0.0
    if T > T_hot:
        return max(0.0, (T_max - T) / (T_max - T_hot)) if T_max > T_hot else 0.0
    return 1.0
