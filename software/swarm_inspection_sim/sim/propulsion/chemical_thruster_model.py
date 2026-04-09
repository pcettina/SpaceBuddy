"""Chemical thruster performance model.

Uses NASA CEA via rocketcea for bipropellant / monopropellant thrusters when
available.  Falls back to an isentropic analytical model for cold-gas thrusters
(no rocketcea dependency) and to a constant-Isp model when rocketcea is not
installed.

Supported thruster_type values
-------------------------------
  bipropellant   – oxidizer + fuel at a specified O/F ratio
  monopropellant – single catalytically decomposed propellant (e.g. N2H4)
  cold_gas       – inert pressurised gas (N2, He, CO2, Ar, R134a)

Usage example
-------------
    cfg = {
        "thruster_type": "cold_gas",
        "fuel": "N2",
        "chamber_pressure_bar": 100.0,
        "expansion_ratio": 50.0,
        "propellant_mass_kg": 0.2,
    }
    model = ChemicalThrusterModel(cfg)
    perf = model.compute_performance()
    print(perf["Isp_vac_s"])          # ~90 s for N2 cold gas
    thrust = model.thrust_from_mdot(0.01)   # N
    dv = model.delta_v(dry_mass_kg=20.0)    # m/s
"""

import logging
from typing import Optional

import numpy as np
from scipy.optimize import brentq

log = logging.getLogger(__name__)

# Physical constants
G0 = 9.80665          # m/s²  standard gravity
R_U = 8.31446         # J/(mol·K)  universal gas constant

# Unit conversions (rocketcea uses US customary internally)
BAR_TO_PSIA = 14.5038
FPS_TO_MPS = 0.3048
RANKINE_TO_K = 5.0 / 9.0

# Thermodynamic properties of common cold-gas propellants
_COLD_GAS_PROPS: dict[str, dict] = {
    "N2":    {"M": 0.028014, "gamma": 1.400},
    "He":    {"M": 0.004003, "gamma": 1.667},
    "CO2":   {"M": 0.044010, "gamma": 1.289},
    "Ar":    {"M": 0.039948, "gamma": 1.670},
    "R134a": {"M": 0.102040, "gamma": 1.137},
}

SUPPORTED_COLD_GAS = tuple(_COLD_GAS_PROPS.keys())
REQUIRED_KEYS = frozenset(
    ["thruster_type", "chamber_pressure_bar", "expansion_ratio", "propellant_mass_kg"]
)


class ChemicalThrusterModel:
    """Chemical / cold-gas thruster performance calculator.

    Parameters
    ----------
    config : dict
        Must contain:
          thruster_type          str   'bipropellant' | 'monopropellant' | 'cold_gas'
          chamber_pressure_bar   float Pc (bar)
          expansion_ratio        float Ae/At (≥ 1)
          propellant_mass_kg     float total usable propellant mass (kg)

        Type-specific:
          fuel        str   CEA fuel name ('RP-1', 'MMH', 'N2H4') or cold-gas gas
                            ('N2', 'He', 'CO2', 'Ar', 'R134a')
          oxidizer    str   CEA oxidizer name, bipropellant only ('LOX', 'N2O4')
          mixture_ratio float O/F mass ratio, bipropellant only (default 1.0)

        Optional:
          ambient_pressure_bar    float Pa (bar); default 0.0 (vacuum)
          cold_gas_temperature_K  float T0 (K) for cold-gas; default 293.15
          isp_fallback_s          float constant Isp used when rocketcea absent
    """

    def __init__(self, config: dict) -> None:
        missing = REQUIRED_KEYS - set(config)
        if missing:
            raise KeyError(f"ChemicalThrusterModel config missing keys: {missing}")

        self.cfg = config
        self.thruster_type: str = config["thruster_type"]
        self.Pc_bar: float = float(config["chamber_pressure_bar"])
        self.epsilon: float = float(config["expansion_ratio"])
        self.Pa_bar: float = float(config.get("ambient_pressure_bar", 0.0))
        self.propellant_mass_kg: float = float(config["propellant_mass_kg"])
        self.mr: float = float(config.get("mixture_ratio", 1.0))

        _valid_types = ("bipropellant", "monopropellant", "cold_gas")
        if self.thruster_type not in _valid_types:
            raise ValueError(
                f"thruster_type must be one of {_valid_types!r}, "
                f"got {self.thruster_type!r}"
            )

        if self.thruster_type == "cold_gas":
            fuel = config.get("fuel", config.get("propellant", "N2"))
            if fuel not in _COLD_GAS_PROPS:
                raise ValueError(
                    f"Cold-gas propellant {fuel!r} not supported. "
                    f"Supported: {SUPPORTED_COLD_GAS}"
                )

        if self.epsilon < 1.0:
            raise ValueError(f"expansion_ratio must be ≥ 1.0, got {self.epsilon}")

        self._cea_available: bool = self._probe_rocketcea()
        self._cache: dict = {}

        log.info(
            "ChemicalThrusterModel ready: type=%s  Pc=%.2f bar  ε=%.1f  "
            "rocketcea=%s",
            self.thruster_type,
            self.Pc_bar,
            self.epsilon,
            "available" if self._cea_available else "not available (fallback active)",
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute_performance(
        self,
        Pc_bar: Optional[float] = None,
        epsilon: Optional[float] = None,
        mr: Optional[float] = None,
    ) -> dict:
        """Compute thruster performance at the given operating point.

        Uses design-point values from config for any argument left as None.

        Returns
        -------
        dict with keys:
          Isp_vac_s    float  vacuum specific impulse (s)
          Isp_s        float  ambient specific impulse (s)
          cstar_m_s    float  characteristic velocity c* (m/s)
          Cf_vac       float  vacuum thrust coefficient
          Cf           float  ambient thrust coefficient
          T_chamber_K  float  stagnation / adiabatic flame temperature (K)
          gamma        float  ratio of specific heats at throat
          M_mol        float  mean molecular weight at throat (kg/mol)
        """
        Pc = float(Pc_bar) if Pc_bar is not None else self.Pc_bar
        eps = float(epsilon) if epsilon is not None else self.epsilon
        mr_ = float(mr) if mr is not None else self.mr

        cache_key = (round(Pc, 8), round(eps, 8), round(mr_, 8))
        if cache_key in self._cache:
            return dict(self._cache[cache_key])

        if self.thruster_type == "cold_gas":
            perf = self._cold_gas_performance(Pc, eps)
        elif self._cea_available:
            perf = self._cea_performance(Pc, eps, mr_)
        else:
            perf = self._fallback_performance()

        self._cache[cache_key] = perf
        log.debug(
            "Computed: Pc=%.2f bar  ε=%.1f  Isp_vac=%.1f s  T_c=%.0f K",
            Pc, eps, perf["Isp_vac_s"],
            perf.get("T_chamber_K") or float("nan"),
        )
        return dict(perf)

    def thrust_from_mdot(self, mdot_kg_s: float) -> float:
        """Vacuum thrust from mass flow rate.

        F = Isp_vac · g0 · ṁ  (N)
        """
        perf = self.compute_performance()
        return perf["Isp_vac_s"] * G0 * mdot_kg_s

    def mdot_from_thrust(self, thrust_N: float) -> float:
        """Mass flow rate required to produce a given vacuum thrust.

        ṁ = F / (Isp_vac · g0)  (kg/s)
        """
        perf = self.compute_performance()
        Isp = perf["Isp_vac_s"]
        if Isp <= 0.0:
            raise ValueError(
                f"Isp_vac_s = {Isp} ≤ 0; cannot invert thrust equation."
            )
        return thrust_N / (Isp * G0)

    def delta_v(self, dry_mass_kg: float) -> float:
        """Total achievable Δv via Tsiolkovsky rocket equation (m/s).

        Δv = Isp_vac · g0 · ln(m_wet / m_dry)
        """
        perf = self.compute_performance()
        wet_mass = dry_mass_kg + self.propellant_mass_kg
        if wet_mass <= dry_mass_kg:
            return 0.0
        return perf["Isp_vac_s"] * G0 * np.log(wet_mass / dry_mass_kg)

    # ------------------------------------------------------------------
    # Internal: rocketcea (bipropellant / monopropellant)
    # ------------------------------------------------------------------

    @staticmethod
    def _probe_rocketcea() -> bool:
        try:
            import rocketcea  # noqa: F401
            return True
        except ImportError:
            log.warning(
                "rocketcea is not installed.  "
                "pip install rocketcea  — using isp_fallback_s for "
                "non-cold-gas thrusters."
            )
            return False

    def _cea_performance(self, Pc_bar: float, epsilon: float, mr: float) -> dict:
        """Query NASA CEA through rocketcea."""
        from rocketcea.cea_obj import CEA_Obj  # type: ignore[import]

        Pc_psia = Pc_bar * BAR_TO_PSIA

        if self.thruster_type == "bipropellant":
            obj = CEA_Obj(
                oxName=self.cfg["oxidizer"],
                fuelName=self.cfg["fuel"],
            )
            Isp_vac, cstar_fps, Tc_R = obj.get_IvacCstrTc(
                Pc=Pc_psia, MR=mr, eps=epsilon
            )
            MolWt_g, gamma = obj.get_Chamber_MolWt_gamma(
                Pc=Pc_psia, MR=mr, eps=epsilon
            )
        else:
            # monopropellant: no oxidizer, MR ignored by CEA
            propellant = self.cfg.get("fuel", self.cfg.get("propellant"))
            obj = CEA_Obj(propName=propellant)
            Isp_vac, cstar_fps, Tc_R = obj.get_IvacCstrTc(
                Pc=Pc_psia, MR=1.0, eps=epsilon
            )
            MolWt_g, gamma = obj.get_Chamber_MolWt_gamma(
                Pc=Pc_psia, MR=1.0, eps=epsilon
            )

        cstar_m_s = float(cstar_fps) * FPS_TO_MPS
        Tc_K = float(Tc_R) * RANKINE_TO_K
        M_mol = float(MolWt_g) / 1000.0  # g/mol → kg/mol

        # Cf derived from definition: Isp_vac = Cf_vac · c* / g0
        Isp_vac_f = float(Isp_vac)
        Cf_vac_f = Isp_vac_f * G0 / cstar_m_s

        # Ambient correction: ΔCf = (Pa / Pc) · ε
        Cf_amb = Cf_vac_f - (self.Pa_bar / Pc_bar) * epsilon
        Isp_amb = Isp_vac_f - (self.Pa_bar / Pc_bar) * epsilon * cstar_m_s / G0

        return {
            "Isp_vac_s": Isp_vac_f,
            "Isp_s": Isp_amb,
            "cstar_m_s": cstar_m_s,
            "Cf_vac": Cf_vac_f,
            "Cf": Cf_amb,
            "T_chamber_K": Tc_K,
            "gamma": float(gamma),
            "M_mol": M_mol,
        }

    # ------------------------------------------------------------------
    # Internal: analytical cold-gas (isentropic)
    # ------------------------------------------------------------------

    def _cold_gas_performance(self, Pc_bar: float, epsilon: float) -> dict:
        """Isentropic performance for cold (non-reacting) gas propellants."""
        fuel = self.cfg.get("fuel", self.cfg.get("propellant", "N2"))
        props = _COLD_GAS_PROPS[fuel]
        g: float = props["gamma"]
        M: float = props["M"]       # kg/mol
        R_spec = R_U / M            # J/(kg·K)
        T0 = float(self.cfg.get("cold_gas_temperature_K", 293.15))

        # Throat parameter Γ (Vandenkerckhove function)
        Gamma = np.sqrt(g) * (2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0)))

        # Characteristic velocity  c* = √(γ R T₀) / Γ
        cstar = np.sqrt(g * R_spec * T0) / Gamma

        # Supersonic exit Mach number for the given area ratio
        M_e = _supersonic_mach(g, epsilon)

        # Isentropic exit pressure
        Pe_Pc = (1.0 + (g - 1.0) / 2.0 * M_e ** 2.0) ** (-(g / (g - 1.0)))
        Pe_bar = Pe_Pc * Pc_bar

        Cf_vac = _thrust_coefficient(g, Pc_bar, Pe_bar, 0.0, epsilon)
        Cf_amb = _thrust_coefficient(g, Pc_bar, Pe_bar, self.Pa_bar, epsilon)

        return {
            "Isp_vac_s": float(Cf_vac * cstar / G0),
            "Isp_s": float(Cf_amb * cstar / G0),
            "cstar_m_s": float(cstar),
            "Cf_vac": float(Cf_vac),
            "Cf": float(Cf_amb),
            "T_chamber_K": float(T0),
            "gamma": float(g),
            "M_mol": float(M),
        }

    # ------------------------------------------------------------------
    # Internal: constant-Isp fallback (no rocketcea)
    # ------------------------------------------------------------------

    def _fallback_performance(self) -> dict:
        Isp_vac = float(self.cfg.get("isp_fallback_s", 220.0))
        log.warning(
            "rocketcea unavailable — using isp_fallback_s = %.1f s.  "
            "Install rocketcea for accurate results.",
            Isp_vac,
        )
        # Estimate c* assuming a representative Cf ≈ 1.80
        Cf_vac = 1.80
        cstar = Isp_vac * G0 / Cf_vac
        Cf_amb = Cf_vac - (self.Pa_bar / self.Pc_bar) * self.epsilon
        Isp_amb = Isp_vac - (self.Pa_bar / self.Pc_bar) * self.epsilon * cstar / G0
        return {
            "Isp_vac_s": Isp_vac,
            "Isp_s": Isp_amb,
            "cstar_m_s": cstar,
            "Cf_vac": Cf_vac,
            "Cf": Cf_amb,
            "T_chamber_K": float("nan"),
            "gamma": float("nan"),
            "M_mol": float("nan"),
        }


# ------------------------------------------------------------------
# Module-level helpers (pure functions, reusable)
# ------------------------------------------------------------------

def _supersonic_mach(gamma: float, epsilon: float) -> float:
    """Supersonic exit Mach number for the given isentropic area ratio Ae/At.

    Solves the implicit relation:
      Ae/At = (1/M) · [(2/(γ+1)) · (1 + (γ-1)/2 · M²)]^((γ+1)/(2(γ-1)))

    Parameters
    ----------
    gamma   : float  ratio of specific heats
    epsilon : float  area ratio Ae/At (must be ≥ 1)

    Returns
    -------
    M_e : float  supersonic exit Mach number (≥ 1)
    """
    if epsilon <= 1.0:
        return 1.0  # choked / no divergence

    exp = (gamma + 1.0) / (2.0 * (gamma - 1.0))

    def residual(M: float) -> float:
        ar = (1.0 / M) * ((2.0 / (gamma + 1.0)) * (1.0 + (gamma - 1.0) / 2.0 * M ** 2.0)) ** exp
        return ar - epsilon

    return float(brentq(residual, 1.0001, 500.0, xtol=1e-10, rtol=1e-8))


def _thrust_coefficient(
    gamma: float,
    Pc_bar: float,
    Pe_bar: float,
    Pa_bar: float,
    epsilon: float,
) -> float:
    """Isentropic thrust coefficient.

    Cf = Γ · √(2γ/(γ-1) · (1 - (Pe/Pc)^((γ-1)/γ))) + (Pe - Pa)/Pc · ε
    """
    g = gamma
    gm1 = g - 1.0
    Gamma = np.sqrt(g) * (2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * gm1))
    Pe_Pc = Pe_bar / Pc_bar
    momentum = Gamma * np.sqrt(2.0 * g / gm1 * (1.0 - Pe_Pc ** (gm1 / g)))
    pressure = (Pe_bar - Pa_bar) / Pc_bar * epsilon
    return float(momentum + pressure)
