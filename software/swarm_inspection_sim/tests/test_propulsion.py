"""Tests for ChemicalThrusterModel.

All tests run without rocketcea installed.  CEA-specific tests are marked with
pytest.importorskip so they are automatically skipped when rocketcea is absent.
"""

import importlib.util
import math
import pytest
import numpy as np

_ROCKETCEA_AVAILABLE = importlib.util.find_spec("rocketcea") is not None

from swarm_inspection_sim.sim.propulsion.chemical_thruster_model import (
    ChemicalThrusterModel,
    _supersonic_mach,
    _thrust_coefficient,
    G0,
)

# ---------------------------------------------------------------------------
# Shared configs
# ---------------------------------------------------------------------------

N2_CFG = {
    "thruster_type": "cold_gas",
    "fuel": "N2",
    "chamber_pressure_bar": 100.0,
    "expansion_ratio": 50.0,
    "propellant_mass_kg": 0.2,
}

HE_CFG = {
    "thruster_type": "cold_gas",
    "fuel": "He",
    "chamber_pressure_bar": 100.0,
    "expansion_ratio": 50.0,
    "propellant_mass_kg": 0.2,
}

FALLBACK_CFG = {
    "thruster_type": "bipropellant",
    "fuel": "MMH",
    "oxidizer": "N2O4",
    "mixture_ratio": 1.65,
    "chamber_pressure_bar": 10.0,
    "expansion_ratio": 100.0,
    "propellant_mass_kg": 1.0,
    "isp_fallback_s": 315.0,
}


# ---------------------------------------------------------------------------
# Instantiation / validation
# ---------------------------------------------------------------------------

class TestInstantiation:
    def test_cold_gas_creates_without_error(self):
        ChemicalThrusterModel(N2_CFG)

    def test_missing_required_key_raises(self):
        bad = {k: v for k, v in N2_CFG.items() if k != "expansion_ratio"}
        with pytest.raises(KeyError):
            ChemicalThrusterModel(bad)

    def test_unknown_thruster_type_raises(self):
        cfg = {**N2_CFG, "thruster_type": "nuclear"}
        with pytest.raises(ValueError):
            ChemicalThrusterModel(cfg)

    def test_unknown_cold_gas_raises(self):
        cfg = {**N2_CFG, "fuel": "Unobtainium"}
        with pytest.raises(ValueError):
            ChemicalThrusterModel(cfg)

    def test_expansion_ratio_lt_one_raises(self):
        cfg = {**N2_CFG, "expansion_ratio": 0.5}
        with pytest.raises(ValueError):
            ChemicalThrusterModel(cfg)


# ---------------------------------------------------------------------------
# compute_performance — output dict structure
# ---------------------------------------------------------------------------

EXPECTED_KEYS = {
    "Isp_vac_s", "Isp_s", "cstar_m_s",
    "Cf_vac", "Cf", "T_chamber_K", "gamma", "M_mol",
}

class TestPerformanceKeys:
    def test_cold_gas_returns_all_keys(self):
        model = ChemicalThrusterModel(N2_CFG)
        perf = model.compute_performance()
        assert EXPECTED_KEYS.issubset(perf.keys())

    def test_fallback_returns_all_keys(self):
        model = ChemicalThrusterModel(FALLBACK_CFG)
        # Patch so rocketcea is reported as unavailable
        model._cea_available = False
        perf = model._fallback_performance()
        assert EXPECTED_KEYS.issubset(perf.keys())


# ---------------------------------------------------------------------------
# Cold-gas analytical model correctness
# ---------------------------------------------------------------------------

class TestColdGas:
    def test_n2_isp_vac_in_expected_range(self):
        """N2 cold gas at 100 bar, ε=50 should give Isp_vac ≈ 80–110 s."""
        model = ChemicalThrusterModel(N2_CFG)
        perf = model.compute_performance()
        assert 60.0 < perf["Isp_vac_s"] < 120.0

    def test_he_isp_higher_than_n2(self):
        """He has lower M → higher c* → higher Isp."""
        n2 = ChemicalThrusterModel(N2_CFG).compute_performance()
        he = ChemicalThrusterModel(HE_CFG).compute_performance()
        assert he["Isp_vac_s"] > n2["Isp_vac_s"]

    def test_he_isp_vac_in_expected_range(self):
        """He cold gas at 100 bar, ε=50 should give Isp_vac ≈ 180–270 s."""
        model = ChemicalThrusterModel(HE_CFG)
        perf = model.compute_performance()
        assert 180.0 < perf["Isp_vac_s"] < 270.0

    def test_gamma_matches_propellant_table(self):
        model = ChemicalThrusterModel(N2_CFG)
        perf = model.compute_performance()
        assert pytest.approx(perf["gamma"], rel=1e-6) == 1.400

    def test_M_mol_matches_propellant_table(self):
        model = ChemicalThrusterModel(N2_CFG)
        perf = model.compute_performance()
        assert pytest.approx(perf["M_mol"], rel=1e-4) == 0.028014

    def test_T_chamber_equals_tank_temperature(self):
        """Cold gas: no combustion, T_chamber = stagnation temp."""
        cfg = {**N2_CFG, "cold_gas_temperature_K": 300.0}
        model = ChemicalThrusterModel(cfg)
        perf = model.compute_performance()
        assert pytest.approx(perf["T_chamber_K"]) == 300.0

    def test_vacuum_isp_exceeds_ambient(self):
        """In atmospheric operation (Pa > 0) Isp must be lower than vacuum."""
        cfg = {**N2_CFG, "ambient_pressure_bar": 1.013}
        model = ChemicalThrusterModel(cfg)
        perf = model.compute_performance()
        assert perf["Isp_vac_s"] > perf["Isp_s"]

    def test_vacuum_cf_exceeds_ambient_cf(self):
        cfg = {**N2_CFG, "ambient_pressure_bar": 1.013}
        model = ChemicalThrusterModel(cfg)
        perf = model.compute_performance()
        assert perf["Cf_vac"] > perf["Cf"]

    def test_cstar_positive(self):
        model = ChemicalThrusterModel(N2_CFG)
        perf = model.compute_performance()
        assert perf["cstar_m_s"] > 0.0

    def test_cf_vac_positive(self):
        model = ChemicalThrusterModel(N2_CFG)
        perf = model.compute_performance()
        assert perf["Cf_vac"] > 0.0

    def test_epsilon_one_gives_lower_isp_than_expanded(self):
        """No divergent section (ε=1) should give less thrust than ε=50."""
        cfg_1 = {**N2_CFG, "expansion_ratio": 1.0}
        cfg_50 = N2_CFG
        isp_1 = ChemicalThrusterModel(cfg_1).compute_performance()["Isp_vac_s"]
        isp_50 = ChemicalThrusterModel(cfg_50).compute_performance()["Isp_vac_s"]
        assert isp_50 > isp_1

    def test_all_cold_gas_propellants_compute(self):
        """Ensure analytical model succeeds for every entry in the table."""
        from swarm_inspection_sim.sim.propulsion.chemical_thruster_model import SUPPORTED_COLD_GAS
        for gas in SUPPORTED_COLD_GAS:
            cfg = {**N2_CFG, "fuel": gas}
            perf = ChemicalThrusterModel(cfg).compute_performance()
            assert perf["Isp_vac_s"] > 0.0, f"Isp_vac_s ≤ 0 for {gas}"


# ---------------------------------------------------------------------------
# Fallback (constant-Isp) model
# ---------------------------------------------------------------------------

class TestFallback:
    def _model_with_fallback(self):
        model = ChemicalThrusterModel(FALLBACK_CFG)
        model._cea_available = False   # force fallback regardless of install
        model._cache.clear()
        return model

    def test_fallback_isp_matches_config(self):
        model = self._model_with_fallback()
        perf = model.compute_performance()
        assert perf["Isp_vac_s"] == 315.0

    def test_fallback_default_isp_when_key_absent(self):
        cfg = {**FALLBACK_CFG}
        cfg.pop("isp_fallback_s", None)
        model = ChemicalThrusterModel(cfg)
        model._cea_available = False
        model._cache.clear()
        perf = model.compute_performance()
        assert perf["Isp_vac_s"] == 220.0   # hard-coded default

    def test_fallback_T_chamber_is_nan(self):
        model = self._model_with_fallback()
        perf = model.compute_performance()
        assert math.isnan(perf["T_chamber_K"])


# ---------------------------------------------------------------------------
# thrust_from_mdot / mdot_from_thrust consistency
# ---------------------------------------------------------------------------

class TestThrustMdot:
    def test_thrust_from_mdot_positive(self):
        model = ChemicalThrusterModel(N2_CFG)
        thrust = model.thrust_from_mdot(0.01)
        assert thrust > 0.0

    def test_thrust_mdot_inverse_roundtrip(self):
        """thrust_from_mdot and mdot_from_thrust should be exact inverses."""
        model = ChemicalThrusterModel(N2_CFG)
        mdot_in = 0.005
        thrust = model.thrust_from_mdot(mdot_in)
        mdot_out = model.mdot_from_thrust(thrust)
        assert pytest.approx(mdot_out, rel=1e-9) == mdot_in

    def test_thrust_proportional_to_mdot(self):
        """Doubling ṁ should double thrust."""
        model = ChemicalThrusterModel(N2_CFG)
        F1 = model.thrust_from_mdot(0.010)
        F2 = model.thrust_from_mdot(0.020)
        assert pytest.approx(F2, rel=1e-9) == 2.0 * F1

    def test_thrust_matches_isp_equation(self):
        """F = Isp_vac · g0 · ṁ"""
        model = ChemicalThrusterModel(N2_CFG)
        perf = model.compute_performance()
        mdot = 0.008
        expected = perf["Isp_vac_s"] * G0 * mdot
        assert pytest.approx(model.thrust_from_mdot(mdot), rel=1e-9) == expected


# ---------------------------------------------------------------------------
# delta_v (Tsiolkovsky)
# ---------------------------------------------------------------------------

class TestDeltaV:
    def test_delta_v_positive(self):
        model = ChemicalThrusterModel(N2_CFG)
        dv = model.delta_v(dry_mass_kg=20.0)
        assert dv > 0.0

    def test_delta_v_tsiolkovsky(self):
        """Δv = Isp · g0 · ln(m_wet / m_dry)."""
        model = ChemicalThrusterModel(N2_CFG)
        perf = model.compute_performance()
        dry = 20.0
        wet = dry + model.propellant_mass_kg
        expected = perf["Isp_vac_s"] * G0 * np.log(wet / dry)
        assert pytest.approx(model.delta_v(dry), rel=1e-9) == expected

    def test_delta_v_zero_propellant(self):
        """No propellant → Δv = 0."""
        cfg = {**N2_CFG, "propellant_mass_kg": 0.0}
        model = ChemicalThrusterModel(cfg)
        assert model.delta_v(dry_mass_kg=20.0) == 0.0

    def test_delta_v_increases_with_more_propellant(self):
        m1 = ChemicalThrusterModel({**N2_CFG, "propellant_mass_kg": 0.5})
        m2 = ChemicalThrusterModel({**N2_CFG, "propellant_mass_kg": 1.0})
        assert m2.delta_v(20.0) > m1.delta_v(20.0)


# ---------------------------------------------------------------------------
# Performance caching
# ---------------------------------------------------------------------------

class TestCaching:
    def test_repeated_call_returns_same_values(self):
        model = ChemicalThrusterModel(N2_CFG)
        p1 = model.compute_performance()
        p2 = model.compute_performance()
        assert p1["Isp_vac_s"] == p2["Isp_vac_s"]

    def test_cache_is_populated_after_first_call(self):
        model = ChemicalThrusterModel(N2_CFG)
        assert len(model._cache) == 0
        model.compute_performance()
        assert len(model._cache) == 1

    def test_different_conditions_yield_different_cache_entries(self):
        model = ChemicalThrusterModel(N2_CFG)
        model.compute_performance()
        model.compute_performance(Pc_bar=200.0)
        assert len(model._cache) == 2

    def test_cached_dict_is_independent_copy(self):
        """Mutating the returned dict must not corrupt the cache."""
        model = ChemicalThrusterModel(N2_CFG)
        p1 = model.compute_performance()
        p1["Isp_vac_s"] = -999.0
        p2 = model.compute_performance()
        assert p2["Isp_vac_s"] > 0.0


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

class TestHelpers:
    def test_supersonic_mach_epsilon_one(self):
        """ε=1 → M=1 (choked throat)."""
        assert _supersonic_mach(1.4, 1.0) == 1.0

    def test_supersonic_mach_recovers_area_ratio(self):
        """Area ratio computed from returned M_e must match requested ε."""
        gamma = 1.4
        epsilon = 20.0
        M_e = _supersonic_mach(gamma, epsilon)
        exp = (gamma + 1.0) / (2.0 * (gamma - 1.0))
        ar = (1.0 / M_e) * (
            (2.0 / (gamma + 1.0)) * (1.0 + (gamma - 1.0) / 2.0 * M_e ** 2.0)
        ) ** exp
        assert pytest.approx(ar, rel=1e-5) == epsilon

    def test_thrust_coefficient_vacuum_positive(self):
        Cf = _thrust_coefficient(gamma=1.4, Pc_bar=100.0, Pe_bar=0.1, Pa_bar=0.0, epsilon=50.0)
        assert Cf > 0.0

    def test_thrust_coefficient_ambient_less_than_vacuum(self):
        Cf_vac = _thrust_coefficient(1.4, 100.0, 0.1, 0.0, 50.0)
        Cf_amb = _thrust_coefficient(1.4, 100.0, 0.1, 1.013, 50.0)
        assert Cf_vac > Cf_amb


# ---------------------------------------------------------------------------
# CEA tests — skipped if rocketcea is not installed
# ---------------------------------------------------------------------------

MMH_N2O4_CFG = {
    "thruster_type": "bipropellant",
    "fuel": "MMH",
    "oxidizer": "N2O4",
    "mixture_ratio": 1.65,
    "chamber_pressure_bar": 8.0,
    "expansion_ratio": 100.0,
    "propellant_mass_kg": 1.0,
}

N2H4_CFG = {
    "thruster_type": "monopropellant",
    "fuel": "N2H4",
    "chamber_pressure_bar": 22.0,
    "expansion_ratio": 100.0,
    "propellant_mass_kg": 0.5,
}


@pytest.mark.skipif(not _ROCKETCEA_AVAILABLE, reason="rocketcea not installed")
class TestCEA:
    def test_mmh_n2o4_isp_in_expected_range(self):
        """MMH / N2O4 Isp_vac in vacuum should be ~310–350 s (ε=100 gives ~341 s)."""
        model = ChemicalThrusterModel(MMH_N2O4_CFG)
        perf = model.compute_performance()
        assert 280.0 < perf["Isp_vac_s"] < 360.0

    def test_n2h4_mono_isp_in_expected_range(self):
        """N2H4 monopropellant Isp_vac should be ~220–240 s."""
        model = ChemicalThrusterModel(N2H4_CFG)
        perf = model.compute_performance()
        assert 200.0 < perf["Isp_vac_s"] < 250.0

    def test_cea_t_chamber_finite(self):
        model = ChemicalThrusterModel(MMH_N2O4_CFG)
        perf = model.compute_performance()
        assert math.isfinite(perf["T_chamber_K"])
        assert perf["T_chamber_K"] > 500.0

    def test_cea_cstar_positive(self):
        model = ChemicalThrusterModel(MMH_N2O4_CFG)
        perf = model.compute_performance()
        assert perf["cstar_m_s"] > 0.0

    def test_biprop_higher_isp_than_cold_gas_n2(self):
        biprop = ChemicalThrusterModel(MMH_N2O4_CFG).compute_performance()
        cold_gas = ChemicalThrusterModel(N2_CFG).compute_performance()
        assert biprop["Isp_vac_s"] > cold_gas["Isp_vac_s"]
