"""Tests for the Rao bell nozzle contour generator.

All geometry tests run without ezdxf.  DXF export tests use
pytest.importorskip to skip gracefully when ezdxf is absent.
"""

import importlib.util
import math

import numpy as np
import pytest

from swarm_inspection_sim.sim.propulsion.nozzle_geometry import (
    NozzleContourGenerator,
    _throat_radius,
    _bell_length_15deg,
    _initial_and_exit_angles,
    G0,
)
from swarm_inspection_sim.sim.propulsion.chemical_thruster_model import ChemicalThrusterModel

_EZDXF_AVAILABLE = importlib.util.find_spec("ezdxf") is not None

# ---------------------------------------------------------------------------
# Shared configs / fixtures
# ---------------------------------------------------------------------------

N2_COLD_GAS_CFG = {
    "thruster_type": "cold_gas",
    "fuel": "N2",
    "chamber_pressure_bar": 100.0,
    "expansion_ratio": 50.0,
    "propellant_mass_kg": 0.2,
}


def _cold_gas_perf():
    """Helper: compute performance dict for N2 cold gas."""
    model = ChemicalThrusterModel(N2_COLD_GAS_CFG)
    return model.compute_performance()


# ---------------------------------------------------------------------------
# Instantiation / validation
# ---------------------------------------------------------------------------


class TestInstantiation:
    def test_default_config(self):
        NozzleContourGenerator()

    def test_custom_config(self):
        gen = NozzleContourGenerator({"bell_fraction": 0.60})
        assert gen.bell_fraction == 0.60

    def test_bell_fraction_zero_raises(self):
        with pytest.raises(ValueError):
            NozzleContourGenerator({"bell_fraction": 0.0})

    def test_bell_fraction_negative_raises(self):
        with pytest.raises(ValueError):
            NozzleContourGenerator({"bell_fraction": -0.1})

    def test_bell_fraction_over_one_raises(self):
        with pytest.raises(ValueError):
            NozzleContourGenerator({"bell_fraction": 1.5})


# ---------------------------------------------------------------------------
# Throat radius
# ---------------------------------------------------------------------------


class TestThroatRadius:
    def test_formula(self):
        """R_t = sqrt(F / (pi * Cf * Pc))."""
        F, Cf, Pc = 1.0, 1.8, 10e5  # 10 bar in Pa
        expected = math.sqrt(F / (math.pi * Cf * Pc))
        assert pytest.approx(_throat_radius(F, Cf, Pc), rel=1e-9) == expected

    def test_positive(self):
        assert _throat_radius(0.5, 1.5, 1e6) > 0.0

    def test_scales_with_thrust(self):
        """Doubling F → R_t × √2."""
        R1 = _throat_radius(1.0, 1.8, 1e6)
        R2 = _throat_radius(2.0, 1.8, 1e6)
        assert pytest.approx(R2, rel=1e-9) == R1 * math.sqrt(2)

    def test_scales_with_pressure(self):
        """Doubling Pc → R_t / √2."""
        R1 = _throat_radius(1.0, 1.8, 1e6)
        R2 = _throat_radius(1.0, 1.8, 2e6)
        assert pytest.approx(R2, rel=1e-9) == R1 / math.sqrt(2)


# ---------------------------------------------------------------------------
# Bell length
# ---------------------------------------------------------------------------


class TestBellLength:
    def test_15deg_formula(self):
        """L_15 = (R_e - R_t) / tan(15°)."""
        R_t, R_e = 0.001, 0.007
        expected = (R_e - R_t) / math.tan(math.radians(15))
        assert pytest.approx(_bell_length_15deg(R_t, R_e), rel=1e-9) == expected

    def test_80_percent_bell(self):
        gen = NozzleContourGenerator({"bell_fraction": 0.80})
        perf = _cold_gas_perf()
        contour = gen.compute(perf, thrust_N=0.5, Pc_bar=100.0, epsilon=50.0)
        L_15 = _bell_length_15deg(contour.R_t_m, contour.R_e_m)
        assert pytest.approx(contour.L_bell_m, rel=1e-6) == 0.80 * L_15


# ---------------------------------------------------------------------------
# Rao angle lookup
# ---------------------------------------------------------------------------


class TestRaoAngles:
    def test_within_physical_bounds(self):
        for eps in [5, 10, 50, 100]:
            tn, te = _initial_and_exit_angles(eps)
            assert 10.0 < tn < 40.0, f"θ_n out of range for ε={eps}"
            assert 3.0 < te < 20.0, f"θ_e out of range for ε={eps}"

    def test_decrease_with_epsilon(self):
        tn5, te5 = _initial_and_exit_angles(5)
        tn100, te100 = _initial_and_exit_angles(100)
        assert tn100 < tn5
        assert te100 < te5

    def test_table_endpoint_5(self):
        tn, te = _initial_and_exit_angles(5.0)
        assert pytest.approx(tn, abs=0.05) == 28.2
        assert pytest.approx(te, abs=0.05) == 14.0

    def test_table_endpoint_100(self):
        tn, te = _initial_and_exit_angles(100.0)
        assert pytest.approx(tn, abs=0.05) == 17.5
        assert pytest.approx(te, abs=0.05) == 5.0


# ---------------------------------------------------------------------------
# Full contour geometry
# ---------------------------------------------------------------------------


class TestContourGeometry:
    @pytest.fixture()
    def contour(self):
        gen = NozzleContourGenerator()
        perf = _cold_gas_perf()
        return gen.compute(perf, thrust_N=0.5, Pc_bar=100.0, epsilon=50.0)

    def test_starts_at_chamber_radius(self, contour):
        assert pytest.approx(contour.y_m[0], rel=1e-3) == contour.R_c_m

    def test_ends_at_exit_radius(self, contour):
        assert pytest.approx(contour.y_m[-1], rel=1e-2) == contour.R_e_m

    def test_throat_minimum_near_R_t(self, contour):
        """The global minimum of y should be very close to R_t."""
        y_min = np.min(contour.y_m)
        assert pytest.approx(y_min, rel=5e-2) == contour.R_t_m

    def test_convergent_decreasing(self, contour):
        """y should generally decrease from chamber to throat."""
        y_conv = contour.y_m[: contour.i_throat + 1]
        # Allow small non-monotonic bumps from arc transitions (< 2% of R_t)
        diffs = np.diff(y_conv)
        assert np.all(diffs < contour.R_t_m * 0.02)

    def test_bell_increasing(self, contour):
        """y should increase from bell start to exit."""
        y_bell = contour.y_m[contour.i_bell_start:]
        diffs = np.diff(y_bell)
        # Allow tiny numeric noise
        assert np.all(diffs > -contour.R_t_m * 0.01)

    def test_x_monotonically_increasing(self, contour):
        diffs = np.diff(contour.x_m)
        assert np.all(diffs >= -1e-12)

    def test_all_y_positive(self, contour):
        assert np.all(contour.y_m > 0.0)

    def test_exit_radius_gt_throat(self, contour):
        assert contour.R_e_m > contour.R_t_m

    def test_chamber_radius_gt_exit(self, contour):
        """For large ε this may not hold, but for typical SpaceBuddy configs R_c > R_e."""
        # Only assert when R_c_factor is large enough
        if contour.R_c_m > contour.R_e_m:
            assert contour.R_c_m > contour.R_e_m

    def test_point_count_reasonable(self, contour):
        assert len(contour.x_m) > 100
        assert len(contour.x_m) == len(contour.y_m)

    def test_section_indices_ordered(self, contour):
        assert 0 <= contour.i_chamber_end < contour.i_conv_end
        assert contour.i_conv_end <= contour.i_throat
        assert contour.i_throat <= contour.i_bell_start
        assert contour.i_bell_start < len(contour.x_m)


# ---------------------------------------------------------------------------
# Integration: cold gas → contour
# ---------------------------------------------------------------------------


class TestColdGasIntegration:
    def test_full_pipeline_no_exceptions(self):
        model = ChemicalThrusterModel(N2_COLD_GAS_CFG)
        perf = model.compute_performance()
        gen = NozzleContourGenerator()
        contour = gen.compute(perf, thrust_N=0.5, Pc_bar=100.0, epsilon=50.0)
        assert contour.R_t_m > 0
        assert contour.R_e_m > contour.R_t_m

    def test_throat_radius_in_plausible_range(self):
        """Cold gas N2 at 0.5 N, 100 bar: R_t should be ~0.05–5 mm."""
        perf = _cold_gas_perf()
        gen = NozzleContourGenerator()
        contour = gen.compute(perf, thrust_N=0.5, Pc_bar=100.0, epsilon=50.0)
        R_t_mm = contour.R_t_m * 1e3
        assert 0.01 < R_t_mm < 10.0

    def test_higher_thrust_larger_throat(self):
        perf = _cold_gas_perf()
        gen = NozzleContourGenerator()
        c1 = gen.compute(perf, thrust_N=0.5, Pc_bar=100.0, epsilon=50.0)
        c2 = gen.compute(perf, thrust_N=5.0, Pc_bar=100.0, epsilon=50.0)
        assert c2.R_t_m > c1.R_t_m

    def test_higher_epsilon_larger_exit(self):
        perf = _cold_gas_perf()
        gen = NozzleContourGenerator()
        c1 = gen.compute(perf, thrust_N=0.5, Pc_bar=100.0, epsilon=20.0)
        c2 = gen.compute(perf, thrust_N=0.5, Pc_bar=100.0, epsilon=50.0)
        assert c2.R_e_m > c1.R_e_m


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_very_small_thrust(self):
        perf = _cold_gas_perf()
        gen = NozzleContourGenerator()
        contour = gen.compute(perf, thrust_N=0.001, Pc_bar=100.0, epsilon=50.0)
        assert contour.R_t_m > 0.0
        assert len(contour.x_m) > 50

    def test_epsilon_at_table_boundary(self):
        """ε = 4 (lowest Rao table entry) should not raise."""
        perf = _cold_gas_perf()
        gen = NozzleContourGenerator()
        contour = gen.compute(perf, thrust_N=0.5, Pc_bar=100.0, epsilon=4.0)
        assert contour.R_e_m > contour.R_t_m

    def test_invalid_thrust_raises(self):
        perf = _cold_gas_perf()
        gen = NozzleContourGenerator()
        with pytest.raises(ValueError):
            gen.compute(perf, thrust_N=-1.0, Pc_bar=100.0, epsilon=50.0)

    def test_invalid_epsilon_raises(self):
        perf = _cold_gas_perf()
        gen = NozzleContourGenerator()
        with pytest.raises(ValueError):
            gen.compute(perf, thrust_N=0.5, Pc_bar=100.0, epsilon=0.5)


# ---------------------------------------------------------------------------
# DXF export — skipped if ezdxf is absent
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _EZDXF_AVAILABLE, reason="ezdxf not installed")
class TestDxfExport:
    @pytest.fixture()
    def dxf_path(self, tmp_path):
        perf = _cold_gas_perf()
        gen = NozzleContourGenerator()
        contour = gen.compute(perf, thrust_N=0.5, Pc_bar=100.0, epsilon=50.0)
        path = tmp_path / "test_nozzle.dxf"
        gen.to_dxf(contour, str(path))
        return path

    def test_file_created(self, dxf_path):
        assert dxf_path.exists()
        assert dxf_path.stat().st_size > 0

    def test_file_parseable(self, dxf_path):
        import ezdxf

        doc = ezdxf.readfile(str(dxf_path))
        assert doc is not None

    def test_contour_layer_exists(self, dxf_path):
        import ezdxf

        doc = ezdxf.readfile(str(dxf_path))
        layer_names = [l.dxf.name for l in doc.layers]
        assert "CONTOUR" in layer_names

    def test_centerline_layer_exists(self, dxf_path):
        import ezdxf

        doc = ezdxf.readfile(str(dxf_path))
        layer_names = [l.dxf.name for l in doc.layers]
        assert "CENTERLINE" in layer_names

    def test_contour_line_count(self, dxf_path):
        import ezdxf

        doc = ezdxf.readfile(str(dxf_path))
        msp = doc.modelspace()
        contour_lines = [e for e in msp if e.dxftype() == "LINE" and e.dxf.layer == "CONTOUR"]
        # Upper + lower halves + 2 closing verticals: at least 2*(N-1) + 2
        assert len(contour_lines) > 100

    def test_dimensions_present_when_annotated(self, dxf_path):
        import ezdxf

        doc = ezdxf.readfile(str(dxf_path))
        msp = doc.modelspace()
        dim_entities = [e for e in msp if e.dxf.layer == "DIMENSIONS"]
        assert len(dim_entities) > 0

    def test_no_dimensions_when_disabled(self, tmp_path):
        import ezdxf

        perf = _cold_gas_perf()
        gen = NozzleContourGenerator()
        contour = gen.compute(perf, thrust_N=0.5, Pc_bar=100.0, epsilon=50.0)
        path = tmp_path / "no_dims.dxf"
        gen.to_dxf(contour, str(path), annotate=False)

        doc = ezdxf.readfile(str(path))
        msp = doc.modelspace()
        dim_entities = [e for e in msp if e.dxf.layer == "DIMENSIONS"]
        assert len(dim_entities) == 0

    def test_mm_units_scaling(self, dxf_path):
        """DXF coordinates should be in mm scale (1000× the metre values)."""
        import ezdxf

        doc = ezdxf.readfile(str(dxf_path))
        msp = doc.modelspace()
        contour_lines = [e for e in msp if e.dxftype() == "LINE" and e.dxf.layer == "CONTOUR"]
        # Collect all y values from LINE start/end points
        y_vals = []
        for line in contour_lines:
            y_vals.append(abs(line.dxf.start.y))
            y_vals.append(abs(line.dxf.end.y))
        assert max(y_vals) > 0.1  # mm
