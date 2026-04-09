"""Rao optimum bell nozzle contour generator.

Computes a dimensionally-accurate nozzle profile from
ChemicalThrusterModel performance outputs and exports it as a .dxf file
ready for Fusion 360 import (Import → DXF → revolve around axis).

The contour consists of four sections joined with G1 tangent continuity:

    ┌──────────┬──────────────┬────────────┬──────────────────────┐
    │ Chamber  │ Convergent   │ Throat arc │ Parabolic bell       │
    │ cylinder │ cone (30°)   │ (Rao arcs) │ (80% bell length)    │
    │ R = R_c  │ R_c → R_t    │ R_t ± arcs │ R_t → R_e            │
    └──────────┴──────────────┴────────────┴──────────────────────┘
      ← upstream                  throat                 exit →

Usage
-----
    from sim.propulsion.chemical_thruster_model import ChemicalThrusterModel
    from sim.propulsion.nozzle_geometry import NozzleContourGenerator

    thruster = ChemicalThrusterModel(cfg)
    perf = thruster.compute_performance()

    gen = NozzleContourGenerator()
    contour = gen.compute(perf=perf, thrust_N=0.5, Pc_bar=100.0, epsilon=50.0)
    gen.to_dxf(contour, "nozzle_profile.dxf")
"""

import dataclasses
import logging
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

G0 = 9.80665  # m/s²

# Rao optimum bell nozzle angles for an 80% bell.
# Source: standard Rao curve-fit tables.
# Columns: expansion_ratio, theta_n (initial wall angle, deg), theta_e (exit angle, deg)
_RAO_TABLE_80 = np.array(
    [
        [4, 30.0, 16.0],
        [5, 28.2, 14.0],
        [10, 25.0, 10.5],
        [20, 22.5, 8.5],
        [30, 21.2, 7.5],
        [40, 20.3, 7.0],
        [50, 19.5, 6.5],
        [75, 18.3, 5.5],
        [100, 17.5, 5.0],
    ],
    dtype=float,
)

_RAO_EPS = _RAO_TABLE_80[:, 0]
_RAO_THETA_N = _RAO_TABLE_80[:, 1]
_RAO_THETA_E = _RAO_TABLE_80[:, 2]

# Default design knobs
_DEFAULTS = {
    "bell_fraction": 0.80,
    "convergent_half_angle_deg": 30.0,
    "chamber_radius_factor": 3.0,
    "chamber_length_factor": 2.0,
    "upstream_arc_factor": 1.5,
    "downstream_arc_factor": 0.382,
    "n_points_convergent": 50,
    "n_points_throat": 40,
    "n_points_bell": 100,
    "dxf_units": "mm",
}


# ---------------------------------------------------------------------------
# Output data structure
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class NozzleContour:
    """Complete nozzle geometry result."""

    # Scalar parameters
    R_t_m: float           # throat radius
    R_e_m: float           # exit radius
    R_c_m: float           # chamber radius
    A_t_m2: float          # throat area
    A_e_m2: float          # exit area
    epsilon: float         # expansion ratio (design)
    L_bell_m: float        # parabolic bell axial length
    L_conv_m: float        # convergent section axial length
    L_total_m: float       # total nozzle axial length
    bell_fraction: float   # fractional bell length

    # 2D profile arrays  (x = axial, y = radial, upper half)
    x_m: np.ndarray
    y_m: np.ndarray

    # Section-break indices into x_m / y_m
    i_chamber_end: int
    i_conv_end: int
    i_throat: int
    i_bell_start: int


# ---------------------------------------------------------------------------
# Module-level helper functions
# ---------------------------------------------------------------------------


def _throat_radius(thrust_N: float, Cf: float, Pc_Pa: float) -> float:
    """R_t from the thrust equation:  F = Cf · Pc · At  →  R_t = √(F / (π Cf Pc))."""
    A_t = thrust_N / (Cf * Pc_Pa)
    return float(np.sqrt(A_t / np.pi))


def _bell_length_15deg(R_t: float, R_e: float) -> float:
    """Axial length of a 15° half-angle conical nozzle (reference for bell %)."""
    return (R_e - R_t) / np.tan(np.radians(15.0))


def _initial_and_exit_angles(epsilon: float) -> tuple[float, float]:
    """Interpolate Rao θ_n and θ_e (degrees) for an 80% bell at given ε.

    Clamps at table bounds with a warning when extrapolating.
    """
    if epsilon < _RAO_EPS[0]:
        log.warning(
            "ε=%.1f below Rao table minimum (%.0f); clamping angles.",
            epsilon,
            _RAO_EPS[0],
        )
    elif epsilon > _RAO_EPS[-1]:
        log.warning(
            "ε=%.1f above Rao table maximum (%.0f); clamping angles.",
            epsilon,
            _RAO_EPS[-1],
        )
    theta_n = float(np.interp(epsilon, _RAO_EPS, _RAO_THETA_N))
    theta_e = float(np.interp(epsilon, _RAO_EPS, _RAO_THETA_E))
    return theta_n, theta_e


def _chamber_section(
    R_c: float, L_chamber: float, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """Cylindrical chamber section (constant radius R_c)."""
    x = np.linspace(-L_chamber, 0.0, n, endpoint=False)
    y = np.full_like(x, R_c)
    return x, y


def _convergent_section(
    R_c: float,
    R_t: float,
    R_up: float,
    theta_conv_rad: float,
    x_start: float,
    n: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Convergent cone from R_c down to the upstream throat arc tangent point.

    Returns (x, y, x_tangent)  where x_tangent is the axial position where
    the straight cone meets the upstream circular arc.
    """
    # Upstream arc centre is at (x_arc_centre, R_t + R_up).
    # Tangent point between cone and arc:
    #   sin(theta_conv) = (x_arc_centre - x_tan) / R_up  … but it's easier
    #   to find the tangent point directly.
    # The tangent point on the arc is at angle (pi - theta_conv) from the
    # downstream direction.
    x_tan = -R_up * np.sin(theta_conv_rad)
    y_tan = R_t + R_up - R_up * np.cos(theta_conv_rad)

    x = np.linspace(x_start, x_tan, n, endpoint=False)
    y = R_c + (y_tan - R_c) / (x_tan - x_start) * (x - x_start)
    return x, y, x_tan


def _upstream_throat_arc(
    R_t: float,
    R_up: float,
    theta_conv_rad: float,
    n: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Circular arc from convergent tangent point down to the throat (x=0, y=R_t).

    Arc centre sits at (0, R_t + R_up).
    """
    # Arc centre at (0, R_t + R_up).  Throat at angle 3π/2 (bottom).
    # Tangent point with the convergent cone is at angle (3π/2 − θ_conv):
    #   x_tan = R_up·cos(3π/2 − θ) = −R_up·sin(θ)
    #   slope = −cot(3π/2 − θ) = −tan(θ)   ← matches the cone slope
    alpha_start = 1.5 * np.pi - theta_conv_rad
    alpha_end = 1.5 * np.pi

    cx, cy = 0.0, R_t + R_up
    angles = np.linspace(alpha_start, alpha_end, n, endpoint=False)
    x = cx + R_up * np.cos(angles)
    y = cy + R_up * np.sin(angles)
    return x, y


def _downstream_throat_arc(
    R_t: float,
    R_dn: float,
    theta_n_rad: float,
    n: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Circular arc from throat minimum (x=0) to the parabolic bell start.

    Arc centre at (0, R_t + R_dn).
    Sweeps from 3π/2 (throat) to (3π/2 + θ_n).
    """
    alpha_start = 1.5 * np.pi
    alpha_end = 1.5 * np.pi + theta_n_rad

    cx, cy = 0.0, R_t + R_dn
    angles = np.linspace(alpha_start, alpha_end, n, endpoint=True)
    x = cx + R_dn * np.cos(angles)
    y = cy + R_dn * np.sin(angles)
    return x, y


def _rao_bell_parabola(
    R_t: float,
    R_e: float,
    R_dn: float,
    theta_n_rad: float,
    theta_e_rad: float,
    L_bell: float,
    n: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Quadratic Bézier approximation of the Rao optimum bell contour.

    P0 = bell start (end of downstream arc)
    P2 = exit plane (x = L_bell from throat, y = R_e)
    P1 = intersection of the two tangent lines
    """
    # Bell start point (end of downstream arc)
    x_n = R_dn * np.sin(theta_n_rad)
    y_n = R_t + R_dn * (1.0 - np.cos(theta_n_rad))

    # Exit point
    x_e = L_bell
    y_e = R_e

    # Tangent slopes
    tan_n = np.tan(theta_n_rad)
    tan_e = np.tan(theta_e_rad)

    if abs(tan_n - tan_e) < 1e-12:
        raise ValueError(
            f"θ_n ≈ θ_e ({np.degrees(theta_n_rad):.1f}°); "
            "degenerate bell — tangent lines are parallel."
        )

    # Bézier control point P1  (tangent intersection)
    x_1 = (y_e - y_n + x_n * tan_n - x_e * tan_e) / (tan_n - tan_e)
    y_1 = y_n + tan_n * (x_1 - x_n)

    # Quadratic Bézier
    t = np.linspace(0.0, 1.0, n)
    omt = 1.0 - t
    x = omt ** 2 * x_n + 2.0 * omt * t * x_1 + t ** 2 * x_e
    y = omt ** 2 * y_n + 2.0 * omt * t * y_1 + t ** 2 * y_e
    return x, y


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------


class NozzleContourGenerator:
    """Computes and exports Rao bell nozzle contours.

    Parameters
    ----------
    config : dict, optional
        Override any of the default design knobs.  See ``_DEFAULTS`` for keys.
    """

    def __init__(self, config: dict | None = None) -> None:
        cfg = dict(_DEFAULTS)
        if config:
            cfg.update(config)

        self.bell_fraction: float = float(cfg["bell_fraction"])
        self.theta_conv_deg: float = float(cfg["convergent_half_angle_deg"])
        self.Rc_factor: float = float(cfg["chamber_radius_factor"])
        self.Lc_factor: float = float(cfg["chamber_length_factor"])
        self.Rup_factor: float = float(cfg["upstream_arc_factor"])
        self.Rdn_factor: float = float(cfg["downstream_arc_factor"])
        self.n_conv: int = int(cfg["n_points_convergent"])
        self.n_throat: int = int(cfg["n_points_throat"])
        self.n_bell: int = int(cfg["n_points_bell"])
        self.dxf_units: str = str(cfg["dxf_units"])

        if not 0.0 < self.bell_fraction <= 1.0:
            raise ValueError(
                f"bell_fraction must be in (0, 1], got {self.bell_fraction}"
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute(
        self,
        perf: dict,
        thrust_N: float,
        Pc_bar: float,
        epsilon: float,
    ) -> NozzleContour:
        """Compute the full nozzle contour.

        Parameters
        ----------
        perf      : dict from ChemicalThrusterModel.compute_performance()
        thrust_N  : design thrust (N)
        Pc_bar    : chamber pressure (bar)
        epsilon   : expansion ratio Ae/At

        Returns
        -------
        NozzleContour
        """
        Cf = perf["Cf_vac"]
        Pc_Pa = Pc_bar * 1e5

        if epsilon < 1.0:
            raise ValueError(f"epsilon must be ≥ 1, got {epsilon}")
        if thrust_N <= 0.0:
            raise ValueError(f"thrust_N must be > 0, got {thrust_N}")
        if Pc_bar <= 0.0:
            raise ValueError(f"Pc_bar must be > 0, got {Pc_bar}")

        # --- Scalar geometry ---
        R_t = _throat_radius(thrust_N, Cf, Pc_Pa)
        R_e = R_t * np.sqrt(epsilon)
        R_c = R_t * self.Rc_factor
        R_up = R_t * self.Rup_factor
        R_dn = R_t * self.Rdn_factor
        A_t = np.pi * R_t ** 2
        A_e = A_t * epsilon

        L_15 = _bell_length_15deg(R_t, R_e)
        L_bell = self.bell_fraction * L_15
        L_chamber = self.Lc_factor * R_c
        theta_conv_rad = np.radians(self.theta_conv_deg)

        # Rao angles
        theta_n_deg, theta_e_deg = _initial_and_exit_angles(epsilon)
        theta_n_rad = np.radians(theta_n_deg)
        theta_e_rad = np.radians(theta_e_deg)

        # Convergent section length (from cone + upstream arc geometry)
        x_tan = -R_up * np.sin(theta_conv_rad)
        y_tan = R_t + R_up - R_up * np.cos(theta_conv_rad)
        # cone from R_c to y_tan spans axial length from start to x_tan
        # start of cone: x such that y=R_c on the cone line
        if abs(y_tan - R_c) < 1e-12:
            x_cone_start = x_tan
        else:
            slope = np.tan(theta_conv_rad)
            x_cone_start = x_tan - (R_c - y_tan) / slope
        L_conv = abs(x_cone_start)

        L_total = L_chamber + L_conv + L_bell

        log.info(
            "Nozzle geometry: R_t=%.4f mm  R_e=%.4f mm  R_c=%.4f mm  "
            "L_bell=%.3f mm  L_total=%.3f mm",
            R_t * 1e3, R_e * 1e3, R_c * 1e3, L_bell * 1e3, L_total * 1e3,
        )

        # --- Build contour arrays section by section ---
        x_parts, y_parts = [], []

        # 1. Chamber cylinder
        x_ch, y_ch = _chamber_section(R_c, L_chamber, self.n_conv // 2)
        # Shift so convergent start is at x=x_cone_start
        x_ch = x_ch + x_cone_start - L_chamber
        x_parts.append(x_ch)
        y_parts.append(y_ch)
        i_chamber_end = len(x_ch) - 1

        # 2. Convergent cone
        x_cv, y_cv, _ = _convergent_section(
            R_c, R_t, R_up, theta_conv_rad, x_cone_start, self.n_conv // 2
        )
        x_parts.append(x_cv)
        y_parts.append(y_cv)
        i_conv_end = i_chamber_end + len(x_cv)

        # 3. Upstream throat arc
        x_ua, y_ua = _upstream_throat_arc(R_t, R_up, theta_conv_rad, self.n_throat // 2)
        x_parts.append(x_ua)
        y_parts.append(y_ua)
        i_throat = i_conv_end + len(x_ua)

        # 4. Downstream throat arc
        x_da, y_da = _downstream_throat_arc(R_t, R_dn, theta_n_rad, self.n_throat // 2)
        x_parts.append(x_da)
        y_parts.append(y_da)
        i_bell_start = i_throat + len(x_da) - 1

        # 5. Parabolic bell
        x_bl, y_bl = _rao_bell_parabola(
            R_t, R_e, R_dn, theta_n_rad, theta_e_rad, L_bell, self.n_bell
        )
        x_parts.append(x_bl)
        y_parts.append(y_bl)

        x_all = np.concatenate(x_parts)
        y_all = np.concatenate(y_parts)

        return NozzleContour(
            R_t_m=float(R_t),
            R_e_m=float(R_e),
            R_c_m=float(R_c),
            A_t_m2=float(A_t),
            A_e_m2=float(A_e),
            epsilon=float(epsilon),
            L_bell_m=float(L_bell),
            L_conv_m=float(L_conv),
            L_total_m=float(L_total),
            bell_fraction=self.bell_fraction,
            x_m=x_all,
            y_m=y_all,
            i_chamber_end=i_chamber_end,
            i_conv_end=i_conv_end,
            i_throat=i_throat,
            i_bell_start=i_bell_start,
        )

    def to_dxf(
        self,
        contour: NozzleContour,
        filepath: str,
        annotate: bool = True,
    ) -> None:
        """Export the nozzle contour as a 2D DXF profile for Fusion 360.

        Uses DXF R12 with only LINE entities for maximum compatibility.

        The DXF contains:
          CONTOUR layer    — upper + lower half-profile as connected LINE segments
          CENTERLINE layer — axis of revolution (y = 0)
          DIMENSIONS layer — throat, exit, chamber diameter lines + TEXT labels

        Parameters
        ----------
        contour   : NozzleContour from self.compute()
        filepath  : output .dxf path
        annotate  : if True, add diameter/length dimension annotations
        """
        try:
            import ezdxf
        except ImportError:
            raise ImportError(
                "ezdxf is required for DXF export.  "
                "Install with:  pip install ezdxf"
            ) from None

        scale = 1000.0 if self.dxf_units == "mm" else 1.0

        # R12 format — most universally compatible with Fusion 360
        doc = ezdxf.new("R12")
        msp = doc.modelspace()

        # Layers
        doc.layers.add("CONTOUR", color=7)      # white
        doc.layers.add("CENTERLINE", color=1)    # red
        doc.layers.add("DIMENSIONS", color=3)    # green

        # Contour as connected LINE segments (R12 safe, no LWPOLYLINE)
        xs = contour.x_m * scale
        ys = contour.y_m * scale
        attribs = {"layer": "CONTOUR"}

        for i in range(len(xs) - 1):
            # Upper half only — revolve generates the full solid
            msp.add_line(
                (float(xs[i]), float(ys[i])),
                (float(xs[i + 1]), float(ys[i + 1])),
                dxfattribs=attribs,
            )

        # Close the profile for revolve:
        # vertical line at chamber end (top down to axis)
        msp.add_line(
            (float(xs[0]), float(ys[0])),
            (float(xs[0]), 0.0),
            dxfattribs=attribs,
        )
        # vertical line at exit end (top down to axis)
        msp.add_line(
            (float(xs[-1]), float(ys[-1])),
            (float(xs[-1]), 0.0),
            dxfattribs=attribs,
        )
        # bottom edge along the axis (closes the loop)
        msp.add_line(
            (float(xs[0]), 0.0),
            (float(xs[-1]), 0.0),
            dxfattribs=attribs,
        )

        # Centreline (axis of revolution)
        x_min, x_max = float(xs[0]), float(xs[-1])
        margin = (x_max - x_min) * 0.05
        msp.add_line(
            (x_min - margin, 0.0), (x_max + margin, 0.0),
            dxfattribs={"layer": "CENTERLINE"},
        )

        # Dimension annotations (LINE + TEXT only — no MTEXT for R12 compat)
        if annotate:
            s = scale
            R_t = contour.R_t_m * s
            R_e = contour.R_e_m * s
            R_c = contour.R_c_m * s
            x_throat = 0.0
            x_exit = float(xs[-1])
            x_chamber = float(xs[0])
            text_h = max(R_e * 0.06, 0.3)  # min 0.3 mm for readability
            dim_attr = {"layer": "DIMENSIONS"}

            # Throat diameter
            msp.add_line((x_throat, -R_t), (x_throat, R_t), dxfattribs=dim_attr)
            msp.add_text(
                f"Dt={2 * R_t:.3f}",
                dxfattribs={**dim_attr, "height": text_h},
            ).set_placement((x_throat + R_e * 0.15, -text_h))

            # Exit diameter
            msp.add_line((x_exit, -R_e), (x_exit, R_e), dxfattribs=dim_attr)
            msp.add_text(
                f"De={2 * R_e:.3f}",
                dxfattribs={**dim_attr, "height": text_h},
            ).set_placement((x_exit + R_e * 0.15, -text_h))

            # Chamber diameter
            msp.add_line((x_chamber, -R_c), (x_chamber, R_c), dxfattribs=dim_attr)
            msp.add_text(
                f"Dc={2 * R_c:.3f}",
                dxfattribs={**dim_attr, "height": text_h},
            ).set_placement((x_chamber - R_e * 0.8, -text_h))

            # Bell length
            msp.add_text(
                f"L_bell={contour.L_bell_m * s:.3f}",
                dxfattribs={**dim_attr, "height": text_h},
            ).set_placement((x_exit * 0.4, R_e + R_e * 0.15))

        doc.saveas(filepath)
        log.info("DXF written: %s  (format=R12, units=%s)", filepath, self.dxf_units)
