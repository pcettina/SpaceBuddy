"""Omnidirectional thruster layout generator for 6-DOF control.

Computes positions, orientations, and the effectiveness matrix (B) for a
dual-ring thruster arrangement on a cylindrical drone bus.

Layout
------
  Upper ring (z = +h/2):  6 thrusters at 60° spacing (0°, 60°, ... 300°)
  Lower ring (z = -h/2):  6 thrusters at 60° spacing, offset 30° (30°, 90°, ... 330°)

That dual ring is the original layout and the default of ``ThrusterLayout``.
``HybridThrusterLayout`` is the layout of the current CAD model: eight fixed
thrusters plus four gimbaled ones on the same two rings.

Each thruster is canted with three components:
  - Radial outward (pushes drone inward from the bus surface)
  - Tangential (alternating CW/CCW for yaw authority)
  - Axial (upper ring points down, lower ring points up — Z translation)

This gives full 6-DOF force + torque authority with redundancy.

Sign convention
---------------
``directions`` point along the EXHAUST, away from the bus, because that is
what the CAD placement needs. The drone is pushed the other way, so the force
of thruster i on the body is ``-directions[i] * u[i]``.

The effectiveness matrix B (6×12) maps individual thrust scalars to
body-frame wrench [Fx, Fy, Fz, Tx, Ty, Tz], compatible with the MATLAB
thruster_allocator.m convention:  wrench = B @ u

Usage
-----
    layout = ThrusterLayout()
    result = layout.compute()
    layout.visualize("drone_layout.png")
    layout.print_placement_table()
"""

import logging
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)

_DEFAULTS = {
    "bus_radius_m": 0.15,         # 300 mm diameter cylindrical bus
    "bus_height_m": 0.12,         # 120 mm tall
    "n_per_ring": 6,              # 6 thrusters per ring, 12 total
    "cant_elevation_deg": 25.0,   # tilt from horizontal plane (axial component)
    "cant_tangential_deg": 20.0,  # tangential offset (yaw authority)
    "upper_ring_offset_deg": 0.0, # azimuthal start angle for upper ring
    "lower_ring_offset_deg": 30.0,  # offset for lower ring (staggered)
    "max_thrust_N": 0.5,          # per thruster
}


@dataclass
class ThrusterLayoutResult:
    """Complete thruster layout geometry and dynamics."""

    n_thrusters: int
    positions: np.ndarray       # (N, 3) thruster positions in body frame (m)
    directions: np.ndarray      # (N, 3) unit EXHAUST direction vectors
    B: np.ndarray               # (6, N) effectiveness matrix
    B_rank: int                 # rank of B (must be 6 for full 6-DOF)
    labels: list                # human-readable thruster labels
    max_thrust_N: float

    # Per-ring info
    upper_indices: list         # indices of upper-ring thrusters
    lower_indices: list         # indices of lower-ring thrusters

    # Bus geometry for visualization
    bus_radius_m: float
    bus_height_m: float


class ThrusterLayout:
    """Generates a dual-ring omnidirectional thruster layout.

    Parameters
    ----------
    config : dict, optional
        Override any key in ``_DEFAULTS``.
    """

    def __init__(self, config: dict | None = None) -> None:
        cfg = dict(_DEFAULTS)
        if config:
            cfg.update(config)

        self.bus_r: float = float(cfg["bus_radius_m"])
        self.bus_h: float = float(cfg["bus_height_m"])
        self.n_per_ring: int = int(cfg["n_per_ring"])
        self.alpha_deg: float = float(cfg["cant_elevation_deg"])
        self.beta_deg: float = float(cfg["cant_tangential_deg"])
        self.upper_offset: float = float(cfg["upper_ring_offset_deg"])
        self.lower_offset: float = float(cfg["lower_ring_offset_deg"])
        self.max_thrust: float = float(cfg["max_thrust_N"])

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute(self) -> ThrusterLayoutResult:
        """Compute the full thruster layout.

        Returns
        -------
        ThrusterLayoutResult
            Positions, directions, B matrix, labels, and metadata.
        """
        n = self.n_per_ring
        N = 2 * n  # total thrusters
        alpha = np.radians(self.alpha_deg)
        beta = np.radians(self.beta_deg)

        positions = np.zeros((N, 3))
        directions = np.zeros((N, 3))
        labels = []
        upper_idx, lower_idx = [], []

        # Upper ring: z = +h/2
        for i in range(n):
            idx = i
            theta = np.radians(self.upper_offset + i * (360.0 / n))
            sign_tang = 1.0 if i % 2 == 0 else -1.0  # alternating tangential

            pos, d = self._thruster_geometry(
                theta, z_sign=+1.0, alpha=alpha,
                beta=beta * sign_tang, axial_sign=-1.0,
            )
            positions[idx] = pos
            directions[idx] = d
            labels.append(f"U{i:d}_{int(np.degrees(theta)):03d}deg")
            upper_idx.append(idx)

        # Lower ring: z = -h/2
        for i in range(n):
            idx = n + i
            theta = np.radians(self.lower_offset + i * (360.0 / n))
            sign_tang = -1.0 if i % 2 == 0 else 1.0  # opposite alternation

            pos, d = self._thruster_geometry(
                theta, z_sign=-1.0, alpha=alpha,
                beta=beta * sign_tang, axial_sign=+1.0,
            )
            positions[idx] = pos
            directions[idx] = d
            labels.append(f"L{i:d}_{int(np.degrees(theta)):03d}deg")
            lower_idx.append(idx)

        # Effectiveness matrix B (6×N)
        B = self._build_B(positions, directions)
        B_rank = int(np.linalg.matrix_rank(B, tol=1e-6))

        if B_rank < 6:
            log.warning(
                "B matrix rank = %d (need 6 for full 6-DOF). "
                "Check cant angles or layout symmetry.", B_rank
            )
        else:
            log.info("Thruster layout: %d thrusters, B rank = %d (full 6-DOF ✓)", N, B_rank)

        return ThrusterLayoutResult(
            n_thrusters=N,
            positions=positions,
            directions=directions,
            B=B,
            B_rank=B_rank,
            labels=labels,
            max_thrust_N=self.max_thrust,
            upper_indices=upper_idx,
            lower_indices=lower_idx,
            bus_radius_m=self.bus_r,
            bus_height_m=self.bus_h,
        )

    def visualize(self, result: ThrusterLayoutResult, save_path: str | None = None):
        """3D matplotlib figure showing the drone bus and thruster vectors.

        Parameters
        ----------
        result    : ThrusterLayoutResult from self.compute()
        save_path : if provided, save PNG + PDF at this path (no extension)
        """
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")

        # Draw cylindrical bus (wireframe circles + vertical lines)
        theta_circle = np.linspace(0, 2 * np.pi, 64)
        r = result.bus_radius_m
        h = result.bus_height_m / 2.0
        for z in [h, -h]:
            ax.plot(
                r * np.cos(theta_circle),
                r * np.sin(theta_circle),
                z * np.ones_like(theta_circle),
                color="0.6", linewidth=1.0, alpha=0.5,
            )
        for angle in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            ax.plot(
                [r * np.cos(angle)] * 2,
                [r * np.sin(angle)] * 2,
                [-h, h],
                color="0.6", linewidth=0.5, alpha=0.5,
            )

        # Thruster positions and direction arrows
        arrow_len = r * 0.6
        for i in range(result.n_thrusters):
            pos = result.positions[i]
            d = result.directions[i]
            color = "#1B9E8C" if i in result.upper_indices else "#E27D3A"
            label = "Upper ring" if i == result.upper_indices[0] else (
                "Lower ring" if i == result.lower_indices[0] else None
            )
            ax.scatter(*pos, color=color, s=40, zorder=5, label=label)
            ax.quiver(
                pos[0], pos[1], pos[2],
                d[0] * arrow_len, d[1] * arrow_len, d[2] * arrow_len,
                color=color, arrow_length_ratio=0.15, linewidth=1.5,
            )
            ax.text(pos[0] * 1.15, pos[1] * 1.15, pos[2], f"T{i}",
                    fontsize=7, ha="center")

        # Axes labels
        ax.set_xlabel("X (m)", fontfamily="Arial", fontsize=10)
        ax.set_ylabel("Y (m)", fontfamily="Arial", fontsize=10)
        ax.set_zlabel("Z (m)", fontfamily="Arial", fontsize=10)
        ax.set_title("SpaceBuddy Thruster Layout (12× Omnidirectional)",
                      fontfamily="Arial", fontsize=12, fontweight="bold")
        ax.legend(frameon=False, fontsize=9)

        # Equal aspect ratio
        max_range = r * 1.5
        ax.set_xlim(-max_range, max_range)
        ax.set_ylim(-max_range, max_range)
        ax.set_zlim(-max_range, max_range)

        fig.tight_layout()

        if save_path:
            fig.savefig(f"{save_path}.png", dpi=300, bbox_inches="tight",
                        facecolor="white")
            fig.savefig(f"{save_path}.pdf", bbox_inches="tight",
                        facecolor="white")
            log.info("Layout figure saved: %s.png / .pdf", save_path)
            plt.close(fig)
        else:
            plt.show()

    def print_placement_table(self, result: ThrusterLayoutResult) -> str:
        """Print a placement guide table for Fusion 360 assembly.

        Returns the table as a string.
        """
        lines = [
            "=" * 90,
            "SPACEBUDDY THRUSTER PLACEMENT GUIDE — Fusion 360",
            f"Bus: ∅{result.bus_radius_m * 2000:.0f} mm × {result.bus_height_m * 1000:.0f} mm cylinder",
            f"Thrusters: {result.n_thrusters}  |  B rank: {result.B_rank}  |  Max thrust: {result.max_thrust_N} N each",
            "=" * 90,
            "",
            f"{'ID':<6} {'Label':<16} {'Ring':<7} "
            f"{'X (mm)':>8} {'Y (mm)':>8} {'Z (mm)':>8}  "
            f"{'Azimuth':>8} {'Elev':>6} {'Dir X':>7} {'Dir Y':>7} {'Dir Z':>7}",
            "-" * 90,
        ]

        for i in range(result.n_thrusters):
            pos = result.positions[i] * 1000.0  # m → mm
            d = result.directions[i]
            ring = "Upper" if i in result.upper_indices else "Lower"
            azimuth = np.degrees(np.arctan2(pos[1], pos[0])) % 360
            elevation = np.degrees(np.arcsin(d[2]))

            lines.append(
                f"T{i:<4d} {result.labels[i]:<16} {ring:<7} "
                f"{pos[0]:>8.2f} {pos[1]:>8.2f} {pos[2]:>8.2f}  "
                f"{azimuth:>7.1f}° {elevation:>5.1f}° "
                f"{d[0]:>7.4f} {d[1]:>7.4f} {d[2]:>7.4f}"
            )

        lines.extend([
            "-" * 90,
            "",
            "FUSION 360 INSTRUCTIONS:",
            "1. Create the cylindrical bus body (Create → Cylinder)",
            "2. For each thruster, create a Construction Point at (X, Y, Z)",
            "3. Create a Construction Axis along the direction vector (Dir X/Y/Z)",
            "4. Place the nozzle component at each point, aligned to the axis",
            "5. The direction vector points OUTWARD, along the exhaust (the drone is pushed the other way)",
            "",
            f"Effectiveness matrix B ({result.B.shape[0]}×{result.B.shape[1]}) "
            f"exported for GNC integration.",
        ])

        table = "\n".join(lines)
        log.info("\n%s", table)
        return table

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _thruster_geometry(
        self, theta: float, z_sign: float, alpha: float,
        beta: float, axial_sign: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute position and thrust direction for one thruster.

        Parameters
        ----------
        theta      : azimuthal angle on the bus (rad)
        z_sign     : +1 for upper ring, -1 for lower ring
        alpha      : elevation cant angle (rad)
        beta       : tangential cant angle (rad), sign determines CW/CCW
        axial_sign : -1 for upper ring (thrust down), +1 for lower (thrust up)
        """
        # Position on bus surface
        pos = np.array([
            self.bus_r * np.cos(theta),
            self.bus_r * np.sin(theta),
            z_sign * self.bus_h / 2.0,
        ])

        # Local coordinate frame at this position
        radial = np.array([np.cos(theta), np.sin(theta), 0.0])      # outward
        tangential = np.array([-np.sin(theta), np.cos(theta), 0.0])  # CCW
        axial = np.array([0.0, 0.0, 1.0])

        # Thrust direction: radial + tangential + axial components
        d = (
            np.cos(alpha) * np.cos(beta) * radial
            + np.cos(alpha) * np.sin(beta) * tangential
            + np.sin(alpha) * axial_sign * axial
        )
        d = d / np.linalg.norm(d)  # ensure unit vector

        return pos, d

    @staticmethod
    def _build_B(positions: np.ndarray, directions: np.ndarray) -> np.ndarray:
        """Build the 6×N effectiveness matrix.

        d_i is the exhaust direction, so the push on the body is -d_i:

        B[:3, i] = -d_i           (force contribution)
        B[3:, i] = r_i × -d_i    (torque contribution)

        Compatible with thruster_allocator.m convention.
        """
        N = positions.shape[0]
        B = np.zeros((6, N))
        for i in range(N):
            force = -directions[i]
            B[0:3, i] = force
            B[3:6, i] = np.cross(positions[i], force)
        return B


# ======================================================================
# Gimbaled Thruster Layout
# ======================================================================

_GIMBAL_DEFAULTS = {
    "bus_radius_m": 0.15,
    "bus_height_m": 0.12,
    "n_gimbaled": 4,
    "gimbal_range_deg": 18.0,
    "nominal_cant_elevation_deg": 30.0,
    "nominal_cant_tangential_deg": 0.0,
    "max_thrust_N": 0.5,
    "layout": "tetrahedral",
    # Tetrahedral positions: (azimuth_deg, z_sign)
    "positions": [
        {"azimuth_deg": 0, "z_sign": 1},
        {"azimuth_deg": 180, "z_sign": 1},
        {"azimuth_deg": 90, "z_sign": -1},
        {"azimuth_deg": 270, "z_sign": -1},
    ],
}


@dataclass
class GimbaledLayoutResult:
    """Gimbaled thruster layout geometry and dynamics at a given gimbal config."""

    n_thrusters: int
    positions: np.ndarray           # (N, 3) body-frame positions (m)
    nominal_directions: np.ndarray  # (N, 3) exhaust directions at gimbal zero
    current_directions: np.ndarray  # (N, 3) exhaust directions at current angles
    gimbal_angles_rad: np.ndarray   # (N, 2) current [pitch, yaw] (rad)
    B: np.ndarray                   # (6, N) effectiveness matrix
    B_rank: int
    B_condition: float              # sigma_min / sigma_max
    labels: list
    max_thrust_N: float
    bus_radius_m: float
    bus_height_m: float
    gimbal_range_deg: float


class GimbaledThrusterLayout:
    """Generates a tetrahedral gimbaled thruster layout for 6-DOF control.

    Unlike ThrusterLayout (fixed directions), this class recomputes the
    effectiveness matrix B at each call to compute() based on current
    gimbal angles.

    Parameters
    ----------
    config : dict, optional
        Override any key in ``_GIMBAL_DEFAULTS``.
    """

    def __init__(self, config: dict | None = None) -> None:
        cfg = dict(_GIMBAL_DEFAULTS)
        if config:
            cfg.update(config)

        self.bus_r: float = float(cfg["bus_radius_m"])
        self.bus_h: float = float(cfg["bus_height_m"])
        self.n: int = int(cfg["n_gimbaled"])
        self.range_deg: float = float(cfg["gimbal_range_deg"])
        self.alpha_nom: float = float(cfg["nominal_cant_elevation_deg"])
        self.beta_nom: float = float(cfg["nominal_cant_tangential_deg"])
        self.max_thrust: float = float(cfg["max_thrust_N"])
        self._pos_spec: list = cfg["positions"]

        # Precompute fixed geometry (positions and nominal directions)
        self._positions, self._nominal_dirs, self._labels = (
            self._compute_nominal_geometry()
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute(
        self, gimbal_angles_rad: np.ndarray | None = None
    ) -> GimbaledLayoutResult:
        """Compute the gimbaled layout at the given gimbal configuration.

        Parameters
        ----------
        gimbal_angles_rad : (N, 2) array of [pitch, yaw] per thruster (rad).
            If None, uses zero (home) configuration.

        Returns
        -------
        GimbaledLayoutResult with configuration-dependent B matrix.
        """
        if gimbal_angles_rad is None:
            angles = np.zeros((self.n, 2))
        else:
            angles = np.asarray(gimbal_angles_rad, dtype=float)
            if angles.shape != (self.n, 2):
                raise ValueError(
                    f"gimbal_angles_rad must be ({self.n}, 2), got {angles.shape}"
                )

        # Compute gimbaled directions
        current_dirs = np.zeros((self.n, 3))
        for i in range(self.n):
            current_dirs[i] = self._apply_gimbal(
                self._nominal_dirs[i], angles[i, 0], angles[i, 1]
            )

        # Build B matrix
        B = ThrusterLayout._build_B(self._positions, current_dirs)
        B_rank = int(np.linalg.matrix_rank(B, tol=1e-6))
        sv = np.linalg.svd(B, compute_uv=False)
        B_cond = float(sv[-1] / sv[0]) if sv[0] > 1e-12 else 0.0

        if B_rank < 4:
            log.warning(
                "Gimbaled B matrix rank = %d at current config. "
                "Check for singular gimbal configuration.", B_rank
            )

        return GimbaledLayoutResult(
            n_thrusters=self.n,
            positions=self._positions.copy(),
            nominal_directions=self._nominal_dirs.copy(),
            current_directions=current_dirs,
            gimbal_angles_rad=angles.copy(),
            B=B,
            B_rank=B_rank,
            B_condition=B_cond,
            labels=list(self._labels),
            max_thrust_N=self.max_thrust,
            bus_radius_m=self.bus_r,
            bus_height_m=self.bus_h,
            gimbal_range_deg=self.range_deg,
        )

    def compute_augmented_jacobian(
        self,
        gimbal_angles_rad: np.ndarray,
        thrust_magnitudes: np.ndarray,
    ) -> np.ndarray:
        """Compute the 6x12 augmented Jacobian for the full control input.

        J = [B(alpha,beta) | dB/d(gimbal) * diag(F)]

        This maps [dF_1..dF_4, dalpha_1, dbeta_1, ..., dalpha_4, dbeta_4]
        to d(wrench).

        Parameters
        ----------
        gimbal_angles_rad : (N, 2) current gimbal angles
        thrust_magnitudes : (N,) current thrust per thruster (N)

        Returns
        -------
        J : (6, 3*N) augmented Jacobian
        """
        angles = np.asarray(gimbal_angles_rad, dtype=float)
        F = np.asarray(thrust_magnitudes, dtype=float)
        N = self.n
        J = np.zeros((6, 3 * N))

        # First N columns: B matrix (wrench per unit thrust change)
        result = self.compute(angles)
        J[:, :N] = result.B

        # Next 2*N columns: wrench sensitivity to gimbal angle changes
        delta = 1e-5  # finite difference step (rad)
        for i in range(N):
            for axis in range(2):
                angles_plus = angles.copy()
                angles_plus[i, axis] += delta
                B_plus = self.compute(angles_plus).B

                angles_minus = angles.copy()
                angles_minus[i, axis] -= delta
                B_minus = self.compute(angles_minus).B

                dB_col = (B_plus[:, i] - B_minus[:, i]) / (2 * delta)
                col_idx = N + 2 * i + axis
                J[:, col_idx] = dB_col * F[i]

        return J

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _compute_nominal_geometry(
        self,
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Compute positions, nominal directions, and labels."""
        N = self.n
        positions = np.zeros((N, 3))
        directions = np.zeros((N, 3))
        labels = []
        alpha = np.radians(self.alpha_nom)
        beta = np.radians(self.beta_nom)

        for i, spec in enumerate(self._pos_spec[:N]):
            theta = np.radians(float(spec["azimuth_deg"]))
            z_sign = float(spec["z_sign"])

            # Position on bus surface
            positions[i] = np.array([
                self.bus_r * np.cos(theta),
                self.bus_r * np.sin(theta),
                z_sign * self.bus_h / 2.0,
            ])

            # Nominal thrust direction (radial outward + axial component)
            radial = np.array([np.cos(theta), np.sin(theta), 0.0])
            tangential = np.array([-np.sin(theta), np.cos(theta), 0.0])
            axial = np.array([0.0, 0.0, 1.0])
            axial_sign = -1.0 if z_sign > 0 else 1.0  # upper points down

            d = (
                np.cos(alpha) * np.cos(beta) * radial
                + np.cos(alpha) * np.sin(beta) * tangential
                + np.sin(alpha) * axial_sign * axial
            )
            directions[i] = d / np.linalg.norm(d)

            az_str = int(np.degrees(theta))
            ring = "upper" if z_sign > 0 else "lower"
            labels.append(f"G{i}_{az_str:03d}_{ring}")

        return positions, directions, labels

    @staticmethod
    def _apply_gimbal(
        nominal_dir: np.ndarray, pitch_rad: float, yaw_rad: float
    ) -> np.ndarray:
        """Rotate a nominal exhaust direction by gimbal pitch and yaw.

        The two axes belong to the thruster, not to the bus:
        - Pitch: about the local tangential axis, z_hat x d
        - Yaw: about the axis perpendicular to both the exhaust and the pitch
          axis, d x tangential

        Both are perpendicular to the nominal exhaust, so a deflection of
        x degrees moves the exhaust by x degrees at every azimuth.
        """
        d = np.asarray(nominal_dir, dtype=float)
        pitch_axis = np.cross([0.0, 0.0, 1.0], d)
        norm = np.linalg.norm(pitch_axis)
        if norm < 1e-9:  # exhaust along the bus axis: any tangential will do
            pitch_axis = np.array([0.0, 1.0, 0.0])
        else:
            pitch_axis = pitch_axis / norm
        yaw_axis = np.cross(d, pitch_axis)

        d = _rotate(d, pitch_axis, pitch_rad)
        d = _rotate(d, yaw_axis, yaw_rad)
        return d / np.linalg.norm(d)


def _rotate(v: np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rodrigues rotation of v about a unit axis."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return v * c + np.cross(axis, v) * s + axis * np.dot(axis, v) * (1.0 - c)


# ======================================================================
# Hybrid layout: fixed + gimbaled (current CAD model)
# ======================================================================

class HybridThrusterLayout:
    """Fixed and gimbaled thrusters on one bus.

    Parameters
    ----------
    fixed : dict
        ``bus_radius_m``, ``bus_height_m``, ``max_thrust_N``,
        ``cant_elevation_deg``, ``cant_tangential_deg`` and
        ``fixed_positions``: a list of ``{azimuth_deg, z_sign,
        tangential_sign}``. ``tangential_sign`` is +1 when the exhaust leans
        counter-clockwise seen from +Z.
    gimbaled : GimbaledThrusterLayout, optional
        Leave it out for a fixed-only vehicle, such as after a gimbal failure.

    Thruster order in B: fixed ones first, then the gimbaled ones.
    """

    def __init__(
        self, fixed: dict, gimbaled: GimbaledThrusterLayout | None = None
    ) -> None:
        self._base = ThrusterLayout({
            k: v for k, v in fixed.items() if k in _DEFAULTS
        })
        self._fixed_spec: list = fixed["fixed_positions"]
        self.gimbaled = gimbaled

    def compute(
        self, gimbal_angles_rad: np.ndarray | None = None
    ) -> ThrusterLayoutResult:
        """Positions, exhaust directions and B at the given gimbal angles."""
        base = self._base
        positions, directions, labels, z_signs = [], [], [], []
        for i, spec in enumerate(self._fixed_spec):
            z_sign = float(spec["z_sign"])
            pos, d = base._thruster_geometry(
                np.radians(float(spec["azimuth_deg"])),
                z_sign=z_sign,
                alpha=np.radians(base.alpha_deg),
                beta=np.radians(base.beta_deg) * float(spec["tangential_sign"]),
                axial_sign=-z_sign,
            )
            positions.append(pos)
            directions.append(d)
            z_signs.append(z_sign)
            ring = "U" if z_sign > 0 else "L"
            labels.append(f"F{i}_{ring}{int(spec['azimuth_deg']):03d}deg")

        if self.gimbaled is not None:
            g = self.gimbaled.compute(gimbal_angles_rad)
            positions.extend(g.positions)
            directions.extend(g.current_directions)
            labels.extend(g.labels)
            z_signs.extend(np.sign(g.positions[:, 2]))

        positions = np.array(positions)
        directions = np.array(directions)
        B = ThrusterLayout._build_B(positions, directions)
        return ThrusterLayoutResult(
            n_thrusters=len(labels),
            positions=positions,
            directions=directions,
            B=B,
            B_rank=int(np.linalg.matrix_rank(B, tol=1e-6)),
            labels=labels,
            max_thrust_N=base.max_thrust,
            upper_indices=[i for i, z in enumerate(z_signs) if z > 0],
            lower_indices=[i for i, z in enumerate(z_signs) if z < 0],
            bus_radius_m=base.bus_r,
            bus_height_m=base.bus_h,
        )


def wrench_authority(B: np.ndarray, u_max: float) -> np.ndarray:
    """Largest pure force or torque along each body axis.

    Each entry is the most the thrusters can give along one signed axis
    while every other force and torque component stays zero.

    Returns
    -------
    (6, 2) array: rows Fx, Fy, Fz [N], Tx, Ty, Tz [N·m]; columns + and -.
    """
    from scipy.optimize import linprog

    out = np.zeros((6, 2))
    for axis in range(6):
        others = [k for k in range(6) if k != axis]
        for col, sign in enumerate((1.0, -1.0)):
            res = linprog(
                -sign * B[axis],
                A_eq=B[others], b_eq=np.zeros(5),
                bounds=[(0.0, u_max)] * B.shape[1],
            )
            out[axis, col] = -res.fun if res.success else 0.0
    return out
