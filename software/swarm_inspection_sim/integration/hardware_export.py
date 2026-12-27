"""Unified config loader + hardware artifact export.

Reads drone_config.yaml (the single source of truth for the SpaceBuddy
Arch Angel) and regenerates every downstream artifact the rest of the
program depends on:

  1. Simulation layout:
     ThrusterLayout / GimbaledThrusterLayout instances built from YAML
  2. CAD artifacts:
     - Rao bell nozzle contour DXF for Fusion 360 import
     - Thruster placement CSV (position + direction for each nozzle)
  3. Firmware artifacts (for the XIAO ESP32-S3 running on the 3D printed
     working model of the Arch Angel):
     - gimbal_config.json  : JSON for runtime-loadable config
     - gimbal_config.h     : C++ header with #define constants

By driving everything from the YAML we keep the simulation, the CAD model,
and the firmware in lockstep. Tweak one value (e.g. a cant angle), re-run
the export script, and every downstream artifact regenerates.

Usage
-----
    python -m swarm_inspection_sim.integration.hardware_export --help

Or call the functions directly from a script:

    from swarm_inspection_sim.integration.hardware_export import (
        load_unified_config, export_all_artifacts,
    )
    cfg = load_unified_config("software/swarm_inspection_sim/config/drone_config.yaml")
    export_all_artifacts(cfg, out_root=Path("hardware"))
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from swarm_inspection_sim.sim.propulsion.chemical_thruster_model import (
    ChemicalThrusterModel,
)
from swarm_inspection_sim.sim.propulsion.nozzle_geometry import NozzleContourGenerator
from swarm_inspection_sim.sim.propulsion.thruster_layout import (
    GimbaledThrusterLayout,
    HybridThrusterLayout,
    ThrusterLayout,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Unified config dataclass
# ---------------------------------------------------------------------------


@dataclass
class UnifiedConfig:
    """Typed view over drone_config.yaml. Every other export reads from here."""

    raw: dict = field(default_factory=dict)

    # Top-level getters that pull from raw for convenience.
    @property
    def drone(self) -> dict:
        return self.raw["drone"]

    @property
    def control(self) -> dict:
        return self.raw.get("control", {})

    @property
    def thruster_layout(self) -> dict:
        return self.raw.get("thruster_layout", {})

    @property
    def gimbal_thrusters(self) -> dict:
        return self.raw.get("gimbal_thrusters", {})

    @property
    def rotate_tilt_gimbal(self) -> dict:
        return self.raw.get("rotate_tilt_gimbal", {})

    @property
    def nozzle_geometry(self) -> dict:
        return self.raw.get("nozzle_geometry", {})

    @property
    def chemical_thrusters(self) -> dict:
        return self.raw.get("chemical_thrusters", {})

    @property
    def hardware_model(self) -> dict:
        return self.raw.get("hardware_model", {})

    # Concrete factories for the sim-side objects.
    def build_thruster_layout(self) -> ThrusterLayout | HybridThrusterLayout:
        """Every thruster on the vehicle.

        A ``fixed_positions`` list in the YAML gives the hybrid layout of the
        CAD model. Without it, the original dual ring is built.
        """
        cfg = {
            "bus_radius_m": self.drone["bus_radius_m"],
            "bus_height_m": self.drone["bus_height_m"],
            "max_thrust_N": self.drone["thruster_max_force_N"],
            **self.thruster_layout,
        }
        if "fixed_positions" in cfg:
            return HybridThrusterLayout(cfg, self.build_gimbaled_layout())
        return ThrusterLayout(cfg)

    def build_gimbaled_layout(self) -> GimbaledThrusterLayout:
        cfg = dict(self.gimbal_thrusters)
        cfg.update({
            "bus_radius_m": self.drone["bus_radius_m"],
            "bus_height_m": self.drone["bus_height_m"],
            "max_thrust_N": self.drone["thruster_max_force_N"],
            "n_gimbaled": self.gimbal_thrusters.get("num_gimbaled", 4),
            "positions": self.gimbal_thrusters.get("tetrahedral_positions", []),
        })
        return GimbaledThrusterLayout(cfg)

    def damping_gains(self) -> tuple[float, float]:
        """Return (pos_kd, att_kd) computed from pos_kp / att_kp and mass/inertia.

        kd = 2 * sqrt(kp * inertia) * damping_ratio
        """
        mass = float(self.drone["mass_kg"])
        Ibar = float(np.mean(self.drone["inertia_kg_m2"]))
        ratio = float(self.control.get("damping_ratio", 0.9))
        pos_kd = 2.0 * np.sqrt(self.control["pos_kp"] * mass) * ratio
        att_kd = 2.0 * np.sqrt(self.control["att_kp"] * Ibar) * ratio
        return float(pos_kd), float(att_kd)


def load_unified_config(path: str | Path) -> UnifiedConfig:
    """Read drone_config.yaml and return a UnifiedConfig wrapper."""
    path = Path(path)
    with path.open("r") as fh:
        raw = yaml.safe_load(fh)
    return UnifiedConfig(raw=raw)


# ---------------------------------------------------------------------------
# CAD exports
# ---------------------------------------------------------------------------


def export_thruster_placement_csv(
    cfg: UnifiedConfig, out_path: Path
) -> Path:
    """Write a CSV with position, direction, and label for every thruster.

    Directions point along the exhaust. Gimbaled thrusters are at gimbal zero.

    Consumed by Fusion 360 placement scripts to drop nozzles at the right
    locations. Units: millimetres for positions, unit vector for directions.
    """
    layout = cfg.build_thruster_layout().compute()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "id", "label", "ring",
            "x_mm", "y_mm", "z_mm",
            "dir_x", "dir_y", "dir_z",
            "max_thrust_N",
        ])
        for i in range(layout.n_thrusters):
            pos = layout.positions[i] * 1000.0  # m to mm
            d = layout.directions[i]
            ring = "upper" if i in layout.upper_indices else "lower"
            writer.writerow([
                i, layout.labels[i], ring,
                f"{pos[0]:.3f}", f"{pos[1]:.3f}", f"{pos[2]:.3f}",
                f"{d[0]:.6f}", f"{d[1]:.6f}", f"{d[2]:.6f}",
                f"{layout.max_thrust_N:.4f}",
            ])
    logger.info("Wrote %s (%d thruster rows)", out_path, layout.n_thrusters)
    return out_path


def export_nozzle_dxf(
    cfg: UnifiedConfig,
    out_path: Path,
    propellant_block: str = "cold_gas_n2",
) -> Path:
    """Generate a Rao bell contour DXF that matches the simulation's nozzle.

    Pulls the selected propellant block from chemical_thrusters:, runs the
    ChemicalThrusterModel to get performance numbers, then hands those to
    NozzleContourGenerator for the DXF export.

    Parameters
    ----------
    propellant_block : str
        Key under chemical_thrusters: in the YAML (e.g. cold_gas_n2,
        monoprop_n2h4, biprop_mmh_n2o4). cold_gas_n2 is the safest default
        because it has no combustion chemistry dependencies.
    """
    cts = cfg.chemical_thrusters
    if propellant_block not in cts:
        raise KeyError(
            f"propellant block '{propellant_block}' not found in chemical_thrusters. "
            f"Available: {sorted(cts.keys())}"
        )
    block = cts[propellant_block]
    thruster = ChemicalThrusterModel(block)
    perf = thruster.compute_performance()

    gen = NozzleContourGenerator(cfg.nozzle_geometry)
    contour = gen.compute(
        perf=perf,
        thrust_N=float(cfg.drone["thruster_max_force_N"]),
        Pc_bar=float(block["chamber_pressure_bar"]),
        epsilon=float(block["expansion_ratio"]),
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gen.to_dxf(contour, str(out_path))
    logger.info("Wrote %s (Rao bell contour, %s)", out_path, propellant_block)
    return out_path


# ---------------------------------------------------------------------------
# Firmware exports (for the XIAO ESP32-S3 running on the 3D printed model)
# ---------------------------------------------------------------------------


def export_firmware_gimbal_json(cfg: UnifiedConfig, out_path: Path) -> Path:
    """Export gimbal servo + controller config as JSON for the firmware.

    Schema
    ------
    {
      "mcu": "XIAO_ESP32S3",
      "imu": "BNO055",
      "control_loop_hz": 50,
      "scale": 0.5,
      "bus": {"radius_m": 0.075, "height_m": 0.06},
      "controller": {
        "pos_kp", "pos_kd", "att_kp", "att_kd",
        "force_max_N", "torque_max_Nm",
        "safety_radius_m", "k_rep"
      },
      "servos": {
        "pulse_us_min", "pulse_us_mid", "pulse_us_max", "deg_per_axis"
      },
      "gimbals": [
        {"id": 0, "label": "G0_000_upper",
         "position_m": [x, y, z],
         "nominal_direction": [dx, dy, dz],
         "pitch_pin": 0, "yaw_pin": 1},
        ...
      ]
    }
    """
    gim_layout = cfg.build_gimbaled_layout().compute()
    hw = cfg.hardware_model
    ctl = cfg.control
    scale = float(hw.get("scale", 1.0))
    pos_kd, att_kd = cfg.damping_gains()

    gimbals = []
    for i in range(gim_layout.n_thrusters):
        pos_scaled = gim_layout.positions[i] * scale
        gimbals.append({
            "id": i,
            "label": gim_layout.labels[i],
            "position_m": [round(float(x), 5) for x in pos_scaled],
            "nominal_direction": [round(float(x), 6) for x in gim_layout.nominal_directions[i]],
            # Pitch uses even GPIO indices, yaw odd. 8 servos total for 4 gimbals.
            "pitch_pin": 2 * i,
            "yaw_pin": 2 * i + 1,
        })

    payload: dict[str, Any] = {
        "mcu": hw.get("mcu", "XIAO_ESP32S3"),
        "imu": hw.get("imu", "BNO055"),
        "control_loop_hz": int(hw.get("control_loop_hz", 50)),
        "scale": scale,
        "bus": {
            "radius_m": float(cfg.drone["bus_radius_m"]) * scale,
            "height_m": float(cfg.drone["bus_height_m"]) * scale,
        },
        "controller": {
            "pos_kp": float(ctl["pos_kp"]),
            "pos_kd": pos_kd,
            "att_kp": float(ctl["att_kp"]),
            "att_kd": att_kd,
            "force_max_N": float(ctl["force_max_N"]),
            "torque_max_Nm": float(ctl["torque_max_Nm"]),
            "safety_radius_m": float(ctl["safety_radius_m"]),
            "k_rep": float(ctl["k_rep"]),
        },
        "servos": {
            "pulse_us_min": int(hw.get("servo_pulse_us_min", 500)),
            "pulse_us_mid": int(hw.get("servo_pulse_us_mid", 1500)),
            "pulse_us_max": int(hw.get("servo_pulse_us_max", 2500)),
            "deg_per_axis": int(hw.get("servo_deg_per_axis", 90)),
        },
        "gimbals": gimbals,
    }

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    logger.info("Wrote %s (%d gimbals)", out_path, len(gimbals))
    return out_path


def export_firmware_gimbal_header(cfg: UnifiedConfig, out_path: Path) -> Path:
    """C++ header with #define constants for the XIAO ESP32-S3 firmware.

    The header is generated from the same YAML as the JSON config above.
    Include it in Arduino sketches or ESP-IDF projects for compile-time
    configuration that stays in lockstep with the simulation.
    """
    gim_layout = cfg.build_gimbaled_layout().compute()
    hw = cfg.hardware_model
    ctl = cfg.control
    scale = float(hw.get("scale", 1.0))
    pos_kd, att_kd = cfg.damping_gains()

    lines: list[str] = [
        "// Auto-generated by hardware_export.py",
        "// Do NOT edit by hand. Source: software/swarm_inspection_sim/config/drone_config.yaml",
        "",
        "#ifndef SPACEBUDDY_GIMBAL_CONFIG_H",
        "#define SPACEBUDDY_GIMBAL_CONFIG_H",
        "",
        f"#define SB_MCU_NAME       \"{hw.get('mcu', 'XIAO_ESP32S3')}\"",
        f"#define SB_IMU_NAME       \"{hw.get('imu', 'BNO055')}\"",
        f"#define SB_CONTROL_LOOP_HZ {int(hw.get('control_loop_hz', 50))}",
        f"#define SB_SCALE          {scale:.6f}f",
        "",
        "// Physical bus (scaled)",
        f"#define SB_BUS_RADIUS_M   {float(cfg.drone['bus_radius_m']) * scale:.6f}f",
        f"#define SB_BUS_HEIGHT_M   {float(cfg.drone['bus_height_m']) * scale:.6f}f",
        "",
        "// Controller gains (must match Python CenteringPolicy)",
        f"#define SB_POS_KP         {float(ctl['pos_kp']):.6f}f",
        f"#define SB_POS_KD         {pos_kd:.6f}f",
        f"#define SB_ATT_KP         {float(ctl['att_kp']):.6f}f",
        f"#define SB_ATT_KD         {att_kd:.6f}f",
        f"#define SB_FORCE_MAX_N    {float(ctl['force_max_N']):.6f}f",
        f"#define SB_TORQUE_MAX_NM  {float(ctl['torque_max_Nm']):.6f}f",
        f"#define SB_SAFETY_RADIUS  {float(ctl['safety_radius_m']):.6f}f",
        f"#define SB_K_REP          {float(ctl['k_rep']):.6f}f",
        "",
        "// Servo pulse limits",
        f"#define SB_SERVO_US_MIN   {int(hw.get('servo_pulse_us_min', 500))}",
        f"#define SB_SERVO_US_MID   {int(hw.get('servo_pulse_us_mid', 1500))}",
        f"#define SB_SERVO_US_MAX   {int(hw.get('servo_pulse_us_max', 2500))}",
        f"#define SB_SERVO_DEG_PER_AXIS {int(hw.get('servo_deg_per_axis', 90))}",
        "",
        f"#define SB_NUM_GIMBALS    {gim_layout.n_thrusters}",
        "",
        "// Gimbal GPIO pin map (pitch_pin, yaw_pin) per gimbal",
        "typedef struct {",
        "    int id;",
        "    int pitch_pin;",
        "    int yaw_pin;",
        "    float position_m[3];",
        "    float nominal_direction[3];",
        "} sb_gimbal_t;",
        "",
        "static const sb_gimbal_t SB_GIMBALS[SB_NUM_GIMBALS] = {",
    ]
    for i in range(gim_layout.n_thrusters):
        pos_scaled = gim_layout.positions[i] * scale
        d = gim_layout.nominal_directions[i]
        lines.append(
            f"    {{ .id={i}, .pitch_pin={2 * i}, .yaw_pin={2 * i + 1}, "
            f".position_m={{ {pos_scaled[0]:.6f}f, {pos_scaled[1]:.6f}f, {pos_scaled[2]:.6f}f }}, "
            f".nominal_direction={{ {d[0]:.6f}f, {d[1]:.6f}f, {d[2]:.6f}f }} }},"
        )
    lines.extend([
        "};",
        "",
        "#endif  // SPACEBUDDY_GIMBAL_CONFIG_H",
        "",
    ])

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines))
    logger.info("Wrote %s", out_path)
    return out_path


# ---------------------------------------------------------------------------
# One-shot export
# ---------------------------------------------------------------------------


def export_all_artifacts(
    cfg: UnifiedConfig,
    out_root: Path,
    propellant_block: str = "cold_gas_n2",
) -> dict[str, Path]:
    """Regenerate every downstream artifact from the unified config.

    Layout
    ------
        out_root/
          designs/exports/
            thruster_placement.csv
            nozzle_contour.dxf
          firmware/
            gimbal_config.json
            gimbal_config.h
    """
    out_root = Path(out_root)
    designs_dir = out_root / "designs" / "exports"
    firmware_dir = out_root / "firmware"

    paths: dict[str, Path] = {}
    paths["thruster_csv"] = export_thruster_placement_csv(
        cfg, designs_dir / "thruster_placement.csv"
    )
    try:
        paths["nozzle_dxf"] = export_nozzle_dxf(
            cfg, designs_dir / "nozzle_contour.dxf", propellant_block=propellant_block
        )
    except Exception as exc:  # noqa: BLE001 — degrade gracefully if rocketcea missing
        logger.warning("Nozzle DXF export skipped: %s", exc)
    paths["firmware_json"] = export_firmware_gimbal_json(
        cfg, firmware_dir / "gimbal_config.json"
    )
    paths["firmware_header"] = export_firmware_gimbal_header(
        cfg, firmware_dir / "gimbal_config.h"
    )
    return paths


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("software/swarm_inspection_sim/config/drone_config.yaml"),
        help="Path to drone_config.yaml",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("hardware"),
        help="Root directory for exported artifacts",
    )
    parser.add_argument(
        "--propellant",
        default="cold_gas_n2",
        help="chemical_thrusters block name to use for the nozzle DXF",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    cfg = load_unified_config(args.config)
    paths = export_all_artifacts(cfg, args.out_root, propellant_block=args.propellant)
    for name, path in paths.items():
        logger.info("  %s: %s", name, path)


if __name__ == "__main__":
    main()
