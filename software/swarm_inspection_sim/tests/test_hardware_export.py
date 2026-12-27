"""Tests for the unified config loader and hardware artifact exports."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from swarm_inspection_sim.integration.hardware_export import (
    UnifiedConfig,
    export_all_artifacts,
    export_firmware_gimbal_header,
    export_firmware_gimbal_json,
    export_thruster_placement_csv,
    load_unified_config,
)

REPO_ROOT = Path(__file__).parent.parent
CONFIG_PATH = REPO_ROOT / "config" / "drone_config.yaml"


@pytest.fixture
def cfg() -> UnifiedConfig:
    return load_unified_config(CONFIG_PATH)


class TestUnifiedConfig:
    def test_loads_raw_yaml(self, cfg: UnifiedConfig):
        assert "drone" in cfg.raw
        assert "control" in cfg.raw
        assert "thruster_layout" in cfg.raw
        assert "hardware_model" in cfg.raw

    def test_drone_section(self, cfg: UnifiedConfig):
        assert cfg.drone["mass_kg"] == pytest.approx(9.96)
        assert cfg.drone["bus_radius_m"] == 0.15

    def test_control_section_has_gains(self, cfg: UnifiedConfig):
        assert "pos_kp" in cfg.control
        assert "att_kp" in cfg.control

    def test_damping_gains_are_positive(self, cfg: UnifiedConfig):
        pos_kd, att_kd = cfg.damping_gains()
        assert pos_kd > 0
        assert att_kd > 0

    def test_damping_matches_expected_formula(self, cfg: UnifiedConfig):
        """kd = 2 * sqrt(kp * I) * damping_ratio — verify the formula."""
        pos_kd, att_kd = cfg.damping_gains()
        ratio = float(cfg.control.get("damping_ratio", 0.9))
        expected_pos_kd = 2.0 * np.sqrt(cfg.control["pos_kp"] * cfg.drone["mass_kg"]) * ratio
        Ibar = float(np.mean(cfg.drone["inertia_kg_m2"]))
        expected_att_kd = 2.0 * np.sqrt(cfg.control["att_kp"] * Ibar) * ratio
        assert abs(pos_kd - expected_pos_kd) < 1e-9
        assert abs(att_kd - expected_att_kd) < 1e-9

    def test_build_thruster_layout_has_12_thrusters(self, cfg: UnifiedConfig):
        layout = cfg.build_thruster_layout().compute()
        assert layout.n_thrusters == 12
        assert layout.B.shape == (6, 12)

    def test_build_thruster_layout_full_rank(self, cfg: UnifiedConfig):
        layout = cfg.build_thruster_layout().compute()
        assert layout.B_rank == 6  # full 6-DOF authority


class TestThrusterPlacementCSV:
    def test_csv_has_12_rows(self, cfg: UnifiedConfig, tmp_path: Path):
        out = tmp_path / "placement.csv"
        export_thruster_placement_csv(cfg, out)
        lines = out.read_text().splitlines()
        # 1 header + 12 thruster rows
        assert len(lines) == 13

    def test_csv_columns(self, cfg: UnifiedConfig, tmp_path: Path):
        out = tmp_path / "placement.csv"
        export_thruster_placement_csv(cfg, out)
        header = out.read_text().splitlines()[0].split(",")
        for col in ("id", "label", "ring", "x_mm", "y_mm", "z_mm", "dir_x", "dir_y", "dir_z", "max_thrust_N"):
            assert col in header

    def test_csv_positions_on_bus_radius(self, cfg: UnifiedConfig, tmp_path: Path):
        out = tmp_path / "placement.csv"
        export_thruster_placement_csv(cfg, out)
        lines = out.read_text().splitlines()[1:]
        bus_radius_mm = cfg.drone["bus_radius_m"] * 1000.0
        for line in lines:
            parts = line.split(",")
            x, y = float(parts[3]), float(parts[4])
            r = np.sqrt(x * x + y * y)
            assert abs(r - bus_radius_mm) < 0.1


class TestFirmwareJSON:
    def test_json_parses(self, cfg: UnifiedConfig, tmp_path: Path):
        out = tmp_path / "gimbal.json"
        export_firmware_gimbal_json(cfg, out)
        payload = json.loads(out.read_text())
        assert payload["mcu"] == "XIAO_ESP32S3"
        assert payload["imu"] == "BNO055"
        assert "controller" in payload
        assert "gimbals" in payload

    def test_controller_gains_match_yaml(self, cfg: UnifiedConfig, tmp_path: Path):
        out = tmp_path / "gimbal.json"
        export_firmware_gimbal_json(cfg, out)
        payload = json.loads(out.read_text())
        assert abs(payload["controller"]["pos_kp"] - cfg.control["pos_kp"]) < 1e-9
        assert abs(payload["controller"]["att_kp"] - cfg.control["att_kp"]) < 1e-9
        # kd computed via damping_gains()
        pos_kd, att_kd = cfg.damping_gains()
        assert abs(payload["controller"]["pos_kd"] - pos_kd) < 1e-9
        assert abs(payload["controller"]["att_kd"] - att_kd) < 1e-9

    def test_scale_applied_to_bus(self, cfg: UnifiedConfig, tmp_path: Path):
        out = tmp_path / "gimbal.json"
        export_firmware_gimbal_json(cfg, out)
        payload = json.loads(out.read_text())
        scale = cfg.hardware_model["scale"]
        expected_bus_r = cfg.drone["bus_radius_m"] * scale
        assert abs(payload["bus"]["radius_m"] - expected_bus_r) < 1e-9

    def test_gimbal_entries_have_unique_pins(self, cfg: UnifiedConfig, tmp_path: Path):
        out = tmp_path / "gimbal.json"
        export_firmware_gimbal_json(cfg, out)
        payload = json.loads(out.read_text())
        pins = set()
        for g in payload["gimbals"]:
            for pin_key in ("pitch_pin", "yaw_pin"):
                assert g[pin_key] not in pins, f"Duplicate pin {g[pin_key]}"
                pins.add(g[pin_key])

    def test_gimbal_positions_scaled(self, cfg: UnifiedConfig, tmp_path: Path):
        """Each gimbal position should lie on the scaled bus surface.

        Tolerance: positions are rounded to 5 decimal places (10 um) in the
        JSON file for human readability, so radius error of up to ~1.5e-5 m
        (worst case sqrt(2)*5e-6 + a small bias) is expected. Anything larger
        would indicate a real bug.
        """
        out = tmp_path / "gimbal.json"
        export_firmware_gimbal_json(cfg, out)
        payload = json.loads(out.read_text())
        scaled_bus_r = cfg.drone["bus_radius_m"] * cfg.hardware_model["scale"]
        for g in payload["gimbals"]:
            px, py = g["position_m"][0], g["position_m"][1]
            r = np.sqrt(px * px + py * py)
            assert abs(r - scaled_bus_r) < 2e-5


class TestFirmwareHeader:
    def test_header_has_guards(self, cfg: UnifiedConfig, tmp_path: Path):
        out = tmp_path / "gimbal.h"
        export_firmware_gimbal_header(cfg, out)
        text = out.read_text()
        assert "#ifndef SPACEBUDDY_GIMBAL_CONFIG_H" in text
        assert "#define SPACEBUDDY_GIMBAL_CONFIG_H" in text
        assert "#endif" in text

    def test_header_has_required_defines(self, cfg: UnifiedConfig, tmp_path: Path):
        out = tmp_path / "gimbal.h"
        export_firmware_gimbal_header(cfg, out)
        text = out.read_text()
        for define in (
            "SB_POS_KP", "SB_POS_KD", "SB_ATT_KP", "SB_ATT_KD",
            "SB_FORCE_MAX_N", "SB_TORQUE_MAX_NM", "SB_SAFETY_RADIUS", "SB_K_REP",
            "SB_SERVO_US_MIN", "SB_SERVO_US_MAX",
            "SB_NUM_GIMBALS", "sb_gimbal_t", "SB_GIMBALS",
        ):
            assert define in text, f"Missing define {define}"

    def test_num_gimbals_matches_yaml(self, cfg: UnifiedConfig, tmp_path: Path):
        out = tmp_path / "gimbal.h"
        export_firmware_gimbal_header(cfg, out)
        text = out.read_text()
        n = cfg.gimbal_thrusters.get("num_gimbaled", 4)
        assert f"#define SB_NUM_GIMBALS    {n}" in text


class TestExportAllArtifacts:
    def test_creates_expected_tree(self, cfg: UnifiedConfig, tmp_path: Path):
        paths = export_all_artifacts(cfg, tmp_path)
        assert paths["thruster_csv"].exists()
        assert paths["firmware_json"].exists()
        assert paths["firmware_header"].exists()
        # Nozzle DXF may be skipped if rocketcea is missing — tolerate absence
        assert (tmp_path / "designs" / "exports" / "thruster_placement.csv").exists()
        assert (tmp_path / "firmware" / "gimbal_config.json").exists()
        assert (tmp_path / "firmware" / "gimbal_config.h").exists()

    def test_idempotent(self, cfg: UnifiedConfig, tmp_path: Path):
        """Two runs from the same config should produce identical byte-for-byte output."""
        paths1 = export_all_artifacts(cfg, tmp_path / "run1")
        paths2 = export_all_artifacts(cfg, tmp_path / "run2")
        for key in ("thruster_csv", "firmware_json", "firmware_header"):
            if key in paths1 and key in paths2:
                b1 = paths1[key].read_bytes()
                b2 = paths2[key].read_bytes()
                assert b1 == b2, f"{key} not idempotent"


class TestSingleSourceOfTruth:
    def test_yaml_edit_propagates_to_firmware(self, cfg: UnifiedConfig, tmp_path: Path):
        """Tweak pos_kp in the YAML, regenerate, and verify firmware header picks it up."""
        modified = dict(cfg.raw)
        modified["control"] = dict(modified["control"])
        modified["control"]["pos_kp"] = 99.0

        modified_yaml = tmp_path / "drone_config.yaml"
        with modified_yaml.open("w") as fh:
            yaml.safe_dump(modified, fh)

        new_cfg = load_unified_config(modified_yaml)
        assert new_cfg.control["pos_kp"] == 99.0
        header_path = tmp_path / "gimbal.h"
        export_firmware_gimbal_header(new_cfg, header_path)
        text = header_path.read_text()
        assert "SB_POS_KP         99.000000f" in text
