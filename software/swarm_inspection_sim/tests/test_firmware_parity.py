"""Static parity tests: firmware C++ math matches the Python sim.

These tests do not compile or run the C++ code (the XIAO toolchain isn't
required to be installed for `pytest` to pass). Instead they read the C++
header files as text and verify two structural invariants that must hold
for the firmware to behave like the Python sim:

  1. The body-frame error quaternion uses the order  q_current* * q_desired,
     NOT the world-frame  q_desired * q_current*  variant. The two compute
     different values when body axes are not world-aligned (the bug we
     hunted earlier this session). The C++ code must agree with Python.

  2. The PD law uses  tau = kp * q_err.vec - kd * (omega - omega_ref),
     with the SAME sign on the kp and kd terms as the Python implementation.

  3. Auto-generated gimbal_config.h must reflect the current YAML config so
     the firmware and the simulation use the same gains. We verify this by
     re-running the export against drone_config.yaml in a tmp dir and
     comparing to the checked-in copy alongside the sketch.
"""

from pathlib import Path

import pytest

from swarm_inspection_sim.integration.hardware_export import (
    export_firmware_gimbal_header,
    load_unified_config,
)

REPO_ROOT = Path(__file__).parent.parent.parent.parent  # repo root
SKETCH_DIR = REPO_ROOT / "hardware" / "firmware" / "spacebuddy_demo"
QUAT_HEADER = SKETCH_DIR / "sb_quaternion.h"
PD_HEADER = SKETCH_DIR / "sb_attitude_pd.h"
GIMBAL_HEADER = SKETCH_DIR / "gimbal_config.h"
YAML_CONFIG = REPO_ROOT / "software" / "swarm_inspection_sim" / "config" / "drone_config.yaml"


@pytest.fixture(scope="module")
def quat_text() -> str:
    assert QUAT_HEADER.exists(), f"sb_quaternion.h missing at {QUAT_HEADER}"
    return QUAT_HEADER.read_text()


@pytest.fixture(scope="module")
def pd_text() -> str:
    assert PD_HEADER.exists(), f"sb_attitude_pd.h missing at {PD_HEADER}"
    return PD_HEADER.read_text()


@pytest.fixture(scope="module")
def gimbal_text() -> str:
    assert GIMBAL_HEADER.exists(), f"gimbal_config.h missing at {GIMBAL_HEADER}"
    return GIMBAL_HEADER.read_text()


# ----------------------------------------------------------------------------
# Body-frame error quaternion convention
# ----------------------------------------------------------------------------


class TestBodyFrameErrorConvention:
    def test_uses_current_conjugate_then_desired(self, quat_text: str):
        """sb_quat_error must compute q_current* * q_desired (body-frame)."""
        # Look for the implementation block
        assert "sb_quat_error" in quat_text
        # The body-frame form must call sb_quat_mult(sb_quat_conjugate(q_current), q_desired)
        assert "sb_quat_mult(sb_quat_conjugate(q_current), q_desired)" in quat_text, (
            "sb_quat_error must use body-frame convention "
            "q_current* * q_desired, not q_desired * q_current*"
        )

    def test_does_not_use_world_frame_form(self, quat_text: str):
        """The world-frame form (the bug we squashed) must not appear."""
        assert "sb_quat_mult(q_desired, sb_quat_conjugate(q_current))" not in quat_text

    def test_negates_for_shortest_arc(self, quat_text: str):
        """Sign-flip when scalar part is negative."""
        assert "if (e.w < 0.0f)" in quat_text


# ----------------------------------------------------------------------------
# PD law sign convention
# ----------------------------------------------------------------------------


class TestAttitudePDLaw:
    def test_kp_term_positive_kd_term_negative(self, pd_text: str):
        """tau = kp * q_err.vec - kd * (omega - omega_ref)"""
        # Match the three torque component lines
        for axis in ("x", "y", "z"):
            line = f"tau.{axis} = gains.kp * e.{axis} - gains.kd * (omega_body.{axis} - omega_ref.{axis});"
            assert line in pd_text, f"Missing PD law for {axis}: expected {line!r}"

    def test_torque_max_saturation(self, pd_text: str):
        """Torque saturation must clip per-axis to ±torque_max."""
        assert "sb_clipf(tau.x, -gains.torque_max, gains.torque_max)" in pd_text


# ----------------------------------------------------------------------------
# Gimbal config drift detection
# ----------------------------------------------------------------------------


class TestGimbalConfigInLockstep:
    def test_header_matches_yaml(self, tmp_path: Path):
        """Regenerating the header from the canonical YAML must match the sketch copy.

        This is the safety net for the "single source of truth" claim. If
        someone hand-edits gimbal_config.h, this test will catch the drift.
        """
        cfg = load_unified_config(YAML_CONFIG)
        regenerated = tmp_path / "gimbal_config.h"
        export_firmware_gimbal_header(cfg, regenerated)
        sketch_text = GIMBAL_HEADER.read_text()
        regen_text = regenerated.read_text()
        assert sketch_text == regen_text, (
            "gimbal_config.h in spacebuddy_demo/ has drifted from drone_config.yaml. "
            "Re-run hardware_export.py to regenerate."
        )

    def test_required_defines_present(self, gimbal_text: str):
        for define in (
            "SB_NUM_GIMBALS",
            "SB_POS_KP", "SB_POS_KD", "SB_ATT_KP", "SB_ATT_KD",
            "SB_TORQUE_MAX_NM",
            "SB_SERVO_US_MIN", "SB_SERVO_US_MAX",
            "SB_CONTROL_LOOP_HZ",
            "SB_GIMBALS",
        ):
            assert define in gimbal_text


# ----------------------------------------------------------------------------
# Sketch hygiene
# ----------------------------------------------------------------------------


class TestSketchStructure:
    def test_sketch_includes_all_three_headers(self):
        sketch = (SKETCH_DIR / "spacebuddy_demo.ino").read_text()
        for header in ("gimbal_config.h", "sb_quaternion.h", "sb_attitude_pd.h", "sb_gimbal_map.h"):
            assert f'#include "{header}"' in sketch, f"Sketch missing #include {header}"

    def test_sketch_calls_attitude_pd(self):
        sketch = (SKETCH_DIR / "spacebuddy_demo.ino").read_text()
        assert "sb_attitude_pd(" in sketch

    def test_sketch_uses_control_loop_hz(self):
        sketch = (SKETCH_DIR / "spacebuddy_demo.ino").read_text()
        assert "SB_CONTROL_LOOP_HZ" in sketch
