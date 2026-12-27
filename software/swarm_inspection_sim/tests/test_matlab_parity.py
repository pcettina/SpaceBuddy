"""Static parity tests: MATLAB port mirrors the Python closed-loop stack.

Like test_firmware_parity.py, these tests do not execute MATLAB (we can't
assume a MATLAB license is available in CI). Instead they read the .m files
as text and verify structural invariants that must hold for the MATLAB port
to behave like the Python sim:

  1. quat_error_body uses the body-frame form  q_current^(-1) * q_desired,
     not the world-frame form  q_desired * q_current^(-1). The sign of this
     matters whenever body and world axes are misaligned.

  2. quat_pd_torque uses the canonical sign convention
         tau = kp * q_err(2:4) - kd * (omega_body - omega_ref)
     matching the Python QuaternionPDController.compute_torque.

  3. rigid_body_step implements classical RK4 with the four-stage weighted
     combine and a trailing quaternion renormalization.

  4. Every MATLAB function has a working Python counterpart listed in the
     README, so the two stacks cannot silently drift.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
GNC_CONTROL = REPO_ROOT / "software" / "swarm_inspection_sim" / "gnc" / "control"
GNC_GUIDANCE = REPO_ROOT / "software" / "swarm_inspection_sim" / "gnc" / "guidance"
SIM_PHYSICS = REPO_ROOT / "software" / "swarm_inspection_sim" / "sim" / "physics"
INTEGRATION = REPO_ROOT / "software" / "swarm_inspection_sim" / "integration"


def _read(p: Path) -> str:
    assert p.exists(), f"MATLAB file missing: {p}"
    return p.read_text()


# ----------------------------------------------------------------------------
# Quaternion helpers exist and have the right public signature
# ----------------------------------------------------------------------------


class TestMatlabFilesExist:
    @pytest.mark.parametrize(
        "rel",
        [
            "gnc/control/quat_mult.m",
            "gnc/control/quat_conjugate.m",
            "gnc/control/quat_error_body.m",
            "gnc/control/quat_pd_torque.m",
            "gnc/control/position_pd_force.m",
            "gnc/guidance/look_at_quaternion.m",
            "gnc/guidance/ring_slot.m",
            "sim/physics/state_derivatives.m",
            "sim/physics/rigid_body_step.m",
            "integration/demo_target_centering.m",
        ],
    )
    def test_exists(self, rel: str):
        p = REPO_ROOT / "software" / "swarm_inspection_sim" / rel
        assert p.exists(), f"MATLAB file missing: {rel}"


# ----------------------------------------------------------------------------
# Body-frame error convention (the bug we hunted)
# ----------------------------------------------------------------------------


class TestBodyFrameConvention:
    def test_quat_error_body_uses_current_conjugate_then_desired(self):
        text = _read(GNC_CONTROL / "quat_error_body.m")
        assert "quat_mult(quat_conjugate(q_current), q_desired)" in text, (
            "quat_error_body.m must compute q_current^(-1) * q_desired "
            "(body-frame), not q_desired * q_current^(-1) (world-frame). "
            "See the Python test_closed_loop_body_frame_regression."
        )

    def test_quat_error_body_does_not_use_world_frame(self):
        text = _read(GNC_CONTROL / "quat_error_body.m")
        assert "quat_mult(q_desired, quat_conjugate(q_current))" not in text

    def test_quat_error_body_flips_on_negative_scalar(self):
        text = _read(GNC_CONTROL / "quat_error_body.m")
        assert "if q_err(1) < 0" in text
        assert "q_err = -q_err" in text


# ----------------------------------------------------------------------------
# PD law sign convention
# ----------------------------------------------------------------------------


class TestPDLaw:
    def test_attitude_pd_formula(self):
        text = _read(GNC_CONTROL / "quat_pd_torque.m")
        # tau = kp * q_err(2:4) - kd * e_omega
        assert "tau_body = kp * q_err(2:4) - kd * e_omega" in text

    def test_attitude_pd_error_uses_body_frame(self):
        """quat_pd_torque must call quat_error_body (not some world-frame helper)."""
        text = _read(GNC_CONTROL / "quat_pd_torque.m")
        assert "quat_error_body(q_current, q_desired)" in text

    def test_position_pd_formula(self):
        text = _read(GNC_CONTROL / "position_pd_force.m")
        assert "f_world = kp * e_pos + kd * e_vel" in text
        assert "e_pos = pos_desired - pos" in text
        assert "e_vel = vel_desired - vel" in text


# ----------------------------------------------------------------------------
# RK4 integrator
# ----------------------------------------------------------------------------


class TestRK4:
    def test_state_derivatives_returns_13_elements(self):
        text = _read(SIM_PHYSICS / "state_derivatives.m")
        assert "dydt = [vel; q_dot; a; alpha]" in text

    def test_rigid_body_step_calls_four_stages(self):
        text = _read(SIM_PHYSICS / "rigid_body_step.m")
        for stage in ("k1 = state_derivatives", "k2 = state_derivatives",
                      "k3 = state_derivatives", "k4 = state_derivatives"):
            assert stage in text, f"Missing RK4 stage: {stage}"

    def test_rk4_uses_standard_weighted_combine(self):
        text = _read(SIM_PHYSICS / "rigid_body_step.m")
        assert "(dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)" in text

    def test_rk4_renormalizes_quaternion(self):
        text = _read(SIM_PHYSICS / "rigid_body_step.m")
        assert "state_new(4:7) = q / norm(q)" in text


# ----------------------------------------------------------------------------
# Quaternion math
# ----------------------------------------------------------------------------


class TestQuatMath:
    def test_hamilton_product_formula(self):
        """The 4 components of quat_mult must match the Python _quat_mult."""
        text = _read(GNC_CONTROL / "quat_mult.m")
        expected_lines = [
            "w1*w2 - x1*x2 - y1*y2 - z1*z2",
            "w1*x2 + x1*w2 + y1*z2 - z1*y2",
            "w1*y2 - x1*z2 + y1*w2 + z1*x2",
            "w1*z2 + x1*y2 - y1*x2 + z1*w2",
        ]
        for line in expected_lines:
            assert line in text, f"Missing Hamilton component: {line}"

    def test_conjugate_formula(self):
        text = _read(GNC_CONTROL / "quat_conjugate.m")
        assert "qc = [q(1); -q(2); -q(3); -q(4)]" in text


# ----------------------------------------------------------------------------
# Look-at guidance
# ----------------------------------------------------------------------------


class TestLookAt:
    def test_body_x_is_los_direction(self):
        text = _read(GNC_GUIDANCE / "look_at_quaternion.m")
        assert "x_axis = los / dist" in text
        # Orthonormal basis construction
        assert "y_axis = cross(up_hint, x_axis)" in text
        assert "z_axis = cross(x_axis, y_axis)" in text

    def test_default_up_hint_is_world_z(self):
        text = _read(GNC_GUIDANCE / "look_at_quaternion.m")
        assert "up_hint = [0; 0; 1]" in text


# ----------------------------------------------------------------------------
# Demo script sanity
# ----------------------------------------------------------------------------


class TestDemo:
    def test_calls_all_pieces(self):
        text = _read(INTEGRATION / "demo_target_centering.m")
        assert "look_at_quaternion(pos, target)" in text
        assert "quat_error_body(" in text
        assert "position_pd_force(" in text
        assert "quat_pd_torque(" in text
        assert "rigid_body_step(" in text

    def test_initial_roll_matches_python_demo(self):
        """Initial attitude must be [cos(pi/4); sin(pi/4); 0; 0] (90 deg roll)."""
        text = _read(INTEGRATION / "demo_target_centering.m")
        assert "[cos(pi/4); sin(pi/4); 0; 0]" in text

    def test_gain_formulas_match_python(self):
        """pos_kd and att_kd must use the 0.9*critical formula."""
        text = _read(INTEGRATION / "demo_target_centering.m")
        assert "2.0 * sqrt(opt.pos_kp * opt.mass_kg) * 0.9" in text
        assert "2.0 * sqrt(opt.att_kp * Ibar) * 0.9" in text


# ----------------------------------------------------------------------------
# README mentions the Python counterparts
# ----------------------------------------------------------------------------


class TestMatlabReadme:
    def test_readme_exists(self):
        assert (GNC_CONTROL / "README_MATLAB.md").exists()

    def test_readme_documents_parity_table(self):
        text = _read(GNC_CONTROL / "README_MATLAB.md")
        # Each MATLAB file must be mentioned with its Python counterpart
        for pair in (
            ("quat_mult.m", "_quat_mult"),
            ("quat_error_body.m", "quat_error"),
            ("quat_pd_torque.m", "QuaternionPDController"),
            ("position_pd_force.m", "PositionPDController"),
            ("look_at_quaternion.m", "look_at_quaternion"),
            ("rigid_body_step.m", "_step_rk4"),
        ):
            assert pair[0] in text, f"README missing {pair[0]}"
            assert pair[1] in text, f"README missing Python counterpart {pair[1]}"
