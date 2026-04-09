"""Tests that the closed-loop generator produces JSON the Blender animator accepts.

The animator runs inside Blender and imports bpy, so we can't just import it
here and call its main(). Instead we read blender_animator.py as text to pin
down exactly which fields it reads from the JSON (pos, quat, thrusting,
frame, meta.n_drones, meta.total_frames, meta.fps, meta.duration_s), and we
verify that generate_viz_log.py's output carries every one of those fields.

This catches any silent schema drift where the StateLogger format changes
but the animator is not updated to match.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
ANIMATOR = REPO_ROOT / "software" / "viz" / "blender_animator.py"
GENERATOR_MODULE = "swarm_inspection_sim.integration.generate_viz_log"


@pytest.fixture(scope="module")
def animator_text() -> str:
    assert ANIMATOR.exists(), f"blender_animator.py missing at {ANIMATOR}"
    return ANIMATOR.read_text()


def _required_meta_keys(animator_text: str) -> set[str]:
    """Parse keys the animator reads from meta[...]"""
    return set(re.findall(r'meta\[[\'"](\w+)[\'"]\]', animator_text))


def _required_frame_keys(animator_text: str) -> set[str]:
    keys = set(re.findall(r'frame_data\[[\'"](\w+)[\'"]\]', animator_text))
    return keys


def _required_drone_keys(animator_text: str) -> set[str]:
    return set(re.findall(r'\bd\[[\'"](\w+)[\'"]\]', animator_text))


class TestAnimatorSchemaExtraction:
    def test_meta_keys_expected(self, animator_text: str):
        keys = _required_meta_keys(animator_text)
        for required in ("n_drones", "total_frames", "fps", "duration_s"):
            assert required in keys, f"Animator no longer reads meta[{required!r}]"

    def test_frame_keys_expected(self, animator_text: str):
        keys = _required_frame_keys(animator_text)
        assert "frame" in keys
        assert "drones" in keys

    def test_drone_keys_expected(self, animator_text: str):
        keys = _required_drone_keys(animator_text)
        for required in ("id", "pos", "quat", "thrusting"):
            assert required in keys, f"Animator no longer reads drone[{required!r}]"


class TestGeneratorOutput:
    @pytest.fixture(scope="class")
    def generated_payload(self, tmp_path_factory) -> dict:
        """Run the generator into a tmp path and parse the resulting JSON."""
        out = tmp_path_factory.mktemp("viz") / "viz_log.json"
        subprocess.run(
            [
                sys.executable, "-m", GENERATOR_MODULE,
                "--scenario", "swarm",
                "--n-drones", "4",
                "--duration", "2.0",
                "--dt", "0.05",
                "--output", str(out),
            ],
            cwd=REPO_ROOT / "software",
            check=True,
            capture_output=True,
            text=True,
        )
        assert out.exists(), "Generator did not write viz_log.json"
        return json.loads(out.read_text())

    def test_has_meta_block(self, generated_payload: dict):
        assert "meta" in generated_payload

    def test_has_frames_list(self, generated_payload: dict):
        assert "frames" in generated_payload
        assert len(generated_payload["frames"]) > 0

    def test_all_required_meta_keys_present(
        self, generated_payload: dict, animator_text: str
    ):
        meta = generated_payload["meta"]
        for key in _required_meta_keys(animator_text):
            assert key in meta, f"Generator output missing meta[{key!r}]"

    def test_all_required_frame_keys_present(
        self, generated_payload: dict, animator_text: str
    ):
        f0 = generated_payload["frames"][0]
        for key in _required_frame_keys(animator_text):
            assert key in f0, f"Generator output missing frame[{key!r}]"

    def test_all_required_drone_keys_present(
        self, generated_payload: dict, animator_text: str
    ):
        drone0 = generated_payload["frames"][0]["drones"][0]
        for key in _required_drone_keys(animator_text):
            assert key in drone0, f"Generator output missing drone[{key!r}]"

    def test_drone_pos_is_3_vector(self, generated_payload: dict):
        drone0 = generated_payload["frames"][0]["drones"][0]
        assert len(drone0["pos"]) == 3

    def test_drone_quat_is_4_vector(self, generated_payload: dict):
        drone0 = generated_payload["frames"][0]["drones"][0]
        assert len(drone0["quat"]) == 4

    def test_drone_thrusting_is_bool(self, generated_payload: dict):
        drone0 = generated_payload["frames"][0]["drones"][0]
        assert isinstance(drone0["thrusting"], bool)
