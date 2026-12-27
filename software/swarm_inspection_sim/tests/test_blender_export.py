"""Tests for the closed-loop -> Blender JSON export."""

import json
from pathlib import Path

import numpy as np
import pytest

from swarm_inspection_sim.gnc.control.thrust_allocation import ThrustAllocator
from swarm_inspection_sim.integration.demo_target_centering import (
    export_to_blender_json,
    orbiting_target,
    run_single_drone,
    run_swarm_ring,
)
from swarm_inspection_sim.sim.propulsion.thruster_layout import ThrusterLayout


def _assert_schema(payload: dict, expected_n_drones: int) -> None:
    """Assert a Blender JSON payload matches the StateLogger schema."""
    assert "meta" in payload
    assert "frames" in payload
    meta = payload["meta"]
    for key in ("n_drones", "fps", "duration_s", "total_frames", "mission"):
        assert key in meta, f"Missing meta key: {key}"
    assert meta["n_drones"] == expected_n_drones
    assert meta["total_frames"] == len(payload["frames"])

    # Inspect a representative frame
    f0 = payload["frames"][0]
    for key in ("t", "frame", "drones", "active_drones"):
        assert key in f0
    assert isinstance(f0["drones"], list)
    assert len(f0["drones"]) == expected_n_drones
    drone0 = f0["drones"][0]
    for key in ("id", "pos", "quat", "vel", "omega", "thrusting"):
        assert key in drone0
    assert len(drone0["pos"]) == 3
    assert len(drone0["quat"]) == 4
    assert len(drone0["vel"]) == 3
    assert len(drone0["omega"]) == 3
    assert isinstance(drone0["thrusting"], bool)


class TestBlenderExport:
    def test_single_drone_round_trip(self, tmp_path: Path):
        result = run_single_drone(duration_s=3.0, dt=0.02)
        out = tmp_path / "single.json"
        path = export_to_blender_json(result, out, mission_label="unit_test_single")
        assert path.exists()
        payload = json.loads(path.read_text())
        _assert_schema(payload, expected_n_drones=1)
        assert payload["meta"]["mission"] == "unit_test_single"

    def test_swarm_round_trip(self, tmp_path: Path):
        result = run_swarm_ring(n_drones=5, duration_s=2.0, dt=0.02)
        out = tmp_path / "swarm.json"
        path = export_to_blender_json(result, out, mission_label="unit_test_swarm")
        payload = json.loads(path.read_text())
        _assert_schema(payload, expected_n_drones=5)
        # With 2 s duration and 24 fps, total_frames should be ~48
        assert 40 <= payload["meta"]["total_frames"] <= 55

    def test_moving_target_round_trip(self, tmp_path: Path):
        fn = orbiting_target(np.zeros(3), radius=3.0, omega_rad_s=0.2)
        result = run_single_drone(duration_s=4.0, dt=0.02, target=fn)
        out = tmp_path / "moving.json"
        export_to_blender_json(result, out, mission_label="unit_test_moving")
        payload = json.loads(out.read_text())
        _assert_schema(payload, expected_n_drones=1)

    def test_allocated_swarm_has_nontrivial_thrusting(self, tmp_path: Path):
        """With thrust allocation, thrusting flag should reflect u_hist."""
        layout = ThrusterLayout().compute()
        allocator = ThrustAllocator(B=layout.B, u_max=layout.max_thrust_N)
        result = run_swarm_ring(
            n_drones=3, duration_s=2.0, dt=0.02, allocator=allocator
        )
        out = tmp_path / "allocated.json"
        export_to_blender_json(result, out, mission_label="unit_test_allocated")
        payload = json.loads(out.read_text())
        _assert_schema(payload, expected_n_drones=3)

        # Some drones should be thrusting during the transient
        thrusting_count = 0
        for frame in payload["frames"]:
            for drone in frame["drones"]:
                if drone["thrusting"]:
                    thrusting_count += 1
        assert thrusting_count > 0, "No thrusting frames detected in allocated run"

    def test_fps_downsampling(self, tmp_path: Path):
        """10 s of sim at 50 Hz (dt=0.02) exported at 10 fps should yield ~100 frames."""
        result = run_single_drone(duration_s=10.0, dt=0.02)
        out = tmp_path / "ds.json"
        export_to_blender_json(result, out, export_fps=10.0)
        payload = json.loads(out.read_text())
        assert 95 <= payload["meta"]["total_frames"] <= 105
