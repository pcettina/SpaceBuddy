"""Tests for the closed-loop SwarmSimulation orchestrator."""

import json
from pathlib import Path

import numpy as np
import pytest

from swarm_inspection_sim.integration.simulation_runner import SwarmSimulation

REPO_ROOT = Path(__file__).parent.parent
DRONE_CFG = REPO_ROOT / "config" / "drone_config.yaml"
MISSION_CFG = REPO_ROOT / "config" / "mission_params.yaml"


@pytest.fixture
def short_sim(tmp_path: Path) -> SwarmSimulation:
    """SwarmSimulation with the duration trimmed to a few seconds for tests."""
    sim = SwarmSimulation(config_path=DRONE_CFG, mission_path=MISSION_CFG)
    sim.duration = 5.0       # 5 s sim instead of 3600 s
    sim.dt = 0.02            # 50 Hz
    return sim


class TestSwarmSimulationConstruction:
    def test_default_is_closed_loop(self):
        sim = SwarmSimulation(config_path=DRONE_CFG, mission_path=MISSION_CFG)
        assert sim.closed_loop is True
        assert sim.policies is not None
        assert len(sim.policies) == sim.n
        assert sim.formation is not None

    def test_closed_loop_off_falls_back(self):
        sim = SwarmSimulation(
            config_path=DRONE_CFG, mission_path=MISSION_CFG, closed_loop=False
        )
        assert sim.policies is None
        assert sim.formation is None
        assert sim.allocator is None

    def test_thrust_allocation_off_by_default(self):
        sim = SwarmSimulation(config_path=DRONE_CFG, mission_path=MISSION_CFG)
        assert sim.allocator is None

    def test_thrust_allocation_on_creates_allocator(self):
        sim = SwarmSimulation(
            config_path=DRONE_CFG,
            mission_path=MISSION_CFG,
            enable_thrust_allocation=True,
        )
        assert sim.allocator is not None
        assert sim.allocator.B.shape == (6, 12)

    def test_drones_spawn_off_target(self):
        """Closed-loop init scatters drones around the target with non-zero distance."""
        sim = SwarmSimulation(config_path=DRONE_CFG, mission_path=MISSION_CFG)
        for drone in sim.drones:
            d = float(np.linalg.norm(drone.state[0:3] - sim.target))
            assert d > 0.5, "Drones should not start at the target"


class TestClosedLoopConvergence:
    def test_drones_move_toward_ring(self, short_sim: SwarmSimulation):
        """After a few seconds the drones should be measurably closer to their slots."""
        slots_at_t0 = short_sim.formation.all_slots(short_sim.target)
        initial_errors = [
            float(np.linalg.norm(slots_at_t0[i].position - short_sim.drones[i].state[0:3]))
            for i in range(short_sim.n)
        ]
        short_sim.run()
        slots_at_end = short_sim.formation.all_slots(short_sim.target)
        final_errors = [
            float(np.linalg.norm(slots_at_end[i].position - short_sim.drones[i].state[0:3]))
            for i in range(short_sim.n)
        ]
        assert sum(final_errors) < sum(initial_errors), (
            f"Total slot error did not decrease: initial={sum(initial_errors):.2f}, "
            f"final={sum(final_errors):.2f}"
        )

    def test_state_log_records_frames(self, short_sim: SwarmSimulation, tmp_path: Path):
        short_sim.run()
        out = short_sim.export_state_log(tmp_path / "sim_log.json")
        payload = json.loads(out.read_text())
        assert payload["meta"]["n_drones"] == short_sim.n
        assert payload["meta"]["total_frames"] > 0
        # Each frame should have all drones
        f0 = payload["frames"][0]
        assert len(f0["drones"]) == short_sim.n

    def test_thrust_allocation_smoke(self, tmp_path: Path):
        """End-to-end run with thrust allocation enabled doesn't crash."""
        sim = SwarmSimulation(
            config_path=DRONE_CFG,
            mission_path=MISSION_CFG,
            enable_thrust_allocation=True,
        )
        sim.duration = 2.0
        sim.dt = 0.02
        sim.run()
        # Should have completed at least 100 sim steps
        assert sim.t >= 1.9
