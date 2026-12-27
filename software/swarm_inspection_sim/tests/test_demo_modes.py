"""Tests for the kinematic <-> closed-loop bridge in DemoScenario."""

import numpy as np
import pytest

from swarm_inspection_sim.integration.demo_trajectory import DemoConfig, DemoScenario
from swarm_inspection_sim.integration.sim_logging.state_logger import StateLogger


def _consume(scenario: DemoScenario) -> list[tuple]:
    return list(scenario.generate())


class TestKinematicMode:
    def test_yields_expected_tuple_shape(self):
        cfg = DemoConfig(n_drones=4, duration_s=2.0, sim_dt=0.1, mode="kinematic")
        frames = _consume(DemoScenario(cfg))
        assert len(frames) > 0
        t, states, active, guidance, flags = frames[0]
        assert isinstance(t, float)
        assert len(states) == 4
        assert len(active) == 4
        assert isinstance(guidance, dict)
        assert len(flags) == 4
        assert states[0].shape == (13,)


class TestClosedLoopMode:
    def test_yields_same_tuple_shape(self):
        cfg = DemoConfig(n_drones=4, duration_s=2.0, sim_dt=0.05, mode="closed_loop")
        frames = _consume(DemoScenario(cfg))
        assert len(frames) > 0
        t, states, active, guidance, flags = frames[0]
        assert isinstance(t, float)
        assert len(states) == 4
        assert len(active) == 4
        assert isinstance(guidance, dict)
        assert len(flags) == 4
        assert states[0].shape == (13,)

    def test_drones_actually_move(self):
        """Closed-loop drones should converge toward the ring over time."""
        cfg = DemoConfig(n_drones=4, duration_s=15.0, sim_dt=0.05, mode="closed_loop")
        frames = _consume(DemoScenario(cfg))
        first = frames[0][1]
        last = frames[-1][1]
        # At least one drone should have moved meaningfully
        max_move = max(
            float(np.linalg.norm(last[i][0:3] - first[i][0:3]))
            for i in range(cfg.n_drones)
        )
        assert max_move > 0.5, f"Drones did not move (max delta {max_move:.3f} m)"

    def test_quaternion_norm_preserved(self):
        cfg = DemoConfig(n_drones=3, duration_s=2.0, sim_dt=0.02, mode="closed_loop")
        frames = _consume(DemoScenario(cfg))
        # Sample 10 frames spread through the run
        for i in range(0, len(frames), max(1, len(frames) // 10)):
            for state in frames[i][1]:
                assert abs(np.linalg.norm(state[3:7]) - 1.0) < 1e-6

    def test_state_log_round_trip(self, tmp_path):
        """Closed-loop output should feed straight into the existing StateLogger."""
        cfg = DemoConfig(n_drones=3, duration_s=1.5, sim_dt=0.05, mode="closed_loop")
        scenario = DemoScenario(cfg)
        sl = StateLogger(
            n_drones=cfg.n_drones,
            sim_dt=cfg.sim_dt,
            export_fps=24.0,
            mission="closed_loop_bridge_test",
        )
        for t, states, active, guidance, flags in scenario.generate():
            sl.record(t, states, active, guidance=guidance, thruster_flags=flags)
        path = sl.export_json(tmp_path / "out.json")
        assert path.exists()


class TestModeValidation:
    def test_invalid_mode_raises(self):
        cfg = DemoConfig(n_drones=2, duration_s=1.0, sim_dt=0.1, mode="bogus")
        scenario = DemoScenario(cfg)
        with pytest.raises(ValueError):
            list(scenario.generate())
