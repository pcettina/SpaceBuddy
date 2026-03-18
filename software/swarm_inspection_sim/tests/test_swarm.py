"""Tests for swarm (P5), fusion (P6), and guidance (P7) modules."""

import time

import numpy as np
import pytest

from swarm_inspection_sim.swarm.formation.formation_controller import (
    ConsensusFormationCenter,
    FormationController,
)
from swarm_inspection_sim.swarm.coverage.coverage_optimizer import CoverageOptimizer
from swarm_inspection_sim.swarm.fault.fault_monitor import FaultMonitor
from swarm_inspection_sim.fusion.ekf_fusion import MultiDroneEKF
from swarm_inspection_sim.fusion.guidance.docking_guidance import DockingGuidance


# ─── Formation Controller ────────────────────────────────────────────────────

class TestFormationController:
    """Tests for PD formation controller."""

    def test_zero_error_zero_command(self):
        """At desired position with zero velocity, command should be zero."""
        offsets = {0: np.array([1.0, 0.0, 0.0])}
        ctrl = FormationController(drone_id=0, formation_offsets=offsets)
        center = np.array([0.0, 0.0, 0.0])
        my_pose = np.array([1.0, 0.0, 0.0])  # at offset
        my_vel = np.zeros(3)
        cmd = ctrl.compute_command(my_pose, center, my_vel)
        np.testing.assert_array_almost_equal(cmd, np.zeros(3))

    def test_error_produces_command(self):
        """Position error should produce a non-zero command."""
        offsets = {0: np.array([1.0, 0.0, 0.0])}
        ctrl = FormationController(drone_id=0, formation_offsets=offsets, k_p=1.0)
        center = np.zeros(3)
        my_pose = np.zeros(3)  # should be at [1,0,0]
        my_vel = np.zeros(3)
        cmd = ctrl.compute_command(my_pose, center, my_vel)
        assert np.linalg.norm(cmd) > 0
        # Command should point toward [1,0,0]
        assert cmd[0] > 0

    def test_velocity_damping(self):
        """Non-zero velocity should produce damping force."""
        offsets = {0: np.zeros(3)}
        ctrl = FormationController(drone_id=0, formation_offsets=offsets, k_d=1.0)
        center = np.zeros(3)
        my_pose = np.zeros(3)
        my_vel = np.array([1.0, 0.0, 0.0])
        cmd = ctrl.compute_command(my_pose, center, my_vel)
        # Damping opposes velocity
        assert cmd[0] < 0


class TestConsensusFormationCenter:
    """Tests for distributed consensus protocol."""

    def test_converges_to_average(self):
        """Multiple consensus rounds should converge estimates."""
        n = 3
        agents = [ConsensusFormationCenter(i, n, alpha=0.5) for i in range(n)]
        agents[0].estimate = np.array([3.0, 0.0, 0.0])
        agents[1].estimate = np.array([0.0, 3.0, 0.0])
        agents[2].estimate = np.array([0.0, 0.0, 3.0])

        for _ in range(50):
            neighbors = {i: agents[i].estimate.copy() for i in range(n)}
            for agent in agents:
                agent.update(neighbors)

        # All should converge near [1, 1, 1]
        for agent in agents:
            np.testing.assert_array_almost_equal(
                agent.estimate, [1.0, 1.0, 1.0], decimal=2)

    def test_empty_neighbors(self):
        """Empty neighbor dict should not change estimate."""
        agent = ConsensusFormationCenter(0, 3)
        agent.estimate = np.array([5.0, 5.0, 5.0])
        result = agent.update({})
        np.testing.assert_array_equal(result, [5.0, 5.0, 5.0])


# ─── Coverage Optimizer ───────────────────────────────────────────────────────

class TestCoverageOptimizer:
    """Tests for Hungarian algorithm sector assignment."""

    def test_assigns_all_drones(self):
        """Every drone should get exactly one sector."""
        optimizer = CoverageOptimizer(n_sectors=3)
        poses = [np.array([i, 0, 0, 1, 0, 0]) for i in range(3)]
        sectors = [np.array([i, 1, 0]) for i in range(3)]
        assignment = optimizer.assign(poses, sectors)
        assert len(assignment) == 3
        assert set(assignment.keys()) == {0, 1, 2}
        assert set(assignment.values()) == {0, 1, 2}

    def test_optimal_assignment(self):
        """Drone closest to a sector should be assigned to it."""
        optimizer = CoverageOptimizer(n_sectors=2)
        # Drone 0 at origin pointing +x, Drone 1 at (10,0,0) pointing +x
        poses = [
            np.array([0, 0, 0, 1, 0, 0]),
            np.array([10, 0, 0, 1, 0, 0]),
        ]
        # Sector 0 at (1,0,0), Sector 1 at (11,0,0)
        sectors = [np.array([1, 0, 0]), np.array([11, 0, 0])]
        assignment = optimizer.assign(poses, sectors)
        assert assignment[0] == 0  # drone 0 -> sector 0
        assert assignment[1] == 1  # drone 1 -> sector 1

    def test_more_sectors_than_drones(self):
        """With fewer drones than sectors, each drone gets one sector."""
        optimizer = CoverageOptimizer(n_sectors=5)
        poses = [np.array([0, 0, 0, 1, 0, 0])]
        sectors = [np.array([i, 0, 0]) for i in range(5)]
        assignment = optimizer.assign(poses, sectors)
        assert len(assignment) == 1


# ─── Fault Monitor ────────────────────────────────────────────────────────────

class TestFaultMonitor:
    """Tests for heartbeat-based fault detection."""

    def test_all_healthy_initially(self):
        """All drones should be active on initialization."""
        monitor = FaultMonitor(n_drones=5, timeout_s=1.0)
        assert len(monitor.get_active()) == 5

    def test_detects_timeout(self):
        """A drone that stops sending heartbeats should be detected as failed."""
        monitor = FaultMonitor(n_drones=3, timeout_s=0.05)
        time.sleep(0.1)
        # Only heartbeat drones 0 and 1
        monitor.heartbeat(0)
        monitor.heartbeat(1)
        failed = monitor.check()
        assert 2 in failed
        assert 2 not in monitor.get_active()

    def test_recovery(self):
        """A recovered drone that sends heartbeat should rejoin active set."""
        monitor = FaultMonitor(n_drones=2, timeout_s=0.05)
        time.sleep(0.1)
        monitor.heartbeat(0)
        monitor.check()  # drone 1 should fail
        assert 1 not in monitor.get_active()
        monitor.heartbeat(1)  # recovery
        assert 1 in monitor.get_active()

    def test_callback_invoked(self):
        """Fault callbacks should be called with the failed drone ID."""
        failed_ids = []
        monitor = FaultMonitor(n_drones=2, timeout_s=0.05)
        monitor.register_callback(lambda did: failed_ids.append(did))
        time.sleep(0.1)
        monitor.heartbeat(0)
        monitor.check()
        assert 1 in failed_ids


# ─── EKF Fusion ──────────────────────────────────────────────────────────────

class TestMultiDroneEKF:
    """Tests for the Extended Kalman Filter."""

    def test_state_dimension(self):
        """State vector should have the expected dimension."""
        ekf = MultiDroneEKF(state_dim=13)
        assert len(ekf.get_state()) == 13

    def test_covariance_shape(self):
        """Covariance matrix should be (n, n)."""
        ekf = MultiDroneEKF(state_dim=13)
        P = ekf.get_covariance()
        assert P.shape == (13, 13)

    def test_predict_preserves_quaternion_norm(self):
        """Quaternion should remain normalized after predict."""
        ekf = MultiDroneEKF()
        for _ in range(100):
            ekf.predict(dt=0.1)
        q = ekf.get_state()[3:7]
        assert abs(np.linalg.norm(q) - 1.0) < 1e-6

    def test_update_moves_state_toward_measurement(self):
        """Update with a measurement should shift state toward it."""
        ekf = MultiDroneEKF()
        measurement = np.array([10.0, 5.0, 3.0, 0.0, 0.0, 0.0])
        ekf.update(measurement, drone_confidence=1.0)
        state = ekf.get_state()
        # Position should have moved toward measurement
        assert state[0] > 0  # was 0, measurement is 10

    def test_low_confidence_reduces_update_weight(self):
        """Low confidence should produce a smaller state update."""
        ekf_hi = MultiDroneEKF()
        ekf_lo = MultiDroneEKF()
        meas = np.array([10.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        ekf_hi.update(meas, drone_confidence=1.0)
        ekf_lo.update(meas, drone_confidence=0.01)
        # High confidence should shift further
        assert abs(ekf_hi.get_state()[0]) > abs(ekf_lo.get_state()[0])


# ─── Docking Guidance ─────────────────────────────────────────────────────────

class TestDockingGuidance:
    """Tests for docking corridor and go/no-go logic."""

    def test_go_when_in_corridor(self):
        """Should return go when within corridor and below closure rate."""
        guide = DockingGuidance(approach_corridor_m=1.0, max_closure_ms=0.5)
        target = np.array([10.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        chaser = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        vel = np.array([0.1, 0.0, 0.0])
        result = guide.compute(target, chaser, vel)
        assert result["go_nogo"] is True
        assert result["range_m"] == pytest.approx(10.0, abs=0.01)

    def test_nogo_excessive_closure_rate(self):
        """Should return no-go when closure rate exceeds limit."""
        guide = DockingGuidance(approach_corridor_m=1.0, max_closure_ms=0.1)
        target = np.array([10.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        chaser = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        vel = np.array([5.0, 0.0, 0.0])  # way too fast
        result = guide.compute(target, chaser, vel)
        assert result["go_nogo"] is False

    def test_nogo_excessive_lateral_error(self):
        """Should return no-go when lateral offset exceeds corridor."""
        guide = DockingGuidance(approach_corridor_m=0.1, max_closure_ms=1.0)
        target = np.array([10.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        chaser = np.array([0.0, 5.0, 0.0, 1.0, 0.0, 0.0, 0.0])  # 5m lateral
        vel = np.zeros(3)
        result = guide.compute(target, chaser, vel)
        assert result["go_nogo"] is False
        assert result["lateral_err_m"] > 0.1

    def test_colocated_degeneracy(self):
        """Co-located target and chaser should return no-go safely."""
        guide = DockingGuidance()
        pose = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        result = guide.compute(pose, pose, np.zeros(3))
        assert result["go_nogo"] is False
        assert result["range_m"] == 0.0

    def test_alignment_metric(self):
        """Identical quaternions should yield alignment = 1.0."""
        guide = DockingGuidance()
        target = np.array([10.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        chaser = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        result = guide.compute(target, chaser, np.zeros(3))
        assert result["alignment"] == pytest.approx(1.0, abs=1e-10)
