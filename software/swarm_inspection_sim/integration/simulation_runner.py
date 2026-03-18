"""Top-level simulation orchestrator.

Spins up N drone instances, connects all subsystem layers
(physics, propulsion, sensors, perception, swarm, fusion, guidance),
runs mission scenarios, and logs results.
"""

import logging
from pathlib import Path

import numpy as np
import yaml
from numpy.typing import NDArray

from swarm_inspection_sim.sim.physics.rigid_body_dynamics import RigidBody6DOF
from swarm_inspection_sim.sim.propulsion.propellant_budget import PropellantBudget
from swarm_inspection_sim.sim.sensors.lidar_noise_model import LidarNoiseModel
from swarm_inspection_sim.swarm.formation.formation_controller import (
    ConsensusFormationCenter,
    FormationController,
)
from swarm_inspection_sim.swarm.fault.fault_monitor import FaultMonitor
from swarm_inspection_sim.fusion.ekf_fusion import MultiDroneEKF
from swarm_inspection_sim.fusion.guidance.docking_guidance import DockingGuidance

logger = logging.getLogger(__name__)


class SwarmSimulation:
    """End-to-end swarm inspection simulation."""

    def __init__(
        self,
        config_path: str | Path = "config/drone_config.yaml",
        mission_path: str | Path = "config/mission_params.yaml",
    ) -> None:
        self.config = self._load_yaml(config_path)
        self.mission = self._load_yaml(mission_path)

        drone_cfg = self.config["drone"]
        prop_cfg = self.config["propulsion"]
        mission_cfg = self.mission["mission"]
        swarm_cfg = self.mission["swarm"]
        ekf_cfg = self.mission["ekf"]
        dock_cfg = self.mission["docking"]

        self.n = swarm_cfg["num_drones"]
        self.dt = mission_cfg["dt_s"]
        self.duration = mission_cfg["duration_s"]

        # Inertia tensor (diagonal)
        I_diag = drone_cfg["inertia_kg_m2"]
        I_tensor = np.diag(I_diag)

        # Subsystems per drone
        self.drones = [
            RigidBody6DOF(mass=drone_cfg["mass_kg"], inertia_tensor=I_tensor)
            for _ in range(self.n)
        ]

        self.propellant = PropellantBudget(
            n_thrusters=drone_cfg["num_thrusters"],
            xe_mass_kg=prop_cfg["propellant_mass_kg"],
            isp_s=prop_cfg["isp_nominal_s"],
        )

        self.noise_model = LidarNoiseModel(
            range_noise_std=self.config["lidar"]["noise"]["sigma_range_m"],
            dropout_prob=self.config["lidar"]["noise"]["dropout_prob"],
        )

        self.fault_monitor = FaultMonitor(
            n_drones=self.n,
            timeout_s=swarm_cfg["fault_timeout_s"],
        )

        self.ekf = MultiDroneEKF(
            state_dim=ekf_cfg["state_dim"],
            Q_scale=ekf_cfg["process_noise_scale"],
            R_scale=ekf_cfg["measurement_noise_scale"],
        )

        self.guidance = DockingGuidance(
            approach_corridor_m=dock_cfg["approach_corridor_m"],
            max_closure_ms=dock_cfg["max_closure_rate_m_s"],
        )

        self.t = 0.0
        self.log: list[dict] = []

        logger.info(
            "Simulation initialized: %d drones, dt=%.3fs, T=%.0fs",
            self.n, self.dt, self.duration,
        )

    def step(self) -> dict | None:
        """Advance simulation by one timestep.

        Returns guidance output dict, or None if simulation is complete.
        """
        if self.t >= self.duration:
            return None

        # Physics step for each drone
        all_states = []
        for i, drone in enumerate(self.drones):
            # Placeholder: zero forces/torques until GNC loop is wired
            forces = np.zeros(3)
            torques = np.zeros(3)
            state = drone.step(forces, torques, self.dt)
            all_states.append(state)

            # Heartbeat
            self.fault_monitor.heartbeat(i)

        # Check faults
        self.fault_monitor.check()

        # EKF prediction
        self.ekf.predict(self.dt)

        # EKF update from each drone's "measurement"
        for i, state in enumerate(all_states):
            # Simplified: use position + quaternion vector as measurement
            meas = np.concatenate([state[0:3], state[4:7]])
            self.ekf.update(meas, drone_confidence=0.9)

        # Guidance
        target_state = self.ekf.get_state()
        chaser_state = all_states[0]
        guidance = self.guidance.compute(
            target_pose=target_state,
            chaser_pose=chaser_state,
            chaser_vel=chaser_state[7:10],
        )

        self.t += self.dt
        self.log.append({"t": self.t, "guidance": guidance})
        return guidance

    def run(self) -> list[dict]:
        """Run the full simulation to completion."""
        logger.info("Simulation started")
        while self.t < self.duration:
            result = self.step()
            if result is None:
                break
        logger.info("Simulation complete: %.1fs, %d steps logged", self.t, len(self.log))
        return self.log

    @staticmethod
    def _load_yaml(path: str | Path) -> dict:
        with open(path) as f:
            return yaml.safe_load(f)
