"""Top-level simulation orchestrator.

Spins up N drone instances, connects all subsystem layers
(physics, propulsion, sensors, perception, swarm, fusion, guidance),
runs mission scenarios, and logs results.

The GNC loop is closed: each drone runs a CenteringPolicy (PD + collision
avoidance + optional thrust allocation) that drives it toward its assigned
slot on a TargetOrbitFormation around the mission target. Disable closed-loop
control by passing closed_loop=False to keep the historical "zero forces"
placeholder behavior used during the early scaffolding period.
"""

import logging
from pathlib import Path

import numpy as np
import yaml
from numpy.typing import NDArray

from swarm_inspection_sim.fusion.ekf_fusion import MultiDroneEKF
from swarm_inspection_sim.fusion.guidance.docking_guidance import DockingGuidance
from swarm_inspection_sim.gnc.control.thrust_allocation import (
    ThrustAllocator,
    apply_allocation,
)
from swarm_inspection_sim.integration.demo_target_centering import (
    CenteringPolicy,
    target_derivatives,
)
from swarm_inspection_sim.integration.demo_trajectory import DemoConfig, DemoScenario
from swarm_inspection_sim.integration.hardware_export import UnifiedConfig
from swarm_inspection_sim.integration.sim_logging.state_logger import StateLogger
from swarm_inspection_sim.sim.physics.rigid_body_dynamics import RigidBody6DOF
from swarm_inspection_sim.sim.propulsion.propellant_budget import PropellantBudget
from swarm_inspection_sim.sim.sensors.lidar_noise_model import LidarNoiseModel
from swarm_inspection_sim.swarm.fault.fault_monitor import FaultMonitor
from swarm_inspection_sim.swarm.formation.formation_controller import (
    ConsensusFormationCenter,
    FormationController,
)
from swarm_inspection_sim.swarm.formation.target_orbit import TargetOrbitFormation

logger = logging.getLogger(__name__)


class SwarmSimulation:
    """End-to-end swarm inspection simulation."""

    def __init__(
        self,
        config_path: str | Path = "config/drone_config.yaml",
        mission_path: str | Path = "config/mission_params.yaml",
        closed_loop: bool = True,
        enable_thrust_allocation: bool = False,
    ) -> None:
        self.config = self._load_yaml(config_path)
        self.mission = self._load_yaml(mission_path)

        drone_cfg = self.config["drone"]
        prop_cfg = self.config["propulsion"]
        control_cfg = self.config.get("control", {})
        mission_cfg = self.mission["mission"]
        swarm_cfg = self.mission["swarm"]
        ekf_cfg = self.mission["ekf"]
        dock_cfg = self.mission["docking"]

        self.n = swarm_cfg["num_drones"]
        self.dt = mission_cfg["dt_s"]
        self.duration = mission_cfg["duration_s"]
        self.closed_loop = closed_loop

        # Inertia tensor (diagonal)
        I_diag = drone_cfg["inertia_kg_m2"]
        I_tensor = np.diag(I_diag)

        # Subsystems per drone
        self.drones = [
            RigidBody6DOF(mass=drone_cfg["mass_kg"], inertia_tensor=I_tensor)
            for _ in range(self.n)
        ]

        # One budget per drone. The thrusters share one tank, so each budget is
        # split evenly and drawn down evenly.
        self.propellant = [
            PropellantBudget(
                n_thrusters=drone_cfg["num_thrusters"],
                xe_mass_kg=prop_cfg["propellant_mass_kg"],
                isp_s=prop_cfg["isp_nominal_s"],
            )
            for _ in range(self.n)
        ]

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

        # Closed-loop GNC stack: per-drone CenteringPolicy + shared formation.
        # When closed_loop is False this stays None and the step() loop falls
        # back to the historical zero-force placeholder behavior.
        self.policies: list[CenteringPolicy] | None = None
        self.formation: TargetOrbitFormation | None = None
        self.target: NDArray = np.zeros(3)
        self.allocator: ThrustAllocator | None = None

        if closed_loop:
            self.target = np.asarray(
                swarm_cfg.get("target_pos_m", [0.0, 0.0, 0.0]), dtype=float
            )
            ring_radius = float(
                swarm_cfg.get("formation", {}).get("radius_m", 6.0)
            )
            self.formation = TargetOrbitFormation(
                n_drones=self.n, radius=ring_radius
            )
            self.policies = [
                CenteringPolicy(
                    mass=float(drone_cfg["mass_kg"]),
                    inertia_diag=tuple(drone_cfg["inertia_kg_m2"]),
                    pos_kp=float(control_cfg.get("pos_kp", 1.5)),
                    att_kp=float(control_cfg.get("att_kp", 6.0)),
                    force_max=control_cfg.get("force_max_N", 8.0),
                    torque_max=control_cfg.get("torque_max_Nm", 1.0),
                    safety_radius=float(control_cfg.get("safety_radius_m", 1.5)),
                    k_rep=float(control_cfg.get("k_rep", 20.0)),
                )
                for _ in range(self.n)
            ]

            # Spawn drones randomly around the target so the rendezvous is
            # nontrivial. Seed lives in the mission file for repeatability.
            spawn_seed = int(swarm_cfg.get("spawn_seed", 7))
            spawn_scale = float(swarm_cfg.get("spawn_scale_m", 6.0))
            rng = np.random.default_rng(spawn_seed)
            for body in self.drones:
                body.state[0:3] = self.target + rng.normal(scale=spawn_scale, size=3)
                q = rng.normal(size=4)
                q = q / np.linalg.norm(q)
                if q[0] < 0:
                    q = -q
                body.state[3:7] = q

            if enable_thrust_allocation:
                layout = UnifiedConfig(self.config).build_thruster_layout().compute()
                self.allocator = ThrustAllocator(
                    B=layout.B, u_max=layout.max_thrust_N
                )
                logger.info(
                    "Thrust allocation ON: %d-thruster B matrix, rank %d",
                    layout.n_thrusters, layout.B_rank,
                )

        self.t = 0.0
        self.log: list[dict] = []

        self.state_logger = StateLogger(
            n_drones=self.n,
            sim_dt=self.dt,
            export_fps=24.0,
            mission=mission_cfg.get("name", "sim"),
        )

        logger.info(
            "Simulation initialized: %d drones, dt=%.3fs, T=%.0fs, closed_loop=%s",
            self.n, self.dt, self.duration, closed_loop,
        )

    def step(self) -> dict | None:
        """Advance simulation by one timestep.

        Returns guidance output dict, or None if simulation is complete.
        """
        if self.t >= self.duration:
            return None

        # Snapshot every drone position once for inter-drone repulsion queries
        # so the policy sees a consistent world for this timestep.
        current_positions = np.array([d.state[0:3].copy() for d in self.drones])

        # Closed-loop GNC: compute slot setpoints, query the policy, step physics.
        slots = (
            self.formation.all_slots(self.target)
            if self.formation is not None
            else None
        )
        thruster_flags: list[bool] = []
        all_states = []
        for i, drone in enumerate(self.drones):
            if self.policies is not None and slots is not None:
                slot = slots[i]
                neighbors = [
                    current_positions[j]
                    for j in range(self.n)
                    if j != i
                ]
                forces, torques = self.policies[i].compute(
                    drone, slot.position, slot.look_quat,
                    vel_desired=np.zeros(3),
                    acc_desired=np.zeros(3),
                    neighbors=neighbors,
                )
                if self.allocator is not None:
                    forces, torques, u, sat = apply_allocation(
                        forces, torques, drone.state[3:7], self.allocator
                    )
                    thruster_flags.append(bool(np.max(u) > 0.05))
                    budget = self.propellant[i]
                    mdot = float(np.sum(u)) / (budget.isp * budget.g0)
                    for k in range(budget.n):
                        budget.consume(k, mdot / budget.n, self.dt)
                else:
                    thruster_flags.append(bool(np.linalg.norm(forces) > 0.1))
            else:
                forces = np.zeros(3)
                torques = np.zeros(3)
                thruster_flags.append(False)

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

        # State logger — records at export fps, no-ops on other steps
        self.state_logger.record(
            t=self.t,
            drone_states=all_states,
            active_drones=list(range(self.n)),
            guidance=guidance,
            thruster_flags=thruster_flags,
        )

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

    def export_state_log(self, output_path: str | Path = "viz_log.json") -> Path:
        """Write the accumulated state log to JSON for Blender import."""
        return self.state_logger.export_json(output_path)

    @classmethod
    def run_demo(
        cls,
        output_path: str | Path = "viz_log.json",
        cfg: DemoConfig | None = None,
    ) -> Path:
        """Generate a parametric demo trajectory and export a Blender-ready JSON.

        Does not require a full GNC loop — uses DemoScenario for kinematics.

        Parameters
        ----------
        output_path : path to write viz_log.json
        cfg         : DemoConfig overrides (optional)

        Returns
        -------
        Path  resolved output path
        """
        demo_cfg = cfg or DemoConfig()
        scenario = DemoScenario(demo_cfg)

        sl = StateLogger(
            n_drones=demo_cfg.n_drones,
            sim_dt=demo_cfg.sim_dt,
            export_fps=24.0,
            mission="spacebuddy_demo",
        )

        for t, states, active, guidance, flags in scenario.generate():
            sl.record(
                t=t,
                drone_states=states,
                active_drones=active,
                guidance=guidance,
                thruster_flags=flags,
            )

        return sl.export_json(output_path)

    @staticmethod
    def _load_yaml(path: str | Path) -> dict:
        with open(path) as f:
            return yaml.safe_load(f)
