# SpaceBuddy

**Autonomous inspection drone swarm for orbital rendezvous, docking, and landing operations.**

SpaceBuddy is developing space-rated drones with full rotational thrusters — omnidirectional maneuvering analogous to modern quadcopter agility, but in orbit. The initial use case is an external mission assistant that provides multiple real-time viewpoints and precision positioning data from outside the primary spacecraft during proximity operations.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   Integration Layer (P7)                 │
│        simulation_runner.py  ·  monte_carlo.m           │
├──────────────────────┬──────────────────────────────────┤
│   Data Fusion (P6)   │       Swarm Layer (P5)           │
│  ekf_fusion.py       │  formation_controller.py         │
│  docking_guidance.py │  coverage_optimizer.py            │
│                      │  fault_monitor.py                 │
├──────────────────────┴──────────────────────────────────┤
│                  Perception Layer (P4)                    │
│        icp_pose_estimator.py  ·  map_fusion.py          │
├─────────────────────────────────────────────────────────┤
│                   Sensor Layer (P3)                       │
│          lidar_sim.py  ·  lidar_noise_model.py          │
├─────────────────────────────────────────────────────────┤
│                 Propulsion Layer (P2)                     │
│       ion_thruster_model.m  ·  propellant_budget.py     │
├─────────────────────────────────────────────────────────┤
│                GNC Foundation (P1)                        │
│  rigid_body_dynamics.py · thruster_allocator.m          │
│  lqr_controller.m                                        │
└─────────────────────────────────────────────────────────┘
```

The simulation suite validates a xenon-ion-propelled drone swarm through 7 development phases — from single-drone 6-DOF dynamics through full multi-drone integration with Monte Carlo validation.

---

## Repository Structure

```
SpaceBuddy/
├── business/                          # Business planning, legal, finance
│   ├── finance/
│   ├── legal/
│   └── planning/
├── docs/                              # Cross-cutting documentation
├── hardware/                          # PCB, mechanical CAD, component specs
│   ├── components/
│   ├── designs/
│   └── testing/
├── research/                          # Literature, feasibility studies
└── software/
    ├── comms/                         # Inter-drone, ground, spacecraft comms
    ├── flight-controller/             # Attitude control, thruster allocation
    ├── vision/                        # Pose estimation, telemetry overlays
    └── swarm_inspection_sim/          # Multi-drone simulation suite
        ├── sim/
        │   ├── physics/               # 6-DOF rigid body dynamics
        │   ├── propulsion/            # Ion thruster model, xenon budget
        │   ├── sensors/               # LiDAR ray-cast, noise models
        │   └── environment/           # Orbital mechanics (planned)
        ├── gnc/
        │   ├── control/               # LQR, thruster allocation (MATLAB)
        │   ├── guidance/              # Proximity ops (planned)
        │   └── navigation/            # State estimation (planned)
        ├── perception/
        │   ├── pose/                  # ICP pose estimation
        │   ├── mapping/               # Multi-drone map fusion
        │   └── tracking/              # Target tracking (planned)
        ├── swarm/
        │   ├── formation/             # PD control + consensus protocol
        │   ├── coverage/              # Hungarian sector assignment
        │   ├── fault/                 # Heartbeat failure detection
        │   └── comms/                 # Mesh network sim (planned)
        ├── fusion/
        │   ├── ekf_fusion.py          # Extended Kalman Filter
        │   ├── guidance/              # Docking corridor + go/no-go
        │   └── compression/           # Point cloud compression (planned)
        ├── integration/
        │   ├── simulation_runner.py   # End-to-end orchestrator
        │   ├── validation/            # Monte Carlo (MATLAB)
        │   └── sim_logging/           # Data logging (planned)
        ├── scripts/                   # Visualization generation
        ├── figures/                   # Publication-quality outputs (PNG + PDF)
        ├── config/                    # YAML parameter files
        ├── tests/                     # pytest suite (47 tests)
        └── docs/                      # Architecture + future directions
```

---

## Quick Start

### Prerequisites

- Python 3.10+ (3.11 recommended for Open3D compatibility)
- MATLAB R2022a+ (optional — for GNC prototyping modules)

### Install & Test

```bash
cd software/swarm_inspection_sim
pip install -r requirements.txt
python -m pytest tests/ -v
```

### Generate Visualizations

```bash
python scripts/generate_visualizations.py
```

Outputs 7 figure sets to `figures/` covering rigid body dynamics, propellant depletion, LiDAR noise, consensus convergence, coverage assignment, EKF fusion, and docking approach.

---

## Simulation Modules

### Phase 1 — GNC Foundation
| Module | Language | Description |
|--------|----------|-------------|
| `sim/physics/rigid_body_dynamics.py` | Python | 6-DOF equations of motion with quaternion kinematics |
| `gnc/control/thruster_allocator.m` | MATLAB | Pseudoinverse + QP thrust allocation for 12 thrusters |
| `gnc/control/lqr_controller.m` | MATLAB | LQR position + attitude controller |

### Phase 2 — Propulsion
| Module | Language | Description |
|--------|----------|-------------|
| `sim/propulsion/ion_thruster_model.m` | MATLAB | RF ion thruster with warmup transient, Isp, xenon depletion |
| `sim/propulsion/propellant_budget.py` | Python | Xenon budget tracker, Tsiolkovsky delta-V estimation |

### Phase 3 — LiDAR Sensor
| Module | Language | Description |
|--------|----------|-------------|
| `sim/sensors/lidar_sim.py` | Python | Open3D ray-cast LiDAR against spacecraft mesh |
| `sim/sensors/lidar_noise_model.py` | Python | Gaussian noise, dropout, multipath, motion blur |

### Phase 4 — Perception & SLAM
| Module | Language | Description |
|--------|----------|-------------|
| `perception/pose/icp_pose_estimator.py` | Python | ICP registration for 6-DOF pose estimation |
| `perception/mapping/map_fusion.py` | Python | Multi-drone point cloud fusion + voxel downsampling |

### Phase 5 — Swarm Coordination
| Module | Language | Description |
|--------|----------|-------------|
| `swarm/formation/formation_controller.py` | Python | PD formation control with gossip consensus |
| `swarm/coverage/coverage_optimizer.py` | Python | Hungarian algorithm sector assignment |
| `swarm/fault/fault_monitor.py` | Python | Heartbeat-based failure detection + callbacks |

### Phase 6 — Data Fusion
| Module | Language | Description |
|--------|----------|-------------|
| `fusion/ekf_fusion.py` | Python | Extended Kalman Filter fusing multi-drone poses |
| `fusion/guidance/docking_guidance.py` | Python | Approach corridor, closure rate, go/no-go logic |

### Phase 7 — Integration
| Module | Language | Description |
|--------|----------|-------------|
| `integration/simulation_runner.py` | Python | Top-level orchestrator wiring all subsystems |
| `integration/use_cases/` | Python | Whole inspection jobs with orbital motion, gas, battery and camera coverage |
| `integration/validation/monte_carlo.m` | MATLAB | Monte Carlo validation with dispersed initial conditions |

---

## Configuration

Tunable parameters live in YAML files — no magic numbers in source:

- **`config/drone_config.yaml`** — mass (9.96 kg) and inertia from the CAD model, 8 fixed + 4 gimbaled cold-gas thrusters (nitrogen, 10 bar feed, Isp 73 s), LiDAR specs
- **`config/mission_params.yaml`** — mission duration, swarm size, formation gains, docking corridor, EKF tuning, Monte Carlo dispersions

---

## Test Suite

```
tests/test_gnc.py         16 tests — rigid body dynamics, quaternion math, propellant budget
tests/test_perception.py   9 tests — LiDAR noise pipeline, ICP registration (Open3D)
tests/test_swarm.py       22 tests — formation, consensus, coverage, fault monitor, EKF, docking
```

**47 total** | 45 passing | 2 skipped (Open3D dependency)

---

## Visualizations

Generated figures in `figures/` (PNG + PDF at 300 DPI):

| Figure | What it shows |
|--------|---------------|
| `p1_rigid_body_dynamics` | Angular velocity and quaternion evolution under torque pulse |
| `p2_propellant_budget` | Delta-V depletion and xenon mass over 24-hour mission |
| `p3_lidar_noise` | Clean vs noisy vs motion-blurred point clouds on sphere target |
| `p5_consensus_convergence` | 5-drone formation center consensus convergence (X, Y, Z) |
| `p5_coverage_assignment` | Hungarian drone-to-sector assignment around target |
| `p6_ekf_convergence` | EKF position estimate converging to true value with error norm |
| `p6_docking_approach` | Range, closure rate, lateral error, and go/no-go over approach |

---

## Roadmap

### Near-Term
- Upgrade to RK4 integrator for energy conservation
- Port MATLAB control modules to Python for full closed-loop in `simulation_runner.py`
- Implement Clohessy-Wiltshire (Hill) equations for orbital relative motion
- Build mesh network comms model with latency and packet loss

### Mid-Term
- Model predictive control (MPC) replacing LQR for constraint-aware trajectories
- GTSAM factor graph SLAM backend
- Camera sensor simulation for visual pose estimation
- ROS 2 node wrappers for distributed simulation

### Long-Term
- Gazebo 3D environment with realistic spacecraft mesh and lighting
- Hardware-in-the-loop with STM32/FPGA flight controller boards
- ns-3 S-band/UHF link simulation with Doppler and propagation
- Parallelized Monte Carlo (1000+ runs) with automated pass/fail

---

## Toolchain

| Tool | Role |
|------|------|
| Python 3.11+ | Physics, perception, swarm, fusion, integration |
| MATLAB/Simulink | GNC prototyping, Monte Carlo, control design |
| NumPy / SciPy | Math backbone for all Python modules |
| Open3D | Point cloud processing, ICP, LiDAR ray-casting |
| PyYAML | Configuration management |
| pytest | Test framework |
| Gazebo (planned) | 3D physics environment |
| ROS 2 (planned) | Multi-drone middleware |
| GTSAM (planned) | Factor graph SLAM |
| ns-3 (planned) | Network simulation |

---

## License

TBD

---

## Contributing

This is a multi-contributor project. Keep module boundaries clean and document interfaces between subsystems explicitly. See `software/swarm_inspection_sim/docs/architecture.md` for the full architecture specification and state vector conventions.
