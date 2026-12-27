# Swarm Inspection Simulation Suite — Architecture

## System Overview

A layered simulation architecture for validating xenon-ion-propelled autonomous
inspection drone swarms operating in orbital proximity to a target spacecraft.

```
┌─────────────────────────────────────────────────────────┐
│                   Integration Layer (P7)                 │
│        simulation_runner.py  •  monte_carlo.m           │
├──────────────────────┬──────────────────────────────────┤
│   Data Fusion (P6)   │       Swarm Layer (P5)           │
│  ekf_fusion.py       │  formation_controller.py         │
│  docking_guidance.py │  coverage_optimizer.py            │
│                      │  fault_monitor.py                 │
├──────────────────────┴──────────────────────────────────┤
│                  Perception Layer (P4)                    │
│        icp_pose_estimator.py  •  map_fusion.py          │
├─────────────────────────────────────────────────────────┤
│                   Sensor Layer (P3)                       │
│          lidar_sim.py  •  lidar_noise_model.py          │
├─────────────────────────────────────────────────────────┤
│                 Propulsion Layer (P2)                     │
│       ion_thruster_model.m  •  propellant_budget.py     │
├─────────────────────────────────────────────────────────┤
│                GNC Foundation (P1)                        │
│  rigid_body_dynamics.py • thruster_allocator.m          │
│  lqr_controller.m                                        │
└─────────────────────────────────────────────────────────┘
```

## Data Flow

```
Physics (6-DOF) ──► Propulsion (thrust/mass) ──► Sensors (LiDAR scan)
       │                                               │
       ▼                                               ▼
  GNC Control  ◄──── Fusion (EKF) ◄──── Perception (ICP/map)
       │                  │
       ▼                  ▼
  Thruster Cmds    Docking Guidance (go/no-go)
```

## State Vector Convention

All modules share a 13-element state vector:

| Index | Symbol | Description           | Units   |
|-------|--------|-----------------------|---------|
| 0-2   | x,y,z  | Position (world)      | m       |
| 3-6   | qw,qx,qy,qz | Orientation (scalar-first) | — |
| 7-9   | vx,vy,vz | Velocity (world)    | m/s     |
| 10-12 | wx,wy,wz | Angular velocity (body) | rad/s |

## Language Boundary

- **Python**: Physics sim, perception, swarm logic, data fusion, integration
- **MATLAB**: Control design (LQR), thruster allocation (QP), Monte Carlo, Simulink prototyping

MATLAB modules are algorithm prototypes. When mature, they should be ported to
Python for unified simulation. `simulation_runner.py` only imports Python modules.

## Configuration

All tunable parameters live in YAML config files:
- `config/drone_config.yaml` — physical properties, propulsion, LiDAR
- `config/mission_params.yaml` — mission timeline, swarm topology, EKF tuning

No magic numbers in source code.

## Testing

```bash
cd software/swarm_inspection_sim
pip install -r requirements.txt
python -m pytest tests/ -v
```

Tests are organized by subsystem:
- `test_gnc.py` — rigid body dynamics, propellant budget
- `test_perception.py` — LiDAR noise model, ICP registration
- `test_swarm.py` — formation, coverage, fault monitor, EKF, docking guidance

## Future Directions

### Near-Term (Next Iteration)
- **RK4 integrator**: Upgrade `rigid_body_dynamics.py` from symplectic Euler to 4th-order Runge-Kutta for improved energy conservation in long simulations
- **Port MATLAB to Python**: Rewrite `thruster_allocator.m` and `lqr_controller.m` in Python (using `scipy.optimize.minimize` for QP, `scipy.linalg.solve_continuous_are` for LQR) so `simulation_runner.py` can close the full GNC loop
- **Orbital mechanics**: Implement Keplerian two-body propagator in `sim/environment/` for realistic relative motion (CW/Hill equations for proximity ops)
- **Comms model**: Build `swarm/comms/mesh_network_sim.py` with latency, bandwidth, and packet loss to stress-test consensus and fault detection under realistic link budgets

### Mid-Term
- **MPC controller**: Replace LQR with a model predictive controller (`gnc/control/mpc_controller.m` → Python) for constraint-aware trajectory optimization with thruster saturation
- **SLAM backend**: Integrate GTSAM factor graph in `perception/tracking/` for multi-drone collaborative SLAM
- **Camera sensor**: Add `sim/sensors/camera_sim.py` for visual pose estimation (feature-based or learned) as a LiDAR complement
- **ROS 2 integration**: Wrap Python modules as ROS 2 nodes for distributed simulation and eventual hardware-in-the-loop

### Long-Term
- **Gazebo world**: Full 3D environment with target spacecraft mesh, solar panel occlusion, and realistic lighting for sensor fidelity
- **Hardware-in-the-loop**: Interface with flight controller dev boards (STM32/FPGA) via UART for real-time thruster allocation validation
- **ns-3 network sim**: Model S-band/UHF inter-drone and ground links with realistic propagation delays and Doppler effects
- **Monte Carlo scaling**: Parallelized Monte Carlo (`parfor` → Python `multiprocessing`) with 1000+ runs and automated pass/fail criteria

## Gimbal Models

| Module | Joint | Use |
|--------|-------|-----|
| `sim/propulsion/gimbal_model.py` | Pitch and yaw | Thrust vectoring, with `GimbaledThrusterLayout` |
| `sim/propulsion/rotate_tilt_gimbal.py` | Rotate and tilt (NASA MFS-TOPS-74) | Payload pointing; not connected to the thruster layout |

Both share the heat model in `sim/propulsion/gimbal_thermal.py`. In the
`rotate_tilt_gimbal` config block, only the values marked NASA are published.

## Use-Case Simulations

`integration/use_cases/` flies one drone through a whole job: a satellite
self-check, a station module survey, a docking watch, a pass around a tumbling
satellite, a leak hunt and a heat shield pass.

```bash
cd software
python -m swarm_inspection_sim.integration.use_cases
```

| Module | Role |
|--------|------|
| `guidance.py` | Paths that use relative orbital motion (Clohessy-Wiltshire) |
| `flight.py` | Six-axis flight with pulsed thrusters, optional wheels, gas, battery, navigation error |
| `targets.py` | Surface patches, lighting, and the detail the camera sees each patch at |
| `leak_search.py` | Bayesian search with a pressure sensor |
| `missions.py` | The jobs, plus drift after thrust loss and a stuck-valve test |

Frame: x away from Earth, y along the orbit, z along the orbit normal. The
camera faces the drone's +X.

Assumed, not measured: 5 ms shortest pulse, thrusters 5% off in strength and
3 mm off line, position known to 1-5 cm, velocity to 1-3 mm/s, lamps that reach
5 m, and the leak sensor's noise. Left out: valve lag, tank cooling, exhaust
hitting the target, flexible parts and obstacle avoidance.
