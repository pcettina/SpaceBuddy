# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

SpaceBuddy is a venture to develop space-rated drones with full rotational thrusters (omnidirectional maneuvering analogous to modern quadcopter agility) for use in space. The initial use case is as an external mission assistant for orbital rendezvous, docking, and landing operations — providing multiple real-time viewpoints and precision positioning data from outside the primary spacecraft.

## Repository Structure

```
SpaceBuddy/
├── business/          # Business planning, legal, and financial documents
│   ├── finance/
│   ├── legal/
│   └── planning/
├── docs/              # Cross-cutting documentation
├── hardware/          # PCB designs, mechanical CAD, component specs, test results
│   ├── components/
│   ├── designs/
│   └── testing/
├── research/          # Literature, feasibility studies, technical references
└── software/          # All firmware and software
    ├── comms/         # Communication protocols (inter-drone, ground, spacecraft)
    ├── flight-controller/  # Attitude control, thruster allocation, GNC
    ├── vision/        # Computer vision, pose estimation, telemetry overlays
    └── swarm_inspection_sim/  # Multi-drone inspection simulation suite
        ├── sim/           # Physics, propulsion, sensor models
        ├── gnc/           # GNC control algorithms (MATLAB + Python)
        ├── perception/    # ICP pose estimation, 3D mapping
        ├── swarm/         # Formation, coverage, fault tolerance
        ├── fusion/        # EKF data fusion, docking guidance
        ├── integration/   # Simulation runner, Monte Carlo validation
        ├── config/        # YAML configuration files
        └── tests/         # pytest test suite
```

## Development Status

Swarm inspection simulation suite scaffolded with 7-phase architecture (GNC → Propulsion → LiDAR → Perception → Swarm → Fusion → Integration). Core modules implemented with starter algorithms; hardware and comms subsystems pending.

## Architecture Notes

- **Flight control**: Full rotational thruster array requires 6-DOF thrust allocation (position + attitude independently controllable). The control stack will need a thruster allocation matrix layer below the attitude/position controller.
- **Vision subsystem**: Primary role is real-time external pose estimation of the host spacecraft and docking targets. Expect tight latency requirements.
- **Comms**: Must handle relay to ground and direct link to the primary spacecraft. Space link protocols (CCSDS, UART over RS-422, or S-band) will govern design choices.
- **Shared project**: Multiple contributors — keep module boundaries clean and document interfaces between subsystems explicitly.

## Build & Test

### Swarm Inspection Simulation Suite

```bash
cd software/swarm_inspection_sim
pip install -r requirements.txt
python -m pytest tests/ -v
```

- **Python deps**: numpy, scipy, open3d, pyyaml, pytest
- **MATLAB modules**: Add `software/swarm_inspection_sim/` to MATLAB path
- **Config files**: `config/drone_config.yaml`, `config/mission_params.yaml`
- **Architecture docs**: `software/swarm_inspection_sim/docs/architecture.md`
