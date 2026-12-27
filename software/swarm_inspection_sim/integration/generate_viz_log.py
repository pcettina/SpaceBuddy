"""Generate a viz_log.json for the Blender animator from a closed-loop run.

This is the bridge between the Python closed-loop simulation and the Blender
animator in software/viz/blender_animator.py. The animator reads a fixed JSON
schema produced by StateLogger, and the closed-loop demo already writes that
exact schema via export_to_blender_json. All this script does is tie the two
ends together with sensible defaults so you can run one command and then
press "Run Script" in Blender.

Usage
-----
    # Default: 30 s single-drone rendezvous scenario, JSON to viz/viz_log.json
    python -m swarm_inspection_sim.integration.generate_viz_log

    # A specific scenario + a custom output path
    python -m swarm_inspection_sim.integration.generate_viz_log \
        --scenario swarm --n-drones 5 --duration 40 \
        --output /path/to/viz_log.json

Then in Blender:
    Scripting workspace -> Open -> software/viz/blender_animator.py -> Run
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from swarm_inspection_sim.gnc.control.thrust_allocation import ThrustAllocator
from swarm_inspection_sim.integration.demo_target_centering import (
    export_to_blender_json,
    orbiting_target,
    run_single_drone,
    run_swarm_ring,
)
from swarm_inspection_sim.integration.hardware_export import load_unified_config
from swarm_inspection_sim.integration.vehicle import DEFAULT_CONFIG

logger = logging.getLogger(__name__)


# The animator's default VIZ_LOG_PATH. Overridable via --output.
DEFAULT_VIZ_LOG = (
    Path(__file__).resolve().parents[3] / "software" / "viz" / "viz_log.json"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario",
        choices=["single", "swarm", "moving", "allocated"],
        default="swarm",
        help="single: 1-drone rendezvous  |  swarm: N-drone ring formation  |  "
             "moving: 1 drone tracking an orbiting target  |  allocated: swarm "
             "with the 12-thruster allocator",
    )
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--n-drones", type=int, default=5)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_VIZ_LOG,
        help="Where to write viz_log.json. Defaults to software/viz/viz_log.json "
             "which matches blender_animator.py's VIZ_LOG_PATH.",
    )
    parser.add_argument(
        "--mission-label",
        default=None,
        help="Overrides the mission name baked into the JSON meta block. "
             "Defaults to the scenario name.",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    label = args.mission_label or f"closed_loop_{args.scenario}"

    if args.scenario == "single":
        result = run_single_drone(duration_s=args.duration, dt=args.dt)
    elif args.scenario == "swarm":
        result = run_swarm_ring(
            n_drones=args.n_drones, duration_s=args.duration, dt=args.dt
        )
    elif args.scenario == "moving":
        moving = orbiting_target(np.zeros(3), radius=4.0, omega_rad_s=0.15)
        result = run_single_drone(
            duration_s=max(args.duration, 45.0),
            dt=args.dt,
            target=moving,
            initial_pos=np.array([12.0, 0.0, 5.0]),
        )
    elif args.scenario == "allocated":
        layout = load_unified_config(DEFAULT_CONFIG).build_thruster_layout().compute()
        allocator = ThrustAllocator(B=layout.B, u_max=layout.max_thrust_N)
        result = run_swarm_ring(
            n_drones=args.n_drones,
            duration_s=args.duration,
            dt=args.dt,
            allocator=allocator,
        )
    else:
        raise ValueError(f"unknown scenario {args.scenario!r}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    path = export_to_blender_json(result, args.output, mission_label=label)
    logger.info(
        "viz_log.json ready at %s  (open blender_animator.py and press Run)",
        path,
    )


if __name__ == "__main__":
    main()
