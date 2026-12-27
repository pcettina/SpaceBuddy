"""Fly every job with the drone in drone_config.yaml and print the results."""

from concurrent.futures import ProcessPoolExecutor

from swarm_inspection_sim.integration.use_cases.flight import Drone
from swarm_inspection_sim.integration.use_cases.missions import JOBS


def _run(name: str) -> dict:
    return JOBS[name](Drone.from_config())[0]


def main() -> None:
    with ProcessPoolExecutor() as pool:
        for name, out in zip(JOBS, pool.map(_run, JOBS)):
            print(f"\n{name}")
            for key, value in out.items():
                shown = ", ".join(f"{v:.1f}" for v in value) if isinstance(value, list) else f"{value:.3g}"
                print(f"  {key.replace('_', ' '):28s} {shown}")


if __name__ == "__main__":
    main()
