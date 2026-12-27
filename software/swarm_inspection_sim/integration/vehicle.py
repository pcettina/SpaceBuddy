"""The simulated vehicle, read from config/drone_config.yaml.

The demos and the swarm runner take their mass, inertia, gains and limits from
here, so changing the YAML changes every simulation.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from swarm_inspection_sim.sim.physics.rigid_body_dynamics import RigidBody6DOF

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "drone_config.yaml"


@dataclass(frozen=True)
class Vehicle:
    mass: float
    inertia_diag: tuple[float, float, float]
    pos_kp: float
    att_kp: float
    force_max: float
    torque_max: float

    def new_body(self) -> RigidBody6DOF:
        """A rigid body at the origin, at rest."""
        return RigidBody6DOF(mass=self.mass, inertia_tensor=np.diag(self.inertia_diag))


@lru_cache(maxsize=None)
def load_vehicle(path: Path = DEFAULT_CONFIG) -> Vehicle:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    drone, control = raw["drone"], raw["control"]
    return Vehicle(
        mass=float(drone["mass_kg"]),
        inertia_diag=tuple(float(x) for x in drone["inertia_kg_m2"]),
        pos_kp=float(control["pos_kp"]),
        att_kp=float(control["att_kp"]),
        force_max=float(control["force_max_N"]),
        torque_max=float(control["torque_max_Nm"]),
    )
