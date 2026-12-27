"""Multi-drone target-orbit formation manager.

Coordinates a swarm of drones into a ring formation around a world-frame
target. Each drone is assigned an equally spaced angular slot on the ring
and aims its body +X axis at the target.

Composes with the single-drone controllers in gnc.control:
  - PositionPDController drives each drone toward its slot position
  - QuaternionPDController drives each drone toward its slot look_quat

Use case in the SpaceBuddy mission profile: the Arch Angel swarm enters a
ring around the host spacecraft during an inspection, each drone streaming
its bore-sighted camera feed back to the primary vehicle.
"""

import logging
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from swarm_inspection_sim.gnc.guidance.target_centering import (
    TargetOrbitSlot,
    ring_slot,
)

logger = logging.getLogger(__name__)


@dataclass
class TargetOrbitFormation:
    """Assigns N drones to N angular slots on a ring around a target.

    Parameters
    ----------
    n_drones : int
    radius : float
        Ring radius [m]
    plane_normal : (3,) ndarray
        Normal of the orbit plane in the world frame. Defaults to +Z.
    phase_offset_rad : float
        Angular offset applied to all slots. Useful for rolling the ring
        around the target over time.
    """
    n_drones: int
    radius: float
    plane_normal: NDArray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    phase_offset_rad: float = 0.0

    def slot_for(self, target: NDArray, drone_id: int) -> TargetOrbitSlot:
        return ring_slot(
            target=target,
            slot_id=drone_id,
            n_slots=self.n_drones,
            radius=self.radius,
            plane_normal=self.plane_normal,
            phase_offset_rad=self.phase_offset_rad,
        )

    def all_slots(self, target: NDArray) -> list[TargetOrbitSlot]:
        return [self.slot_for(target, i) for i in range(self.n_drones)]

    def advance_phase(self, dphase_rad: float) -> None:
        """Roll the ring by dphase radians. Useful for rotating inspection sweeps."""
        self.phase_offset_rad = (self.phase_offset_rad + dphase_rad) % (2.0 * np.pi)
