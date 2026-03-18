"""Mission-level xenon propellant budget tracker.

Tracks per-thruster consumption and estimates remaining delta-V
using the Tsiolkovsky rocket equation.
"""

import logging

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


class PropellantBudget:
    """Track xenon propellant across N thrusters."""

    def __init__(
        self,
        n_thrusters: int,
        xe_mass_kg: float,
        isp_s: float = 2150.0,
    ) -> None:
        self.n = n_thrusters
        self.xe = [xe_mass_kg / n_thrusters] * n_thrusters
        self.isp = isp_s
        self.g0 = 9.80665

    def consume(self, thruster_id: int, mdot: float, dt: float) -> None:
        """Deplete xenon from a specific thruster."""
        consumed = mdot * dt
        self.xe[thruster_id] = max(0.0, self.xe[thruster_id] - consumed)

    def delta_v_remaining(self, dry_mass_kg: float) -> float:
        """Estimate remaining delta-V via Tsiolkovsky rocket equation.

        dv = Isp * g0 * ln(m_wet / m_dry)
        """
        total_xe = sum(self.xe)
        wet_mass = dry_mass_kg + total_xe
        if wet_mass <= dry_mass_kg:
            return 0.0
        return self.isp * self.g0 * np.log(wet_mass / dry_mass_kg)

    def total_remaining_kg(self) -> float:
        """Total xenon remaining across all thrusters."""
        return sum(self.xe)

    def report(self) -> dict:
        """Return per-thruster propellant status."""
        status = {}
        for i, x in enumerate(self.xe):
            status[f"thruster_{i:02d}"] = round(x * 1000, 2)  # grams
            logger.info("Thruster %2d: %.2f g remaining", i, x * 1000)
        return status
