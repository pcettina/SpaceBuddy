"""Finding a gas leak on a hull with a pressure sensor.

A small leak into vacuum spreads as a cosine plume: the pressure falls with the
square of the distance and with the angle from the hull's normal. The search
keeps a probability for every hull patch and leak size, and updates it after
each reading.
"""

import numpy as np

from swarm_inspection_sim.integration.use_cases.targets import Target

# Peak pressure 1 m from a 100 lb/year ammonia leak, a rate seen on the ISS.
AMMONIA_100_LB_YR = 8.1e-7  # Torr
SENSOR_FLOOR = 1e-9  # Torr, assumed background noise
SENSOR_GAIN_ERROR = 0.2  # assumed spread of each reading


def pressure(source: np.ndarray, normal: np.ndarray, eye: np.ndarray, strength: float) -> np.ndarray:
    ray = eye - source
    squared = (ray * ray).sum(-1)
    cosine = (ray * normal).sum(-1) / np.sqrt(squared)
    return strength * np.maximum(cosine, 0) / squared


def reading(rng, source, normal, eye, strength) -> float:
    true = float(pressure(source, normal, eye, strength))
    return true * np.exp(SENSOR_GAIN_ERROR * rng.standard_normal()) + SENSOR_FLOOR * rng.standard_normal()


class LeakMap:
    def __init__(self, hull: Target, strengths=np.geomspace(3e-8, 3e-5, 25)):
        self.hull, self.strengths = hull, strengths
        self.log = np.zeros((len(hull.points), len(strengths)))

    def update(self, eye: np.ndarray, value: float) -> None:
        unit = pressure(self.hull.points, self.hull.normals, eye, 1.0)
        want = unit[:, None] * self.strengths
        spread = np.hypot(SENSOR_GAIN_ERROR * want, SENSOR_FLOOR)
        self.log -= 0.5 * ((value - want) / spread) ** 2 + np.log(spread / SENSOR_FLOOR)

    def by_patch(self) -> np.ndarray:
        p = np.exp(self.log - self.log.max()).sum(1)
        return p / p.sum()

    def best(self) -> int:
        return int(self.by_patch().argmax())

    def spread_m(self) -> float:
        """Typical distance of the probability from the best patch."""
        p = self.by_patch()
        return float(np.sqrt((p * ((self.hull.points - self.hull.points[self.best()]) ** 2).sum(1)).sum()))
