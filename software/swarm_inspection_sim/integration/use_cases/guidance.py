"""Reference paths near a target in orbit.

Frame: LVLH at the target. x points away from Earth, y along the orbit, z along
the orbit normal. Relative motion follows the Clohessy-Wiltshire equations, so
paths can coast instead of burning gas the whole way.
"""

from dataclasses import dataclass

import numpy as np


def cw_matrices(n: float, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """State transition blocks (rr, rv, vr, vv) after coasting for t seconds."""
    s, c = np.sin(n * t), np.cos(n * t)
    rr = np.array([[4 - 3 * c, 0, 0], [6 * (s - n * t), 1, 0], [0, 0, c]])
    rv = np.array([[s, 2 * (1 - c), 0], [2 * (c - 1), 4 * s - 3 * n * t, 0], [0, 0, s]]) / n
    vr = np.array([[3 * n * s, 0, 0], [6 * n * (c - 1), 0, 0], [0, 0, -n * s]])
    vv = np.array([[c, 2 * s, 0], [-2 * s, 4 * c - 3, 0], [0, 0, c]])
    return rr, rv, vr, vv


def cw_acceleration(n: float, r: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.array([3 * n * n * r[0] + 2 * n * v[1], -2 * n * v[0], -n * n * r[2]])


def safety_ellipse(n: float, radial: float, cross: float, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closed relative orbit that circles the target's flight path without thrust."""
    s, c = np.sin(n * t), np.cos(n * t)
    r = np.stack([-radial * c, 2 * radial * s, cross * s], axis=1)
    v = n * np.stack([radial * s, 2 * radial * c, cross * c], axis=1)
    return r, v


@dataclass
class Path:
    """Sampled reference: position, velocity and the point the camera looks at."""

    dt: float
    r: np.ndarray
    v: np.ndarray
    look: np.ndarray

    @property
    def duration(self) -> float:
        return len(self.r) * self.dt


class PathBuilder:
    """Chains path segments, starting at rest at ``start``."""

    def __init__(self, n: float, start, dt: float = 0.2):
        self.n, self.dt = n, dt
        self.here = np.asarray(start, float)
        self._r: list[np.ndarray] = []
        self._v: list[np.ndarray] = []
        self._look: list[np.ndarray] = []

    def _add(self, r: np.ndarray, v: np.ndarray, look) -> "PathBuilder":
        self._r.append(r)
        self._v.append(v)
        look = np.asarray(look, float)
        self._look.append(np.broadcast_to(look, r.shape) if look.ndim == 1 else look)
        self.here = r[-1] + v[-1] * self.dt
        return self

    def _times(self, duration: float) -> np.ndarray:
        return np.arange(max(1, round(duration / self.dt))) * self.dt

    def hold(self, duration: float, look) -> "PathBuilder":
        t = self._times(duration)
        return self._add(np.tile(self.here, (len(t), 1)), np.zeros((len(t), 3)), look)

    def line(self, to, speed: float, look) -> "PathBuilder":
        step = np.asarray(to, float) - self.here
        length = np.linalg.norm(step)
        if length < 1e-9:
            return self
        t = self._times(length / speed)
        v = step / (len(t) * self.dt)
        return self._add(self.here + t[:, None] * v, np.tile(v, (len(t), 1)), look)

    def coast(self, to, duration: float, look) -> "PathBuilder":
        """One push, then drift: arrives at ``to`` after ``duration`` seconds."""
        t = self._times(duration)
        rr, rv, _, _ = cw_matrices(self.n, len(t) * self.dt)
        r0 = self.here
        v0 = np.linalg.solve(rv, np.asarray(to, float) - rr @ r0)
        r, v = np.empty((len(t), 3)), np.empty((len(t), 3))
        for i, ti in enumerate(t):
            a, b, c, d = cw_matrices(self.n, ti) if ti > 0 else (np.eye(3), np.zeros((3, 3)), np.zeros((3, 3)), np.eye(3))
            r[i], v[i] = a @ r0 + b @ v0, c @ r0 + d @ v0
        return self._add(r, v, look)

    def arc(self, center, axis, angle: float, speed: float, look=None) -> "PathBuilder":
        """Fly part of a circle about ``axis``, by default facing its centre."""
        center, axis = np.asarray(center, float), np.asarray(axis, float)
        axis = axis / np.linalg.norm(axis)
        arm = self.here - center
        arm = arm - axis * (arm @ axis)
        radius = np.linalg.norm(arm)
        t = self._times(abs(angle) * radius / speed)
        phi = np.linspace(0, angle, len(t), endpoint=False)[:, None]
        side = np.cross(axis, arm)
        plane = self.here - arm
        r = plane + np.cos(phi) * arm + np.sin(phi) * side
        v = (-np.sin(phi) * arm + np.cos(phi) * side) * (angle / (len(t) * self.dt))
        return self._add(r, v, np.asarray(plane if look is None else look, float))

    def custom(self, r: np.ndarray, v: np.ndarray, look) -> "PathBuilder":
        return self._add(r, v, look)

    def build(self) -> Path:
        return Path(self.dt, np.vstack(self._r), np.vstack(self._v), np.vstack(self._look))
