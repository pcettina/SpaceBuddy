"""Inspection targets as surface patches, and what the camera has seen of them."""

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Camera:
    width_px: int
    height_px: int
    fov_deg: float  # horizontal

    @property
    def focal_px(self) -> float:
        return self.width_px / 2 / np.tan(np.radians(self.fov_deg) / 2)


@dataclass(frozen=True)
class Box:
    """Solid that can hide patches behind it."""

    center: tuple[float, float, float]
    size: tuple[float, float, float]


@dataclass
class Target:
    points: np.ndarray
    normals: np.ndarray
    areas: np.ndarray
    solids: list[Box] = field(default_factory=list)
    names: np.ndarray | None = None


def cylinder(radius: float, length: float, patch: float = 0.4) -> Target:
    """Side wall of a cylinder along y (no end caps)."""
    around, along = round(2 * np.pi * radius / patch), round(length / patch)
    a, y = np.meshgrid((np.arange(around) + 0.5) * 2 * np.pi / around,
                       ((np.arange(along) + 0.5) / along - 0.5) * length, indexing="ij")
    normals = np.stack([np.cos(a), np.zeros_like(a), np.sin(a)], -1).reshape(-1, 3)
    points = radius * normals + np.stack([0 * y, y, 0 * y], -1).reshape(-1, 3)
    return Target(points, normals, np.full(len(points), 2 * np.pi * radius * length / len(points)))


def boxes(solids: list[Box], names: list[str], patch: float = 0.4) -> Target:
    points, normals, areas, labels = [], [], [], []
    for solid, name in zip(solids, names):
        c, half = np.array(solid.center), np.array(solid.size) / 2
        for axis in range(3):
            i, j = [k for k in range(3) if k != axis]
            ni, nj = (max(1, round(2 * half[k] / patch)) for k in (i, j))
            u, w = np.meshgrid(((np.arange(ni) + 0.5) / ni * 2 - 1) * half[i],
                               ((np.arange(nj) + 0.5) / nj * 2 - 1) * half[j], indexing="ij")
            for sign in (1.0, -1.0):
                p = np.zeros((u.size, 3))
                p[:, i], p[:, j], p[:, axis] = u.ravel(), w.ravel(), sign * half[axis]
                normal = np.zeros(3)
                normal[axis] = sign
                points.append(p + c)
                normals.append(np.tile(normal, (u.size, 1)))
                areas.append(np.full(u.size, 4 * half[i] * half[j] / u.size))
                labels += [name] * u.size
    target = Target(np.vstack(points), np.vstack(normals), np.concatenate(areas), list(solids), np.array(labels))
    # Faces pressed against another box can't be seen by anyone.
    probe = target.points + 0.02 * target.normals
    hidden = np.zeros(len(probe), bool)
    for solid in solids:
        hidden |= (np.abs(probe - np.array(solid.center)) < np.array(solid.size) / 2).all(1)
    keep = ~hidden
    return Target(target.points[keep], target.normals[keep], target.areas[keep], target.solids, target.names[keep])


def _blocked(eye: np.ndarray, points: np.ndarray, solids: list[Box]) -> np.ndarray:
    """True where a box stands between the eye and the patch."""
    blocked = np.zeros(len(points), bool)
    d = points - eye
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    for solid in solids:
        c, half = np.array(solid.center), np.array(solid.size) / 2
        t1, t2 = (c - half - eye) / d, (c + half - eye) / d
        enter, leave = np.minimum(t1, t2).max(1), np.maximum(t1, t2).min(1)
        blocked |= (enter < leave) & (enter > 0) & (enter < 0.995)
    return blocked


class Coverage:
    """Finest detail (metres per pixel) each patch has been photographed at.

    A view counts when the patch is in frame, seen within ``max_incidence_deg``
    of square-on, not hidden, and lit by the sun, by sunlit Earth, or by the
    drone's own lamps within ``lamp_range`` metres.
    """

    def __init__(self, target: Target, camera: Camera, lamp_range: float = 5.0, max_incidence_deg: float = 60.0):
        self.target, self.camera, self.lamp_range = target, camera, lamp_range
        self.min_cos = np.cos(np.radians(max_incidence_deg))
        self.best = np.full(len(target.points), np.inf)

    def look(self, eye, axes, sun, earth_lit: bool, tumble: np.ndarray | None = None) -> None:
        """``axes`` rows are the camera's forward, left and up directions."""
        target = self.target
        if tumble is not None:  # work in the target's own turning frame
            eye, axes, sun = tumble.T @ eye, axes @ tumble, None if sun is None else tumble.T @ sun
        nadir = np.array([-1.0, 0, 0]) if tumble is None else tumble.T @ np.array([-1.0, 0, 0])
        ray = target.points - eye
        distance = np.linalg.norm(ray, axis=1)
        cos_view = -(ray * target.normals).sum(1) / distance
        forward = ray @ axes[0]
        focal = self.camera.focal_px
        seen = cos_view > self.min_cos
        seen &= forward > 0.05
        forward = np.where(forward > 0.05, forward, 1.0)
        seen &= np.abs(ray @ axes[1]) / forward * focal < self.camera.width_px / 2
        seen &= np.abs(ray @ axes[2]) / forward * focal < self.camera.height_px / 2
        lit = distance < self.lamp_range
        if sun is not None:
            lit |= target.normals @ sun > 0.05
        if earth_lit:
            lit |= target.normals @ nadir > 0.3
        seen &= lit
        if not seen.any():
            return
        index = np.flatnonzero(seen)
        index = index[~_blocked(eye, target.points[index], target.solids)]
        self.best[index] = np.minimum(self.best[index], distance[index] / focal / cos_view[index])

    def fraction(self, detail: float, where: np.ndarray | None = None) -> float:
        """Share of the area seen at ``detail`` metres per pixel or finer."""
        where = np.ones(len(self.best), bool) if where is None else where
        return float(self.target.areas[where & (self.best <= detail)].sum() / self.target.areas[where].sum())
