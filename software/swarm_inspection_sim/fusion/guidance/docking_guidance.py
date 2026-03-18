"""Docking guidance: approach corridor, closure rate, and go/no-go logic.

Converts fused target pose estimate into actionable docking commands
for the chaser spacecraft.
"""

import logging

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


class DockingGuidance:
    """Evaluate docking approach geometry and issue go/no-go decisions."""

    def __init__(
        self,
        approach_corridor_m: float = 0.5,
        max_closure_ms: float = 0.1,
    ) -> None:
        self.corridor = approach_corridor_m
        self.max_close = max_closure_ms

    def compute(
        self,
        target_pose: NDArray,
        chaser_pose: NDArray,
        chaser_vel: NDArray,
    ) -> dict:
        """Compute docking guidance parameters.

        Parameters
        ----------
        target_pose : (7,) or (13,) — target [pos(3), quat(4), ...]
        chaser_pose : (7,) or (13,) — chaser [pos(3), quat(4), ...]
        chaser_vel : (3,) — chaser velocity in world frame [m/s]

        Returns
        -------
        guidance : dict with keys:
            range_m, closure_ms, lateral_err_m, alignment, go_nogo
        """
        # Relative position and velocity
        r_rel = target_pose[:3] - chaser_pose[:3]
        dist = np.linalg.norm(r_rel)

        if dist < 1e-9:
            logger.warning("Target and chaser co-located — degenerate case")
            return {
                "range_m": 0.0,
                "closure_ms": 0.0,
                "lateral_err_m": 0.0,
                "alignment": 1.0,
                "go_nogo": False,
            }

        r_hat = r_rel / dist

        # Closure rate (positive = approaching target)
        # r_hat points from chaser to target; dot(vel, r_hat) > 0 when
        # the chaser moves toward the target.
        closure_rate = float(np.dot(chaser_vel, r_hat))

        # Lateral offset from the target's approach axis.
        # Approach axis = target +x in target body frame (identity quat → [1,0,0]).
        # We compute the chaser's perpendicular distance from this axis.
        approach_dir = _quat_rotate(target_pose[3:7], np.array([1.0, 0.0, 0.0]))
        r_chaser = chaser_pose[:3] - target_pose[:3]  # target → chaser
        along = np.dot(r_chaser, approach_dir) * approach_dir
        lateral = r_chaser - along
        lat_err = float(np.linalg.norm(lateral))

        # Attitude alignment (quaternion dot product → 1.0 = aligned)
        q_tgt = target_pose[3:7]
        q_chs = chaser_pose[3:7]
        alignment = float(abs(np.dot(q_tgt, q_chs)))

        go = lat_err < self.corridor and closure_rate < self.max_close

        if go:
            logger.info(
                "GO: range=%.2fm, closure=%.3fm/s, lat=%.3fm, align=%.3f",
                dist, closure_rate, lat_err, alignment,
            )
        else:
            logger.warning(
                "NO-GO: range=%.2fm, closure=%.3fm/s, lat=%.3fm, align=%.3f",
                dist, closure_rate, lat_err, alignment,
            )

        return {
            "range_m": float(dist),
            "closure_ms": closure_rate,
            "lateral_err_m": lat_err,
            "alignment": alignment,
            "go_nogo": go,
        }


def _quat_rotate(q: NDArray, v: NDArray) -> NDArray:
    """Rotate vector v by quaternion q (scalar-first: [w, x, y, z])."""
    w, x, y, z = q
    # Rodrigues via quaternion sandwich: q * [0,v] * q_conj
    t = 2.0 * np.cross(np.array([x, y, z]), v)
    return v + w * t + np.cross(np.array([x, y, z]), t)
