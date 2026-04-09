"""Inter-drone potential field repulsion for swarm collision avoidance.

A lightweight, numerically stable alternative to the classic Khatib inverse
potential field: each neighbor inside `safety_radius` contributes a linear
spring force that grows as they approach. Outside the safety radius the
contribution is exactly zero, so drones far apart pay no control cost.

    F_rep_ij = k_rep * max(0, r_safe - d_ij) * (p_i - p_j) / d_ij

This is symmetric (Newton's third law), continuous across the boundary,
and has a well-defined zero gradient at exactly d = r_safe. It composes
additively with the PD rendezvous force from PositionPDController.

Usage pattern
-------------
    f_rendezvous = pos_ctrl.compute_force(pos, vel, pos_desired)
    f_repulsion  = repulsion_force(pos, neighbors, safety_radius=1.5, k_rep=20.0)
    f_total      = f_rendezvous + f_repulsion
    body.step(f_total, tau, dt)

Tuning
------
- `safety_radius` : hard minimum separation you want enforced [m]
- `k_rep` : repulsion stiffness. A rough rule: pick k_rep so that at
            half the safety radius, the repulsion force dominates the PD
            pull-in force for a typical slot offset. For the Arch Angel
            demo (mass 25 kg, pos_kp ~ 1.5 N/m, slot error ~ 6 m), the PD
            force is ~9 N. To dominate at d = r_safe/2, need
            k_rep * (r_safe/2) > 9  →  k_rep > 18/r_safe ≈ 12 for r_safe=1.5.
            Start at k_rep=20 and bump as needed.
"""

import logging

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


def repulsion_force(
    pos: NDArray,
    neighbor_positions: list[NDArray] | NDArray,
    safety_radius: float = 1.5,
    k_rep: float = 20.0,
) -> NDArray:
    """Linear-spring repulsion force against neighbors inside safety_radius.

    Parameters
    ----------
    pos : (3,) position of the drone this force will be applied to [m]
    neighbor_positions : list of (3,) arrays or (M, 3) ndarray
        World-frame positions of every OTHER drone in the swarm.
        Do not include `pos` itself in the list.
    safety_radius : float
        Maximum distance at which repulsion is non-zero [m].
    k_rep : float
        Repulsion stiffness [N/m]. See module docstring for tuning.

    Returns
    -------
    F : (3,) world-frame repulsion force [N]
    """
    pos = np.asarray(pos, dtype=float)
    if len(neighbor_positions) == 0:
        return np.zeros(3)

    neighbors = np.asarray(neighbor_positions, dtype=float)
    if neighbors.ndim == 1:
        neighbors = neighbors.reshape(1, 3)

    total = np.zeros(3)
    for npos in neighbors:
        delta = pos - npos
        d = float(np.linalg.norm(delta))
        if d < 1e-6:
            # Degenerate: push in an arbitrary direction so the optimizer does not stall.
            direction = np.array([1.0, 0.0, 0.0])
            penetration = safety_radius
        elif d >= safety_radius:
            continue
        else:
            direction = delta / d
            penetration = safety_radius - d
        total += k_rep * penetration * direction
    return total


def min_pairwise_distance(positions: NDArray) -> float:
    """Minimum pairwise distance in a set of N positions.

    Useful as a safety metric for closed-loop demos: if
    min_pairwise_distance ever drops below safety_radius, the avoidance
    system has failed.
    """
    positions = np.asarray(positions, dtype=float)
    n = positions.shape[0]
    if n < 2:
        return float("inf")
    min_d = float("inf")
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(positions[i] - positions[j]))
            if d < min_d:
                min_d = d
    return min_d
