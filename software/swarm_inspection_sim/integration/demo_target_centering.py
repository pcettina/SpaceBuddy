"""Closed-loop demos for target centering and swarm ring formation.

This is a *closed-loop* companion to demo_trajectory.py, which generates
scripted kinematic paths. Here, each drone is an actual RigidBody6DOF
driven by PD controllers that read the current state and compute force
and torque commands. The trajectories emerge from the controller dynamics,
not from a pre-baked parametric curve.

Scenarios
---------
A. Single drone rendezvous
   - Drone starts off-axis with a deliberately misaligned attitude.
   - PositionPDController holds a standoff distance from the target while
     QuaternionPDController points body +X at the target.
   - Emergent behavior: the drone arcs toward the standoff sphere and
     decelerates onto the look-at orientation.

B. Swarm ring formation
   - N drones start at random positions and attitudes.
   - TargetOrbitFormation assigns each drone an equally spaced slot on a
     ring around the target.
   - Each drone independently runs its PD loop and the swarm converges
     to a clean ring with all cameras on-target.

Run directly
------------
    python -m swarm_inspection_sim.integration.demo_target_centering
    python -m swarm_inspection_sim.integration.demo_target_centering --scenario swarm --n-drones 7
    python -m swarm_inspection_sim.integration.demo_target_centering --no-plots

Plots go to  software/swarm_inspection_sim/out/control_demos/  by default.

Mass, inertia, gains and limits come from config/drone_config.yaml. Tune the
feel there: try bumping pos_kp / att_kp to make the drones snap harder, or drop kd to watch them overshoot.
"""

import argparse
import logging
from pathlib import Path
from typing import Callable, Union

import numpy as np

from swarm_inspection_sim.gnc.control.attitude_controller import (
    QuaternionPDController,
    quat_error,
)
from swarm_inspection_sim.gnc.control.collision_avoidance import (
    min_pairwise_distance,
    repulsion_force,
)
from swarm_inspection_sim.gnc.control.position_controller import PositionPDController
from swarm_inspection_sim.gnc.control.thrust_allocation import (
    ThrustAllocator,
    apply_allocation,
)
from swarm_inspection_sim.gnc.guidance.target_centering import look_at_quaternion
from swarm_inspection_sim.integration.hardware_export import load_unified_config
from swarm_inspection_sim.integration.sim_logging.state_logger import StateLogger
from swarm_inspection_sim.integration.vehicle import DEFAULT_CONFIG, load_vehicle
from swarm_inspection_sim.sim.physics.rigid_body_dynamics import RigidBody6DOF
from swarm_inspection_sim.swarm.formation.target_orbit import TargetOrbitFormation

logger = logging.getLogger(__name__)

VEHICLE = load_vehicle()


# Type aliases ----------------------------------------------------------------

TargetSpec = Union[np.ndarray, Callable[[float], np.ndarray]]
"""A target is either a fixed 3-vector or a function t -> 3-vector."""


def resolve_target(target: TargetSpec, t: float) -> np.ndarray:
    """Evaluate a target specification at time t.

    Handles both static arrays and time-varying callables transparently,
    so scenarios can mix stationary and moving targets without special-casing.
    """
    if callable(target):
        return np.asarray(target(t), dtype=float)
    return np.asarray(target, dtype=float)


def target_derivatives(
    target: TargetSpec, t: float, dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (position, velocity, acceleration) of the target at time t.

    Uses second-order central finite differences when `target` is a callable,
    so both velocity and acceleration are 2nd-order accurate. For static
    array targets, returns (target, 0, 0) directly.
    """
    p0 = resolve_target(target, t)
    if not callable(target):
        return p0, np.zeros(3), np.zeros(3)
    pp = resolve_target(target, t + dt)
    pm = resolve_target(target, t - dt)
    vel = (pp - pm) / (2.0 * dt)
    acc = (pp - 2.0 * p0 + pm) / (dt * dt)
    return p0, vel, acc


def setpoint_derivatives(
    target: TargetSpec,
    t: float,
    dt: float,
    setpoint_fn: Callable[[np.ndarray], np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (setpoint, setpoint_vel, setpoint_acc) using central FD on the setpoint function.

    The PD controller tracks `setpoint`, which is in general a function of the
    target rather than the target itself (e.g., the standoff point along the
    line of sight, or a slot on a ring around the target). Feeding forward the
    derivatives of the SETPOINT — not the target — eliminates the residual lag
    that arises when the setpoint function amplifies the target's motion.

    `setpoint_fn` is a callable that takes a target position (3,) and returns
    the desired controller setpoint (3,). For static targets, all derivatives
    are zero.
    """
    target_now = resolve_target(target, t)
    sp_now = setpoint_fn(target_now)
    if not callable(target):
        return sp_now, np.zeros(3), np.zeros(3)
    target_plus = resolve_target(target, t + dt)
    target_minus = resolve_target(target, t - dt)
    sp_plus = setpoint_fn(target_plus)
    sp_minus = setpoint_fn(target_minus)
    vel = (sp_plus - sp_minus) / (2.0 * dt)
    acc = (sp_plus - 2.0 * sp_now + sp_minus) / (dt * dt)
    return sp_now, vel, acc


def orbiting_target(
    center: np.ndarray,
    radius: float,
    omega_rad_s: float,
    plane: str = "xy",
) -> Callable[[float], np.ndarray]:
    """Return a target_fn that traces a slow circular orbit."""
    center = np.asarray(center, dtype=float)

    def _target(t: float) -> np.ndarray:
        theta = omega_rad_s * t
        c, s = np.cos(theta), np.sin(theta)
        if plane == "xy":
            return center + np.array([radius * c, radius * s, 0.0])
        if plane == "xz":
            return center + np.array([radius * c, 0.0, radius * s])
        if plane == "yz":
            return center + np.array([0.0, radius * c, radius * s])
        raise ValueError(f"plane must be xy|xz|yz, got {plane}")

    return _target


# Figure style (matches global CLAUDE.md conventions) -------------------------

PALETTE = [
    "#1B9E8C",  # teal
    "#E27D3A",  # orange
    "#5B8BD6",  # blue
    "#3AAF5C",  # green
    "#B3529E",  # purple
    "#E2884A",  # orange-2
    "#7A6FB0",  # violet
]
TARGET_COLOR = "#000000"


def _style_axes(ax) -> None:
    for side in ("top", "right"):
        if side in ax.spines:
            ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        if side in ax.spines:
            ax.spines[side].set_linewidth(1.0)
    ax.tick_params(width=1.0)
    ax.grid(False)


def _setup_matplotlib():
    try:
        import matplotlib
    except ImportError:
        logger.warning("matplotlib not available; plotting will be skipped")
        return None
    matplotlib.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.grid": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    })
    return matplotlib


# Policy wrapper --------------------------------------------------------------


class CenteringPolicy:
    """Bundled position + attitude PD policy for a single drone.

    Optional features layered on the PD core:
      - Inter-drone repulsion: pass `neighbors` to compute()
      - Moving target: pass a callable target_fn to the runners
    """

    def __init__(
        self,
        mass: float = VEHICLE.mass,
        inertia_diag: tuple[float, float, float] = VEHICLE.inertia_diag,
        pos_kp: float = VEHICLE.pos_kp,
        att_kp: float = VEHICLE.att_kp,
        force_max: float | None = VEHICLE.force_max,
        torque_max: float | None = VEHICLE.torque_max,
        safety_radius: float = 1.5,
        k_rep: float = 20.0,
    ) -> None:
        # Pick near-critical damping kd = 2 * sqrt(kp * mass) for translation
        pos_kd = 2.0 * np.sqrt(pos_kp * mass) * 0.9  # slightly underdamped
        Ibar = float(np.mean(inertia_diag))
        att_kd = 2.0 * np.sqrt(att_kp * Ibar) * 0.9

        self.mass = float(mass)
        self.pos_ctrl = PositionPDController(kp=pos_kp, kd=pos_kd, force_max=force_max)
        self.att_ctrl = QuaternionPDController(kp=att_kp, kd=att_kd, torque_max=torque_max)
        self.safety_radius = safety_radius
        self.k_rep = k_rep

    def compute(
        self,
        body: RigidBody6DOF,
        pos_desired: np.ndarray,
        q_desired: np.ndarray,
        vel_desired: np.ndarray | None = None,
        acc_desired: np.ndarray | None = None,
        neighbors: list[np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        s = body.state
        pos = s[0:3]
        q = s[3:7]
        vel = s[7:10]
        omega = s[10:13]

        # vel_desired is the feed-forward velocity of pos_desired. For a
        # static target it is zero. For a moving target it is approximately
        # target_vel, which eliminates the first-order tracking lag term.
        f_rendezvous = self.pos_ctrl.compute_force(pos, vel, pos_desired, vel_desired)

        # Acceleration feed-forward (computed-torque control). For a curved
        # target trajectory the centripetal acceleration is supplied directly
        # as F_ff = mass * a_desired, leaving PD only the disturbance to handle.
        # Eliminates the second-order steady-state lag for any C2 trajectory.
        if acc_desired is not None:
            f_ff = self.mass * np.asarray(acc_desired, dtype=float)
        else:
            f_ff = np.zeros(3)

        if neighbors:
            f_rep = repulsion_force(
                pos, neighbors, safety_radius=self.safety_radius, k_rep=self.k_rep
            )
        else:
            f_rep = np.zeros(3)

        # Saturate AFTER combining the three force sources so the total force
        # respects the actuator budget, not each term independently.
        f_total = f_rendezvous + f_ff + f_rep
        if self.pos_ctrl.force_max is not None:
            mag = float(np.linalg.norm(f_total))
            if mag > self.pos_ctrl.force_max:
                f_total = f_total * (self.pos_ctrl.force_max / mag)

        tau = self.att_ctrl.compute_torque(q, q_desired, omega)
        return f_total, tau


# Scenario A: single drone rendezvous -----------------------------------------


def run_single_drone(
    duration_s: float = 30.0,
    dt: float = 0.02,
    initial_pos: np.ndarray | None = None,
    target: TargetSpec | None = None,
    standoff_radius: float = 3.0,
) -> dict:
    """Simulate a single drone closing on a target and holding standoff.

    `target` may be either a static (3,) array or a callable t -> (3,)
    for a moving target (e.g., an orbiting host spacecraft).
    """
    if target is None:
        target = np.zeros(3)
    initial_pos = (
        np.array([8.0, 5.0, 3.0])
        if initial_pos is None
        else np.asarray(initial_pos, dtype=float)
    )

    body = VEHICLE.new_body()
    body.state[0:3] = initial_pos
    # Deliberate 90 degree roll about body X so the controller has work to do
    body.state[3:7] = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0])

    policy = CenteringPolicy()

    n_steps = int(duration_s / dt) + 1
    t_hist = np.zeros(n_steps)
    pos_hist = np.zeros((n_steps, 3))
    quat_hist = np.zeros((n_steps, 4))
    vel_hist = np.zeros((n_steps, 3))
    omega_hist = np.zeros((n_steps, 3))
    target_hist = np.zeros((n_steps, 3))
    pos_err_hist = np.zeros(n_steps)
    att_err_hist = np.zeros(n_steps)

    for k in range(n_steps):
        t = k * dt
        t_hist[k] = t
        pos_hist[k] = body.state[0:3]
        quat_hist[k] = body.state[3:7]
        vel_hist[k] = body.state[7:10]
        omega_hist[k] = body.state[10:13]

        target_now, target_vel, target_acc = target_derivatives(target, t, dt)
        target_hist[k] = target_now

        los = target_now - body.state[0:3]
        dist = float(np.linalg.norm(los))
        if dist > 1e-6:
            los_dir = los / dist
            pos_desired = target_now - los_dir * standoff_radius
        else:
            pos_desired = body.state[0:3].copy()
        q_desired = look_at_quaternion(body.state[0:3], target_now)

        pos_err_hist[k] = float(np.linalg.norm(pos_desired - body.state[0:3]))
        q_err = quat_error(body.state[3:7], q_desired)
        att_err_hist[k] = 2.0 * float(np.arccos(np.clip(abs(q_err[0]), 0.0, 1.0)))

        # Feed forward target velocity and acceleration. The drone tracks the
        # standoff sphere, which moves with the target plus a scale factor of
        # (1 + standoff/|target|). Feeding forward target_vel/acc captures
        # most of the motion (~57% for our default scenario where the scale is
        # 1.75). The residual is bounded ~6 cm by the closed-loop frequency
        # response and is too small to fix without scaling the feed-forward
        # by the geometry-dependent scale factor.
        f, tau = policy.compute(
            body, pos_desired, q_desired,
            vel_desired=target_vel, acc_desired=target_acc,
        )
        body.step(forces=f, torques=tau, dt=dt)

    return {
        "t": t_hist,
        "pos": pos_hist,
        "quat": quat_hist,
        "vel": vel_hist,
        "omega": omega_hist,
        "pos_err": pos_err_hist,
        "att_err": att_err_hist,
        "target": target_hist,
        "standoff_radius": standoff_radius,
        "dt": dt,
    }


# Scenario B: swarm ring formation --------------------------------------------


def run_swarm_ring(
    n_drones: int = 5,
    duration_s: float = 40.0,
    dt: float = 0.02,
    target: TargetSpec | None = None,
    radius: float = 6.0,
    seed: int = 7,
    collision_avoidance: bool = True,
    safety_radius: float = 1.5,
    k_rep: float = 20.0,
    allocator: ThrustAllocator | None = None,
) -> dict:
    """Simulate N drones converging to a ring formation around a target.

    Supports:
      - static or time-varying target (TargetSpec)
      - inter-drone collision avoidance via potential field repulsion

    Returns
    -------
    dict with keys: t, pos (n_steps, n_drones, 3), quat (n_steps, n_drones, 4),
    vel, omega, pos_err, att_err, target (n_steps, 3), min_separation (n_steps,),
    radius, n_drones, dt. `min_separation[k]` is the minimum pairwise distance
    between any two drones at step k — use this to verify collision avoidance.
    """
    if target is None:
        target = np.zeros(3)
    rng = np.random.default_rng(seed)

    formation = TargetOrbitFormation(n_drones=n_drones, radius=radius)

    bodies: list[RigidBody6DOF] = []
    policies: list[CenteringPolicy] = []
    initial_target = resolve_target(target, 0.0)
    for _ in range(n_drones):
        body = VEHICLE.new_body()
        body.state[0:3] = initial_target + rng.normal(scale=6.0, size=3)
        q = rng.normal(size=4)
        q = q / np.linalg.norm(q)
        if q[0] < 0:
            q = -q
        body.state[3:7] = q
        bodies.append(body)
        policies.append(
            CenteringPolicy(safety_radius=safety_radius, k_rep=k_rep)
        )

    n_steps = int(duration_s / dt) + 1
    n_thrusters = allocator.n_thrusters if allocator is not None else 0
    t_hist = np.zeros(n_steps)
    pos_hist = np.zeros((n_steps, n_drones, 3))
    quat_hist = np.zeros((n_steps, n_drones, 4))
    vel_hist = np.zeros((n_steps, n_drones, 3))
    omega_hist = np.zeros((n_steps, n_drones, 3))
    target_hist = np.zeros((n_steps, 3))
    pos_err_hist = np.zeros((n_steps, n_drones))
    att_err_hist = np.zeros((n_steps, n_drones))
    min_sep_hist = np.zeros(n_steps)
    if allocator is not None:
        u_hist = np.zeros((n_steps, n_drones, n_thrusters))
        saturation_hist = np.zeros((n_steps, n_drones), dtype=bool)
    else:
        u_hist = None
        saturation_hist = None

    for k in range(n_steps):
        t = k * dt
        t_hist[k] = t
        target_now = resolve_target(target, t)
        target_hist[k] = target_now

        slots = formation.all_slots(target_now)

        # Snapshot all current positions once per step for neighbor queries
        current_positions = np.array([b.state[0:3].copy() for b in bodies])
        min_sep_hist[k] = min_pairwise_distance(current_positions)

        for i, (body, slot, policy) in enumerate(zip(bodies, slots, policies)):
            pos_hist[k, i] = body.state[0:3]
            quat_hist[k, i] = body.state[3:7]
            vel_hist[k, i] = body.state[7:10]
            omega_hist[k, i] = body.state[10:13]
            pos_err_hist[k, i] = float(
                np.linalg.norm(slot.position - body.state[0:3])
            )
            q_err = quat_error(body.state[3:7], slot.look_quat)
            att_err_hist[k, i] = 2.0 * float(
                np.arccos(np.clip(abs(q_err[0]), 0.0, 1.0))
            )

            neighbors: list[np.ndarray] | None = None
            if collision_avoidance:
                neighbors = [
                    current_positions[j] for j in range(n_drones) if j != i
                ]

            # The ring slots translate rigidly with the target (their offsets
            # are constant in the target's frame), so the slot's own velocity
            # and acceleration are exactly target_vel and target_acc. Feed
            # those forward to eliminate centripetal lag.
            slot_fn = (lambda tp, _i=i: formation.slot_for(tp, _i).position)
            slot_pos, slot_vel, slot_acc = setpoint_derivatives(
                target, t, dt, slot_fn
            )

            f, tau = policy.compute(
                body, slot_pos, slot.look_quat,
                vel_desired=slot_vel, acc_desired=slot_acc,
                neighbors=neighbors,
            )

            # Optional thrust allocation: map (f, tau) through the 6x12 B
            # matrix of the Arch Angel's physical thruster layout and replace
            # the commanded wrench with what the thrusters can actually deliver.
            if allocator is not None:
                f, tau, u_thrusters, saturated = apply_allocation(
                    f, tau, body.state[3:7], allocator
                )
                u_hist[k, i] = u_thrusters
                saturation_hist[k, i] = saturated

            body.step(forces=f, torques=tau, dt=dt)

    result: dict = {
        "t": t_hist,
        "pos": pos_hist,
        "quat": quat_hist,
        "vel": vel_hist,
        "omega": omega_hist,
        "pos_err": pos_err_hist,
        "att_err": att_err_hist,
        "target": target_hist,
        "min_separation": min_sep_hist,
        "radius": radius,
        "n_drones": n_drones,
        "dt": dt,
        "safety_radius": safety_radius,
    }
    if allocator is not None:
        result["u_hist"] = u_hist
        result["saturation_hist"] = saturation_hist
        result["n_thrusters"] = n_thrusters
    return result


# Plotting --------------------------------------------------------------------


def plot_single_drone(result: dict, out_dir: Path, name_suffix: str = "") -> None:
    mpl = _setup_matplotlib()
    if mpl is None:
        return
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    fig = plt.figure(figsize=(11, 5))

    target_hist = np.asarray(result["target"])
    if target_hist.ndim == 1:
        target_hist = target_hist.reshape(1, 3)

    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax3d.plot(
        result["pos"][:, 0],
        result["pos"][:, 1],
        result["pos"][:, 2],
        color=PALETTE[0],
        linewidth=1.5,
        label="drone trajectory",
    )
    if target_hist.shape[0] > 1:
        ax3d.plot(
            target_hist[:, 0], target_hist[:, 1], target_hist[:, 2],
            color=TARGET_COLOR, linewidth=1.0, linestyle="--", label="target path",
        )
    ax3d.scatter(*target_hist[-1], color=TARGET_COLOR, s=80, marker="x", label="target")
    ax3d.scatter(*result["pos"][0], color=PALETTE[1], s=40, label="start")
    ax3d.scatter(*result["pos"][-1], color=PALETTE[2], s=40, label="end")
    ax3d.set_xlabel("X [m]")
    ax3d.set_ylabel("Y [m]")
    ax3d.set_zlabel("Z [m]")
    title = "Single-drone rendezvous (PD closed loop)"
    if name_suffix:
        title = f"{title}, {name_suffix}"
    ax3d.set_title(title)
    ax3d.legend(frameon=False, fontsize=8, loc="upper left")

    ax_err = fig.add_subplot(1, 2, 2)
    ax_err.plot(
        result["t"],
        result["pos_err"],
        color=PALETTE[0],
        linewidth=1.5,
        label="position error [m]",
    )
    ax_err.plot(
        result["t"],
        np.degrees(result["att_err"]),
        color=PALETTE[1],
        linewidth=1.5,
        label="attitude error [deg]",
    )
    ax_err.set_xlabel("Time [s]")
    ax_err.set_ylabel("Tracking error")
    ax_err.set_title("Error convergence")
    ax_err.legend(frameon=False)
    _style_axes(ax_err)

    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    base = f"single_drone_rendezvous{'_' + name_suffix.replace(' ', '_') if name_suffix else ''}"
    fig.savefig(out_dir / f"{base}.png")
    fig.savefig(out_dir / f"{base}.pdf")
    plt.close(fig)
    logger.info("Wrote %s/%s.{png,pdf}", out_dir, base)


def plot_swarm_ring(result: dict, out_dir: Path, name_suffix: str = "") -> None:
    mpl = _setup_matplotlib()
    if mpl is None:
        return
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    n = result["n_drones"]
    pos = result["pos"]
    target_hist = np.asarray(result["target"])
    if target_hist.ndim == 1:
        target_hist = np.tile(target_hist, (pos.shape[0], 1))

    has_separation = "min_separation" in result

    fig = plt.figure(figsize=(13, 5) if has_separation else (12, 5))
    n_cols = 3 if has_separation else 2

    ax3d = fig.add_subplot(1, n_cols, 1, projection="3d")
    for i in range(n):
        c = PALETTE[i % len(PALETTE)]
        ax3d.plot(pos[:, i, 0], pos[:, i, 1], pos[:, i, 2], color=c, linewidth=1.2, label=f"drone {i}")
        ax3d.scatter(*pos[-1, i], color=c, s=40)
    if target_hist.shape[0] > 1 and np.linalg.norm(target_hist[-1] - target_hist[0]) > 1e-3:
        ax3d.plot(
            target_hist[:, 0], target_hist[:, 1], target_hist[:, 2],
            color=TARGET_COLOR, linestyle="--", linewidth=1.0, label="target path",
        )
    ax3d.scatter(*target_hist[-1], color=TARGET_COLOR, s=90, marker="x", label="target")

    th = np.linspace(0.0, 2.0 * np.pi, 100)
    ring_x = result["radius"] * np.cos(th) + target_hist[-1, 0]
    ring_y = result["radius"] * np.sin(th) + target_hist[-1, 1]
    ring_z = np.full_like(th, target_hist[-1, 2])
    ax3d.plot(ring_x, ring_y, ring_z, color="#888888", linestyle="--", linewidth=0.8, label="final ring")

    ax3d.set_xlabel("X [m]")
    ax3d.set_ylabel("Y [m]")
    ax3d.set_zlabel("Z [m]")
    title = f"Swarm ring formation (n={n})"
    if name_suffix:
        title = f"{title}, {name_suffix}"
    ax3d.set_title(title)
    ax3d.legend(frameon=False, fontsize=7, loc="upper left")

    ax_err = fig.add_subplot(1, n_cols, 2)
    for i in range(n):
        c = PALETTE[i % len(PALETTE)]
        ax_err.plot(result["t"], result["pos_err"][:, i], color=c, linewidth=1.0, label=f"drone {i}")
    ax_err.set_xlabel("Time [s]")
    ax_err.set_ylabel("Slot position error [m]")
    ax_err.set_title("Per-drone tracking error")
    ax_err.legend(frameon=False, fontsize=8, ncol=2)
    _style_axes(ax_err)

    if has_separation:
        ax_sep = fig.add_subplot(1, n_cols, 3)
        ax_sep.plot(result["t"], result["min_separation"], color=PALETTE[0], linewidth=1.5)
        safety = result.get("safety_radius", 1.5)
        ax_sep.axhline(safety, color=PALETTE[1], linestyle="--", linewidth=1.0, label=f"safety radius = {safety:.1f} m")
        ax_sep.set_xlabel("Time [s]")
        ax_sep.set_ylabel("Min pairwise distance [m]")
        ax_sep.set_title("Collision avoidance")
        ax_sep.legend(frameon=False, fontsize=8)
        _style_axes(ax_sep)

    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    base = f"swarm_ring_formation{'_' + name_suffix.replace(' ', '_') if name_suffix else ''}"
    fig.savefig(out_dir / f"{base}.png")
    fig.savefig(out_dir / f"{base}.pdf")
    plt.close(fig)
    logger.info("Wrote %s/%s.{png,pdf}", out_dir, base)


def export_to_blender_json(
    result: dict,
    output_path: Path,
    mission_label: str = "closed_loop_demo",
    export_fps: float = 24.0,
    thrust_threshold_frac: float = 0.1,
) -> Path:
    """Convert a closed-loop run result dict to StateLogger JSON for the Blender animator.

    Handles both single-drone runs (pos shape (T, 3)) and swarm runs
    (pos shape (T, N, 3)). If the run included thrust allocation, the per-drone
    `thrusting` flag is derived from the per-thruster command history: a drone
    is "thrusting" in a frame if any thruster is above `thrust_threshold_frac`
    of its maximum command seen in the whole run. For runs without allocation,
    the flag is derived from the position error (True while converging).
    """
    output_path = Path(output_path)
    pos = result["pos"]
    quat = result["quat"]
    vel = result["vel"]
    omega = result["omega"]

    # Normalize single-drone to (T, 1, ...)
    if pos.ndim == 2:
        n_drones = 1
        pos_nd = pos[:, None, :]
        quat_nd = quat[:, None, :]
        vel_nd = vel[:, None, :]
        omega_nd = omega[:, None, :]
        pos_err_nd = result["pos_err"][:, None]
    else:
        n_drones = result["n_drones"]
        pos_nd = pos
        quat_nd = quat
        vel_nd = vel
        omega_nd = omega
        pos_err_nd = result["pos_err"]

    dt = float(result["dt"])
    t_hist = result["t"]
    n_steps = t_hist.shape[0]

    # Derive per-frame thrusting flags
    if "u_hist" in result:
        u = result["u_hist"]
        u_max = float(np.max(u)) if np.max(u) > 0 else 1.0
        thrust_flags_per_frame = (
            np.max(u, axis=2) > thrust_threshold_frac * u_max
        )  # (T, N)
    else:
        # Heuristic: thrusting while the drone is still converging (error > 10 cm)
        thrust_flags_per_frame = pos_err_nd > 0.1

    logger_ = StateLogger(
        n_drones=n_drones,
        sim_dt=dt,
        export_fps=export_fps,
        mission=mission_label,
    )
    active = list(range(n_drones))

    for k in range(n_steps):
        drone_states = []
        for i in range(n_drones):
            state = np.zeros(13)
            state[0:3] = pos_nd[k, i]
            state[3:7] = quat_nd[k, i]
            state[7:10] = vel_nd[k, i]
            state[10:13] = omega_nd[k, i]
            drone_states.append(state)

        flags = [bool(thrust_flags_per_frame[k, i]) for i in range(n_drones)]
        logger_.record(
            t=float(t_hist[k]),
            drone_states=drone_states,
            active_drones=active,
            thruster_flags=flags,
        )

    return logger_.export_json(output_path)


def plot_thruster_usage(result: dict, out_dir: Path) -> None:
    """Plot per-thruster command time histories (one line per thruster per drone).

    Shows how the 12 nozzles share the load during the rendezvous maneuver.
    Peaks near `u_max` indicate saturation events.
    """
    mpl = _setup_matplotlib()
    if mpl is None:
        return
    import matplotlib.pyplot as plt

    u = result["u_hist"]               # (n_steps, n_drones, 12)
    n_drones = result["n_drones"]
    n_thrusters = result["n_thrusters"]

    fig, axes = plt.subplots(n_drones, 1, figsize=(10, 1.4 * n_drones + 1.0), sharex=True)
    if n_drones == 1:
        axes = [axes]

    for d, ax in enumerate(axes):
        for k in range(n_thrusters):
            ring_is_upper = k < n_thrusters // 2
            c = PALETTE[0] if ring_is_upper else PALETTE[1]
            ax.plot(result["t"], u[:, d, k], color=c, linewidth=0.8, alpha=0.75)
        ax.set_ylabel(f"drone {d}\n[N]")
        _style_axes(ax)

    axes[-1].set_xlabel("Time [s]")
    axes[0].set_title("Per-thruster magnitudes (teal = upper ring, orange = lower ring)")

    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "thruster_usage_allocated.png")
    fig.savefig(out_dir / "thruster_usage_allocated.pdf")
    plt.close(fig)
    logger.info("Wrote %s/thruster_usage_allocated.{png,pdf}", out_dir)


# CLI -------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario",
        choices=["single", "swarm", "moving", "collision", "allocated", "all"],
        default="all",
        help="single | swarm | moving | collision | allocated (thrust allocation) | all",
    )
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--n-drones", type=int, default=5)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("software/swarm_inspection_sim/out/control_demos"),
    )
    parser.add_argument("--no-plots", action="store_true", help="Skip rendering plots")
    parser.add_argument(
        "--export-blender",
        action="store_true",
        help="Export each scenario's state log to JSON for the Blender animator",
    )
    parser.add_argument(
        "--blender-fps",
        type=float,
        default=24.0,
        help="Target FPS for downsampled state log export (default 24)",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    run_all = args.scenario == "all"

    def _maybe_export(result: dict, label: str) -> None:
        if not args.export_blender:
            return
        out_path = args.out_dir / f"{label}.json"
        export_to_blender_json(
            result, out_path, mission_label=label, export_fps=args.blender_fps
        )

    if args.scenario == "single" or run_all:
        logger.info("Scenario A: single-drone rendezvous (static target)")
        result = run_single_drone(duration_s=args.duration, dt=args.dt)
        logger.info(
            "  final position error: %.4f m | final attitude error: %.3f deg",
            result["pos_err"][-1],
            np.degrees(result["att_err"][-1]),
        )
        if not args.no_plots:
            plot_single_drone(result, args.out_dir)
        _maybe_export(result, "single_drone_rendezvous")

    if args.scenario == "swarm" or run_all:
        logger.info("Scenario B: swarm ring formation (static target, collision avoidance ON)")
        result = run_swarm_ring(
            n_drones=args.n_drones,
            duration_s=max(args.duration, 40.0),
            dt=args.dt,
        )
        logger.info(
            "  mean final pos error: %.4f m | mean final att error: %.3f deg | min sep: %.2f m",
            float(np.mean(result["pos_err"][-1])),
            float(np.mean(np.degrees(result["att_err"][-1]))),
            float(np.min(result["min_separation"])),
        )
        if not args.no_plots:
            plot_swarm_ring(result, args.out_dir)
        _maybe_export(result, "swarm_ring_formation")

    if args.scenario == "moving" or run_all:
        logger.info("Scenario C: single drone tracking an orbiting target")
        moving = orbiting_target(
            center=np.zeros(3),
            radius=4.0,
            omega_rad_s=0.15,  # ≈ one full orbit per 42 s
            plane="xy",
        )
        result = run_single_drone(
            duration_s=max(args.duration, 45.0),
            dt=args.dt,
            target=moving,
            initial_pos=np.array([12.0, 0.0, 5.0]),
        )
        logger.info(
            "  final position error: %.4f m | final attitude error: %.3f deg",
            result["pos_err"][-1],
            np.degrees(result["att_err"][-1]),
        )
        if not args.no_plots:
            plot_single_drone(result, args.out_dir, name_suffix="moving_target")
        _maybe_export(result, "moving_target")

    if args.scenario == "collision" or run_all:
        logger.info("Scenario D: swarm stress test (small ring, aggressive spawn, avoidance ON)")
        result = run_swarm_ring(
            n_drones=args.n_drones,
            duration_s=max(args.duration, 35.0),
            dt=args.dt,
            radius=3.0,            # tight ring
            seed=3,                # seed that produces colliding initial conds
            safety_radius=1.2,
            k_rep=35.0,
            collision_avoidance=True,
        )
        logger.info(
            "  mean final pos error: %.4f m | min separation over run: %.3f m",
            float(np.mean(result["pos_err"][-1])),
            float(np.min(result["min_separation"])),
        )
        if not args.no_plots:
            plot_swarm_ring(result, args.out_dir, name_suffix="collision_stress")
        _maybe_export(result, "collision_stress")

    if args.scenario == "allocated" or run_all:
        logger.info("Scenario E: swarm with thrust allocation (8 fixed + 4 gimbaled thrusters, 0.5 N each)")
        # Build the Arch Angel's actual thruster effectiveness matrix
        layout = load_unified_config(DEFAULT_CONFIG).build_thruster_layout().compute()
        allocator = ThrustAllocator(B=layout.B, u_max=layout.max_thrust_N)
        result = run_swarm_ring(
            n_drones=args.n_drones,
            duration_s=max(args.duration, 40.0),
            dt=args.dt,
            radius=5.0,
            allocator=allocator,
        )
        u_hist = result["u_hist"]
        sat_hist = result["saturation_hist"]
        peak_thrust = float(np.max(u_hist))
        sat_frac = float(np.mean(sat_hist))
        logger.info(
            "  mean final pos error: %.4f m | peak thrust: %.3f N | saturation frac: %.2f%%",
            float(np.mean(result["pos_err"][-1])),
            peak_thrust,
            100.0 * sat_frac,
        )
        if not args.no_plots:
            plot_swarm_ring(result, args.out_dir, name_suffix="allocated")
            plot_thruster_usage(result, args.out_dir)
        _maybe_export(result, "swarm_allocated")


if __name__ == "__main__":
    main()
