"""Generate base visualizations for all simulation subsystems.

Produces publication-quality figures demonstrating each module's
core behavior. Outputs to software/swarm_inspection_sim/figures/.

Usage:
    python scripts/generate_visualizations.py
"""

import logging
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

# Ensure package is importable (add software/ so swarm_inspection_sim is a package)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from swarm_inspection_sim.sim.physics.rigid_body_dynamics import RigidBody6DOF
from swarm_inspection_sim.sim.propulsion.propellant_budget import PropellantBudget
from swarm_inspection_sim.sim.sensors.lidar_noise_model import LidarNoiseModel
from swarm_inspection_sim.swarm.formation.formation_controller import (
    ConsensusFormationCenter,
    FormationController,
)
from swarm_inspection_sim.swarm.coverage.coverage_optimizer import CoverageOptimizer
from swarm_inspection_sim.swarm.fault.fault_monitor import FaultMonitor
from swarm_inspection_sim.fusion.ekf_fusion import MultiDroneEKF
from swarm_inspection_sim.fusion.guidance.docking_guidance import DockingGuidance

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

# ── Style constants (from CLAUDE.md figure conventions) ──────────────────────
FONT_FAMILY = "DejaVu Sans"
FONT_SIZE = 10
SPINE_LW = 1.0
DPI = 300
# Group colors
C_CONTROL = "#000000"
C_TEAL = "#1B9E8C"
C_ORANGE = "#E27D3A"
# Region colors
C_BLUE = "#5B8BD6"
C_GREEN = "#3AAF5C"


def setup_ax(ax, xlabel="", ylabel="", title=""):
    """Apply publication style to an axes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(SPINE_LW)
    ax.spines["bottom"].set_linewidth(SPINE_LW)
    ax.grid(False)
    ax.set_xlabel(xlabel, fontfamily=FONT_FAMILY, fontsize=FONT_SIZE)
    ax.set_ylabel(ylabel, fontfamily=FONT_FAMILY, fontsize=FONT_SIZE)
    if title:
        ax.set_title(title, fontfamily=FONT_FAMILY, fontsize=FONT_SIZE + 1,
                      fontweight="bold")
    ax.tick_params(labelsize=FONT_SIZE - 1)


def save(fig, name):
    """Save figure as PNG and PDF."""
    for ext in ("png", "pdf"):
        path = FIGURES_DIR / f"{name}.{ext}"
        fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.warning("Saved: %s", name)


# ═══════════════════════════════════════════════════════════════════════════════
# P1: Rigid Body Dynamics — free rotation under torque
# ═══════════════════════════════════════════════════════════════════════════════
def viz_p1_rigid_body():
    I = np.diag([2.0, 2.0, 1.0])
    body = RigidBody6DOF(mass=25.0, inertia_tensor=I)
    body.state[10] = 0.1  # initial spin about x

    dt = 0.01
    t_arr, wx_arr, wy_arr, wz_arr = [], [], [], []
    qw_arr, qx_arr, qy_arr, qz_arr = [], [], [], []

    for step in range(2000):
        t = step * dt
        # Apply a brief torque pulse
        torque = np.array([0.0, 0.0, 0.5]) if 2.0 < t < 4.0 else np.zeros(3)
        body.step(forces=np.zeros(3), torques=torque, dt=dt)
        t_arr.append(t)
        wx_arr.append(body.state[10])
        wy_arr.append(body.state[11])
        wz_arr.append(body.state[12])
        qw_arr.append(body.state[3])
        qx_arr.append(body.state[4])
        qy_arr.append(body.state[5])
        qz_arr.append(body.state[6])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 5), sharex=True)

    ax1.plot(t_arr, wx_arr, color=C_BLUE, label=r"$\omega_x$", linewidth=1.2)
    ax1.plot(t_arr, wy_arr, color=C_ORANGE, label=r"$\omega_y$", linewidth=1.2)
    ax1.plot(t_arr, wz_arr, color=C_GREEN, label=r"$\omega_z$", linewidth=1.2)
    ax1.axvspan(2, 4, alpha=0.08, color=C_TEAL, label="Torque pulse")
    ax1.legend(frameon=False, fontsize=FONT_SIZE - 1)
    setup_ax(ax1, ylabel="Angular velocity [rad/s]",
             title="P1: 6-DOF Rigid Body — Free Rotation Under Torque Pulse")

    ax2.plot(t_arr, qw_arr, color=C_CONTROL, label="qw", linewidth=1.0)
    ax2.plot(t_arr, qx_arr, color=C_BLUE, label="qx", linewidth=1.0)
    ax2.plot(t_arr, qy_arr, color=C_ORANGE, label="qy", linewidth=1.0)
    ax2.plot(t_arr, qz_arr, color=C_GREEN, label="qz", linewidth=1.0)
    ax2.legend(frameon=False, fontsize=FONT_SIZE - 1, ncol=2)
    setup_ax(ax2, xlabel="Time [s]", ylabel="Quaternion components")

    fig.tight_layout()
    save(fig, "p1_rigid_body_dynamics")


# ═══════════════════════════════════════════════════════════════════════════════
# P2: Propellant Budget — delta-V depletion curve
# ═══════════════════════════════════════════════════════════════════════════════
def viz_p2_propellant():
    budget = PropellantBudget(n_thrusters=12, xe_mass_kg=0.5, isp_s=2150)
    dry_mass = 25.0
    mdot = 5e-8  # kg/s per thruster (representative for ion)

    t_arr, dv_arr, mass_arr = [], [], []
    dt = 60.0  # 1-minute steps
    for step in range(int(3600 * 24 / dt)):  # 24 hours
        t_arr.append(step * dt / 3600)
        dv_arr.append(budget.delta_v_remaining(dry_mass))
        mass_arr.append(budget.total_remaining_kg() * 1000)  # grams
        for thr_id in range(12):
            budget.consume(thr_id, mdot, dt)
        if budget.total_remaining_kg() <= 0:
            break

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(t_arr, dv_arr, color=C_TEAL, linewidth=1.5)
    setup_ax(ax1, xlabel="Mission time [hours]", ylabel=r"$\Delta v$ remaining [m/s]",
             title="P2: Delta-V Depletion (Tsiolkovsky)")

    ax2.plot(t_arr, mass_arr, color=C_ORANGE, linewidth=1.5)
    setup_ax(ax2, xlabel="Mission time [hours]", ylabel="Xenon remaining [g]",
             title="P2: Propellant Mass Over Mission")

    fig.tight_layout()
    save(fig, "p2_propellant_budget")


# ═══════════════════════════════════════════════════════════════════════════════
# P3: LiDAR Noise — noise pipeline effect on point cloud
# ═══════════════════════════════════════════════════════════════════════════════
def viz_p3_lidar_noise():
    rng = np.random.default_rng(42)
    # Generate a sphere surface point cloud
    n_pts = 2000
    theta = rng.uniform(0, 2 * np.pi, n_pts)
    phi = rng.uniform(0, np.pi, n_pts)
    r = 5.0
    clean = np.stack([
        r * np.sin(phi) * np.cos(theta),
        r * np.sin(phi) * np.sin(theta),
        r * np.cos(phi),
    ], axis=1)

    model = LidarNoiseModel(
        range_noise_std=0.15, dropout_prob=0.05,
        multipath_prob=0.01, motion_blur_threshold=0.5,
    )
    np.random.seed(42)
    noisy = model.apply(clean, angular_velocity=0.0)

    np.random.seed(99)
    blurred = model.apply(clean, angular_velocity=3.0)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), subplot_kw={"projection": "3d"})

    for ax, pts, title in zip(
        axes,
        [clean, noisy, blurred],
        ["Clean", "Noisy (dropout+range)", "Motion blur (3 rad/s)"],
    ):
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
                   s=0.3, alpha=0.5, c=pts[:, 2], cmap="viridis")
        ax.set_title(title, fontsize=FONT_SIZE, fontweight="bold",
                     fontfamily=FONT_FAMILY)
        ax.set_xlabel("X", fontsize=8)
        ax.set_ylabel("Y", fontsize=8)
        ax.set_zlabel("Z", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_xlim(-7, 7)
        ax.set_ylim(-7, 7)
        ax.set_zlim(-7, 7)

    fig.suptitle("P3: LiDAR Noise Pipeline Effect on Spherical Target",
                 fontsize=FONT_SIZE + 2, fontweight="bold", fontfamily=FONT_FAMILY)
    fig.tight_layout()
    save(fig, "p3_lidar_noise")


# ═══════════════════════════════════════════════════════════════════════════════
# P5: Swarm Formation — consensus convergence
# ═══════════════════════════════════════════════════════════════════════════════
def viz_p5_consensus():
    n = 5
    agents = [ConsensusFormationCenter(i, n, alpha=0.3) for i in range(n)]
    rng = np.random.default_rng(42)
    for a in agents:
        a.estimate = rng.uniform(-10, 10, 3)

    history = {i: [agents[i].estimate.copy()] for i in range(n)}

    for _ in range(40):
        neighbors = {i: agents[i].estimate.copy() for i in range(n)}
        for a in agents:
            a.update(neighbors)
        for i in range(n):
            history[i].append(agents[i].estimate.copy())

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharex=True)
    colors = [C_BLUE, C_ORANGE, C_GREEN, C_TEAL, "#A78BFA"]
    labels = ["X", "Y", "Z"]

    for dim, (ax, label) in enumerate(zip(axes, labels)):
        for i in range(n):
            vals = [h[dim] for h in history[i]]
            ax.plot(vals, color=colors[i], linewidth=1.2,
                    label=f"Drone {i}" if dim == 0 else None)
        setup_ax(ax, xlabel="Consensus round", ylabel=f"{label} [m]",
                 title=f"P5: Formation Center — {label} Component")

    axes[0].legend(frameon=False, fontsize=FONT_SIZE - 2)
    fig.tight_layout()
    save(fig, "p5_consensus_convergence")


# ═══════════════════════════════════════════════════════════════════════════════
# P5: Coverage Assignment — drone-to-sector map
# ═══════════════════════════════════════════════════════════════════════════════
def viz_p5_coverage():
    optimizer = CoverageOptimizer(n_sectors=6)
    rng = np.random.default_rng(42)
    drone_poses = [np.concatenate([rng.uniform(-5, 5, 3), [1, 0, 0]]) for _ in range(4)]
    # Sectors on a ring around the target
    angles = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    sectors = [np.array([10 * np.cos(a), 10 * np.sin(a), 0]) for a in angles]

    assignment = optimizer.assign(drone_poses, sectors)

    fig, ax = plt.subplots(figsize=(6, 6))

    # Plot sectors
    for j, s in enumerate(sectors):
        ax.scatter(s[0], s[1], s=120, c=C_TEAL, marker="s", zorder=3)
        ax.annotate(f"S{j}", (s[0] + 0.3, s[1] + 0.3), fontsize=8,
                    color=C_TEAL, fontfamily=FONT_FAMILY)

    # Plot drones and assignment lines
    colors = [C_BLUE, C_ORANGE, C_GREEN, "#A78BFA"]
    for i, pose in enumerate(drone_poses):
        ax.scatter(pose[0], pose[1], s=80, c=colors[i], marker="^", zorder=4)
        ax.annotate(f"D{i}", (pose[0] + 0.3, pose[1] - 0.5), fontsize=8,
                    color=colors[i], fontfamily=FONT_FAMILY)
        if i in assignment:
            s = sectors[assignment[i]]
            ax.plot([pose[0], s[0]], [pose[1], s[1]], "--",
                    color=colors[i], alpha=0.5, linewidth=1)

    # Target at center
    ax.scatter(0, 0, s=200, c=C_CONTROL, marker="*", zorder=5, label="Target")
    ax.legend(frameon=False, fontsize=FONT_SIZE - 1)
    setup_ax(ax, xlabel="X [m]", ylabel="Y [m]",
             title="P5: Coverage Sector Assignment (Hungarian)")
    ax.set_aspect("equal")
    fig.tight_layout()
    save(fig, "p5_coverage_assignment")


# ═══════════════════════════════════════════════════════════════════════════════
# P6: EKF Fusion — state estimation convergence
# ═══════════════════════════════════════════════════════════════════════════════
def viz_p6_ekf():
    ekf = MultiDroneEKF(state_dim=13, Q_scale=1e-4, R_scale=5e-2)
    true_pos = np.array([10.0, 5.0, -3.0])
    rng = np.random.default_rng(42)

    t_arr, est_x, est_y, est_z = [], [], [], []
    err_arr = []

    dt = 0.1
    for step in range(300):
        ekf.predict(dt)
        # Noisy measurement from 3 drones
        for _ in range(3):
            noise = rng.normal(0, 0.2, 3)
            meas = np.concatenate([true_pos + noise, [0.0, 0.0, 0.0]])
            ekf.update(meas, drone_confidence=0.8)

        state = ekf.get_state()
        t_arr.append(step * dt)
        est_x.append(state[0])
        est_y.append(state[1])
        est_z.append(state[2])
        err_arr.append(np.linalg.norm(state[0:3] - true_pos))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 5), sharex=True)

    ax1.axhline(true_pos[0], color=C_CONTROL, linestyle=":", linewidth=0.8, label="True X")
    ax1.axhline(true_pos[1], color=C_CONTROL, linestyle="--", linewidth=0.8, label="True Y")
    ax1.axhline(true_pos[2], color=C_CONTROL, linestyle="-.", linewidth=0.8, label="True Z")
    ax1.plot(t_arr, est_x, color=C_BLUE, linewidth=1.2, label="Est X")
    ax1.plot(t_arr, est_y, color=C_ORANGE, linewidth=1.2, label="Est Y")
    ax1.plot(t_arr, est_z, color=C_GREEN, linewidth=1.2, label="Est Z")
    ax1.legend(frameon=False, fontsize=FONT_SIZE - 2, ncol=2)
    setup_ax(ax1, ylabel="Position [m]",
             title="P6: EKF Multi-Drone Fusion — Position Convergence")

    ax2.plot(t_arr, err_arr, color=C_TEAL, linewidth=1.2)
    ax2.fill_between(t_arr, 0, err_arr, color=C_TEAL, alpha=0.25)
    setup_ax(ax2, xlabel="Time [s]", ylabel="Position error [m]",
             title="Position Error Norm")

    fig.tight_layout()
    save(fig, "p6_ekf_convergence")


# ═══════════════════════════════════════════════════════════════════════════════
# P6: Docking Guidance — approach profile
# ═══════════════════════════════════════════════════════════════════════════════
def viz_p6_docking():
    guide = DockingGuidance(approach_corridor_m=0.5, max_closure_ms=0.1)
    target = np.array([50.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])

    t_arr, range_arr, closure_arr, lat_arr, go_arr = [], [], [], [], []

    # Simulate straight-in approach with slight lateral drift
    pos = np.array([0.0, 0.5, 0.0])
    vel = np.array([0.08, -0.001, 0.0])

    dt = 1.0
    for step in range(600):
        chaser = np.concatenate([pos, [1.0, 0.0, 0.0, 0.0]])
        result = guide.compute(target, chaser, vel)
        t_arr.append(step * dt)
        range_arr.append(result["range_m"])
        closure_arr.append(result["closure_ms"])
        lat_arr.append(result["lateral_err_m"])
        go_arr.append(result["go_nogo"])
        pos += vel * dt
        # Slow lateral correction
        vel[1] *= 0.998

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)

    axes[0, 0].plot(t_arr, range_arr, color=C_BLUE, linewidth=1.2)
    setup_ax(axes[0, 0], ylabel="Range [m]", title="P6: Docking Approach Profile")

    axes[0, 1].plot(t_arr, closure_arr, color=C_ORANGE, linewidth=1.2)
    axes[0, 1].axhline(0.1, color="red", linestyle=":", linewidth=0.8, label="Max")
    axes[0, 1].legend(frameon=False, fontsize=FONT_SIZE - 2)
    setup_ax(axes[0, 1], ylabel="Closure rate [m/s]", title="Closure Rate")

    axes[1, 0].plot(t_arr, lat_arr, color=C_GREEN, linewidth=1.2)
    axes[1, 0].axhline(0.5, color="red", linestyle=":", linewidth=0.8, label="Corridor")
    axes[1, 0].legend(frameon=False, fontsize=FONT_SIZE - 2)
    setup_ax(axes[1, 0], xlabel="Time [s]", ylabel="Lateral error [m]",
             title="Lateral Offset")

    go_arr_float = [1.0 if g else 0.0 for g in go_arr]
    axes[1, 1].fill_between(t_arr, 0, go_arr_float, color=C_TEAL, alpha=0.4, step="mid")
    axes[1, 1].set_yticks([0, 1])
    axes[1, 1].set_yticklabels(["NO-GO", "GO"])
    setup_ax(axes[1, 1], xlabel="Time [s]", title="Go / No-Go Decision")

    fig.tight_layout()
    save(fig, "p6_docking_approach")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("Generating visualizations...")
    viz_p1_rigid_body()
    print("  [1/6] P1: Rigid body dynamics")
    viz_p2_propellant()
    print("  [2/6] P2: Propellant budget")
    viz_p3_lidar_noise()
    print("  [3/6] P3: LiDAR noise")
    viz_p5_consensus()
    print("  [4/6] P5: Consensus convergence")
    viz_p5_coverage()
    print("  [5/6] P5: Coverage assignment")
    viz_p6_ekf()
    print("  [6/6] P6: EKF convergence")
    viz_p6_docking()
    print("  [7/7] P6: Docking approach")
    print(f"\nAll figures saved to: {FIGURES_DIR}")
