"""Plot how well the rotate-and-tilt gimbal follows a target near its centre.

A target crosses the field of view in a straight line at 1 deg/s, passing the
centre at various distances.  Close passes demand a fast rotation, which is
where this kind of joint falls behind: it keeps up only while
speed / sin(closest approach) stays under the rotation limit.

The model picks the quicker joint move at each instant and does not look ahead,
which causes the sharp peak near 1 deg.  A planner that knows the path could
choose to swap sides earlier and do better.

Usage (from software/swarm_inspection_sim):
    python scripts/plot_rotate_tilt_tracking.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from swarm_inspection_sim.integration.hardware_export import load_unified_config
from swarm_inspection_sim.sim.propulsion.rotate_tilt_gimbal import RotateTiltGimbal

ROOT = Path(__file__).resolve().parent.parent
SPEED_DEG_S = 1.0
HALF_SPAN_DEG = 8.0
DT = 0.01
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {0.5: "#257de0", 2.0: "#f47230", 6.0: "#00b894"}


def track(config: dict, miss_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (time from closest approach, pointing error in deg)."""
    def target(t):
        x, y = np.radians([SPEED_DEG_S * t, miss_deg])
        return [np.tan(x), np.tan(y), 1.0]

    gimbal = RotateTiltGimbal(config)
    end = HALF_SPAN_DEG / SPEED_DEG_S
    gimbal.point_at(target(-end))
    for _ in range(2500):                 # settle on the starting point
        gimbal.step(DT)
    times = np.arange(-end, end, DT)
    errors = []
    for t in times:
        gimbal.point_at(target(t))
        errors.append(gimbal.state().pointing_error_deg)
        gimbal.step(DT)
    return times, np.array(errors)


def main() -> None:
    config = load_unified_config(ROOT / "config" / "drone_config.yaml")
    params = config.rotate_tilt_gimbal

    plt.rcParams.update({
        "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
    })
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.4))

    for miss, color in COLORS.items():
        t, e = track(params, miss)
        left.plot(t, e, color=color, lw=2, label=f"{miss:g}° from centre")
    left.set(xlabel="Time from closest approach (s)", ylabel="Pointing error (deg)")
    left.set_title("Error during one pass", loc="left", fontsize=11)
    left.legend(frameon=False, title="Closest approach", alignment="left")

    misses = np.concatenate([np.arange(0, 2, 0.1), np.arange(2, 8.01, 0.5)])
    worst = [track(params, m)[1].max() for m in misses]
    right.plot(misses, worst, color=COLORS[0.5], lw=2)
    right.set(
        xlabel="Closest approach to centre (deg)", ylabel="Worst pointing error (deg)"
    )
    right.set_title("Worst error against how close the pass is", loc="left", fontsize=11)
    for m in (0.0, 0.5, 2.0, 6.0):
        print(f"miss {m:3.1f} deg: worst error {track(params, m)[1].max():.3f} deg")

    for ax in (left, right):
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Rotate-and-tilt gimbal following a target that moves at 1°/s (simulated)",
        x=0.01, ha="left", fontsize=12.5,
    )
    fig.text(
        0.01, 0.01,
        f"Rotation limited to {params['rotation_speed_deg_s']:g}°/s. "
        "Motor, linkage and hinge values are assumptions, not NASA data. "
        "The gimbal reacts to the target and does not plan ahead.",
        color=MUTED, fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.98))
    out = ROOT / "figures" / "rotate_tilt_tracking.png"
    fig.savefig(out, dpi=200)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
