"""Per-frame drone state recorder for visualization export.

Records the 13-element state vector for each drone at a user-specified export
frame-rate (downsampled from the high-frequency simulation timestep), then
writes a compact JSON log that the Blender animator script consumes.

JSON schema
-----------
{
  "meta": {
    "n_drones": int,
    "fps": float,
    "duration_s": float,
    "total_frames": int,
    "mission": str
  },
  "frames": [
    {
      "t": float,
      "frame": int,
      "drones": [
        {
          "id": int,
          "pos":  [x, y, z],          // metres, world frame
          "quat": [w, x, y, z],       // scalar-first
          "vel":  [vx, vy, vz],       // m/s
          "omega": [wx, wy, wz],      // rad/s, body frame
          "thrusting": bool
        }, ...
      ],
      "active_drones": [int, ...],
      "guidance": { ... }             // optional
    }, ...
  ]
}
"""

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)


class StateLogger:
    """Records drone states at export frame-rate and writes JSON.

    Parameters
    ----------
    n_drones    : int    number of drones in the swarm
    sim_dt      : float  simulation timestep (s)
    export_fps  : float  target Blender frame-rate (default 24)
    mission     : str    label written into the JSON meta block
    """

    def __init__(
        self,
        n_drones: int,
        sim_dt: float,
        export_fps: float = 24.0,
        mission: str = "sim",
    ) -> None:
        if sim_dt <= 0:
            raise ValueError(f"sim_dt must be > 0, got {sim_dt}")
        if export_fps <= 0:
            raise ValueError(f"export_fps must be > 0, got {export_fps}")

        self.n_drones = n_drones
        self.sim_dt = sim_dt
        self.export_fps = export_fps
        self.mission = mission

        # How many sim steps to skip between exports
        self._record_every: int = max(1, round(1.0 / (sim_dt * export_fps)))
        self._step_count: int = 0
        self.frames: list[dict] = []

        log.info(
            "StateLogger: %d drones  sim_dt=%.4fs  export_fps=%.1f  "
            "recording every %d steps",
            n_drones, sim_dt, export_fps, self._record_every,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def record(
        self,
        t: float,
        drone_states: list,
        active_drones: list[int],
        guidance: Optional[dict] = None,
        thruster_flags: Optional[list[bool]] = None,
    ) -> None:
        """Record one simulation step.

        Only writes to the buffer when the step counter reaches the
        downsampling interval; all other calls are no-ops.

        Parameters
        ----------
        t              : float  current simulation time (s)
        drone_states   : list   N × 13-element numpy arrays
        active_drones  : list   indices of drones without active faults
        guidance       : dict   optional docking guidance output
        thruster_flags : list   per-drone bool — True when firing
        """
        if self._step_count % self._record_every != 0:
            self._step_count += 1
            return

        flags = thruster_flags or [False] * len(drone_states)

        drone_data = []
        for i, state in enumerate(drone_states):
            s = np.asarray(state, dtype=float)
            drone_data.append(
                {
                    "id": i,
                    "pos": [round(float(s[0]), 5), round(float(s[1]), 5), round(float(s[2]), 5)],
                    "quat": [round(float(s[3]), 7), round(float(s[4]), 7),
                             round(float(s[5]), 7), round(float(s[6]), 7)],
                    "vel": [round(float(s[7]), 5), round(float(s[8]), 5), round(float(s[9]), 5)],
                    "omega": [round(float(s[10]), 5), round(float(s[11]), 5), round(float(s[12]), 5)],
                    "thrusting": bool(flags[i]) if i < len(flags) else False,
                }
            )

        frame: dict = {
            "t": round(float(t), 6),
            "frame": len(self.frames),
            "drones": drone_data,
            "active_drones": list(active_drones),
        }

        if guidance:
            frame["guidance"] = _serialise_dict(guidance)

        self.frames.append(frame)
        self._step_count += 1

    def export_json(self, output_path: str | Path) -> Path:
        """Write the full state log to a compact JSON file.

        Returns the resolved output path.
        """
        if not self.frames:
            raise RuntimeError("No frames recorded — run the simulation before exporting.")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        duration_s = self.frames[-1]["t"]
        payload = {
            "meta": {
                "n_drones": self.n_drones,
                "fps": self.export_fps,
                "duration_s": duration_s,
                "total_frames": len(self.frames),
                "mission": self.mission,
            },
            "frames": self.frames,
        }

        with open(output_path, "w") as fh:
            json.dump(payload, fh, separators=(",", ":"))

        size_mb = output_path.stat().st_size / 1e6
        log.info(
            "State log → %s  (%.2f MB  %d frames  %.1f s)",
            output_path, size_mb, len(self.frames), duration_s,
        )
        return output_path

    @property
    def frame_count(self) -> int:
        return len(self.frames)

    def reset(self) -> None:
        """Clear all recorded frames and reset step counter."""
        self.frames.clear()
        self._step_count = 0
        log.debug("StateLogger reset")


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------

def _serialise_dict(d: dict) -> dict:
    """Convert numpy scalars in a dict to plain Python floats/bools."""
    out = {}
    for k, v in d.items():
        if isinstance(v, (np.floating, np.integer)):
            out[k] = float(v)
        elif isinstance(v, np.bool_):
            out[k] = bool(v)
        else:
            out[k] = v
    return out
