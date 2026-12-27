"""Parametric demo trajectory generator for visualization.

Produces plausible-looking swarm maneuvers without a full GNC loop.
Suitable for generating the state log consumed by the Blender animator.

Scenario (default 120 s)
------------------------
  Phase 1  0 – 45 s   Ring formation: all 5 drones orbit target at 8 m radius
  Phase 2 45 – 75 s   Drone 0 breaks off for close inspection pass (2 m)
  Phase 3 75 – 95 s   Drone 0 approaches docking port (+Z axis, 1 m out)
  Phase 4 95 – 120 s  All drones return to parking formation

State vector layout (13-element, consistent with sim/physics)
  [0:3]   x, y, z        position (world)   m
  [3:7]   qw, qx, qy, qz quaternion (scalar-first)
  [7:10]  vx, vy, vz     velocity (world)   m/s
  [10:13] wx, wy, wz     angular velocity   rad/s
"""

import logging
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

log = logging.getLogger(__name__)

TWO_PI = 2.0 * np.pi


@dataclass
class DemoConfig:
    n_drones: int = 5
    duration_s: float = 120.0
    sim_dt: float = 0.05          # 20 Hz is plenty for parametric trajectories
    ring_radius_m: float = 8.0
    ring_omega_rad_s: float = 0.15   # one orbit ≈ 41 s
    ring_height_spread_m: float = 2.0
    inspect_radius_m: float = 2.0
    dock_offset_m: float = 1.2     # distance from target when "docked"
    thruster_pulse_period_s: float = 3.0   # seconds between pulses per drone
    mode: str = "kinematic"        # "kinematic" or "closed_loop"
    spawn_seed: int = 7            # used by closed_loop mode for initial conditions
    spawn_scale_m: float = 6.0     # std dev of initial position scatter


class DemoScenario:
    """Generates a kinematic demonstration trajectory for the full swarm.

    Parameters
    ----------
    cfg : DemoConfig  (optional)
    """

    def __init__(self, cfg: DemoConfig | None = None) -> None:
        self.cfg = cfg or DemoConfig()

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def generate(self) -> Iterator[tuple]:
        """Yield (t, states, active_drones, guidance, thruster_flags) per step.

        In `kinematic` mode, drone states are produced by the parametric path
        functions in this module — fast and deterministic, but no real
        controller. In `closed_loop` mode, the same tuple format is produced
        by the actual PD-controlled rigid body dynamics from the closed-loop
        sim, so the existing StateLogger / Blender pipeline works either way.

        Yields
        ------
        t              : float
        states         : list of n_drones × 13-element np.ndarray
        active_drones  : list[int]
        guidance       : dict (simplified proxy for docking guidance)
        thruster_flags : list[bool]
        """
        if self.cfg.mode == "closed_loop":
            yield from self._generate_closed_loop()
            return
        if self.cfg.mode != "kinematic":
            raise ValueError(
                f"DemoConfig.mode must be 'kinematic' or 'closed_loop', got {self.cfg.mode!r}"
            )

        cfg = self.cfg
        n = cfg.n_drones
        t = 0.0
        step = 0

        log.info(
            "DemoScenario [kinematic]: %d drones  %.0f s  dt=%.3f s",
            n, cfg.duration_s, cfg.sim_dt,
        )

        while t <= cfg.duration_s:
            states = [self._drone_state(i, t) for i in range(n)]
            flags = [self._thrusting(i, t) for i in range(n)]
            guidance = self._guidance_proxy(states[0], t)
            yield (t, states, list(range(n)), guidance, flags)
            t = round(t + cfg.sim_dt, 8)
            step += 1

    # ------------------------------------------------------------------
    # Closed-loop bridge (real PD dynamics, same tuple format)
    # ------------------------------------------------------------------

    def _generate_closed_loop(self) -> Iterator[tuple]:
        """Closed-loop alternative path: real PD dynamics, same yield format.

        Imports the closed-loop pieces lazily so the kinematic mode has zero
        extra dependencies and runs fast. The closed-loop mode reuses
        CenteringPolicy + TargetOrbitFormation from the integration package,
        and produces the same five-tuple per frame so the StateLogger and
        Blender animator are agnostic to which mode generated the data.
        """
        # Lazy imports to avoid pulling closed-loop code into kinematic users.
        from swarm_inspection_sim.integration.demo_target_centering import (
            CenteringPolicy,
        )
        from swarm_inspection_sim.integration.vehicle import load_vehicle
        from swarm_inspection_sim.sim.physics.rigid_body_dynamics import RigidBody6DOF
        from swarm_inspection_sim.swarm.formation.target_orbit import (
            TargetOrbitFormation,
        )

        cfg = self.cfg
        n = cfg.n_drones
        target = np.zeros(3)
        formation = TargetOrbitFormation(n_drones=n, radius=cfg.ring_radius_m)

        rng = np.random.default_rng(cfg.spawn_seed)
        bodies: list[RigidBody6DOF] = []
        policies: list[CenteringPolicy] = []
        for _ in range(n):
            body = load_vehicle().new_body()
            body.state[0:3] = target + rng.normal(scale=cfg.spawn_scale_m, size=3)
            q = rng.normal(size=4)
            q = q / np.linalg.norm(q)
            if q[0] < 0:
                q = -q
            body.state[3:7] = q
            bodies.append(body)
            policies.append(CenteringPolicy())

        log.info(
            "DemoScenario [closed_loop]: %d drones  %.0f s  dt=%.3f s  ring=%.1f m",
            n, cfg.duration_s, cfg.sim_dt, cfg.ring_radius_m,
        )

        t = 0.0
        while t <= cfg.duration_s:
            slots = formation.all_slots(target)
            current_positions = [b.state[0:3].copy() for b in bodies]

            states: list[np.ndarray] = []
            flags: list[bool] = []
            for i, body in enumerate(bodies):
                neighbors = [current_positions[j] for j in range(n) if j != i]
                f, tau = policies[i].compute(
                    body, slots[i].position, slots[i].look_quat,
                    neighbors=neighbors,
                )
                # "Thrusting" if commanded force is non-trivial — used by
                # the Blender animator to fade thruster plume LEDs in/out.
                flags.append(bool(np.linalg.norm(f) > 0.5))
                state = body.step(f, tau, cfg.sim_dt)
                states.append(state.copy())

            guidance = self._guidance_proxy(states[0], t)
            yield (t, states, list(range(n)), guidance, flags)
            t = round(t + cfg.sim_dt, 8)

    # ------------------------------------------------------------------
    # Internal: per-drone state
    # ------------------------------------------------------------------

    def _drone_state(self, drone_id: int, t: float) -> np.ndarray:
        cfg = self.cfg
        n = cfg.n_drones
        state = np.zeros(13)

        # Quaternion: identity (no attitude control for demo)
        state[3] = 1.0

        if drone_id == 0:
            pos, vel = self._drone0_trajectory(t)
        else:
            pos, vel = self._ring_drone(drone_id, n, t)

        state[0:3] = pos
        state[7:10] = vel
        return state

    def _ring_drone(
        self, drone_id: int, n: int, t: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Circular orbit in XY plane with height stagger."""
        cfg = self.cfg
        phase = TWO_PI * drone_id / n
        theta = phase + cfg.ring_omega_rad_s * t
        r = cfg.ring_radius_m
        z = cfg.ring_height_spread_m * (drone_id / max(n - 1, 1) - 0.5)

        pos = np.array([r * np.cos(theta), r * np.sin(theta), z])
        # Tangential velocity
        speed = r * cfg.ring_omega_rad_s
        vel = np.array([-speed * np.sin(theta), speed * np.cos(theta), 0.0])
        return pos, vel

    def _drone0_trajectory(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Drone 0: ring → inspection → docking → ring."""
        cfg = self.cfg

        # Ring position at current time
        ring_pos, ring_vel = self._ring_drone(0, cfg.n_drones, t)

        if t < 45.0:
            # Phase 1: in ring
            return ring_pos, ring_vel

        if 45.0 <= t < 75.0:
            # Phase 2: close inspection pass
            alpha = _smooth(t, 45.0, 75.0)
            inspect_pos = _inspection_position(t, cfg.inspect_radius_m,
                                               cfg.ring_omega_rad_s)
            pos = _lerp(ring_pos, inspect_pos, alpha)
            vel = ring_vel * (1.0 - alpha)
            return pos, vel

        if 75.0 <= t < 95.0:
            # Phase 3: approach docking port (+Z axis)
            alpha = _smooth(t, 75.0, 95.0)
            inspect_pos = _inspection_position(t, cfg.inspect_radius_m,
                                               cfg.ring_omega_rad_s)
            dock_pos = np.array([0.0, 0.0, cfg.dock_offset_m])
            pos = _lerp(inspect_pos, dock_pos, alpha)
            vel = np.zeros(3)
            return pos, vel

        # Phase 4: return to ring (from dock_pos)
        alpha = _smooth(t, 95.0, cfg.duration_s)
        dock_pos = np.array([0.0, 0.0, cfg.dock_offset_m])
        ring_pos_now, ring_vel_now = self._ring_drone(0, cfg.n_drones, t)
        pos = _lerp(dock_pos, ring_pos_now, alpha)
        vel = ring_vel_now * alpha
        return pos, vel

    # ------------------------------------------------------------------
    # Internal: thruster pulses
    # ------------------------------------------------------------------

    def _thrusting(self, drone_id: int, t: float) -> bool:
        """Simple pulse pattern: each drone fires briefly every N seconds."""
        period = self.cfg.thruster_pulse_period_s
        # Stagger drone firing by 1/n_drones of the period
        offset = (drone_id / self.cfg.n_drones) * period
        phase_in_period = (t + offset) % period
        pulse_duration = 0.3  # seconds
        return phase_in_period < pulse_duration

    # ------------------------------------------------------------------
    # Internal: docking guidance proxy
    # ------------------------------------------------------------------

    def _guidance_proxy(self, drone0_state: np.ndarray, t: float) -> dict:
        target_pos = np.zeros(3)
        pos = drone0_state[0:3]
        vel = drone0_state[7:10]
        rng = float(np.linalg.norm(pos - target_pos))
        closure = float(-np.dot(vel, (pos - target_pos)) / max(rng, 0.001))
        go_nogo = 75.0 <= t < 95.0 and rng < 3.0
        return {
            "range_m": round(rng, 4),
            "closure_ms": round(closure, 5),
            "lateral_err_m": 0.0,
            "alignment": 1.0,
            "go_nogo": go_nogo,
        }


# ------------------------------------------------------------------
# Module-level helpers
# ------------------------------------------------------------------

def _smooth(t: float, t_start: float, t_end: float) -> float:
    """Smoothstep interpolant clamped to [0, 1]."""
    x = np.clip((t - t_start) / (t_end - t_start), 0.0, 1.0)
    return float(x * x * (3.0 - 2.0 * x))


def _lerp(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    return (1.0 - alpha) * a + alpha * b


def _inspection_position(t: float, radius: float, omega: float) -> np.ndarray:
    """Slow circular pass close to the target, offset in XZ plane."""
    theta = omega * 0.3 * t
    return np.array([radius * np.cos(theta), 0.0, radius * np.sin(theta)])
