"""Heartbeat-based fault detection for swarm health monitoring.

Detects drone failures via heartbeat timeout and triggers callbacks
for coverage replanning and formation reconfiguration.
"""

import logging
import time
from typing import Callable

logger = logging.getLogger(__name__)


class FaultMonitor:
    """Monitor drone heartbeats and detect failures."""

    def __init__(
        self,
        n_drones: int,
        timeout_s: float = 2.0,
    ) -> None:
        self.timeout = timeout_s
        now = time.time()
        self.last_seen: dict[int, float] = {i: now for i in range(n_drones)}
        self.active: set[int] = set(range(n_drones))
        self.callbacks: list[Callable[[int], None]] = []

    def heartbeat(self, drone_id: int) -> None:
        """Register a heartbeat from a drone."""
        self.last_seen[drone_id] = time.time()
        if drone_id not in self.active:
            self.active.add(drone_id)
            logger.info("Drone %d recovered", drone_id)

    def check(self) -> list[int]:
        """Check for timed-out drones. Returns list of newly failed IDs."""
        now = time.time()
        failed = []
        for did in list(self.active):
            if now - self.last_seen[did] > self.timeout:
                self.active.discard(did)
                failed.append(did)
                logger.warning(
                    "Drone %d lost (%.1fs since last heartbeat)",
                    did, now - self.last_seen[did],
                )
                for cb in self.callbacks:
                    try:
                        cb(did)
                    except Exception:
                        logger.exception(
                            "Fault callback failed for drone %d", did)
        return failed

    def register_callback(self, cb: Callable[[int], None]) -> None:
        """Register a callback invoked on drone failure."""
        self.callbacks.append(cb)

    def get_active(self) -> set[int]:
        """Return the set of currently active drone IDs."""
        return self.active.copy()
