"""Shared fixtures for swarm_inspection_sim tests."""

import pytest
import numpy as np


@pytest.fixture
def sample_state_13():
    """13-element state: [pos(3), quat(4), vel(3), omega(3)]."""
    state = np.zeros(13)
    state[3] = 1.0  # identity quaternion
    return state


@pytest.fixture
def drone_config():
    """Minimal drone configuration dict."""
    return {
        "mass_kg": 25.0,
        "dry_mass_kg": 20.0,
        "inertia_kg_m2": [2.0, 2.0, 1.5],
        "num_thrusters": 12,
        "thruster_max_force_N": 0.5,
    }


@pytest.fixture
def propulsion_config():
    """Propulsion configuration dict."""
    return {
        "isp_nominal_s": 2150.0,
        "propellant_mass_kg": 0.5,
        "n_thrusters": 12,
    }


@pytest.fixture
def identity_pose_4x4():
    """4x4 identity pose matrix."""
    return np.eye(4)


@pytest.fixture
def random_point_cloud():
    """Random (100, 3) point cloud in a 10m cube."""
    rng = np.random.default_rng(42)
    return rng.uniform(-5, 5, size=(100, 3))
