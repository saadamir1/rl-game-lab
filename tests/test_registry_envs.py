"""Every registered lab env must pass Gymnasium check_env."""

from __future__ import annotations

import gymnasium as gym
import pytest
from gymnasium.utils.env_checker import check_env

from rlgamelab.envs import LAB_ENV_IDS, register_envs


@pytest.mark.parametrize("env_id", LAB_ENV_IDS)
def test_registered_env_passes_check_env(env_id: str) -> None:
    register_envs()
    kwargs = {}
    if env_id == "Snake-v0":
        kwargs = {"grid_size": 8, "max_steps": 50}
    elif env_id == "Maze-v0":
        kwargs = {"grid_size": 7, "max_steps": 50}
    elif env_id == "ExampleCatch-v0":
        kwargs = {"size": 6, "max_steps": 30}
    env = gym.make(env_id, **kwargs)
    check_env(env.unwrapped, skip_render_check=True)
    env.close()


def test_lab_env_ids_nonempty() -> None:
    assert len(LAB_ENV_IDS) >= 2
