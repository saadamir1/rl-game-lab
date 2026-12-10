"""Smoke: Farama LunarLander-v3 + Box2D is importable and checkable."""

from __future__ import annotations

import gymnasium as gym
from gymnasium.utils.env_checker import check_env


def test_lunar_lander_make_and_step() -> None:
    env = gym.make("LunarLander-v3")
    assert env.observation_space.shape == (8,)
    assert env.action_space.n == 4
    obs, info = env.reset(seed=0)
    assert obs.shape == (8,)
    obs2, reward, terminated, truncated, info2 = env.step(env.action_space.sample())
    assert obs2.shape == (8,)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    env.close()


def test_lunar_lander_check_env() -> None:
    env = gym.make("LunarLander-v3")
    check_env(env.unwrapped, skip_render_check=True)
    env.close()
