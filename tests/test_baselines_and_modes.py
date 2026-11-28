from __future__ import annotations

import gymnasium as gym
import numpy as np

from rlgamelab.agents.baselines import greedy_shortest_path_action, run_baseline
from rlgamelab.envs import register_envs
from rlgamelab.envs.snake_env import SnakeEnv


def test_reward_modes_and_grid_obs() -> None:
    for mode in ("sparse", "dense", "survival", "aggressive", "safe", "hunter", "anti_trap"):
        env = SnakeEnv(grid_size=8, max_steps=20, reward_mode=mode)
        obs, _ = env.reset(seed=0)
        assert obs.shape == (12,)
        env.step(1)
        env.close()
    env = SnakeEnv(grid_size=6, max_steps=10, obs_mode="grid")
    obs, _ = env.reset(seed=1)
    assert obs.shape == (6, 6, 3)
    assert obs.dtype == np.uint8
    assert env.observation_space.contains(obs)
    env.close()

    fs = SnakeEnv(grid_size=8, max_steps=20, obs_mode="vector_fs")
    obs, _ = fs.reset(seed=0)
    assert obs.shape == (17,)
    assert fs.action_masks().shape == (4,)
    assert fs.action_masks().dtype == np.bool_
    fs.close()

    body = SnakeEnv(grid_size=8, max_steps=20, obs_mode="vector_body")
    obs, _ = body.reset(seed=0)
    assert obs.shape == (16,)
    body.close()


def test_greedy_baseline_runs() -> None:
    register_envs()
    env = gym.make("Snake-v0", grid_size=8, max_steps=50)
    stats = run_baseline(env, "greedy", episodes=3, seed=0)
    assert stats["episodes"] == 3
    assert stats["mean_score"] >= 0
    a = greedy_shortest_path_action(env)
    assert a in (0, 1, 2, 3)
    env.close()
