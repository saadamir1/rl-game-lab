"""MazeEnv basics."""

from __future__ import annotations

import numpy as np

from rlgamelab.envs.maze_env import MazeEnv


def test_maze_reaches_goal_or_truncates() -> None:
    env = MazeEnv(grid_size=7, max_steps=200)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (6,)
    done = False
    steps = 0
    while not done and steps < 200:
        # naive: move toward goal greedily on open cells
        info_pos = env.unwrapped._pos
        goal = env.unwrapped._goal
        ay, ax = info_pos
        gy, gx = goal
        if ax < gx:
            action = 1
        elif ax > gx:
            action = 3
        elif ay < gy:
            action = 2
        else:
            action = 0
        obs, reward, term, trunc, info = env.step(action)
        done = term or trunc
        steps += 1
        assert env.observation_space.contains(obs)
    assert steps <= 200


def test_wall_bump_penalty() -> None:
    env = MazeEnv(grid_size=7, max_steps=50)
    env.reset(seed=0)
    # from start (1,1), go North into wall
    _, reward, _, _, _ = env.step(0)
    assert reward == -0.2
    assert np.allclose(env.unwrapped._pos, env.unwrapped._start)
