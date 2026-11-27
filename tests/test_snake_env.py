"""Unit tests for SnakeEnv movement, collision, food, reward."""

from __future__ import annotations

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from rlgamelab.envs.snake_env import SnakeEnv


@pytest.fixture
def env() -> SnakeEnv:
    e = SnakeEnv(grid_size=8, max_steps=100)
    e.reset(seed=42)
    return e


def test_check_env() -> None:
    e = SnakeEnv(grid_size=8, max_steps=50)
    # check_env calls reset itself
    check_env(e, skip_render_check=True)


def test_obs_shape_and_bounds(env: SnakeEnv) -> None:
    obs, _ = env.reset(seed=0)
    assert obs.shape == (12,)
    assert obs.dtype == np.float32
    assert env.observation_space.contains(obs)


def test_invalid_action_raises(env: SnakeEnv) -> None:
    with pytest.raises(ValueError):
        env.step(99)


def test_eat_food_grows_and_rewards() -> None:
    """Place food one step east of head; moving east should eat."""
    e = SnakeEnv(grid_size=8, max_steps=50)
    e.reset(seed=1)
    # Force known geometry: head at (4,4), facing East, food at (4,5)
    from collections import deque

    e._snake = deque([(4, 2), (4, 3), (4, 4)])
    e._direction = 1  # E
    e._food = (4, 5)
    before = len(e._snake)
    obs, reward, terminated, truncated, info = e.step(1)  # E
    assert reward == 1.0
    assert not terminated
    assert len(e._snake) == before + 1
    assert info["score"] == 1
    assert e.observation_space.contains(obs)


def test_wall_collision_terminates() -> None:
    e = SnakeEnv(grid_size=8, max_steps=50)
    e.reset(seed=0)
    from collections import deque

    # Head at top row facing North → next step hits wall
    e._snake = deque([(0, 3), (0, 4), (0, 5)])
    e._direction = 0  # N
    e._food = (4, 4)
    _, reward, terminated, truncated, _ = e.step(0)
    assert reward == -1.0
    assert terminated is True
    assert truncated is False


def test_self_collision_terminates() -> None:
    e = SnakeEnv(grid_size=8, max_steps=50)
    e.reset(seed=0)
    from collections import deque

    # Compact snake; moving into body
    e._snake = deque([(2, 2), (2, 3), (2, 4), (3, 4), (3, 3)])
    e._direction = 3  # W — from (3,3) west into (3,2) empty actually
    # Better: head (3,3), body includes (2,3); face North into (2,3)
    e._snake = deque([(2, 2), (2, 3), (2, 4), (3, 4), (3, 3)])
    e._direction = 1
    e._food = (0, 0)
    _, reward, terminated, _, _ = e.step(0)  # N into (2,3) which is body
    assert reward == -1.0
    assert terminated is True


def test_reverse_ignored() -> None:
    e = SnakeEnv(grid_size=8, max_steps=50)
    e.reset(seed=0)
    from collections import deque

    e._snake = deque([(4, 2), (4, 3), (4, 4)])
    e._direction = 1  # E
    e._food = (0, 0)
    # Action West (3) is opposite of East — should keep going East
    _, _, terminated, _, info = e.step(3)
    assert info["direction"] == 1
    assert info["head"] == (4, 5) or terminated  # moved east unless weird collision


def test_truncate_on_max_steps() -> None:
    e = SnakeEnv(grid_size=8, max_steps=5)
    e.reset(seed=0)
    terminated = truncated = False
    steps = 0
    while not (terminated or truncated):
        _, _, terminated, truncated, _ = e.step(e.action_space.sample())
        steps += 1
        assert steps <= 5
    # Random may die early; if survived, must truncate
    if not terminated:
        assert truncated is True
        assert steps == 5
