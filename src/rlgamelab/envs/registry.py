"""Register Gymnasium envs so new games plug in by name."""

from __future__ import annotations

from gymnasium.envs.registration import register
from gymnasium.envs.registration import registry as gym_registry

_REGISTERED = False

# Keep this list in sync when adding a game — CI tests every id here.
LAB_ENV_IDS: list[str] = [
    "Snake-v0",
    "ExampleCatch-v0",
    "Maze-v0",
]


def register_envs() -> None:
    """Idempotent registration of all lab environments."""
    global _REGISTERED
    if _REGISTERED:
        return

    specs = {
        "Snake-v0": "rlgamelab.envs.snake_env:SnakeEnv",
        "ExampleCatch-v0": "rlgamelab.envs.example_env:ExampleCatchEnv",
        "Maze-v0": "rlgamelab.envs.maze_env:MazeEnv",
    }
    for env_id, entry in specs.items():
        if env_id not in gym_registry:
            register(id=env_id, entry_point=entry, max_episode_steps=None)

    _REGISTERED = True


def registered_lab_ids() -> list[str]:
    register_envs()
    return list(LAB_ENV_IDS)
