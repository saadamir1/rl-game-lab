"""Register Gymnasium envs so new games plug in by name."""

from __future__ import annotations

from gymnasium.envs.registration import register

_REGISTERED = False


def register_envs() -> None:
    """Idempotent registration of all lab environments."""
    global _REGISTERED
    if _REGISTERED:
        return

    register(
        id="Snake-v0",
        entry_point="rlgamelab.envs.snake_env:SnakeEnv",
        max_episode_steps=None,  # truncation handled inside env via max_steps
    )
    _REGISTERED = True
