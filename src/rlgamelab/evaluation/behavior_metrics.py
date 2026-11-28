"""Rich Snake rollout metrics: death mix, survival, proximity (personalities / anti-trap)."""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from stable_baselines3 import A2C, DQN, PPO

from rlgamelab.envs import register_envs
from rlgamelab.evaluation.evaluate import _maybe_transpose


def _load_model(path: Path):
    last_err: Exception | None = None
    loaders: list[Any] = [PPO, DQN, A2C]
    try:
        from sb3_contrib import MaskablePPO

        loaders.insert(0, MaskablePPO)
    except ImportError:
        pass
    for cls in loaders:
        try:
            return cls.load(str(path)), cls.__name__
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(f"Could not load model at {path}: {last_err}")


def analyze_policy(
    model_path: Path | None,
    *,
    episodes: int = 50,
    grid_size: int = 10,
    max_steps: int = 300,
    seed: int = 50_000,
    reward_mode: str = "sparse",
    obs_mode: str = "vector",
    deterministic: bool = True,
    label: str | None = None,
) -> dict[str, Any]:
    """Roll out and collect score + survival + proximity + death cause."""
    register_envs()
    env = gym.make(
        "Snake-v0",
        grid_size=grid_size,
        max_steps=max_steps,
        reward_mode=reward_mode,
        obs_mode=obs_mode,
    )
    model = None
    backend = "random"
    if model_path is not None:
        model, backend = _load_model(model_path)

    scores: list[int] = []
    steps_list: list[int] = []
    wall_prox: list[float] = []
    body_prox: list[float] = []
    free_space: list[float] = []
    deaths = {"body": 0, "wall": 0, "timeout": 0}

    use_mask = backend == "MaskablePPO"

    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        terminated = truncated = False
        ep_wall: list[float] = []
        ep_body: list[float] = []
        ep_free: list[float] = []
        while not (terminated or truncated):
            ep_wall.append(float(info.get("min_wall_dist", 0)))
            ep_body.append(float(info.get("min_body_dist", 0)))
            ep_free.append(float(info.get("free_space", 0)))
            if model is None:
                action = int(env.action_space.sample())
            else:
                model_obs = _maybe_transpose(np.asarray(obs), obs_mode)
                if use_mask:
                    masks = env.unwrapped.action_masks()
                    action, _ = model.predict(
                        model_obs, deterministic=deterministic, action_masks=masks
                    )
                else:
                    action, _ = model.predict(model_obs, deterministic=deterministic)
            obs, _reward, terminated, truncated, info = env.step(int(action))

        scores.append(int(info.get("score", 0)))
        steps_list.append(int(info.get("steps", 0)))
        if ep_wall:
            wall_prox.append(float(statistics.mean(ep_wall)))
            body_prox.append(float(statistics.mean(ep_body)))
            free_space.append(float(statistics.mean(ep_free)))

        if truncated and not terminated:
            deaths["timeout"] += 1
        elif terminated:
            if info.get("death_oob"):
                deaths["wall"] += 1
            else:
                deaths["body"] += 1

    env.close()
    n = float(episodes) or 1.0
    return {
        "label": label or (str(model_path) if model_path else "random"),
        "backend": backend,
        "obs_mode": obs_mode,
        "reward_mode": reward_mode,
        "episodes": episodes,
        "mean_score": float(statistics.mean(scores)),
        "max_score": float(max(scores)),
        "mean_steps": float(statistics.mean(steps_list)),
        "mean_wall_proximity": float(statistics.mean(wall_prox)) if wall_prox else 0.0,
        "mean_body_proximity": float(statistics.mean(body_prox)) if body_prox else 0.0,
        "mean_free_space": float(statistics.mean(free_space)) if free_space else 0.0,
        "death_body_pct": 100.0 * deaths["body"] / n,
        "death_wall_pct": 100.0 * deaths["wall"] / n,
        "death_timeout_pct": 100.0 * deaths["timeout"] / n,
        "deaths": deaths,
    }
