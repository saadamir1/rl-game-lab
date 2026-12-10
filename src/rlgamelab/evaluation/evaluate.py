"""
Evaluate a policy (or random) over N episodes.

Usage:
  python -m rlgamelab.evaluation.evaluate --random --episodes 30
  python -m rlgamelab.evaluation.evaluate --model models/.../agent_best.zip
"""

from __future__ import annotations

import argparse
import logging
import statistics
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from stable_baselines3 import A2C, DQN, PPO

from rlgamelab.envs import register_envs
from rlgamelab.utils.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def _load_sb3(path: Path):
    last_err: Exception | None = None
    loaders: list[Any] = [PPO, DQN, A2C]
    try:
        from sb3_contrib import MaskablePPO

        loaders.insert(0, MaskablePPO)
    except ImportError:
        pass
    for cls in loaders:
        try:
            return cls.load(str(path))
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(f"Could not load SB3 model at {path}: {last_err}")


def _maybe_transpose(obs: np.ndarray, obs_mode: str) -> np.ndarray:
    # Models trained with VecTransposeImage expect (C, H, W)
    if obs_mode == "grid" and obs.ndim == 3 and obs.shape[-1] in (1, 3, 4):
        return np.transpose(obs, (2, 0, 1))
    return obs


def evaluate(
    model_path: Path | None,
    episodes: int,
    grid_size: int,
    max_steps: int,
    seed: int,
    deterministic: bool = True,
    env_id: str = "Snake-v0",
    reward_mode: str = "sparse",
    obs_mode: str = "vector",
) -> dict[str, float]:
    register_envs()
    # Farama Box2D envs (LunarLander-v3, …) take no lab kwargs.
    kwargs: dict[str, Any] = {}
    if env_id.startswith("Snake"):
        kwargs = {
            "grid_size": grid_size,
            "max_steps": max_steps,
            "reward_mode": reward_mode,
            "obs_mode": obs_mode,
        }
    elif env_id.startswith("Maze"):
        kwargs = {"grid_size": grid_size, "max_steps": max_steps}
    elif env_id.startswith("Example"):
        kwargs = {"size": grid_size, "max_steps": max_steps}
    elif (
        env_id.startswith("LunarLander")
        or env_id.startswith("BipedalWalker")
        or env_id.startswith("CarRacing")
    ):
        kwargs = {}
    else:
        # Custom lab envs: pass max_steps when they accept it
        kwargs = {"max_steps": max_steps}

    env = gym.make(env_id, **kwargs)
    model = _load_sb3(model_path) if model_path is not None else None

    scores: list[int] = []
    lengths: list[int] = []
    ep_returns: list[float] = []

    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        terminated = truncated = False
        ep_ret = 0.0
        while not (terminated or truncated):
            if model is None:
                action = env.action_space.sample()
            else:
                model_obs = _maybe_transpose(np.asarray(obs), obs_mode)
                action, _ = model.predict(model_obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(int(action))
            ep_ret += float(reward)
        scores.append(int(info.get("score", 0)))
        lengths.append(int(info.get("length", info.get("steps", 0))))
        ep_returns.append(ep_ret)

    env.close()
    summary = {
        "episodes": float(episodes),
        "mean_score": float(statistics.mean(scores)),
        "max_score": float(max(scores)),
        "mean_length": float(statistics.mean(lengths)),
        "mean_return": float(statistics.mean(ep_returns)),
    }
    logger.info(
        "eval model=%s mean_score=%.2f max_score=%.0f mean_return=%.2f mean_len=%.2f (n=%d)",
        model_path or "RANDOM",
        summary["mean_score"],
        summary["max_score"],
        summary["mean_return"],
        summary["mean_length"],
        episodes,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--env-id", default="Snake-v0")
    parser.add_argument("--reward-mode", default="sparse")
    parser.add_argument("--obs-mode", default="vector")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--grid-size", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(args.log_level)
    if not args.random and args.model is None:
        raise SystemExit("Pass --model PATH or --random")
    evaluate(
        None if args.random else args.model,
        args.episodes,
        args.grid_size,
        args.max_steps,
        args.seed,
        env_id=args.env_id,
        reward_mode=args.reward_mode,
        obs_mode=args.obs_mode,
    )


if __name__ == "__main__":
    main()
