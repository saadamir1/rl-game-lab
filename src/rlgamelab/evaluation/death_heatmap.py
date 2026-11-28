"""
Failure analysis: where the agent dies most often.

Usage:
  python -m rlgamelab.evaluation.death_heatmap --model models/ppo_snake_long/agent_best.zip
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import A2C, DQN, PPO

from rlgamelab.envs import register_envs
from rlgamelab.utils.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def _load(path: Path):
    last = None
    loaders = [PPO, DQN, A2C]
    try:
        from sb3_contrib import MaskablePPO

        loaders.insert(0, MaskablePPO)
    except ImportError:
        pass
    for cls in loaders:
        try:
            return cls.load(str(path), device="cpu"), cls.__name__
        except Exception as exc:  # noqa: BLE001
            last = exc
    raise RuntimeError(last)


def collect_deaths(
    model_path: Path,
    episodes: int,
    grid_size: int,
    max_steps: int,
    seed: int,
    obs_mode: str = "vector",
) -> dict:
    register_envs()
    env = gym.make(
        "Snake-v0", grid_size=grid_size, max_steps=max_steps, obs_mode=obs_mode
    )
    model, backend = _load(model_path)
    heat = np.zeros((grid_size, grid_size), dtype=np.float64)
    wall_hits = 0
    body_hits = 0
    timeouts = 0
    scores: list[int] = []
    use_mask = backend == "MaskablePPO"

    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        terminated = truncated = False
        while not (terminated or truncated):
            if use_mask:
                masks = env.unwrapped.action_masks()
                action, _ = model.predict(obs, deterministic=True, action_masks=masks)
            else:
                action, _ = model.predict(obs, deterministic=True)
            obs, _r, terminated, truncated, info = env.step(int(action))
        scores.append(int(info.get("score", 0)))
        if truncated and not terminated:
            timeouts += 1
            continue
        cell = info.get("death_cell")
        if cell is None:
            continue
        hy, hx = int(cell[0]), int(cell[1])
        if info.get("death_oob"):
            wall_hits += 1
            hy = int(np.clip(hy, 0, grid_size - 1))
            hx = int(np.clip(hx, 0, grid_size - 1))
        else:
            body_hits += 1
        heat[hy, hx] += 1.0

    env.close()
    return {
        "episodes": episodes,
        "grid_size": grid_size,
        "obs_mode": obs_mode,
        "mean_score": float(np.mean(scores)),
        "wall_or_oob_deaths": wall_hits,
        "body_deaths": body_hits,
        "timeouts": timeouts,
        "heatmap": heat.tolist(),
        "hottest_cells": _top_cells(heat, 5),
    }


def run_heatmap(
    model_path: Path,
    *,
    episodes: int = 100,
    grid_size: int = 10,
    max_steps: int = 300,
    seed: int = 50_000,
    obs_mode: str = "vector",
    out_png: Path | None = None,
    out_json: Path | None = None,
) -> dict:
    data = collect_deaths(
        model_path, episodes, grid_size, max_steps, seed, obs_mode=obs_mode
    )
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(data, indent=2), encoding="utf-8")
    if out_png is not None:
        save_plot(
            np.asarray(data["heatmap"]),
            out_png,
            f"Death heatmap ({episodes} eps) mean apples={data['mean_score']:.1f}",
        )
    return data


def _top_cells(heat: np.ndarray, k: int) -> list[dict]:
    flat = heat.ravel()
    idx = np.argsort(flat)[::-1][:k]
    g = heat.shape[0]
    out = []
    for i in idx:
        if flat[i] <= 0:
            continue
        y, x = divmod(int(i), g)
        out.append({"y": y, "x": x, "count": float(flat[i])})
    return out


def save_plot(heat: np.ndarray, out_png: Path, title: str) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(heat, cmap="hot", origin="upper")
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(im, ax=ax, fraction=0.046, label="death count")
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("models/ppo_snake_long/agent_best.zip"))
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--grid-size", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--seed", type=int, default=50_000)
    p.add_argument("--out-json", type=Path, default=Path("docs/phase6/death_heatmap.json"))
    p.add_argument("--out-png", type=Path, default=Path("assets/death_heatmap.png"))
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args()
    setup_logging(args.log_level)

    data = run_heatmap(
        args.model,
        episodes=args.episodes,
        grid_size=args.grid_size,
        max_steps=args.max_steps,
        seed=args.seed,
        out_png=args.out_png,
        out_json=args.out_json,
    )
    logger.info(
        "deaths wall/oob=%s body=%s timeouts=%s hot=%s → %s",
        data["wall_or_oob_deaths"],
        data["body_deaths"],
        data["timeouts"],
        data["hottest_cells"],
        args.out_png,
    )


if __name__ == "__main__":
    main()
