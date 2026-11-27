"""Rule baselines for Snake (no learning)."""

from __future__ import annotations

from typing import Any

import numpy as np


def random_action(env: Any) -> int:
    return int(env.action_space.sample())


def greedy_shortest_path_action(env: Any) -> int:
    """
    Greedy: move toward food on Manhattan distance; avoid immediate wall/body if possible.
    Uses unwrapped SnakeEnv state.
    """
    raw = env.unwrapped
    hy, hx = raw._snake[-1]
    fy, fx = raw._food
    body = set(raw._snake)
    g = raw.grid_size
    preferred: list[int] = []
    if fy < hy:
        preferred.append(0)
    elif fy > hy:
        preferred.append(2)
    if fx > hx:
        preferred.append(1)
    elif fx < hx:
        preferred.append(3)
    # fill remaining dirs
    for a in (0, 1, 2, 3):
        if a not in preferred:
            preferred.append(a)

    opposite = {0: 2, 1: 3, 2: 0, 3: 1}
    dirs = ((-1, 0), (0, 1), (1, 0), (0, -1))
    for a in preferred:
        if a == opposite.get(raw._direction):
            continue
        dy, dx = dirs[a]
        ny, nx = hy + dy, hx + dx
        if ny < 0 or nx < 0 or ny >= g or nx >= g:
            continue
        if (ny, nx) in body:
            continue
        return a
    return int(raw._direction)


def run_baseline(
    env: Any,
    policy: str,
    episodes: int,
    seed: int,
) -> dict[str, float]:
    scores: list[int] = []
    returns: list[float] = []
    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        terminated = truncated = False
        ep_ret = 0.0
        while not (terminated or truncated):
            if policy == "random":
                action = random_action(env)
            elif policy == "greedy":
                action = greedy_shortest_path_action(env)
            else:
                raise ValueError(policy)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_ret += float(reward)
        scores.append(int(info["score"]))
        returns.append(ep_ret)
    return {
        "mean_score": float(np.mean(scores)),
        "max_score": float(np.max(scores)),
        "mean_return": float(np.mean(returns)),
        "episodes": float(episodes),
    }
