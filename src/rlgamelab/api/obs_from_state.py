"""Build Snake vector observation from API state (mirrors SnakeEnv._vector_obs)."""

from __future__ import annotations

import numpy as np

_DIRS = ((-1, 0), (0, 1), (1, 0), (0, -1))


def vector_obs_from_state(
    grid_size: int,
    snake: list[list[int]],
    food: list[int],
    direction: int,
    steps: int,
    max_steps: int,
) -> np.ndarray:
    hy, hx = int(snake[-1][0]), int(snake[-1][1])
    body = {(int(y), int(x)) for y, x in snake}
    danger = np.zeros(4, dtype=np.float32)
    for i, (dy, dx) in enumerate(_DIRS):
        ny, nx = hy + dy, hx + dx
        if ny < 0 or ny >= grid_size or nx < 0 or nx >= grid_size or (ny, nx) in body:
            danger[i] = 1.0
    direction_oh = np.zeros(4, dtype=np.float32)
    direction_oh[int(direction)] = 1.0
    fy, fx = int(food[0]), int(food[1])
    g = float(grid_size - 1) or 1.0
    food_dx = (fx - hx) / g
    food_dy = (fy - hy) / g
    length_frac = len(snake) / float(grid_size * grid_size)
    steps_left = max(0, max_steps - steps) / float(max_steps)
    return np.concatenate(
        [
            danger,
            direction_oh,
            np.array([food_dx, food_dy], dtype=np.float32),
            np.array([length_frac, steps_left], dtype=np.float32),
        ]
    ).astype(np.float32)
