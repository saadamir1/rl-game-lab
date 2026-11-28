"""Build Snake vector observation from API state (mirrors SnakeEnv)."""

from __future__ import annotations

from collections import deque

import numpy as np

_DIRS = ((-1, 0), (0, 1), (1, 0), (0, -1))


def _in_bounds(y: int, x: int, grid_size: int) -> bool:
    return 0 <= y < grid_size and 0 <= x < grid_size


def _flood_count(
    start: tuple[int, int], blocked: set[tuple[int, int]], grid_size: int
) -> int:
    if start in blocked or not _in_bounds(*start, grid_size):
        return 0
    seen = {start}
    q: deque[tuple[int, int]] = deque([start])
    while q:
        y, x = q.popleft()
        for dy, dx in _DIRS:
            ny, nx = y + dy, x + dx
            nxt = (ny, nx)
            if not _in_bounds(ny, nx, grid_size) or nxt in blocked or nxt in seen:
                continue
            seen.add(nxt)
            q.append(nxt)
    return len(seen)


def _base_vector(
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


def _free_space_per_action(
    grid_size: int, snake: list[list[int]], food: list[int]
) -> np.ndarray:
    hy, hx = int(snake[-1][0]), int(snake[-1][1])
    body = [(int(y), int(x)) for y, x in snake]
    body_set = set(body)
    food_t = (int(food[0]), int(food[1]))
    cells = float(grid_size * grid_size) or 1.0
    out = np.zeros(4, dtype=np.float32)
    for i, (dy, dx) in enumerate(_DIRS):
        ny, nx = hy + dy, hx + dx
        nxt = (ny, nx)
        if not _in_bounds(ny, nx, grid_size) or nxt in body_set:
            out[i] = 0.0
            continue
        new_body = set(body)
        new_body.add(nxt)
        if nxt != food_t:
            new_body.discard(body[0])
        blocked = new_body - {nxt}
        out[i] = _flood_count(nxt, blocked, grid_size) / cells
    return out


def vector_obs_from_state(
    grid_size: int,
    snake: list[list[int]],
    food: list[int],
    direction: int,
    steps: int,
    max_steps: int,
    obs_mode: str = "vector",
) -> np.ndarray:
    base = _base_vector(grid_size, snake, food, direction, steps, max_steps)
    if obs_mode == "vector_fs":
        g = float(grid_size - 1) or 1.0
        hy, hx = int(snake[-1][0]), int(snake[-1][1])
        ty, tx = int(snake[0][0]), int(snake[0][1])
        tail = abs(hy - ty) + abs(hx - tx)
        tail_frac = tail / (2.0 * g)
        return np.concatenate(
            [
                base,
                _free_space_per_action(grid_size, snake, food),
                np.array([tail_frac], dtype=np.float32),
            ]
        ).astype(np.float32)
    if obs_mode == "vector_body":
        hy, hx = int(snake[-1][0]), int(snake[-1][1])
        body = {(int(y), int(x)) for y, x in snake}
        g = float(grid_size) or 1.0
        dists = np.zeros(4, dtype=np.float32)
        for i, (dy, dx) in enumerate(_DIRS):
            dist = 0
            y, x = hy, hx
            while True:
                y += dy
                x += dx
                dist += 1
                if not _in_bounds(y, x, grid_size) or (y, x) in body:
                    break
            dists[i] = dist / g
        return np.concatenate([base, dists]).astype(np.float32)
    return base
