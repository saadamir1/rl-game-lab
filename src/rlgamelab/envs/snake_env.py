"""
Snake as a Gymnasium environment.

RL concept — Environment:
  The agent picks an action each step. The env returns (observation, reward, terminated, truncated, info).
  - terminated: episode ended for a real reason (hit wall / self).
  - truncated: time limit hit (not a "death", just stop).

Observation (vector, size 12) — good for a small MLP policy:
  [0:4]  danger in absolute dirs N,E,S,W (1.0 if next cell is wall or body)
  [4:8]  current direction one-hot (N,E,S,W)
  [8:10] food offset (dx, dy) normalized to [-1, 1]
  [10]   length / (grid_size^2)
  [11]   steps_left / max_steps

Actions (Discrete 4): 0=N, 1=E, 2=S, 3=W
  180° reverses are ignored (keep current direction) so the snake cannot instantly turn into itself.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Deque, Optional, SupportsFloat, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

# Absolute directions: (dy, dx) on a row-major grid (y down).
_DIRS: Tuple[Tuple[int, int], ...] = (
    (-1, 0),  # N
    (0, 1),  # E
    (1, 0),  # S
    (0, -1),  # W
)
_OPPOSITE = {0: 2, 1: 3, 2: 0, 3: 1}


class SnakeEnv(gym.Env):
    metadata = {"render_modes": ["human", "ansi", "rgb_array"], "render_fps": 10}

    def __init__(
        self,
        grid_size: int = 16,
        max_steps: int = 1000,
        render_mode: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        if grid_size < 4:
            raise ValueError("grid_size must be >= 4")
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")

        self.grid_size = int(grid_size)
        self.max_steps = int(max_steps)
        self.render_mode = render_mode

        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(12,), dtype=np.float32
        )

        self._snake: Deque[Tuple[int, int]] = deque()
        self._direction: int = 1  # start East
        self._food: Tuple[int, int] = (0, 0)
        self._steps: int = 0
        self._score: int = 0  # apples eaten this episode
        self._rng = np.random.default_rng(seed)

    # --- Gymnasium API -------------------------------------------------

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> Tuple[NDArray[np.float32], dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        mid = self.grid_size // 2
        self._snake = deque([(mid, mid - 1), (mid, mid), (mid, mid + 1)])
        # head is the rightmost (east) cell; moving East
        self._direction = 1
        self._steps = 0
        self._score = 0
        self._spawn_food()

        obs = self._get_obs()
        info = self._info()
        if self.render_mode == "human":
            self._render_human()
        return obs, info

    def step(
        self, action: int
    ) -> Tuple[NDArray[np.float32], SupportsFloat, bool, bool, dict[str, Any]]:
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action {action}")

        # Ignore 180° reverse
        if action != _OPPOSITE[self._direction]:
            self._direction = action

        dy, dx = _DIRS[self._direction]
        hy, hx = self._snake[-1]
        new_head = (hy + dy, hx + dx)

        self._steps += 1
        reward = 0.0
        terminated = False
        truncated = False

        if self._is_collision(new_head):
            reward = -1.0
            terminated = True
        else:
            self._snake.append(new_head)
            if new_head == self._food:
                reward = 1.0
                self._score += 1
                if len(self._snake) >= self.grid_size * self.grid_size:
                    # filled the board — win
                    terminated = True
                else:
                    self._spawn_food()
            else:
                self._snake.popleft()  # move without growing

            if not terminated and self._steps >= self.max_steps:
                truncated = True

        obs = self._get_obs()
        info = self._info()
        if self.render_mode == "human":
            self._render_human()
        return obs, reward, terminated, truncated, info

    def render(self) -> Optional[str | NDArray[np.uint8]]:
        if self.render_mode == "ansi" or self.render_mode is None:
            return self._grid_str()
        if self.render_mode == "rgb_array":
            return self._rgb_array()
        if self.render_mode == "human":
            self._render_human()
            return None
        return None

    def close(self) -> None:
        return None

    # --- Internals -----------------------------------------------------

    def _spawn_food(self) -> None:
        occupied = set(self._snake)
        free = [
            (y, x)
            for y in range(self.grid_size)
            for x in range(self.grid_size)
            if (y, x) not in occupied
        ]
        if not free:
            self._food = self._snake[-1]
            return
        idx = int(self._rng.integers(0, len(free)))
        self._food = free[idx]

    def _is_collision(self, cell: Tuple[int, int]) -> bool:
        y, x = cell
        if y < 0 or y >= self.grid_size or x < 0 or x >= self.grid_size:
            return True
        # Allow moving into the tail cell that will vacate this step only if not growing;
        # simplest safe rule: collide with any current body cell.
        return cell in self._snake

    def _get_obs(self) -> NDArray[np.float32]:
        hy, hx = self._snake[-1]
        body = set(self._snake)

        danger = np.zeros(4, dtype=np.float32)
        for i, (dy, dx) in enumerate(_DIRS):
            ny, nx = hy + dy, hx + dx
            if (
                ny < 0
                or ny >= self.grid_size
                or nx < 0
                or nx >= self.grid_size
                or (ny, nx) in body
            ):
                danger[i] = 1.0

        direction = np.zeros(4, dtype=np.float32)
        direction[self._direction] = 1.0

        fy, fx = self._food
        g = float(self.grid_size - 1) or 1.0
        food_dx = (fx - hx) / g
        food_dy = (fy - hy) / g

        length_frac = len(self._snake) / float(self.grid_size * self.grid_size)
        steps_left = max(0, self.max_steps - self._steps) / float(self.max_steps)

        obs = np.concatenate(
            [
                danger,
                direction,
                np.array([food_dx, food_dy], dtype=np.float32),
                np.array([length_frac, steps_left], dtype=np.float32),
            ]
        ).astype(np.float32)
        return obs

    def _info(self) -> dict[str, Any]:
        return {
            "score": self._score,
            "length": len(self._snake),
            "steps": self._steps,
            "head": self._snake[-1],
            "food": self._food,
            "direction": self._direction,
        }

    def _grid_str(self) -> str:
        grid = [["."] * self.grid_size for _ in range(self.grid_size)]
        fy, fx = self._food
        grid[fy][fx] = "*"
        for i, (y, x) in enumerate(self._snake):
            grid[y][x] = "H" if i == len(self._snake) - 1 else "o"
        return "\n".join("".join(row) for row in grid)

    def _rgb_array(self) -> NDArray[np.uint8]:
        cell = 10
        img = np.zeros((self.grid_size * cell, self.grid_size * cell, 3), dtype=np.uint8)
        img[:, :] = (30, 30, 30)
        fy, fx = self._food
        img[fy * cell : (fy + 1) * cell, fx * cell : (fx + 1) * cell] = (220, 60, 60)
        for i, (y, x) in enumerate(self._snake):
            color = (60, 200, 80) if i == len(self._snake) - 1 else (40, 140, 60)
            img[y * cell : (y + 1) * cell, x * cell : (x + 1) * cell] = color
        return img

    def _render_human(self) -> None:
        print(self._grid_str())
        print(f"score={self._score} length={len(self._snake)} steps={self._steps}\n")
