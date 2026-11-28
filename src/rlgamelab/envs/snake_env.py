"""
Snake as a Gymnasium environment.

Observation modes:
  - vector (default): 12-dim features for MLP (Pages / ONNX demo)
  - vector_fs: vector + flood-fill free space per move + tail distance
  - vector_body: vector + directional distance to nearest body
  - grid: (H, W, 3) channels body/head/food for CNN

Reward modes:
  - sparse (default): +1 food, -1 death
  - dense / survival / aggressive / safe / hunter — see Phase 6
  - anti_trap: sparse + penalty when a move shrinks reachable space below length
"""

from __future__ import annotations

from collections import deque
from typing import Any, SupportsFloat

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

_DIRS: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (0, 1),
    (1, 0),
    (0, -1),
)
_OPPOSITE = {0: 2, 1: 3, 2: 0, 3: 1}
_REWARD_MODES = (
    "sparse",
    "dense",
    "survival",
    "aggressive",
    "safe",
    "hunter",
    "anti_trap",
)
_OBS_MODES = ("vector", "vector_fs", "vector_body", "grid")
_OBS_DIM = {
    "vector": 12,
    "vector_fs": 17,  # 12 + 4 free-space fractions + 1 tail distance
    "vector_body": 16,  # 12 + 4 body distances
}


class SnakeEnv(gym.Env):
    metadata = {"render_modes": ["human", "ansi", "rgb_array"], "render_fps": 10}

    def __init__(
        self,
        grid_size: int = 16,
        max_steps: int = 1000,
        render_mode: str | None = None,
        seed: int | None = None,
        reward_mode: str = "sparse",
        obs_mode: str = "vector",
    ) -> None:
        super().__init__()
        if grid_size < 4:
            raise ValueError("grid_size must be >= 4")
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if reward_mode not in _REWARD_MODES:
            raise ValueError(f"reward_mode must be one of {_REWARD_MODES}")
        if obs_mode not in _OBS_MODES:
            raise ValueError(f"obs_mode must be one of {_OBS_MODES}")

        self.grid_size = int(grid_size)
        self.max_steps = int(max_steps)
        self.render_mode = render_mode
        self.reward_mode = reward_mode
        self.obs_mode = obs_mode

        self.action_space = spaces.Discrete(4)
        if obs_mode == "grid":
            g = self.grid_size
            self.observation_space = spaces.Box(low=0, high=255, shape=(g, g, 3), dtype=np.uint8)
        else:
            dim = _OBS_DIM[obs_mode]
            self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(dim,), dtype=np.float32)

        self._snake: deque[tuple[int, int]] = deque()
        self._direction: int = 1
        self._food: tuple[int, int] = (0, 0)
        self._steps: int = 0
        self._score: int = 0
        self._rng = np.random.default_rng(seed)

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        mid = self.grid_size // 2
        self._snake = deque([(mid, mid - 1), (mid, mid), (mid, mid + 1)])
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
    ) -> tuple[NDArray[np.float32], SupportsFloat, bool, bool, dict[str, Any]]:
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action {action}")

        if action != _OPPOSITE[self._direction]:
            self._direction = action

        hy, hx = self._snake[-1]
        old_dist = self._manhattan((hy, hx), self._food)
        free_before = self._reachable_from_head()
        dy, dx = _DIRS[self._direction]
        new_head = (hy + dy, hx + dx)

        self._steps += 1
        reward = 0.0
        terminated = False
        truncated = False

        death_cell: tuple[int, int] | None = None
        if self._is_collision(new_head):
            reward = self._death_penalty()
            terminated = True
            death_cell = new_head
        else:
            self._snake.append(new_head)
            if new_head == self._food:
                reward = self._food_reward()
                self._score += 1
                if len(self._snake) >= self.grid_size * self.grid_size:
                    terminated = True
                else:
                    self._spawn_food()
            else:
                self._snake.popleft()
                reward += self._shaping_reward(old_dist, new_head, free_before)

            if not terminated and self._steps >= self.max_steps:
                truncated = True

        obs = self._get_obs()
        info = self._info()
        if death_cell is not None:
            info["death_cell"] = death_cell
            info["death_oob"] = (
                death_cell[0] < 0
                or death_cell[1] < 0
                or death_cell[0] >= self.grid_size
                or death_cell[1] >= self.grid_size
            )
        if self.render_mode == "human":
            self._render_human()
        return obs, float(reward), terminated, truncated, info

    def action_masks(self) -> NDArray[np.bool_]:
        """True = legal (not instant wall/body death). Used by MaskablePPO."""
        hy, hx = self._snake[-1]
        body = set(self._snake)
        masks = np.ones(4, dtype=np.bool_)
        for i, (dy, dx) in enumerate(_DIRS):
            ny, nx = hy + dy, hx + dx
            if ny < 0 or ny >= self.grid_size or nx < 0 or nx >= self.grid_size:
                masks[i] = False
            elif (ny, nx) in body:
                # Moving onto current tail is OK if we are not growing this step
                # (tail vacates). Instant body hit otherwise.
                if (ny, nx) != self._snake[0] or (ny, nx) == self._food:
                    masks[i] = False
        # Always leave at least one action (env still handles collisions)
        if not masks.any():
            masks[:] = True
        return masks

    def render(self) -> str | NDArray[np.uint8] | None:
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

    def _is_collision(self, cell: tuple[int, int]) -> bool:
        y, x = cell
        if y < 0 or y >= self.grid_size or x < 0 or x >= self.grid_size:
            return True
        return cell in self._snake

    def _food_reward(self) -> float:
        if self.reward_mode == "aggressive":
            return 2.0
        if self.reward_mode == "safe":
            return 0.5
        return 1.0

    def _death_penalty(self) -> float:
        if self.reward_mode == "aggressive":
            return -0.5
        if self.reward_mode == "safe":
            return -3.0
        return -1.0

    def _shaping_reward(self, old_dist: int, new_head: tuple[int, int], free_before: int) -> float:
        if self.reward_mode in ("dense", "hunter"):
            scale = 0.25 if self.reward_mode == "hunter" else 0.1
            new_dist = self._manhattan(new_head, self._food)
            return scale * (old_dist - new_dist)
        if self.reward_mode in ("survival", "safe"):
            return 0.01 if self.reward_mode == "safe" else 0.001
        if self.reward_mode == "anti_trap":
            free_after = self._reachable_from_head()
            length = len(self._snake)
            # Penalize moves that leave less free space than the snake needs
            if free_after < length:
                return -0.05
            if free_after < free_before and free_after < length + 2:
                return -0.02
            return 0.0
        return 0.0

    @staticmethod
    def _manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _in_bounds(self, y: int, x: int) -> bool:
        return 0 <= y < self.grid_size and 0 <= x < self.grid_size

    def _flood_count(self, start: tuple[int, int], blocked: set[tuple[int, int]]) -> int:
        if start in blocked or not self._in_bounds(*start):
            return 0
        seen = {start}
        q: deque[tuple[int, int]] = deque([start])
        while q:
            y, x = q.popleft()
            for dy, dx in _DIRS:
                ny, nx = y + dy, x + dx
                nxt = (ny, nx)
                if not self._in_bounds(ny, nx) or nxt in blocked or nxt in seen:
                    continue
                seen.add(nxt)
                q.append(nxt)
        return len(seen)

    def _reachable_from_head(self) -> int:
        body = set(self._snake)
        return self._flood_count(self._snake[-1], body - {self._snake[-1]})

    def _free_space_per_action(self) -> NDArray[np.float32]:
        """Reachable empty cells after taking each action (tail advances if not food)."""
        hy, hx = self._snake[-1]
        body = list(self._snake)
        body_set = set(body)
        cells = float(self.grid_size * self.grid_size) or 1.0
        out = np.zeros(4, dtype=np.float32)
        for i, (dy, dx) in enumerate(_DIRS):
            ny, nx = hy + dy, hx + dx
            nxt = (ny, nx)
            if not self._in_bounds(ny, nx) or nxt in body_set:
                out[i] = 0.0
                continue
            # Simulate: add head; drop tail unless eating
            new_body = set(body)
            new_body.add(nxt)
            if nxt != self._food:
                new_body.discard(body[0])
            # Head cell is free for flood start
            blocked = new_body - {nxt}
            out[i] = self._flood_count(nxt, blocked) / cells
        return out

    def _tail_distance_frac(self) -> float:
        g = float(self.grid_size - 1) or 1.0
        return self._manhattan(self._snake[-1], self._snake[0]) / (2.0 * g)

    def _body_distances(self) -> NDArray[np.float32]:
        """Normalized steps to nearest body/wall in each cardinal direction."""
        hy, hx = self._snake[-1]
        body = set(self._snake)
        g = float(self.grid_size) or 1.0
        out = np.zeros(4, dtype=np.float32)
        for i, (dy, dx) in enumerate(_DIRS):
            dist = 0
            y, x = hy, hx
            while True:
                y += dy
                x += dx
                dist += 1
                if not self._in_bounds(y, x) or (y, x) in body:
                    break
            out[i] = dist / g
        return out

    def _get_obs(self) -> NDArray[np.float32]:
        if self.obs_mode == "grid":
            return self._grid_obs()
        base = self._base_vector_obs()
        if self.obs_mode == "vector_fs":
            return np.concatenate(
                [
                    base,
                    self._free_space_per_action(),
                    np.array([self._tail_distance_frac()], dtype=np.float32),
                ]
            ).astype(np.float32)
        if self.obs_mode == "vector_body":
            return np.concatenate([base, self._body_distances()]).astype(np.float32)
        return base

    def _base_vector_obs(self) -> NDArray[np.float32]:
        hy, hx = self._snake[-1]
        body = set(self._snake)
        danger = np.zeros(4, dtype=np.float32)
        for i, (dy, dx) in enumerate(_DIRS):
            ny, nx = hy + dy, hx + dx
            if ny < 0 or ny >= self.grid_size or nx < 0 or nx >= self.grid_size or (ny, nx) in body:
                danger[i] = 1.0
        direction = np.zeros(4, dtype=np.float32)
        direction[self._direction] = 1.0
        fy, fx = self._food
        g = float(self.grid_size - 1) or 1.0
        food_dx = (fx - hx) / g
        food_dy = (fy - hy) / g
        length_frac = len(self._snake) / float(self.grid_size * self.grid_size)
        steps_left = max(0, self.max_steps - self._steps) / float(self.max_steps)
        return np.concatenate(
            [
                danger,
                direction,
                np.array([food_dx, food_dy], dtype=np.float32),
                np.array([length_frac, steps_left], dtype=np.float32),
            ]
        ).astype(np.float32)

    def _grid_obs(self) -> NDArray[np.uint8]:
        g = self.grid_size
        img = np.zeros((g, g, 3), dtype=np.uint8)
        for y, x in self._snake:
            img[y, x, 0] = 255
        hy, hx = self._snake[-1]
        img[hy, hx, 1] = 255
        fy, fx = self._food
        img[fy, fx, 2] = 255
        return img

    def _info(self) -> dict[str, Any]:
        hy, hx = self._snake[-1]
        body = list(self._snake)[:-1]
        min_body = min((self._manhattan((hy, hx), b) for b in body), default=0)
        min_wall = min(hy, hx, self.grid_size - 1 - hy, self.grid_size - 1 - hx)
        return {
            "score": self._score,
            "length": len(self._snake),
            "steps": self._steps,
            "head": self._snake[-1],
            "food": self._food,
            "direction": self._direction,
            "reward_mode": self.reward_mode,
            "obs_mode": self.obs_mode,
            "min_body_dist": min_body,
            "min_wall_dist": min_wall,
            "free_space": self._reachable_from_head(),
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
