"""
Minimal copy-paste starter env (1D Catch).

Agent starts at 0 on a line of length `size`. Target is at `size-1`.
Actions: 0=left, 1=stay, 2=right. Reward +1 at target, -0.01 per step.

Replace this file's logic when adding a real game — keep the Gymnasium API shape.
"""

from __future__ import annotations

from typing import Any, SupportsFloat

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray


class ExampleCatchEnv(gym.Env):
    metadata = {"render_modes": ["ansi"], "render_fps": 4}

    def __init__(self, size: int = 8, max_steps: int = 40, render_mode: str | None = None):
        super().__init__()
        if size < 3:
            raise ValueError("size must be >= 3")
        self.size = int(size)
        self.max_steps = int(max_steps)
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(2,), dtype=np.float32)
        self._pos = 0
        self._steps = 0
        self._target = self.size - 1

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        super().reset(seed=seed)
        self._pos = 0
        self._steps = 0
        return self._obs(), {"pos": self._pos, "target": self._target}

    def step(
        self, action: int
    ) -> tuple[NDArray[np.float32], SupportsFloat, bool, bool, dict[str, Any]]:
        action = int(action)
        if action == 0:
            self._pos = max(0, self._pos - 1)
        elif action == 2:
            self._pos = min(self.size - 1, self._pos + 1)
        self._steps += 1

        terminated = self._pos == self._target
        truncated = (not terminated) and self._steps >= self.max_steps
        reward = 1.0 if terminated else -0.01
        return self._obs(), reward, terminated, truncated, {"pos": self._pos, "steps": self._steps}

    def render(self) -> str:
        row = ["."] * self.size
        row[self._target] = "T"
        row[self._pos] = "A"
        return "".join(row)

    def _obs(self) -> NDArray[np.float32]:
        return np.array(
            [self._pos / (self.size - 1), self._target / (self.size - 1)],
            dtype=np.float32,
        )
