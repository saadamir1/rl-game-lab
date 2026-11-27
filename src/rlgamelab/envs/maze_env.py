"""
Simple grid maze — second game to prove the plug-in pipeline.

Agent (A) finds the goal (G). Walls block movement.
Obs (6,): ax, ay, gx, gy normalized; open_right; open_down (cheap local cues).
Actions: 0=N, 1=E, 2=S, 3=W.
Reward: +1 goal, -0.01 step, -0.2 bump into wall (stay put).
"""

from __future__ import annotations

from typing import Any, SupportsFloat

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

_DIRS = ((-1, 0), (0, 1), (1, 0), (0, -1))


def _default_layout(size: int) -> list[str]:
    """Open border path with a few interior walls — works for size >= 5."""
    rows = [["."] * size for _ in range(size)]
    for i in range(size):
        rows[0][i] = rows[size - 1][i] = "#"
        rows[i][0] = rows[i][size - 1] = "#"
    # carve a simple corridor
    for x in range(1, size - 1):
        rows[1][x] = "."
        rows[size - 2][x] = "."
    for y in range(1, size - 1):
        rows[y][1] = "."
        rows[y][size - 2] = "."
    # a few blockers
    if size >= 7:
        rows[2][3] = "#"
        rows[3][3] = "#"
        rows[4][2] = "#"
    rows[1][1] = "S"
    rows[size - 2][size - 2] = "G"
    return ["".join(r) for r in rows]


class MazeEnv(gym.Env):
    metadata = {"render_modes": ["ansi"], "render_fps": 8}

    def __init__(
        self,
        grid_size: int = 7,
        max_steps: int = 100,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if grid_size < 5:
            raise ValueError("grid_size must be >= 5")
        self.grid_size = int(grid_size)
        self.max_steps = int(max_steps)
        self.render_mode = render_mode
        self._layout = _default_layout(self.grid_size)
        self._start = self._find("S")
        self._goal = self._find("G")
        self._pos = self._start
        self._steps = 0

        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(6,), dtype=np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        super().reset(seed=seed)
        self._pos = self._start
        self._steps = 0
        return self._obs(), {"pos": self._pos, "goal": self._goal}

    def step(
        self, action: int
    ) -> tuple[NDArray[np.float32], SupportsFloat, bool, bool, dict[str, Any]]:
        action = int(action)
        dy, dx = _DIRS[action]
        ny, nx = self._pos[0] + dy, self._pos[1] + dx
        self._steps += 1
        reward = -0.01
        if not self._passable(ny, nx):
            reward = -0.2
        else:
            self._pos = (ny, nx)

        terminated = self._pos == self._goal
        if terminated:
            reward = 1.0
        truncated = (not terminated) and self._steps >= self.max_steps
        return (
            self._obs(),
            reward,
            terminated,
            truncated,
            {"pos": self._pos, "steps": self._steps, "success": terminated},
        )

    def render(self) -> str:
        rows = [list(r.replace("S", ".").replace("G", ".")) for r in self._layout]
        gy, gx = self._goal
        ay, ax = self._pos
        rows[gy][gx] = "G"
        rows[ay][ax] = "A"
        return "\n".join("".join(r) for r in rows)

    def _find(self, ch: str) -> tuple[int, int]:
        for y, row in enumerate(self._layout):
            x = row.find(ch)
            if x >= 0:
                return (y, x)
        raise ValueError(f"layout missing {ch}")

    def _passable(self, y: int, x: int) -> bool:
        if y < 0 or x < 0 or y >= self.grid_size or x >= self.grid_size:
            return False
        return self._layout[y][x] != "#"

    def _obs(self) -> NDArray[np.float32]:
        g = float(self.grid_size - 1) or 1.0
        ay, ax = self._pos
        gy, gx = self._goal
        open_e = 1.0 if self._passable(ay, ax + 1) else 0.0
        open_s = 1.0 if self._passable(ay + 1, ax) else 0.0
        return np.array(
            [ax / g, ay / g, gx / g, gy / g, open_e, open_s],
            dtype=np.float32,
        )
