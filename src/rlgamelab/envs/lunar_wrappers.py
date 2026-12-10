"""LunarLander robustness wrappers — domain randomization + precision pad.

Industry pattern (Sim2Real / SB3 tips):
  train under randomized wind/turbulence so the policy does not overfit calm air.
Tight-pad reshapes the terminal reward so center hits are required (hard UI match).
"""

from __future__ import annotations

from typing import Any, SupportsFloat

import gymnasium as gym
import numpy as np
from gymnasium.core import ActType, ObsType


class LunarRobustWrapper(gym.Wrapper):
    """Domain-randomize wind each reset; optional tight-pad terminal penalty."""

    def __init__(
        self,
        env: gym.Env,
        wind_low: float = 0.0,
        wind_high: float = 18.0,
        turb_low: float = 0.0,
        turb_high: float = 1.8,
        tight_pad: float = 0.10,
        force_wind: bool = True,
    ) -> None:
        super().__init__(env)
        self.wind_low = float(wind_low)
        self.wind_high = float(wind_high)
        self.turb_low = float(turb_low)
        self.turb_high = float(turb_high)
        self.tight_pad = float(tight_pad)
        self.force_wind = bool(force_wind)
        self._rng = np.random.default_rng()

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[ObsType, dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        obs, info = self.env.reset(seed=seed, options=options)
        u = self.unwrapped
        wind = float(self._rng.uniform(self.wind_low, self.wind_high))
        turb = float(self._rng.uniform(self.turb_low, self.turb_high))
        if self.force_wind or wind > 0.05:
            u.enable_wind = True
        u.wind_power = wind
        u.turbulence_power = turb
        info = dict(info)
        info["wind_power"] = wind
        info["turbulence_power"] = turb
        return obs, info

    def step(self, action: ActType) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info)
        if terminated and not bool(getattr(self.unwrapped, "game_over", False)):
            # Successful sleep-land off the tight zone → treat as miss for learning.
            if abs(float(obs[0])) > self.tight_pad:
                reward = -100.0
                info["missed_pad"] = True
            else:
                info["precision_land"] = True
        return obs, reward, terminated, truncated, info
