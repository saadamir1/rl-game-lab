"""Custom SB3 feature extractors for tiny grid observations."""

from __future__ import annotations

import gymnasium as gym
import torch as th
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


class SmallCNN(BaseFeaturesExtractor):
    """CNN that works on small HxW grids (e.g. 8x8 Snake) after VecTransposeImage.

    NatureCNN assumes ~Atari sizes; its 8x8 / 4x4 kernels blow up on 8x8 boards.
    """

    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 64) -> None:
        super().__init__(observation_space, features_dim)
        n_input = int(observation_space.shape[0])
        self.cnn = nn.Sequential(
            nn.Conv2d(n_input, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with th.no_grad():
            sample = th.as_tensor(observation_space.sample()[None]).float()
            n_flat = int(self.cnn(sample).shape[1])
        self.linear = nn.Sequential(nn.Linear(n_flat, features_dim), nn.ReLU())

    def forward(self, observations: th.Tensor) -> th.Tensor:
        return self.linear(self.cnn(observations))
