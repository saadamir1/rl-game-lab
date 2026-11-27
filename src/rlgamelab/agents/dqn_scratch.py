"""
From-scratch DQN (PyTorch) for vector Snake.

RL concept — DQN:
  Learn Q(s,a) ≈ expected return. Act with epsilon-greedy.
  Store transitions in a replay buffer; train on random minibatches.
  A target network is copied periodically for stable TD targets.

This is intentionally small — validate against Stable-Baselines3 DQN.
"""

from __future__ import annotations

import logging
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

logger = logging.getLogger(__name__)

Transition = tuple[np.ndarray, int, float, np.ndarray, bool]


class QNet(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class ScratchDQNConfig:
    gamma: float = 0.99
    lr: float = 1e-3
    batch_size: int = 64
    buffer_size: int = 20_000
    start_learning: int = 500
    target_sync: int = 250
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 15_000
    device: str = "cpu"


class ScratchDQNAgent:
    def __init__(self, obs_dim: int, n_actions: int, cfg: ScratchDQNConfig):
        self.cfg = cfg
        self.n_actions = n_actions
        self.device = torch.device(cfg.device)
        self.q = QNet(obs_dim, n_actions).to(self.device)
        self.target = QNet(obs_dim, n_actions).to(self.device)
        self.target.load_state_dict(self.q.state_dict())
        self.opt = optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.buffer: deque[Transition] = deque(maxlen=cfg.buffer_size)
        self.steps = 0

    def epsilon(self) -> float:
        t = min(1.0, self.steps / max(1, self.cfg.eps_decay_steps))
        return self.cfg.eps_start + t * (self.cfg.eps_end - self.cfg.eps_start)

    def act(self, obs: np.ndarray, deterministic: bool = False) -> int:
        eps = 0.0 if deterministic else self.epsilon()
        if random.random() < eps:
            return random.randrange(self.n_actions)
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            return int(self.q(x).argmax(dim=1).item())

    def push(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        self.buffer.append((obs, action, reward, next_obs, done))

    def learn_step(self) -> float | None:
        if len(self.buffer) < max(self.cfg.start_learning, self.cfg.batch_size):
            return None
        batch = random.sample(self.buffer, self.cfg.batch_size)
        obs, acts, rews, next_obs, dones = zip(*batch, strict=True)
        obs_t = torch.as_tensor(np.array(obs), dtype=torch.float32, device=self.device)
        next_t = torch.as_tensor(np.array(next_obs), dtype=torch.float32, device=self.device)
        acts_t = torch.as_tensor(acts, dtype=torch.int64, device=self.device).unsqueeze(1)
        rews_t = torch.as_tensor(rews, dtype=torch.float32, device=self.device)
        dones_t = torch.as_tensor(dones, dtype=torch.float32, device=self.device)

        q_sa = self.q(obs_t).gather(1, acts_t).squeeze(1)
        with torch.no_grad():
            next_q = self.target(next_t).max(dim=1).values
            target = rews_t + self.cfg.gamma * next_q * (1.0 - dones_t)
        loss = nn.functional.mse_loss(q_sa, target)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

        if self.steps % self.cfg.target_sync == 0:
            self.target.load_state_dict(self.q.state_dict())
        return float(loss.item())

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"q": self.q.state_dict(), "cfg": self.cfg.__dict__}, path)

    def load(self, path: Path) -> None:
        data = torch.load(path, map_location=self.device, weights_only=False)
        self.q.load_state_dict(data["q"])
        self.target.load_state_dict(data["q"])


def train_scratch_dqn(
    env,
    total_timesteps: int,
    cfg: ScratchDQNConfig,
    seed: int = 0,
) -> ScratchDQNAgent:
    obs, _ = env.reset(seed=seed)
    obs_dim = int(np.prod(obs.shape))
    agent = ScratchDQNAgent(obs_dim, int(env.action_space.n), cfg)
    ep_ret = 0.0
    ep = 0
    while agent.steps < total_timesteps:
        action = agent.act(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = bool(terminated or truncated)
        agent.push(obs, action, float(reward), next_obs, done)
        agent.steps += 1
        loss = agent.learn_step()
        ep_ret += float(reward)
        obs = next_obs
        if done:
            if ep % 20 == 0:
                logger.info(
                    "scratch_dqn ep=%s steps=%s return=%.2f score=%s eps=%.2f loss=%s",
                    ep,
                    agent.steps,
                    ep_ret,
                    info.get("score"),
                    agent.epsilon(),
                    f"{loss:.4f}" if loss is not None else "-",
                )
            ep += 1
            ep_ret = 0.0
            obs, _ = env.reset(seed=seed + ep)
    return agent
