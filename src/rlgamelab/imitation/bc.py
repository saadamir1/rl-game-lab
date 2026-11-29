"""
Behavioral cloning: supervised MLP that copies greedy actions.

Learning idea: instead of reward, learn P(action | obs) from expert demos.
Same 17-dim vector_fs observation as the Pages PPO agent.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from rlgamelab.agents.baselines import greedy_shortest_path_action
from rlgamelab.envs import register_envs

logger = logging.getLogger(__name__)


class BCNet(nn.Module):
    def __init__(self, obs_dim: int = 17, n_actions: int = 4, hidden: int = 64):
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

    def probs(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.forward(x), dim=-1)


@dataclass
class BCConfig:
    obs_mode: str = "vector_fs"
    grid_size: int = 10
    max_steps: int = 300
    reward_mode: str = "sparse"
    collect_steps: int = 80_000
    epochs: int = 12
    batch_size: int = 256
    lr: float = 1e-3
    hidden: int = 64
    seed: int = 11
    device: str = "cpu"


def _make_env(cfg: BCConfig) -> gym.Env:
    register_envs()
    return gym.make(
        "Snake-v0",
        grid_size=cfg.grid_size,
        max_steps=cfg.max_steps,
        reward_mode=cfg.reward_mode,
        obs_mode=cfg.obs_mode,
    )


def collect_greedy_dataset(
    cfg: BCConfig,
    out_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    env = _make_env(cfg)
    obs_list: list[np.ndarray] = []
    act_list: list[int] = []
    ep = 0
    obs, _ = env.reset(seed=cfg.seed)
    while len(obs_list) < cfg.collect_steps:
        action = greedy_shortest_path_action(env)
        obs_list.append(np.asarray(obs, dtype=np.float32))
        act_list.append(int(action))
        obs, _reward, term, trunc, _info = env.step(action)
        if term or trunc:
            ep += 1
            obs, _ = env.reset(seed=cfg.seed + ep)
    env.close()
    x = np.stack(obs_list[: cfg.collect_steps], axis=0)
    y = np.asarray(act_list[: cfg.collect_steps], dtype=np.int64)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, obs=x, actions=y)
        logger.info("Wrote BC dataset %s shape=%s", out_path, x.shape)
    return x, y


def train_bc(
    x: np.ndarray,
    y: np.ndarray,
    cfg: BCConfig,
    model_path: Path,
) -> BCNet:
    device = torch.device(cfg.device)
    obs_dim = int(x.shape[1])
    net = BCNet(obs_dim=obs_dim, hidden=cfg.hidden).to(device)
    opt = optim.Adam(net.parameters(), lr=cfg.lr)
    loss_fn = nn.CrossEntropyLoss()

    n = len(x)
    rng = np.random.default_rng(cfg.seed)
    for epoch in range(cfg.epochs):
        idx = rng.permutation(n)
        total_loss = 0.0
        batches = 0
        for start in range(0, n, cfg.batch_size):
            batch_i = idx[start : start + cfg.batch_size]
            xb = torch.as_tensor(x[batch_i], dtype=torch.float32, device=device)
            yb = torch.as_tensor(y[batch_i], dtype=torch.int64, device=device)
            logits = net(xb)
            loss = loss_fn(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            batches += 1
        # train accuracy
        with torch.no_grad():
            xt = torch.as_tensor(x, dtype=torch.float32, device=device)
            pred = net(xt).argmax(dim=1).cpu().numpy()
            acc = float(np.mean(pred == y))
        logger.info(
            "BC epoch %s/%s loss=%.4f train_acc=%.3f",
            epoch + 1,
            cfg.epochs,
            total_loss / max(1, batches),
            acc,
        )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": net.state_dict(),
            "obs_dim": obs_dim,
            "hidden": cfg.hidden,
            "cfg": cfg.__dict__,
        },
        model_path,
    )
    logger.info("Saved BC model → %s", model_path)
    return net


def load_bc(model_path: Path, device: str = "cpu") -> BCNet:
    data = torch.load(model_path, map_location=device, weights_only=False)
    net = BCNet(obs_dim=int(data["obs_dim"]), hidden=int(data.get("hidden", 64)))
    net.load_state_dict(data["state_dict"])
    net.eval()
    return net.to(device)


def eval_bc(
    net: BCNet,
    *,
    episodes: int = 50,
    seed: int = 50_000,
    grid_size: int = 10,
    max_steps: int = 300,
    obs_mode: str = "vector_fs",
    reward_mode: str = "sparse",
    device: str = "cpu",
) -> dict[str, float]:
    register_envs()
    env = gym.make(
        "Snake-v0",
        grid_size=grid_size,
        max_steps=max_steps,
        reward_mode=reward_mode,
        obs_mode=obs_mode,
    )
    scores: list[int] = []
    steps_list: list[int] = []
    returns: list[float] = []
    net = net.to(device).eval()
    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        done = False
        ep_ret = 0.0
        n_steps = 0
        while not done:
            with torch.no_grad():
                t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                action = int(net(t).argmax(dim=1).item())
            obs, reward, term, trunc, info = env.step(action)
            ep_ret += float(reward)
            n_steps += 1
            done = term or trunc
        scores.append(int(info["score"]))
        steps_list.append(n_steps)
        returns.append(ep_ret)
    env.close()
    return {
        "mean_score": float(np.mean(scores)),
        "max_score": float(np.max(scores)),
        "mean_steps": float(np.mean(steps_list)),
        "mean_return": float(np.mean(returns)),
        "episodes": float(episodes),
        "eval_seed_base": float(seed),
    }


class _OnnxBC(nn.Module):
    def __init__(self, net: BCNet):
        super().__init__()
        self.net = net

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.net(obs), dim=1)


def export_bc_onnx(model_path: Path, out_path: Path, opset: int = 17) -> Path:
    data = torch.load(model_path, map_location="cpu", weights_only=False)
    net = BCNet(obs_dim=int(data["obs_dim"]), hidden=int(data.get("hidden", 64)))
    net.load_state_dict(data["state_dict"])
    net.eval()
    wrapper = _OnnxBC(net).eval()
    obs_dim = int(data["obs_dim"])
    dummy = torch.randn(1, obs_dim, dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        dummy,
        str(out_path),
        opset_version=opset,
        input_names=["obs"],
        output_names=["probs"],
        dynamic_axes={"obs": {0: "batch"}, "probs": {0: "batch"}},
        dynamo=False,
    )
    meta = {
        "source_model": str(model_path).replace("\\", "/"),
        "kind": "behavioral_cloning",
        "expert": "greedy",
        "obs_dim": obs_dim,
        "obs_mode": "vector_fs" if obs_dim == 17 else "vector",
        "n_actions": 4,
        "output": "softmax_probs",
        "action_meanings": ["up", "right", "down", "left"],
    }
    out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("Exported BC ONNX → %s", out_path)
    return out_path
