"""Export scratch DQN Q-network to ONNX (softmax over Q for browser bars)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import torch
import torch.nn as nn

from rlgamelab.agents.dqn_scratch import QNet, ScratchDQNAgent, ScratchDQNConfig

logger = logging.getLogger(__name__)


class _OnnxQSoftmax(nn.Module):
    def __init__(self, q: QNet):
        super().__init__()
        self.q = q

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.q(obs), dim=1)


def export_scratch_dqn_onnx(model_path: Path, out_path: Path, opset: int = 17) -> Path:
    data = torch.load(model_path, map_location="cpu", weights_only=False)
    cfg_dict = data.get("cfg") or {}
    # Infer obs dim from first linear layer
    weight = data["q"]["net.0.weight"]
    obs_dim = int(weight.shape[1])
    n_actions = int(data["q"]["net.4.weight"].shape[0])
    hidden = int(weight.shape[0])
    q = QNet(obs_dim, n_actions, hidden=hidden)
    q.load_state_dict(data["q"])
    q.eval()
    wrapper = _OnnxQSoftmax(q).eval()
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
        "kind": "scratch_dqn",
        "obs_dim": obs_dim,
        "obs_mode": "vector_fs" if obs_dim == 17 else "vector",
        "n_actions": n_actions,
        "output": "softmax_over_q",
        "cfg": cfg_dict,
        "action_meanings": ["up", "right", "down", "left"],
    }
    out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("Exported scratch DQN ONNX → %s", out_path)
    return out_path


def load_scratch_agent(model_path: Path, device: str = "cpu") -> ScratchDQNAgent:
    data = torch.load(model_path, map_location=device, weights_only=False)
    weight = data["q"]["net.0.weight"]
    obs_dim = int(weight.shape[1])
    n_actions = int(data["q"]["net.4.weight"].shape[0])
    cfg = ScratchDQNConfig(**{k: v for k, v in (data.get("cfg") or {}).items() if k in ScratchDQNConfig.__dataclass_fields__})
    cfg.device = device
    agent = ScratchDQNAgent(obs_dim, n_actions, cfg)
    agent.load(model_path)
    return agent
