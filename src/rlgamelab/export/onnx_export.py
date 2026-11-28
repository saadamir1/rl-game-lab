"""
Export an SB3 PPO (vector MLP) policy to ONNX for browser inference.

RL note: ONNX freezes the trained network graph. The browser only needs the
forward pass — no training, no Gymnasium.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch as th
from stable_baselines3 import PPO

from rlgamelab.utils.logging_setup import setup_logging

logger = logging.getLogger(__name__)


class OnnxablePPOPolicy(th.nn.Module):
    """Wrap SB3 policy → action softmax probs (browser takes argmax)."""

    def __init__(self, policy: th.nn.Module) -> None:
        super().__init__()
        self.policy = policy

    def forward(self, observation: th.Tensor) -> th.Tensor:
        # features → action logits → softmax probs [batch, 4]
        features = self.policy.extract_features(observation)
        if self.policy.share_features_extractor:
            latent_pi, _latent_vf = self.policy.mlp_extractor(features)
        else:
            pi_features, _vf_features = features  # type: ignore[misc]
            latent_pi = self.policy.mlp_extractor.forward_actor(pi_features)
        logits = self.policy.action_net(latent_pi)
        return th.softmax(logits, dim=1)


def export_ppo_onnx(
    model_path: Path,
    out_path: Path,
    obs_dim: int = 12,
    opset: int = 17,
) -> Path:
    model = PPO.load(str(model_path), device="cpu")
    wrapper = OnnxablePPOPolicy(model.policy).eval()
    dummy = th.randn(1, obs_dim, dtype=th.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # dynamo=False → classic exporter (no onnxscript required on Windows CPU torch)
    th.onnx.export(
        wrapper,
        dummy,
        str(out_path),
        opset_version=opset,
        input_names=["obs"],
        output_names=["probs"],
        dynamic_axes={"obs": {0: "batch"}, "probs": {0: "batch"}},
        dynamo=False,
    )
    # Sidecar metadata for the web demo
    obs_mode = "vector_fs" if obs_dim == 17 else "vector" if obs_dim == 12 else f"dim{obs_dim}"
    meta = {
        "source_model": str(model_path).replace("\\", "/"),
        "obs_dim": obs_dim,
        "obs_mode": obs_mode,
        "n_actions": 4,
        "output": "softmax_probs",
        "grid_size": 10,
        "max_steps": 300,
        "action_meanings": ["up", "right", "down", "left"],
    }
    meta_path = out_path.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("Exported ONNX → %s (+ %s)", out_path, meta_path.name)
    return out_path


def smoke_compare(model_path: Path, onnx_path: Path, n: int = 32, seed: int = 0) -> float:
    """Fraction of matching actions SB3 vs ONNX on random obs."""
    import onnxruntime as ort

    model = PPO.load(str(model_path), device="cpu")
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(seed)
    # Infer obs dim from ONNX input
    inp = sess.get_inputs()[0]
    shape = inp.shape
    obs_dim = int(shape[1]) if len(shape) > 1 and isinstance(shape[1], int) else 12
    match = 0
    for _ in range(n):
        obs = rng.uniform(-1, 1, size=(obs_dim,)).astype(np.float32)
        sb3_act, _ = model.predict(obs, deterministic=True)
        onnx_out = sess.run(None, {"obs": obs[None, :]})[0]
        # Softmax probs [1,4] or legacy scalar action
        if getattr(onnx_out, "ndim", 1) == 2 and onnx_out.shape[-1] == 4:
            onnx_act = int(np.argmax(onnx_out[0]))
        else:
            onnx_act = int(onnx_out[0])
        if int(sb3_act) == onnx_act:
            match += 1
    frac = match / n
    logger.info("ONNX vs SB3 agreement: %.0f%% (%s/%s) dim=%s", 100 * frac, match, n, obs_dim)
    return frac


def main() -> None:
    p = argparse.ArgumentParser(description="Export PPO MLP to ONNX")
    p.add_argument(
        "--model",
        type=Path,
        default=Path("models/ppo_snake_freespace_long/agent_best.zip"),
    )
    p.add_argument("--out", type=Path, default=Path("web/models/snake_ppo.onnx"))
    p.add_argument("--obs-dim", type=int, default=17)
    p.add_argument("--smoke", action="store_true", help="Compare SB3 vs ONNX on random obs")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args()
    setup_logging(args.log_level)
    if not args.model.exists():
        raise SystemExit(f"Model not found: {args.model}")
    export_ppo_onnx(args.model, args.out, obs_dim=args.obs_dim)
    if args.smoke:
        frac = smoke_compare(args.model, args.out)
        if frac < 0.99:
            raise SystemExit(f"ONNX mismatch too high: {frac:.2%}")


if __name__ == "__main__":
    main()
