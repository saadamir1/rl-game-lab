"""Load zoo models (SB3 or ONNX) and predict discrete actions."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import A2C, DQN, PPO

from rlgamelab.zoo.catalog import ZooModel, default_model, get_model

logger = logging.getLogger(__name__)

ACTION_NAMES = ("up", "right", "down", "left")


def _load_sb3(path: Path) -> Any:
    last: Exception | None = None
    for cls in (PPO, DQN, A2C):
        try:
            return cls.load(str(path), device="cpu")
        except Exception as exc:  # noqa: BLE001
            last = exc
    raise RuntimeError(f"Could not load SB3 model at {path}: {last}")


class ModelServer:
    def __init__(self) -> None:
        self._sb3: dict[str, Any] = {}
        self._onnx: dict[str, Any] = {}

    def resolve(self, model_id: str | None) -> ZooModel:
        if model_id:
            return get_model(model_id)
        return default_model()

    def predict(
        self,
        obs: np.ndarray,
        model_id: str | None = None,
        deterministic: bool = True,
    ) -> tuple[int, str, str, str]:
        zoo = self.resolve(model_id)
        avail = zoo.available()
        # Prefer ONNX when present (works on fresh clones with committed web model)
        if avail["onnx"] and zoo.onnx_path is not None:
            action = self._predict_onnx(zoo.id, zoo.onnx_path, obs)
            return action, ACTION_NAMES[action], zoo.id, "onnx"
        if avail["sb3"] and zoo.sb3_path is not None:
            action = self._predict_sb3(zoo.id, zoo.sb3_path, obs, deterministic)
            return action, ACTION_NAMES[action], zoo.id, "sb3"
        raise FileNotFoundError(
            f"Model {zoo.id} has no local SB3 or ONNX file. Train or place weights first."
        )

    def _predict_sb3(self, model_id: str, path: Path, obs: np.ndarray, deterministic: bool) -> int:
        if model_id not in self._sb3:
            logger.info("Loading SB3 model %s from %s", model_id, path)
            self._sb3[model_id] = _load_sb3(path)
        action, _ = self._sb3[model_id].predict(obs, deterministic=deterministic)
        return int(action)

    def _predict_onnx(self, model_id: str, path: Path, obs: np.ndarray) -> int:
        if model_id not in self._onnx:
            import onnxruntime as ort

            logger.info("Loading ONNX model %s from %s", model_id, path)
            self._onnx[model_id] = ort.InferenceSession(
                str(path), providers=["CPUExecutionProvider"]
            )
        sess = self._onnx[model_id]
        inp = obs.astype(np.float32)[None, :]
        out = sess.run(None, {"obs": inp})[0]
        # Softmax probs [1,4] (new) or scalar action (legacy)
        if getattr(out, "ndim", 1) == 2 and out.shape[-1] == 4:
            return int(np.argmax(out[0]))
        return int(out[0])

    def _onnx_probs(self, model_id: str, path: Path, obs: np.ndarray) -> tuple[int, list[float]]:
        if model_id not in self._onnx:
            import onnxruntime as ort

            self._onnx[model_id] = ort.InferenceSession(
                str(path), providers=["CPUExecutionProvider"]
            )
        sess = self._onnx[model_id]
        out = sess.run(None, {"obs": obs.astype(np.float32)[None, :]})[0]
        if getattr(out, "ndim", 1) == 2 and out.shape[-1] == 4:
            probs = [float(x) for x in out[0].tolist()]
            return int(np.argmax(probs)), probs
        action = int(out[0])
        probs = [0.0, 0.0, 0.0, 0.0]
        probs[action] = 1.0
        return action, probs

    def explain(
        self,
        obs: np.ndarray,
        model_id: str | None = None,
    ) -> dict[str, Any]:
        """Return action probabilities (+ value when SB3 policy is available)."""
        zoo = self.resolve(model_id)
        avail = zoo.available()
        if avail["sb3"] and zoo.sb3_path is not None:
            return self._explain_sb3(zoo.id, zoo.sb3_path, obs)
        action, probs = self._onnx_probs(zoo.id, zoo.onnx_path, obs)  # type: ignore[arg-type]
        soft = abs(sum(probs) - 1.0) < 1e-3 and max(probs) < 0.999
        return {
            "action": action,
            "action_name": ACTION_NAMES[action],
            "action_probs": {ACTION_NAMES[i]: probs[i] for i in range(4)},
            "value": None,
            "model_id": zoo.id,
            "backend": "onnx",
            "note": None if soft else "Legacy ONNX argmax export; probs are one-hot.",
        }

    def _explain_sb3(self, model_id: str, path: Path, obs: np.ndarray) -> dict[str, Any]:
        import torch as th

        if model_id not in self._sb3:
            logger.info("Loading SB3 model %s from %s", model_id, path)
            self._sb3[model_id] = _load_sb3(path)
        model = self._sb3[model_id]
        with th.no_grad():
            obs_t, _ = model.policy.obs_to_tensor(obs)
            dist = model.policy.get_distribution(obs_t)
            probs_t = dist.distribution.probs.squeeze(0)
            probs = probs_t.detach().cpu().numpy().tolist()
            action = int(th.argmax(probs_t).item())
            value = float(model.policy.predict_values(obs_t).squeeze().cpu().item())
        return {
            "action": action,
            "action_name": ACTION_NAMES[action],
            "action_probs": {ACTION_NAMES[i]: float(probs[i]) for i in range(4)},
            "value": value,
            "model_id": model_id,
            "backend": "sb3",
            "note": None,
        }
