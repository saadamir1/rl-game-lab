"""Live LunarLander sessions for the professional test UI (Box2D + SB3)."""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = ROOT / "models" / "ppo_lunar" / "agent_best.zip"
ACTION_NAMES = ("noop", "left", "main", "right")
Outcome = Literal["flying", "settling", "landed", "missed", "crashed", "timeout"]
Difficulty = Literal["standard", "hard"]

# Obs-space pad is about [-0.2, 0.2]. Hard mode requires a tighter center hit.
PAD_X1, PAD_X2 = -0.20, 0.20
HARD_PAD_HALF = 0.10


@dataclass
class LunarSession:
    env: gym.Env
    obs: np.ndarray
    difficulty: Difficulty = "standard"
    episode_return: float = 0.0
    steps: int = 0
    done: bool = False
    outcome: Outcome = "flying"
    last_action: int = 0
    last_reward: float = 0.0
    seed: int = 0
    action_probs: list[float] = field(default_factory=lambda: [0.25] * 4)


class LunarPlayService:
    def __init__(self, model_path: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, LunarSession] = {}
        self._model_path = model_path or DEFAULT_MODEL
        self._model: PPO | None = None

    def available(self) -> bool:
        return self._model_path.exists()

    def model_path(self) -> str:
        return str(self._model_path).replace("\\", "/")

    def _load_model(self) -> PPO:
        if self._model is None:
            if not self._model_path.exists():
                raise FileNotFoundError(
                    f"Lunar model missing: {self._model_path}. Train with configs/ppo_lunar.yaml"
                )
            self._model = PPO.load(str(self._model_path), device="cpu")
        return self._model

    def _probs(self, obs: np.ndarray) -> list[float]:
        model = self._load_model()
        import torch as th

        obs_t = th.as_tensor(obs.reshape(1, -1), dtype=th.float32, device="cpu")
        with th.no_grad():
            dist = model.policy.get_distribution(obs_t)
            probs = dist.distribution.probs.squeeze(0).cpu().numpy()
        return [float(x) for x in probs.tolist()]

    def _make_env(self, difficulty: Difficulty) -> gym.Env:
        if difficulty == "hard":
            # Wind + turbulence — harder than the no-wind training default.
            return gym.make(
                "LunarLander-v3",
                enable_wind=True,
                wind_power=18.0,
                turbulence_power=1.8,
            )
        return gym.make("LunarLander-v3")

    def _outcome(self, s: LunarSession, terminated: bool, truncated: bool) -> Outcome:
        u = s.env.unwrapped
        legs = getattr(u, "legs", None)
        both_legs = bool(
            legs is not None and legs[0].ground_contact and legs[1].ground_contact
        )
        awake = bool(getattr(getattr(u, "lander", None), "awake", True))

        if truncated and not terminated:
            return "timeout"
        if not (terminated or truncated):
            # Gymnasium only awards +100 land when the body falls asleep.
            if both_legs and awake:
                return "settling"
            return "flying"

        if bool(getattr(u, "game_over", False)):
            return "crashed"
        # Successful sleep-land: optionally require tighter pad for hard mode.
        x = float(s.obs[0])
        if s.difficulty == "hard" and abs(x) > HARD_PAD_HALF:
            return "missed"
        if both_legs or not awake:
            return "landed"
        return "landed"

    def _payload(self, session_id: str, s: LunarSession) -> dict[str, Any]:
        o = s.obs.astype(float).tolist()
        u = s.env.unwrapped
        lander = getattr(u, "lander", None)
        awake = bool(getattr(lander, "awake", True)) if lander is not None else True
        pad_half = HARD_PAD_HALF if s.difficulty == "hard" else abs(PAD_X1)
        return {
            "session_id": session_id,
            "observation": o,
            "x": o[0],
            "y": o[1],
            "vx": o[2],
            "vy": o[3],
            "angle": o[4],
            "ang_vel": o[5],
            "leg_left": bool(o[6] > 0.5),
            "leg_right": bool(o[7] > 0.5),
            "action": s.last_action,
            "action_name": ACTION_NAMES[s.last_action],
            "action_probs": {ACTION_NAMES[i]: s.action_probs[i] for i in range(4)},
            "reward": s.last_reward,
            "episode_return": s.episode_return,
            "steps": s.steps,
            "done": s.done,
            "outcome": s.outcome,
            "seed": s.seed,
            "model_path": self.model_path(),
            "difficulty": s.difficulty,
            "lander_awake": awake,
            "pad_x1": -pad_half,
            "pad_x2": pad_half,
            "pad_y": -0.09,
            "note": (
                "Success needs the lander to fully settle (Box2D sleep). "
                "Hard = wind + tighter pad."
                if s.difficulty == "hard"
                else "Success needs the lander to fully settle (Box2D sleep)."
            ),
        }

    def reset(
        self,
        seed: int | None = None,
        difficulty: Difficulty = "hard",
    ) -> dict[str, Any]:
        with self._lock:
            self._load_model()
            if difficulty not in ("standard", "hard"):
                raise ValueError("difficulty must be standard or hard")
            env = self._make_env(difficulty)
            use_seed = int(np.random.randint(0, 1_000_000)) if seed is None else int(seed)
            obs, _ = env.reset(seed=use_seed)
            sid = uuid.uuid4().hex[:12]
            if len(self._sessions) >= 8:
                oldest = next(iter(self._sessions))
                old = self._sessions.pop(oldest)
                old.env.close()
            sess = LunarSession(
                env=env,
                obs=np.asarray(obs, dtype=np.float32),
                difficulty=difficulty,
                seed=use_seed,
                action_probs=self._probs(np.asarray(obs, dtype=np.float32)),
            )
            self._sessions[sid] = sess
            return self._payload(sid, sess)

    def step(
        self,
        session_id: str,
        mode: Literal["agent", "human"] = "agent",
        action: int | None = None,
        deterministic: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            if session_id not in self._sessions:
                raise KeyError(f"Unknown session_id={session_id}")
            s = self._sessions[session_id]
            if s.done:
                return self._payload(session_id, s)

            if mode == "human":
                if action is None or not (0 <= int(action) <= 3):
                    raise ValueError("human mode requires action in 0..3")
                act = int(action)
            else:
                model = self._load_model()
                pred, _ = model.predict(s.obs, deterministic=deterministic)
                act = int(pred)

            obs, reward, terminated, truncated, _info = s.env.step(act)
            s.obs = np.asarray(obs, dtype=np.float32)
            s.last_action = act
            s.last_reward = float(reward)
            s.episode_return += float(reward)
            s.steps += 1
            s.done = bool(terminated or truncated)
            s.outcome = self._outcome(s, bool(terminated), bool(truncated))
            # Hard missed: keep episode done; do not rewrite Gym reward.
            s.action_probs = self._probs(s.obs) if not s.done else s.action_probs
            return self._payload(session_id, s)

    def close(self, session_id: str) -> None:
        with self._lock:
            s = self._sessions.pop(session_id, None)
            if s is not None:
                s.env.close()


lunar_play = LunarPlayService()
