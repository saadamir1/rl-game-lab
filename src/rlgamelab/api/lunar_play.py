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
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rlgamelab.envs.lunar_wrappers import LunarRobustWrapper

ROOT = Path(__file__).resolve().parents[3]
# Prefer hard (domain-rand) checkpoint when present.
HARD_MODEL = ROOT / "models" / "ppo_lunar_hard" / "agent_best.zip"
HARD_VEC = ROOT / "models" / "ppo_lunar_hard" / "vecnormalize.pkl"
EASY_MODEL = ROOT / "models" / "ppo_lunar" / "agent_best.zip"
ACTION_NAMES = ("noop", "left", "main", "right")
Outcome = Literal["flying", "settling", "landed", "missed", "crashed", "timeout"]
Difficulty = Literal["standard", "hard"]

PAD_X1, PAD_X2 = -0.20, 0.20
HARD_PAD_HALF = 0.10
# Gym only ends a soft land when Box2D sleeps. Thruster chatter keeps it awake → timeout.
# After this many still frames on the pad, we declare touchdown for the live demo.
SETTLE_FRAMES = 18
# Obs y=0 ⇒ lander center at helipad_y + LEG_DOWN/SCALE (feet on deck). LEG_DOWN=18, SCALE=30.
FOOT_OBS = 0.09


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
    settle_streak: int = 0
    action_probs: list[float] = field(default_factory=lambda: [0.25] * 4)


class LunarPlayService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, LunarSession] = {}
        self._models: dict[str, PPO] = {}
        self._vec_norm: VecNormalize | None = None

    def _resolve_model_path(self, difficulty: Difficulty) -> Path:
        if difficulty == "hard" and HARD_MODEL.exists():
            return HARD_MODEL
        if EASY_MODEL.exists():
            return EASY_MODEL
        if HARD_MODEL.exists():
            return HARD_MODEL
        raise FileNotFoundError(
            "No Lunar model found. Train configs/ppo_lunar.yaml or ppo_lunar_hard.yaml"
        )

    def available(self) -> bool:
        return HARD_MODEL.exists() or EASY_MODEL.exists()

    def model_path(self, difficulty: Difficulty = "hard") -> str:
        try:
            return str(self._resolve_model_path(difficulty)).replace("\\", "/")
        except FileNotFoundError:
            return str(HARD_MODEL).replace("\\", "/")

    def _load_model(self, difficulty: Difficulty) -> PPO:
        path = self._resolve_model_path(difficulty)
        key = str(path)
        if key not in self._models:
            self._models[key] = PPO.load(str(path), device="cpu")
            if path.parent.name == "ppo_lunar_hard" and HARD_VEC.exists():
                # Stats for obs normalization at inference (match train-time VecNormalize).
                dummy = DummyVecEnv([lambda: gym.make("LunarLander-v3", enable_wind=True)])
                self._vec_norm = VecNormalize.load(str(HARD_VEC), dummy)
                self._vec_norm.training = False
                self._vec_norm.norm_reward = False
        return self._models[key]

    def _normalize_obs(self, obs: np.ndarray, difficulty: Difficulty) -> np.ndarray:
        if difficulty == "hard" and self._vec_norm is not None:
            return self._vec_norm.normalize_obs(obs.reshape(1, -1)).astype(np.float32).reshape(-1)
        return obs

    def _probs(self, obs: np.ndarray, difficulty: Difficulty) -> list[float]:
        model = self._load_model(difficulty)
        import torch as th

        obs_n = self._normalize_obs(obs, difficulty)
        obs_t = th.as_tensor(obs_n.reshape(1, -1), dtype=th.float32, device="cpu")
        with th.no_grad():
            dist = model.policy.get_distribution(obs_t)
            probs = dist.distribution.probs.squeeze(0).cpu().numpy()
        return [float(x) for x in probs.tolist()]

    def _make_env(self, difficulty: Difficulty) -> gym.Env:
        if difficulty == "hard":
            env = gym.make(
                "LunarLander-v3",
                enable_wind=True,
                wind_power=15.0,
                turbulence_power=1.5,
            )
            return LunarRobustWrapper(
                env,
                wind_low=8.0,
                wind_high=18.0,
                turb_low=0.8,
                turb_high=1.8,
                tight_pad=HARD_PAD_HALF,
                force_wind=True,
            )
        return gym.make("LunarLander-v3")

    @staticmethod
    def _read_obs(env: gym.Env) -> np.ndarray:
        """Build the standard 8-dim Lunar obs from the live Box2D bodies."""
        from gymnasium.envs.box2d.lunar_lander import FPS, LEG_DOWN, SCALE, VIEWPORT_H, VIEWPORT_W

        u = env.unwrapped
        pos = u.lander.position
        vel = u.lander.linearVelocity
        w = VIEWPORT_W / SCALE
        h = VIEWPORT_H / SCALE
        state = [
            (pos.x - w / 2) / (w / 2),
            (pos.y - (u.helipad_y + LEG_DOWN / SCALE)) / (h / 2),
            vel.x * (w / 2) / FPS,
            vel.y * (h / 2) / FPS,
            u.lander.angle,
            20.0 * u.lander.angularVelocity / FPS,
            1.0 if u.legs[0].ground_contact else 0.0,
            1.0 if u.legs[1].ground_contact else 0.0,
        ]
        return np.asarray(state, dtype=np.float32)

    def _place_craft(
        self,
        env: gym.Env,
        start_x: float,
        start_y: float,
        start_angle: float = 0.0,
    ) -> np.ndarray:
        """Teleport lander + legs to obs-space pose (custom drop stress test)."""
        from gymnasium.envs.box2d.lunar_lander import (
            LEG_AWAY,
            LEG_DOWN,
            SCALE,
            VIEWPORT_H,
            VIEWPORT_W,
        )

        u = env.unwrapped
        w = VIEWPORT_W / SCALE
        h = VIEWPORT_H / SCALE
        wx = w / 2 + float(start_x) * (w / 2)
        wy = (u.helipad_y + LEG_DOWN / SCALE) + float(start_y) * (h / 2)
        ang = float(start_angle)

        u.lander.position = (wx, wy)
        u.lander.angle = ang
        u.lander.linearVelocity = (0.0, 0.0)
        u.lander.angularVelocity = 0.0
        u.lander.awake = True

        # Keep revolute joints happy — move each leg with the hull.
        for i, leg in zip((-1, +1), u.legs, strict=False):
            lx = wx - i * (LEG_AWAY / SCALE)
            ly = wy
            leg.position = (lx, ly)
            leg.angle = i * 0.05
            leg.linearVelocity = (0.0, 0.0)
            leg.angularVelocity = 0.0
            leg.awake = True
            leg.ground_contact = False

        return self._read_obs(env)

    def _calm_lateral_spawn(self, env: gym.Env) -> np.ndarray:
        """Manual practice: remove Gym's random sideways kick; keep downward fall."""
        u = env.unwrapped
        lander = u.lander
        lander.angle = 0.0
        lander.angularVelocity = 0.0
        vy = float(lander.linearVelocity[1])
        lander.linearVelocity = (0.0, vy)
        lander.awake = True
        # Nudge legs under a level hull so joints don't yank sideways on frame 1.
        from gymnasium.envs.box2d.lunar_lander import LEG_AWAY, SCALE

        wx, wy = float(lander.position[0]), float(lander.position[1])
        for i, leg in zip((-1, +1), u.legs, strict=False):
            leg.position = (wx - i * (LEG_AWAY / SCALE), wy)
            leg.angle = i * 0.05
            leg.linearVelocity = (0.0, vy)
            leg.angularVelocity = 0.0
            leg.awake = True
            leg.ground_contact = False
        return self._read_obs(env)

    @staticmethod
    def _is_resting(obs: np.ndarray) -> bool:
        """Low motion + on/near pad — safe to call the landing done for the UI."""
        y = float(obs[1])
        vx, vy = float(obs[2]), float(obs[3])
        ang, ang_v = float(obs[4]), float(obs[5])
        legs = bool(obs[6] > 0.5 and obs[7] > 0.5)
        near_deck = y < 0.06
        still = abs(vx) < 0.10 and abs(vy) < 0.10 and abs(ang) < 0.35 and abs(ang_v) < 0.20
        return still and (legs or near_deck)

    def _final_land_outcome(self, s: LunarSession) -> Outcome:
        """TOUCHDOWN = pad + upright + both feet. Hull kiss must not override a clean pad rest."""
        u = s.env.unwrapped
        x = float(s.obs[0])
        ang = float(s.obs[4])
        both_legs = bool(s.obs[6] > 0.5 and s.obs[7] > 0.5)
        pad_half = HARD_PAD_HALF if s.difficulty == "hard" else abs(PAD_X1)
        on_pad = abs(x) <= pad_half
        upright = abs(ang) <= 0.4
        if on_pad and both_legs and upright:
            return "landed"
        if bool(getattr(u, "game_over", False)):
            return "crashed"
        if not on_pad:
            return "missed"
        if not upright:
            return "crashed"
        return "missed"

    def _outcome(self, s: LunarSession, terminated: bool, truncated: bool) -> Outcome:
        u = s.env.unwrapped
        legs = getattr(u, "legs", None)
        both_legs = bool(legs is not None and legs[0].ground_contact and legs[1].ground_contact)
        awake = bool(getattr(getattr(u, "lander", None), "awake", True))

        if truncated and not terminated:
            return "timeout"
        if not (terminated or truncated):
            if both_legs and awake:
                return "settling"
            if self._is_resting(s.obs):
                return "settling"
            return "flying"

        return self._final_land_outcome(s)

    def _payload(self, session_id: str, s: LunarSession) -> dict[str, Any]:
        o = s.obs.astype(float).tolist()
        u = s.env.unwrapped
        lander = getattr(u, "lander", None)
        awake = bool(getattr(lander, "awake", True)) if lander is not None else True
        pad_half = HARD_PAD_HALF if s.difficulty == "hard" else abs(PAD_X1)
        hard_ready = HARD_MODEL.exists()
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
            "model_path": self.model_path(s.difficulty),
            "difficulty": s.difficulty,
            "lander_awake": awake,
            "pad_x1": -pad_half,
            "pad_x2": pad_half,
            # Helipad deck in obs space (center y=0 ⇒ feet on this plane).
            "pad_y": -FOOT_OBS,
            "hard_model_ready": hard_ready,
            "settle_streak": s.settle_streak,
            "max_episode_steps": 1000,
            "wind_power": float(getattr(u, "wind_power", 0.0) or 0.0),
            "note": (
                "Storm: randomized wind + tight pad."
                if s.difficulty == "hard"
                else "Calm: still air, standard pad."
            ),
        }

    def reset(
        self,
        seed: int | None = None,
        difficulty: Difficulty = "hard",
        start_x: float | None = None,
        start_y: float | None = None,
        start_angle: float | None = None,
        calm_spawn: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            if difficulty not in ("standard", "hard"):
                raise ValueError("difficulty must be standard or hard")
            self._load_model(difficulty)
            env = self._make_env(difficulty)
            use_seed = int(np.random.randint(0, 1_000_000)) if seed is None else int(seed)
            obs, _ = env.reset(seed=use_seed)
            obs = np.asarray(obs, dtype=np.float32)
            if start_x is not None and start_y is not None:
                obs = self._place_craft(
                    env,
                    start_x=float(start_x),
                    start_y=float(start_y),
                    start_angle=float(start_angle or 0.0),
                )
            elif calm_spawn:
                obs = self._calm_lateral_spawn(env)
            sid = uuid.uuid4().hex[:12]
            if len(self._sessions) >= 8:
                oldest = next(iter(self._sessions))
                old = self._sessions.pop(oldest)
                old.env.close()
            sess = LunarSession(
                env=env,
                obs=obs,
                difficulty=difficulty,
                seed=use_seed,
                action_probs=self._probs(obs, difficulty),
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

            resting_now = self._is_resting(s.obs)

            if mode == "human":
                if action is None or not (0 <= int(action) <= 3):
                    raise ValueError("human mode requires action in 0..3")
                act = int(action)
            elif resting_now:
                # Cut thrusters so Box2D can sleep — stops endless RCS chatter on the pad.
                act = 0
            else:
                model = self._load_model(s.difficulty)
                obs_n = self._normalize_obs(s.obs, s.difficulty)
                pred, _ = model.predict(obs_n, deterministic=deterministic)
                act = int(pred)

            obs, reward, terminated, truncated, _info = s.env.step(act)
            s.obs = np.asarray(obs, dtype=np.float32)
            s.last_action = act
            s.last_reward = float(reward)
            s.episode_return += float(reward)
            s.steps += 1

            if self._is_resting(s.obs):
                s.settle_streak += 1
            else:
                s.settle_streak = 0

            # Soft touchdown for the live UI (don't wait for Fuel-clock timeout).
            if not (terminated or truncated) and s.settle_streak >= SETTLE_FRAMES:
                terminated = True
                s.outcome = self._final_land_outcome(s)
                s.done = True
                # Quiet the body so Gym agrees on the next interaction.
                lander = getattr(s.env.unwrapped, "lander", None)
                if lander is not None:
                    lander.awake = False
            else:
                s.done = bool(terminated or truncated)
                s.outcome = self._outcome(s, bool(terminated), bool(truncated))

            s.action_probs = self._probs(s.obs, s.difficulty) if not s.done else s.action_probs
            return self._payload(session_id, s)

    def close(self, session_id: str) -> None:
        with self._lock:
            s = self._sessions.pop(session_id, None)
            if s is not None:
                s.env.close()


lunar_play = LunarPlayService()
