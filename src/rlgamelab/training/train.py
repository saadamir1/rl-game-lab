"""
Train an RL agent from a YAML config (PPO / DQN / A2C).

Usage:
  python -m rlgamelab.training.train --config configs/ppo_snake_quick.yaml
  python -m rlgamelab.training.train --config configs/dqn_snake_quick.yaml
"""

from __future__ import annotations

import argparse
import logging
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import gymnasium as gym
from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
    VecEnv,
    VecNormalize,
    VecTransposeImage,
)

from rlgamelab.envs import register_envs
from rlgamelab.envs.lunar_wrappers import LunarRobustWrapper
from rlgamelab.training.callbacks import EvalMetricsBridge
from rlgamelab.training.policies import SmallCNN
from rlgamelab.training.tracking import Tracker
from rlgamelab.utils.config import deep_merge, load_yaml, save_yaml
from rlgamelab.utils.device import DeviceChoice, resolve_device
from rlgamelab.utils.logging_setup import setup_logging

# Keys passed to gym.make for Farama LunarLander / similar.
_LUNAR_MAKE_KEYS = ("enable_wind", "wind_power", "turbulence_power", "continuous", "gravity")
_LAB_MAKE_KEYS = ("grid_size", "max_steps", "size", "reward_mode", "obs_mode")

logger = logging.getLogger(__name__)

_ALGOS: dict[str, Any] = {"PPO": PPO, "DQN": DQN, "A2C": A2C}
try:
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
    from sb3_contrib.common.wrappers import ActionMasker

    _ALGOS["MASKABLEPPO"] = MaskablePPO
    _HAS_MASKABLE = True
except ImportError:  # pragma: no cover
    MaskablePPO = None  # type: ignore[misc, assignment]
    MaskableEvalCallback = None  # type: ignore[misc, assignment]
    ActionMasker = None  # type: ignore[misc, assignment]
    _HAS_MASKABLE = False


def _snake_action_mask_fn(env: gym.Env) -> Any:
    # gym.make unwrap: ActionMasker calls on the wrapped env
    base = env
    while hasattr(base, "env"):
        if hasattr(base, "action_masks"):
            break
        base = base.env  # type: ignore[attr-defined]
    if hasattr(base, "unwrapped") and hasattr(base.unwrapped, "action_masks"):
        return base.unwrapped.action_masks()
    if hasattr(base, "action_masks"):
        return base.action_masks()  # type: ignore[no-any-return]
    raise RuntimeError("Env does not expose action_masks()")


def _split_make_and_wrap(
    env_id: str, env_cfg: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Separate gym.make kwargs from lab wrapper options."""
    make_kwargs: dict[str, Any] = {}
    wrap_kwargs: dict[str, Any] = {}
    for key in _LAB_MAKE_KEYS + _LUNAR_MAKE_KEYS:
        if key in env_cfg:
            make_kwargs[key] = env_cfg[key]
    for key in ("domain_random", "tight_pad", "wind_low", "wind_high", "turb_low", "turb_high"):
        if key in env_cfg:
            wrap_kwargs[key] = env_cfg[key]
    # Robust lunar training defaults when domain_random is on.
    if env_id.startswith("LunarLander") and wrap_kwargs.get("domain_random"):
        make_kwargs.setdefault("enable_wind", True)
        make_kwargs.setdefault("wind_power", 15.0)
        make_kwargs.setdefault("turbulence_power", 1.5)
    return make_kwargs, wrap_kwargs


def make_env_fn(
    env_id: str,
    env_kwargs: dict[str, Any],
    seed: int,
    rank: int,
    use_action_mask: bool = False,
    wrap_kwargs: dict[str, Any] | None = None,
) -> Callable[[], gym.Env]:
    wrap_kwargs = wrap_kwargs or {}

    def _thunk() -> gym.Env:
        register_envs()
        env = gym.make(env_id, **env_kwargs)
        if env_id.startswith("LunarLander") and (
            wrap_kwargs.get("domain_random") or wrap_kwargs.get("tight_pad") is not None
        ):
            env = LunarRobustWrapper(
                env,
                wind_low=float(wrap_kwargs.get("wind_low", 0.0)),
                wind_high=float(wrap_kwargs.get("wind_high", 18.0)),
                turb_low=float(wrap_kwargs.get("turb_low", 0.0)),
                turb_high=float(wrap_kwargs.get("turb_high", 1.8)),
                tight_pad=float(wrap_kwargs.get("tight_pad", 0.10)),
                force_wind=bool(wrap_kwargs.get("domain_random", True)),
            )
        if use_action_mask:
            if not _HAS_MASKABLE or ActionMasker is None:
                raise RuntimeError("MaskablePPO requires sb3-contrib (pip install sb3-contrib)")
            env = ActionMasker(env, _snake_action_mask_fn)
        env = Monitor(env)
        env.reset(seed=seed + rank)
        return env

    return _thunk


def build_vec_env(
    env_id: str,
    env_kwargs: dict[str, Any],
    seed: int,
    n_envs: int,
    kind: str,
    image_obs: bool,
    use_action_mask: bool = False,
    wrap_kwargs: dict[str, Any] | None = None,
) -> VecEnv:
    fns = [
        make_env_fn(
            env_id,
            env_kwargs,
            seed,
            i,
            use_action_mask=use_action_mask,
            wrap_kwargs=wrap_kwargs,
        )
        for i in range(n_envs)
    ]
    if kind == "subproc" and n_envs > 1:
        venv: VecEnv = SubprocVecEnv(fns)
    else:
        venv = DummyVecEnv(fns)
    if image_obs:
        venv = VecTransposeImage(venv)
    return venv


def _algo_kwargs(
    name: str, section: dict[str, Any], device: str, seed: int, tb: str
) -> dict[str, Any]:
    common = {
        "verbose": 1,
        "seed": seed,
        "device": device,
        "tensorboard_log": tb,
    }
    if name in ("PPO", "MASKABLEPPO"):
        out = {
            **common,
            "learning_rate": float(section.get("learning_rate", 3e-4)),
            "n_steps": int(section.get("n_steps", 2048)),
            "batch_size": int(section.get("batch_size", 64)),
            "gamma": float(section.get("gamma", 0.99)),
        }
        if "ent_coef" in section:
            out["ent_coef"] = float(section["ent_coef"])
        return out
    if name == "A2C":
        return {
            **common,
            "learning_rate": float(section.get("learning_rate", 7e-4)),
            "n_steps": int(section.get("n_steps", 5)),
            "gamma": float(section.get("gamma", 0.99)),
        }
    # DQN
    return {
        **common,
        "learning_rate": float(section.get("learning_rate", 1e-4)),
        "buffer_size": int(section.get("buffer_size", 50_000)),
        "learning_starts": int(section.get("learning_starts", 1_000)),
        "batch_size": int(section.get("batch_size", 32)),
        "gamma": float(section.get("gamma", 0.99)),
        "target_update_interval": int(section.get("target_update_interval", 500)),
        "exploration_fraction": float(section.get("exploration_fraction", 0.2)),
        "exploration_final_eps": float(section.get("exploration_final_eps", 0.05)),
    }


def train(cfg: dict[str, Any], overrides: dict[str, Any]) -> Path:
    merged = deep_merge(cfg, {k: v for k, v in overrides.items() if v is not None})
    env_cfg = merged.get("env", {}) if isinstance(merged.get("env"), dict) else {}
    log_cfg = merged.get("logging", {}) if isinstance(merged.get("logging"), dict) else {}
    track_cfg = merged.get("tracking", {}) if isinstance(merged.get("tracking"), dict) else {}

    algo_name = str(merged.get("algorithm", "PPO")).upper()
    if algo_name not in _ALGOS:
        raise ValueError(f"algorithm must be one of {list(_ALGOS)} , got {algo_name}")
    if algo_name == "MASKABLEPPO" and not _HAS_MASKABLE:
        raise RuntimeError("Install sb3-contrib for MaskablePPO")
    algo_cls = _ALGOS[algo_name]
    # YAML key: ppo / maskableppo / dqn / a2c
    section_key = "ppo" if algo_name == "MASKABLEPPO" else algo_name.lower()
    algo_section = merged.get(section_key, {})
    if not isinstance(algo_section, dict):
        algo_section = {}
    # Allow nested maskableppo: block too
    if algo_name == "MASKABLEPPO" and isinstance(merged.get("maskableppo"), dict):
        algo_section = {**algo_section, **merged["maskableppo"]}

    seed = int(merged.get("seed", 42))
    device_pref: DeviceChoice = merged.get("device", "auto")  # type: ignore[assignment]
    device = resolve_device(device_pref)

    env_id = str(env_cfg.get("id", "Snake-v0"))
    env_kwargs, wrap_kwargs = _split_make_and_wrap(env_id, env_cfg)

    image_obs = str(env_kwargs.get("obs_mode", "vector")) == "grid"
    use_action_mask = algo_name == "MASKABLEPPO"
    policy = str(merged.get("policy", "CnnPolicy" if image_obs else "MlpPolicy"))
    use_vec_norm = bool(merged.get("vec_normalize", False))

    total_timesteps = int(merged.get("total_timesteps", 100_000))
    experiment = str(merged.get("experiment_name", f"{algo_name.lower()}_run"))
    n_envs = int(merged.get("n_envs", 1))
    if algo_name == "DQN":
        n_envs = 1  # DQN is off-policy; keep single env for simplicity
    vec_kind = str(merged.get("vec_env", "dummy")).lower()

    models_dir = Path("models") / experiment
    tb_dir = Path(log_cfg.get("tensorboard_log", "logs/tb")) / experiment
    models_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)

    saved_cfg = {**merged, "resolved_device": device, "resolved_policy": policy}
    save_yaml(saved_cfg, models_dir / "config_resolved.yaml")

    tracker = Tracker(
        enabled=bool(track_cfg.get("mlflow", False)),
        experiment_name=experiment,
        tracking_uri=track_cfg.get("mlflow_uri"),
    )
    tracker.log_params(
        {
            "env_id": env_id,
            "seed": seed,
            "device": device,
            "total_timesteps": total_timesteps,
            "n_envs": n_envs,
            "algorithm": algo_name,
            "policy": policy,
            "obs_mode": env_kwargs.get("obs_mode", "vector"),
            "reward_mode": env_kwargs.get("reward_mode", "sparse"),
            "vec_normalize": use_vec_norm,
            "domain_random": bool(wrap_kwargs.get("domain_random", False)),
        }
    )

    train_env = build_vec_env(
        env_id,
        env_kwargs,
        seed,
        n_envs,
        vec_kind,
        image_obs,
        use_action_mask=use_action_mask,
        wrap_kwargs=wrap_kwargs,
    )
    eval_env = build_vec_env(
        env_id,
        env_kwargs,
        seed + 10_000,
        1,
        "dummy",
        image_obs,
        use_action_mask=use_action_mask,
        wrap_kwargs=wrap_kwargs,
    )
    resume_raw = merged.get("resume")
    resume_path = Path(str(resume_raw)) if resume_raw else None
    vec_src_raw = merged.get("vecnormalize_path")
    vec_src = Path(str(vec_src_raw)) if vec_src_raw else None
    reset_num_timesteps = bool(merged.get("reset_num_timesteps", True))

    if use_vec_norm:
        # SB3 tip: normalize obs (+ reward on train only). Critical for PPO on physics envs.
        # Fine-tune: load prior running stats — do not reset obs_rms (industry continue-train).
        if resume_path and vec_src and vec_src.exists():
            train_env = VecNormalize.load(str(vec_src), train_env)
            train_env.training = True
            train_env.norm_obs = True
            train_env.norm_reward = True
            train_env.clip_obs = 10.0
            eval_env = VecNormalize.load(str(vec_src), eval_env)
            eval_env.training = False
            eval_env.norm_reward = False
            eval_env.norm_obs = True
            eval_env.clip_obs = 10.0
            eval_env.obs_rms = train_env.obs_rms
            logger.info("Loaded VecNormalize from %s", vec_src)
        else:
            train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)
            eval_env = VecNormalize(
                eval_env, norm_obs=True, norm_reward=False, training=False, clip_obs=10.0
            )
            eval_env.obs_rms = train_env.obs_rms

    kwargs_section = algo_section
    kwargs = _algo_kwargs(algo_name, kwargs_section, device, seed, str(tb_dir))
    if image_obs and "Cnn" in policy:
        # NatureCNN kernels don't fit 8x8 boards — use SmallCNN
        kwargs["policy_kwargs"] = {
            "features_extractor_class": SmallCNN,
            "features_extractor_kwargs": {"features_dim": 64},
        }

    if resume_path and resume_path.exists():
        # Continue-training: load weights + attach env; apply FT hyperparams from YAML.
        model = algo_cls.load(str(resume_path), env=train_env, device=device)
        if "learning_rate" in kwargs_section:
            model.learning_rate = float(kwargs_section["learning_rate"])
        if "ent_coef" in kwargs_section and hasattr(model, "ent_coef"):
            model.ent_coef = float(kwargs_section["ent_coef"])
        logger.info("Resumed policy from %s (reset_num_timesteps=%s)", resume_path, reset_num_timesteps)
    else:
        if resume_path:
            logger.warning("resume path missing (%s) — training from scratch", resume_path)
        model = algo_cls(policy, train_env, **kwargs)

    ckpt_steps = int(merged.get("checkpoint_freq_steps") or max(5_000, total_timesteps // 5))
    eval_steps = int(merged.get("eval_freq_steps") or max(2_500, total_timesteps // 10))
    n_eval_eps = int(merged.get("n_eval_episodes") or 5)
    checkpoint_cb = CheckpointCallback(
        save_freq=max(1, ckpt_steps // max(1, n_envs)),
        save_path=str(models_dir / "checkpoints"),
        name_prefix="agent",
    )
    eval_cb_cls = MaskableEvalCallback if use_action_mask and MaskableEvalCallback else EvalCallback
    eval_cb = eval_cb_cls(
        eval_env,
        best_model_save_path=str(models_dir / "best"),
        log_path=str(models_dir / "eval"),
        eval_freq=max(1, eval_steps // max(1, n_envs)),
        n_eval_episodes=n_eval_eps,
        deterministic=True,
    )
    bridge = EvalMetricsBridge(tracker)

    logger.info(
        "Training start experiment=%s algo=%s env=%s timesteps=%s device=%s n_envs=%s policy=%s resume=%s",
        experiment,
        algo_name,
        env_id,
        total_timesteps,
        device,
        n_envs,
        policy,
        bool(resume_path and resume_path.exists()),
    )
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=[checkpoint_cb, eval_cb, bridge],
            reset_num_timesteps=reset_num_timesteps,
        )
    finally:
        final_path = models_dir / "agent_final.zip"
        model.save(str(final_path))
        if env_id.startswith("Snake") and algo_name == "PPO":
            shutil.copy2(final_path, models_dir / "ppo_snake_final.zip")
        if use_vec_norm and isinstance(train_env, VecNormalize):
            train_env.save(str(models_dir / "vecnormalize.pkl"))
            logger.info("Saved VecNormalize stats → %s", models_dir / "vecnormalize.pkl")
        logger.info("Training end — saved %s", final_path.resolve())

        best = models_dir / "best" / "best_model.zip"
        if best.exists():
            shutil.copy2(best, models_dir / "agent_best.zip")
            if env_id.startswith("Snake") and algo_name == "PPO":
                shutil.copy2(best, models_dir / "ppo_snake_best.zip")
            tracker.log_artifact(best)

        tracker.log_artifact(models_dir / "config_resolved.yaml")
        tracker.close()
        train_env.close()
        eval_env.close()

    return models_dir / "agent_final.zip"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO/DQN/A2C from YAML config")
    parser.add_argument("--config", type=Path, default=Path("configs/ppo_snake.yaml"))
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    parser.add_argument("--n-envs", type=int, default=None)
    parser.add_argument("--mlflow", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(args.log_level)
    cfg = load_yaml(args.config if args.config.exists() else None)
    overrides: dict[str, Any] = {
        "total_timesteps": args.timesteps,
        "seed": args.seed,
        "device": args.device,
        "n_envs": args.n_envs,
    }
    if args.mlflow:
        overrides["tracking"] = {"mlflow": True}
    train(cfg, overrides)


if __name__ == "__main__":
    main()
