"""
Controlled self-trapping A/B (one change at a time).

Variants vs matched-budget baseline (default 200k × 3 seeds, held-out n=50):
  1. vector_fs   — flood-fill free space + tail distance
  2. vector_body — directional body distances
  3. maskable    — MaskablePPO (block instant-death actions)
  4. anti_trap   — trap penalty reward
  5. high_gamma  — gamma 0.995

Usage:
  python scripts/anti_trap_study.py
  python scripts/anti_trap_study.py --timesteps 200000 --seeds 7 42 123
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

import yaml

from rlgamelab.evaluation.behavior_metrics import analyze_policy
from rlgamelab.evaluation.death_heatmap import run_heatmap
from rlgamelab.training.train import train
from rlgamelab.utils.logging_setup import setup_logging

ROOT = Path(__file__).resolve().parents[1]


def _base_cfg(timesteps: int) -> dict[str, Any]:
    return {
        "seed": 42,
        "device": "cpu",
        "algorithm": "PPO",
        "total_timesteps": timesteps,
        "n_envs": 8,
        "vec_env": "dummy",
        "policy": "MlpPolicy",
        "env": {
            "id": "Snake-v0",
            "grid_size": 10,
            "max_steps": 300,
            "reward_mode": "sparse",
            "obs_mode": "vector",
        },
        "ppo": {
            "learning_rate": 0.0005,
            "n_steps": 1024,
            "batch_size": 64,
            "gamma": 0.979,
        },
        "tracking": {"mlflow": False},
        "logging": {"level": "WARNING", "tensorboard_log": "logs/tb"},
    }


VARIANTS: list[dict[str, Any]] = [
    {"id": "baseline", "desc": "matched-budget PPO (vector sparse)"},
    {
        "id": "freespace",
        "desc": "obs vector_fs (flood fill + tail dist)",
        "env": {"obs_mode": "vector_fs"},
    },
    {
        "id": "bodydist",
        "desc": "obs vector_body (directional body distance)",
        "env": {"obs_mode": "vector_body"},
    },
    {
        "id": "maskable",
        "desc": "MaskablePPO action masking",
        "algorithm": "MaskablePPO",
    },
    {
        "id": "antitrap",
        "desc": "anti_trap reward penalty",
        "env": {"reward_mode": "anti_trap"},
    },
    {
        "id": "high_gamma",
        "desc": "gamma 0.995",
        "ppo": {"gamma": 0.995},
    },
]


def _merge_variant(base: dict[str, Any], variant: dict[str, Any], seed: int) -> dict[str, Any]:
    cfg = json.loads(json.dumps(base))  # deep copy via JSON
    cfg["experiment_name"] = f"antitrap_{variant['id']}_s{seed}"
    cfg["seed"] = seed
    if "algorithm" in variant:
        cfg["algorithm"] = variant["algorithm"]
    if "env" in variant:
        cfg["env"].update(variant["env"])
    if "ppo" in variant:
        cfg["ppo"].update(variant["ppo"])
    return cfg


def _best_model(exp_dir: Path) -> Path:
    for name in ("agent_best.zip", "agent_final.zip"):
        p = exp_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(exp_dir)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--timesteps", type=int, default=200_000)
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 123])
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--eval-seed", type=int, default=50_000)
    p.add_argument("--only", nargs="*", default=None, help="Run subset of variant ids")
    p.add_argument("--skip-train", action="store_true", help="Eval only; fail if model missing")
    p.add_argument("--force-train", action="store_true", help="Retrain even if zip exists")
    p.add_argument("--out", type=Path, default=Path("docs/phase6/anti_trap_study.json"))
    args = p.parse_args()
    setup_logging("INFO")

    variants = VARIANTS
    if args.only:
        allow = set(args.only)
        variants = [v for v in VARIANTS if v["id"] in allow]

    base = _base_cfg(args.timesteps)
    summary_rows: list[dict[str, Any]] = []

    for variant in variants:
        seed_rows: list[dict[str, Any]] = []
        for seed in args.seeds:
            cfg = _merge_variant(base, variant, seed)
            exp = Path("models") / cfg["experiment_name"]
            model_path = exp / "agent_best.zip"
            if not model_path.exists():
                model_path = exp / "agent_final.zip"
            already = model_path.exists()
            if args.skip_train and not already:
                raise FileNotFoundError(f"Missing model for {cfg['experiment_name']}")
            if already and not args.force_train:
                print(f"reuse {model_path}", flush=True)
            else:
                # Persist config for audit
                exp.mkdir(parents=True, exist_ok=True)
                (exp / "study_variant.yaml").write_text(
                    yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
                )
                train(cfg, {})
            model_path = _best_model(exp)
            obs_mode = str(cfg["env"]["obs_mode"])
            reward_mode = str(cfg["env"]["reward_mode"])
            metrics = analyze_policy(
                model_path,
                episodes=args.episodes,
                grid_size=10,
                max_steps=300,
                seed=args.eval_seed,
                reward_mode="sparse",  # fair apple compare; train reward may differ
                obs_mode=obs_mode,
                label=f"{variant['id']}_s{seed}",
            )
            # For anti_trap train, also note train reward; eval still sparse
            metrics["train_reward_mode"] = reward_mode
            metrics["seed"] = seed
            metrics["variant"] = variant["id"]
            seed_rows.append(metrics)
            print(json.dumps(metrics), flush=True)

        means = [r["mean_score"] for r in seed_rows]
        body_pcts = [r["death_body_pct"] for r in seed_rows]
        row = {
            "variant": variant["id"],
            "desc": variant["desc"],
            "timesteps": args.timesteps,
            "seeds": args.seeds,
            "mean_apples": statistics.mean(means),
            "stdev_apples": statistics.stdev(means) if len(means) > 1 else 0.0,
            "mean_body_death_pct": statistics.mean(body_pcts),
            "mean_steps": statistics.mean(r["mean_steps"] for r in seed_rows),
            "seed_rows": seed_rows,
        }
        summary_rows.append(row)
        print(
            f"== {variant['id']}: apples {row['mean_apples']:.2f}±{row['stdev_apples']:.2f} "
            f"body_death% {row['mean_body_death_pct']:.0f}",
            flush=True,
        )

    # Death heatmaps: baseline seed 42 vs best variant by mean apples
    heat: dict[str, Any] = {}
    try:
        base_model = _best_model(Path("models/antitrap_baseline_s42"))
        heat["baseline"] = run_heatmap(
            base_model, episodes=100, grid_size=10, max_steps=300, seed=60_000, obs_mode="vector"
        )
    except Exception as exc:  # noqa: BLE001
        heat["baseline_error"] = str(exc)

    best = max(summary_rows, key=lambda r: r["mean_apples"]) if summary_rows else None
    if best is not None:
        try:
            bm = _best_model(Path(f"models/antitrap_{best['variant']}_s42"))
            obs = "vector"
            for v in variants:
                if v["id"] == best["variant"] and "env" in v and "obs_mode" in v["env"]:
                    obs = v["env"]["obs_mode"]
            heat["best"] = run_heatmap(
                bm,
                episodes=100,
                grid_size=10,
                max_steps=300,
                seed=60_000,
                obs_mode=obs,
                out_png=ROOT / "assets" / f"death_heatmap_{best['variant']}.png",
                out_json=ROOT / "docs" / "phase6" / f"death_heatmap_{best['variant']}.json",
            )
            heat["best_variant"] = best["variant"]
        except Exception as exc:  # noqa: BLE001
            heat["best_error"] = str(exc)

    payload = {
        "protocol": {
            "timesteps": args.timesteps,
            "seeds": args.seeds,
            "eval_episodes": args.episodes,
            "eval_seed": args.eval_seed,
            "note": "Eval apples under sparse reward for fair compare",
        },
        "rows": summary_rows,
        "heatmaps": heat,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = args.out.with_suffix(".md")
    lines = [
        "# Anti-trap study (self-collision)",
        "",
        (
            f"Matched budget: **{args.timesteps:,}** steps × seeds `{args.seeds}`, "
            f"held-out n={args.episodes}."
        ),
        "",
        "| Variant | Mean apples ± stdev | Body death % | Mean steps | Keep? |",
        "|---------|---------------------|--------------|------------|-------|",
    ]
    base_apples = next((r["mean_apples"] for r in summary_rows if r["variant"] == "baseline"), None)
    for r in summary_rows:
        keep = ""
        if base_apples is not None and r["variant"] != "baseline":
            keep = "yes" if r["mean_apples"] > base_apples + 0.5 else "no"
        elif r["variant"] == "baseline":
            keep = "—"
        lines.append(
            f"| `{r['variant']}` | {r['mean_apples']:.2f} ± {r['stdev_apples']:.2f} | "
            f"{r['mean_body_death_pct']:.0f} | {r['mean_steps']:.1f} | {keep} |"
        )
    lines += ["", f"Raw JSON: `{args.out.as_posix()}`", ""]
    md.write_text("\n".join(lines), encoding="utf-8")
    print("Wrote", args.out, "and", md)


if __name__ == "__main__":
    main()
