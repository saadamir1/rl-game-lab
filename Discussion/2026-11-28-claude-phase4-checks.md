# Claude Phase-4 checks (2026-11-28)

## Asks
1. Greedy (16.7) > PPO (9.6) — beat greedy before showcase.
2. Scratch DQN too high — explain before resume bullets.
3. Short CPU runs = hints only.

## Scratch DQN — explained

**Cause:** train/eval **seed overlap**, not a wrong reward.

- Train resets with `seed=0+ep` each episode.
- Phase-4 eval used `seed_base=99` → those episodes were already seen in training.
- Also: vector obs already has danger + food Δ (greedy-like features) + aggressive per-step DQN updates → can reach near-greedy skill fast. SB3 DQN @20k stayed weak (~7).

| Eval | Mean apples |
|------|-------------|
| Scratch @ seeds 99 (reported 18.56) | **18.56** (contaminated) |
| Scratch held-out @50k (n=50) | **16.68** |
| Scratch held-out @123456 (n=50) | **15.98** |
| Greedy held-out @50k (n=50) | **17.66** |
| SB3 DQN held-out @50k (n=50) | **7.56** |

**Honest takeaway:** Scratch DQN ≈ greedy-ish on fair seeds; does **not** beat greedy. Do not cite 18.56 on a resume.

Fix shipped: `train_scratch_dqn` now evals at `seed+50_000`.

## Long PPO — done (beats greedy)

- Config: `configs/ppo_snake_long.yaml` — **1M** steps, Optuna-ish LR/n_steps, grid=10, CPU.
- Fair held-out seed **50_000**, **50** episodes:

| Agent | Mean apples | Max |
|-------|-------------|-----|
| Long PPO (best) | **21.7** | 34 |
| Greedy | 17.66 | 31 |

- **beats_greedy = true** (gap **+4.04**). Artifact: `docs/phase4/long_ppo_vs_greedy.json`.

## 3-seed confirmation (2026-11-28 morning)

| Seed | PPO | Greedy | Gap |
|------|-----|--------|-----|
| 7 | 20.2 | 17.66 | +2.5 |
| 42 | 21.7 | 17.66 | +4.0 |
| 123 | 20.86 | 17.66 | +3.2 |

**all_beat_greedy = true** · mean **20.9 ± 0.75**.

Resume: *“PPO agent outperformed a rule-based greedy baseline on held-out seeds (20.9±0.75 vs 17.7 apples, 3 seeds).”*

## Phase 5 ONNX
Browser demo under `web/` — see `web/README.md`.
