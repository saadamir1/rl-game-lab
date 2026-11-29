# 00 — Overview

**In short:** This repo trains a Snake-playing agent with reinforcement learning (PPO), then runs the frozen policy in the browser via ONNX.

## What you built

A small **RL platform** centered on Snake:

| Piece | Role |
|-------|------|
| Gymnasium env | Snake rules, observation, reward |
| Stable-Baselines3 | Train with PPO (also tried DQN / A2C) |
| PyTorch | Neural-net math under SB3 |
| Config YAMLs | Experiment settings |
| Eval scripts | Held-out apples, death mix, vs greedy |
| ONNX + GitHub Pages | Public demo (no Python for visitors) |
| FastAPI (local) | Predict / explain APIs on your machine only |

Portfolio repo: [saadamir1/rl-game-lab](https://github.com/saadamir1/rl-game-lab).  
Live demo: [Pages](https://saadamir1.github.io/rl-game-lab/).

## Pipeline

```mermaid
flowchart LR
  A[SnakeEnv<br/>obs + reward] --> B[SB3 PPO train<br/>1M steps]
  B --> C[agent_best.zip<br/>weights]
  C --> D[ONNX export]
  D --> E[Browser demo<br/>onnxruntime-web]
  C --> F[Held-out eval<br/>seed 50000+]
```

## Headline results (verified)

Free-space PPO, grid 10, **1M** steps, **3** training seeds `(7, 42, 123)`, held-out eval seed base `50000`:

| Agent | Mean apples |
|-------|-------------|
| Random (short study) | ~0.1–0.4 |
| Greedy heuristic | **17.7** |
| Old vector obs PPO 1M | **20.9 ± 0.75** |
| **Free-space PPO 1M** | **30.0 ± 0.73** |

Sources: [`docs/phase6/multi_seed_freespace_long.md`](../phase6/multi_seed_freespace_long.md), README.

## Stack in one line

**Gymnasium** (games) → **Stable-Baselines3** (PPO) → **PyTorch** (MLP weights) → **ONNX** (browser).

Model vs weights vs algorithm: see [`02-how-training-works.md`](02-how-training-works.md).

## Read next

1. [`01-rl-basics.md`](01-rl-basics.md)  
2. [`02-how-training-works.md`](02-how-training-works.md)  
3. [`03-project-design.md`](03-project-design.md)  
4. Later: [`07-imitation-vs-rl.md`](07-imitation-vs-rl.md) · [`phase7/REPORT.md`](../phase7/REPORT.md)

Also: compact cheatsheet [`docs/HOW_IT_WORKS.md`](../HOW_IT_WORKS.md).
