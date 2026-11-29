# 02 — How training works

**In short:** Play many steps → batch-update the neural net with PPO → repeat. Gamma decides how far back a later reward blames earlier moves. Seeds make runs repeatable and check luck.

## Model vs weights vs algorithm

| Thing | What it is | In this project |
|-------|------------|-----------------|
| **Model (architecture)** | Network structure | MLP: 17 → (64) → (64) → 4 actions (+ value head) |
| **Weights** | Numbers inside the net | What training changes; saved in `.zip` / ONNX |
| **Algorithm** | Rule for changing weights | **PPO** (Stable-Baselines3) |

Analogy: wiring = architecture, connection strengths = weights, teaching method = PPO.

SB3 builds an `MlpPolicy` on **PyTorch**. No custom `net_arch` in the long free-space config → SB3 defaults (two layers of 64). See [`configs/ppo_snake_freespace_long.yaml`](../../configs/ppo_snake_freespace_long.yaml).

## Play-and-update loop

1. Run **8** parallel Snake envs (`n_envs: 8`).  
2. Collect rollouts (`n_steps: 1024` per env → on the order of ~8k steps per update).  
3. PPO updates policy + value networks (clipped updates; “proximal” = don’t jump too far).  
4. Repeat until `total_timesteps` (resume path: **1_000_000**).

Entry: `python -m rlgamelab.training.train --config …`

## Gamma (discount)

A reward *n* steps later is worth about **γⁿ** of its face value. Rough horizon ≈ `1 / (1 − γ)`:

| Gamma | Looks about this far ahead |
|-------|----------------------------|
| 0.9 | ~10 moves |
| **0.979** (this project) | ~48 moves |
| 0.99 | ~100 moves |

Training looks at a recorded trajectory and works **backward** from outcomes. Blame for a death fades as you go earlier:

| Steps before death | γ = 0.9 | γ = 0.979 |
|--------------------|---------|-----------|
| 5 | 59% | 90% |
| 10 | 35% | 81% |
| 20 | 12% | 65% |
| 50 | ~1% | 35% |

**Playing** does not simulate futures. High gamma only teaches the net to care about delayed consequences *during learning*. Raising gamma alone did **not** win the anti-trap study; better **observation** did.

## Seeds

A seed starts a deterministic “random” sequence. Same seed → same shuffle.

Used for:

- initial network weights  
- which actions get sampled in training  
- where apples appear in games  

**Training seeds** `7 / 42 / 123` = three full trainings (same method, different luck). Results **30.66 / 29.20 / 30.04** → mean **30.0 ± 0.73**.

**Held-out eval** uses base `50000` (games `50000, 50001, …`). Weights are **frozen**; the seed only changes apple layouts. It is **not** 50k weight trials.

## Batches

PPO does **not** update after every single move or only at game end. It updates after a **batch** of steps from the parallel envs, using returns computed with gamma (and SB3’s GAE defaults unless overridden).
