# 04 — Experiments and results

**In short:** Free-space observation was the anti-trap win. Long PPO beats greedy. Personalities change *how* games end even when apple scores look similar. Always use held-out seeds.

## Baselines

| Agent | Mean apples (context) |
|-------|------------------------|
| Random | ~0.1–0.4 (short evals) |
| Greedy shortest-path | **~17.7** (grid 10, held-out) |
| Short RL (20k, phase 4) | PPO ≈ DQN ≈ 7; A2C ≪ both |

Greedy is the bar long training must beat.

## Algorithm compare (phase 4, 20k steps)

| Algo | Mean apples |
|------|-------------|
| PPO | 7.32 |
| DQN | 7.16 |
| A2C | 0.96 |

Source: [`docs/phase4/REPORT.md`](../phase4/REPORT.md). Vector MLP ≫ tiny-grid CNN at that budget (7.05 vs 0.65).

## Anti-trap study (200k × 3 seeds)

One change at a time; apples under **sparse** eval:

| Variant | Mean apples ± stdev | Body death % | Keep? |
|---------|---------------------|--------------|-------|
| baseline | 19.88 ± 2.82 | 93 | — |
| **freespace** | **22.72 ± 0.59** | **79** | **yes** |
| bodydist | 18.14 ± 3.25 | 78 | no |
| maskable | 18.11 ± 1.92 | 80 | no |
| antitrap penalty | 20.16 ± 0.11 | 94 | no |
| high_gamma | 18.94 ± 1.63 | 92 | no |

Source: [`docs/phase6/anti_trap_study.md`](../phase6/anti_trap_study.md).  
Lesson: more gamma without the right features does not fix trapping.

## Free-space 1M (resume number)

| Seed | Freespace | Greedy |
|------|-----------|--------|
| 7 | 30.66 | 17.66 |
| 42 | 29.20 | 17.66 |
| 123 | 30.04 | 17.66 |
| **Mean ± stdev** | **30.0 ± 0.73** | 17.66 |

Old vector 1M: **20.9 ± 0.75**. Gain ≈ **+9 apples**.  
[`docs/phase6/multi_seed_freespace_long.md`](../phase6/multi_seed_freespace_long.md).

## Personalities (`vector_fs`, 1M each)

Same algo/obs; different reward. Held-out sparse score + death mix (`brains.json`):

| Brain | Apples | Body % | Wall % | Timeout % |
|-------|--------|--------|--------|-----------|
| Final (sparse) | 29.2 | 42 | 6 | 52 |
| Hunter | 29.5 | 40 | 8 | 52 |
| Safe | 29.4 | **8** | 4 | **88** |
| Aggressive | 28.1 | **58** | 10 | 32 |

Safe mostly **times out**; aggressive self-collides more. Scores alone would hide that. Older short personality runs (~5–9 apples) were on the old 12-dim path / short budget — not these freespace 1M brains.

## Curriculum & Optuna (phase 4)

- Curriculum small→large grid: large-after-curriculum **15.88** vs scratch large **8.00** (gain **~7.9**).  
- Optuna best PPO trial ~**9.1** apples at short budget; suggested `gamma ≈ 0.979`, `lr ≈ 5e-4` (aligned with long config).

## Seed-leak lesson

A from-scratch DQN once looked better than it was because **train and eval shared overlapping seeds** (same apple sequences). Fair held-out re-eval cut the claim down. Always keep eval seed base (e.g. `50000`) away from training seeds. See phase 4 “From-scratch DQN” diagnosis in [`REPORT.md`](../phase4/REPORT.md).

## How to re-eval

```text
python -m rlgamelab.evaluation.evaluate \
  --model models/ppo_snake_freespace_long/agent_best.zip \
  --obs-mode vector_fs --reward-mode sparse \
  --episodes 50 --seed 50000
```
