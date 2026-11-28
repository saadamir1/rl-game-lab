# Phase 4 report — RL depth

Auto-generated after `scripts/run_phase4.py`.

## 1. Algorithm comparison (PPO vs DQN vs A2C)


Trained each algo for **20000** steps on Snake grid=10.
Evaluated **25** episodes (seed=42+100).

| Algo | Mean apples | Max | Mean return |
|------|-------------|-----|-------------|
| PPO | 7.32 | 20 | 6.32 |
| DQN | 7.16 | 11 | 6.88 |
| A2C | 0.96 | 4 | 0.96 |

![algo compare](algo_compare.png)

## 2. Baselines vs RL

| Agent | Mean apples | Max |
|-------|-------------|-----|
| Random | 0.13 | 1 |
| Greedy shortest-path | 16.70 | 29 |
| RL (PPO) | 9.57 | 23 |

## 3. Reward shaping

| Mode | Mean apples | Mean return |
|------|-------------|-------------|
| sparse | 4.48 | 3.48 |
| dense | 5.08 | 6.48 |
| survival | 3.20 | 2.43 |

- **sparse**: +1 food / −1 death (default)
- **dense**: + progress toward food
- **survival**: tiny alive bonus

## 4. Observation study (vector MLP vs grid CNN)

| Obs | Policy | Mean apples |
|-----|--------|-------------|
| vector | MlpPolicy | 7.05 |
| grid | CnnPolicy | 0.65 |

## 5. Optuna (PPO)

- Best mean apples: **9.10**
- Best params: `{'learning_rate': 0.0005066825187657725, 'n_steps': 1024, 'batch_size': 64, 'gamma': 0.9787823515843731}`

## 6. Curriculum learning

- Small grid eval mean: 11.52
- Large from scratch: 8.00
- Large after curriculum: 15.88
- Gain (curriculum − scratch): **7.88**

## 7. From-scratch DQN vs SB3

- Phase-4 reported scratch **18.56** vs SB3 **6.12** — **do not use 18.56 in resume bullets.**
- **Root cause:** train/eval seed overlap (`seed=0+ep` in train; eval started at 99).
- Fair held-out re-eval (see `scratch_dqn_diagnosis.json`): scratch **~16.0–16.7**, greedy **17.66**, SB3 DQN **7.56**.
- Scratch is near-greedy (vector obs already encodes danger + food Δ); it does **not** beat greedy on fair seeds.

## Takeaways

- Prefer apples (`mean_score`) over return when comparing reward modes.
- At 20k steps: **PPO ≈ DQN ≫ A2C** on this Snake setup; greedy heuristic still beats short RL.
- Dense shaping helped apples a little; survival did not (at this budget).
- Vector MLP ≫ tiny-grid CNN (NatureCNN is wrong size — we use `SmallCNN`; still needs more steps).
- Curriculum (8→12) clearly helped vs training large from scratch.
- Short study budgets are directional; re-run with more steps for final claims.
- Long PPO **1M** steps (held-out seed 50k, n=50): **21.7** apples vs greedy **17.66** — beats greedy (+4.0). See `long_ppo_vs_greedy.json`.
- **3-seed check** (seeds 7 / 42 / 123): means **20.2 / 21.7 / 20.9** vs greedy **17.66** — **all beat greedy**. Overall RL **20.9 ± 0.75**. See `multi_seed_ppo_vs_greedy.json`.
