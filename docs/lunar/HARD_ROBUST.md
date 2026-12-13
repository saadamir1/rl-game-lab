# Starfall / hard Lunar — robust training stack

**Why calm-air PPO failed on Hard:** distribution shift. Wind + tight pad were never in the training distribution (classic Sim2Real gap).

## Industry methods used (resume keywords)

| Method | What we did | Why it matters |
|--------|-------------|----------------|
| **Domain randomization** | Sample `wind_power` ∈ [0,18] and turbulence each episode | Policy must generalize across physics; Sim2Real staple |
| **Precision reward shaping** | Sleep-land outside ±0.10 → terminal −100 | Aligns train objective with hard UI success zone |
| **VecNormalize** | Running obs + reward normalization (SB3) | Standard PPO tip for continuous-state physics envs |
| **Longer on-policy run** | PPO 1M steps · 8 envs | Harder MDP needs more samples |
| **Held-out eval** | Separate seeds, deterministic greedy | Honest portfolio number (not training curve peak) |
| **Curriculum-ready wrapper** | `LunarRobustWrapper` | Can later ramp wind range by timestep |

## Train

```powershell
python -m rlgamelab.training.train --config configs/ppo_lunar_hard.yaml
# → models/ppo_lunar_hard/agent_best.zip + vecnormalize.pkl
```

## Fine-tune (continue from best)

Industry continue-train: keep VecNorm stats, lower LR, same DR MDP, dense checkpoints + held-out land-rate curve.

```powershell
python -m rlgamelab.training.train --config configs/ppo_lunar_hard_ft.yaml
python scripts/track_lunar_ft_curve.py --watch   # baseline + each ~100k ckpt
# → models/ppo_lunar_hard_ft/ + ft_curve.jsonl
```

## LinkedIn one-liner

> Trained a PPO Lunar Lander with **domain-randomized wind**, **VecNormalize**, and **precision-pad shaping**, then shipped a cinematic live Box2D demo (Starfall) for hard-mode descent.

## Limits

- Continuous-action SAC/TD3 not used (discrete 4-thrust matches Gym default + UI).
- Single train seed for the hard run unless multi-seed script is re-run.
- Calm profile still uses the older no-wind checkpoint when present.
