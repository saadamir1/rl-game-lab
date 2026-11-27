# RL Game Lab

Reusable platform to **train, compare, explain, and showcase** game-playing RL agents.

Starts with **Snake**, but the foundation is env-agnostic (any Gymnasium env).

> Personal portfolio / learning project by [Saad Amir](https://github.com/saadamir1) (`saadamir070@gmail.com`).

**Repo:** https://github.com/saadamir1/rl-game-lab

## Demo

![Trained PPO Snake](assets/snake_demo.gif)

| Agent | Mean apples (30 eps, grid 12) | Max |
|-------|-------------------------------|-----|
| Random | 0.43 | 3 |
| PPO 40k steps (best) | **18.7** | **30** |

### Learning curve

![Eval learning curve](assets/learning_curve.png)

### Early (10k) vs best

![Early vs best](assets/compare_early_vs_final.gif)

## Status

**Phase 1** — core env + PPO (done).  
**Phase 2** — pygame viewer, plots, GIFs (done).

## Setup

```powershell
cd D:\MYAPPS\rl-game-lab
python -m venv .venv
.\.venv\Scripts\Activate.ps1
$env:PIP_CACHE_DIR = "D:\MYAPPS\caches\pip"   # keep pip cache off C:
pip install -r requirements.txt
pip install -e .
```

## How to run

```powershell
# Unit tests
python -m pytest tests/ -v

# Train (quick ~1 min on CPU)
python -m rlgamelab.training.train --config configs/ppo_snake_quick.yaml

# Evaluate
python -m rlgamelab.evaluation.evaluate --model models/ppo_snake_quick/ppo_snake_best.zip --episodes 10 --grid-size 12 --max-steps 400

# Watch live (pygame window)
python -m rlgamelab.viewer.play --model models/ppo_snake_quick/ppo_snake_best.zip --grid-size 12

# Early vs best side-by-side
python -m rlgamelab.viewer.compare `
  --early models/ppo_snake_quick/checkpoints/ppo_snake_10000_steps.zip `
  --late  models/ppo_snake_quick/ppo_snake_best.zip

# Rebuild plot + GIFs
python scripts/make_phase2_assets.py
```

Controls in the viewer: **Space** = pause, **Esc** = quit.

## Device

`device: auto | cpu | cuda` in YAML. Small MLP Snake policies default to **CPU**. Pip torch here is the CPU wheel; CUDA can be added later for CNN policies.

## Layout

```
rl-game-lab/
  configs/
  src/rlgamelab/   # envs, training, evaluation, viewer
  tests/
  models/          # checkpoints (gitignored)
  assets/          # GIFs + plots for README
  PROJECT.md
  PROGRESS.md
```

## GitHub note (personal vs office)

Local git identity = `saadamir070@gmail.com`. Before `git push`:

```powershell
& "D:\MYAPPS\tools\gh\gh.exe" auth switch --user saadamir1
git push
& "D:\MYAPPS\tools\gh\gh.exe" auth switch --user saadamir-ds
```

## License

MIT
