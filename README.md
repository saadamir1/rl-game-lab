# RL Game Lab

Reusable platform to **train, compare, explain, and showcase** game-playing RL agents.

Starts with **Snake**, but the foundation is env-agnostic (any Gymnasium env).

> Personal portfolio / learning project by [Saad Amir](https://github.com/saadamir1) (`saadamir070@gmail.com`).

**Repo:** https://github.com/saadamir1/rl-game-lab

## Status

**Phase 1 complete (core agent).** See `PROGRESS.md` and `PROJECT.md`.

| Agent | Mean apples (30 eps, grid 12) | Max |
|-------|-------------------------------|-----|
| Random | 0.43 | 3 |
| PPO 40k steps (best) | **18.7** | **30** |

## Setup

```powershell
cd C:\Users\DELL\Desktop\rl-game-lab
python -m venv .venv
.\.venv\Scripts\Activate.ps1
$env:PIP_CACHE_DIR = "D:\MYAPPS\caches\pip"   # optional: spare C:
pip install -r requirements.txt
pip install -e .
```

## How to run

```powershell
# Random baseline smoke
python scripts/smoke_random_snake.py --episodes 15

# Unit tests + Gymnasium check_env
python -m pytest tests/ -v

# Train (quick proof ~1 min on CPU)
python -m rlgamelab.training.train --config configs/ppo_snake_quick.yaml

# Longer default train
python -m rlgamelab.training.train --config configs/ppo_snake.yaml

# Evaluate
python -m rlgamelab.evaluation.evaluate --random --episodes 30 --grid-size 12 --max-steps 400
python -m rlgamelab.evaluation.evaluate --model models/ppo_snake_quick/ppo_snake_best.zip --episodes 30 --grid-size 12 --max-steps 400
```

## Device

`device: auto | cpu | cuda` in YAML. Small MLP Snake policies default to **CPU** (often faster). Current Windows pip torch is CPU wheel; CUDA torch can be installed later for the RTX A2000 when using CNNs.

## Layout

```
rl-game-lab/
  configs/           # YAML experiment configs
  src/rlgamelab/     # envs, agents, training, evaluation, viewer
  tests/
  models/            # checkpoints (gitignored)
  logs/              # app logs + TB (gitignored)
  assets/            # GIFs / plots for README
  docs/
  PROJECT.md         # full roadmap
  PROGRESS.md        # session log
```

## GitHub note (personal vs office)

This repo uses **local** git identity `saadamir070@gmail.com`. Before `git push`:

```powershell
& "D:\MYAPPS\tools\gh\gh.exe" auth switch --user saadamir1
git push
& "D:\MYAPPS\tools\gh\gh.exe" auth switch --user saadamir-ds
```

## License

MIT
