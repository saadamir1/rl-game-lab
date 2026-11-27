# RL Game Lab

Reusable platform to **train, compare, explain, and showcase** game-playing RL agents.

Starts with **Snake**, but the foundation is env-agnostic (any Gymnasium env).

> Personal portfolio / learning project by [Saad Amir](https://github.com/saadamir1) (`saadamir070@gmail.com`).

## Status

**Phase 1 — in progress** (project scaffold + tooling). See `PROGRESS.md` and `PROJECT.md`.

## Quick start (after Phase 1)

```bash
# from project root
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .

# later (Phase 1+):
# python -m rlgamelab.training.train --config configs/ppo_snake.yaml
# python -m rlgamelab.viewer.play --model models/ppo_snake.zip
```

## Device

Code auto-detects `cuda` if available, else `cpu`. Override in config: `device: auto | cpu | cuda`.

- Office laptop: NVIDIA RTX A2000 (4 GB) — use GPU where CNNs / big nets help.
- Small MLP Snake policies often train fine (sometimes faster) on CPU.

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

## License

MIT
