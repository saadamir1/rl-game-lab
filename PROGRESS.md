# Progress log

Read this at the start of each session. Newest entries on top.

---

## 2026-11-28 — Phase 1 step 1: project scaffold

**Done**
- Created project at `C:\Users\DELL\Desktop\rl-game-lab` (Desktop, not MYAPPS).
- Folder layout per `PROJECT.md` (envs/agents/training/evaluation/viewer/utils, configs, tests, models, logs, assets, docs).
- Copied `PROJECT.md` from Downloads.
- Added `pyproject.toml`, `requirements.txt`, `.gitignore`, README.
- Device helper (`utils/device.py`) + logging helper (`utils/logging_setup.py`) from day one.
- Git init with **local** personal identity only (`saadamir070@gmail.com` / Saad Amir). Global office git config left unchanged.
- GitHub repo under **@saadamir1** (personal). Office account `saadamir-ds` switched back to active after push.
- Discussion Area + Milestones + terminal-trace started.

**Key decisions**
- Desktop location (user request) instead of `D:\MYAPPS`.
- Pip cache directed to `D:\MYAPPS\caches\pip` to spare C: drive.
- YAML configs later (Phase 3); no Hydra yet — keep Phase 1 simple.
- Python 3.11.9 on this machine (meets ≥3.10).

**Results**
- Package importable after `pip install -e .` (verify in same session).
- Remote: `https://github.com/saadamir1/rl-game-lab` (created this session).

**Problems**
- System `gh` not on PATH; using `D:\MYAPPS\tools\gh\gh.exe`.
- Both GitHub accounts were logged in; office was active — switched only for create/push, then restored.

**Next**
- Phase 1 step 2: build `snake_env.py`, random-action smoke test.
- Then Gymnasium `check_env`, then PPO `train.py`.
