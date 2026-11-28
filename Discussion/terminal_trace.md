# Terminal trace — RL Game Lab

Keep short. Newest on top. For other agents / resume.

## 2026-11-28 — Phase 6 train + heatmap + push

```powershell
cd D:\MYAPPS\rl-game-lab
.\.venv\Scripts\python.exe -m rlgamelab.evaluation.death_heatmap --episodes 100
.\.venv\Scripts\python.exe scripts\train_personalities.py
.\.venv\Scripts\python.exe -m pytest tests/ -q   # 20 passed
& "D:\MYAPPS\tools\gh\gh.exe" auth switch --user saadamir1
git push origin main   # 88802f9
& "D:\MYAPPS\tools\gh\gh.exe" auth switch --user saadamir-ds
```

Caches: `$env:PIP_CACHE_DIR = "D:\MYAPPS\caches\pip"` (prefer D:, not C:).
