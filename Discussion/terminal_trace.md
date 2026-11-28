# Terminal trace — RL Game Lab

Keep short. Newest on top. For other agents / resume.

## 2026-11-28 — Anti-trap study resume + finish

```powershell
cd D:\MYAPPS\rl-game-lab
.\.venv\Scripts\pip.exe install "sb3-contrib>=2.3.0,<3.0.0"   # MaskablePPO
.\.venv\Scripts\python.exe scripts\compare_personality_behavior.py
.\.venv\Scripts\python.exe scripts\anti_trap_study.py --timesteps 200000 --seeds 7 42 123
# reuses finished zips; freespace winner 22.72±0.59 vs baseline 19.88±2.82
```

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
