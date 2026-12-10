# Progress log

Read this at the start of each session. Newest entries on top.

---

## 2026-12-11 — Starfall demo chapter CLOSED

- Reel mode · Showcase · Duel drop · fuel bar · streak · slow-mo · big outcomes
- Manual calm spawn · Enter relaunch · Space=main · hold thrusters
- Storyboard: `docs/lunar/DEMO_REEL.md` · UI has no marketing words

## 2026-12-10 — Starfall + hard robust PPO

- Why Hard failed: calm-air PPO vs wind/tight pad (distribution shift)
- Retrain 1M: domain-rand wind · VecNormalize · tight-pad −100 · 8 envs
- Held-out hard: **mean 172.6 · land 88% · miss 10% · crash 2%** (50 eps)
- UI **Starfall** (cinematic craft + lit pad)
- Docs: `docs/lunar/HARD_ROBUST.md`

## 2026-12-10 — Lunar live test UI

- Professional `web/lunar.html` + API play session (`/v1/lunar/*`)
- Real Box2D + trained PPO; agent / human thrusters; probs + telemetry
- `python -m rlgamelab.api.app` → http://127.0.0.1:8000/

## 2026-12-10 — Lunar Lander E2E (second showcase)

- gh active account → **`saadamir1`** (office `saadamir-ds` left logged in but inactive)
- Deps: **`Box2D==2.3.10`** wheels — `box2d-py`/SWIG path blocked on Windows
- Configs `ppo_lunar_quick` / `ppo_lunar`; eval supports Farama Box2D ids; `scripts/record_lunar_gif.py`
- PPO **500k** · held-out 50 eps seed 10000: **mean return 249.8** (solved ≥200)
- Assets: `assets/lunar_demo.gif`, `assets/lunar_learning_curve.png` · report `docs/lunar/REPORT.md`

## 2026-11-30 — Phase 7 AIML depth CLOSED

- BC (greedy expert): 17.32 apples, 99.6% action agree vs greedy 17.66 — imitation works
- Scratch DQN 200k `vector_fs`, fair eval seed 50000: **29.74** apples (PPO 1M: 29.20)
- ONNX in Brain dropdown: `bc_greedy`, `scratch_dqn`; report `docs/phase7/REPORT.md` + learn/07
- **Park Snake AIML** — next project should be a new domain

## 2026-11-29 — docs/learn/ + personality brains shipped

- Claude chat ask: learner docs as **7 short files** (`docs/learn/00`–`06`), plain GitHub tone, facts checked vs configs/phase6
- Linked from README + HOW_IT_WORKS; quiz kept on HOW_IT_WORKS
- Personality 1M `vector_fs` done — Hunter 29.5 / Safe 29.4 (88% timeout) / Aggressive 28.1 (58% body) in `brains.json` + ONNX

## 2026-11-29 — Brain dropdown (checkpoints live; personalities training)

- Demo **Brain** select: Final / Early(200k) / Mid(600k) from `web/models/brains.json`
- Meta line: blurb + offline apples/steps + body/wall/timeout %; bars use selected ONNX
- Checkpoint ONNX already exported (`snake_ppo{,_early,_mid}.onnx`)
- Started `build_brain_zoo.py --personalities-only` (hunter/safe/aggressive × 1M vector_fs) — merge into catalog when done

## 2026-11-29 — HOW_IT_WORKS learner doc

- `docs/HOW_IT_WORKS.md`: glossary, vector_fs obs, rewards, MLP/PPO, eval, file map, 5 quiz questions
- Linked from README; next: Brain dropdown (personalities + checkpoints on free-space)

## 2026-11-29 — Mobile turn pad under board

- Move ▲◀▶▼ under the canvas (not buried in the side panel)
- Larger thumb targets (~3.4rem) + accent border; show on phone width / coarse pointer

## 2026-11-29 — Body/probs/mobile locked (stop polish)

- Constant-width Path2D only (round caps = soft tail) — **removed broken taper**
- Prob bars: width === % instantly (killed CSS transition + 2% floor)
- TOP chip back beside direction label; `%` column clean
- Eat ring/dots brief + only on apple; no tongue red spike
- Mobile: swipe on board (`touch-action: none`) + on-screen ▲◀▶▼ pad
- Industry: single stroke path (canvas snake tutorials) + swipe queue
- **Stop UI polish** — write-up already shipped

## 2026-11-29 — Write-up + park

- `docs/writeup-snake-antitrap.md` — death → 5 fixes → freespace → 1M (linked from README)

## 2026-11-29 — Professional continuous snake body (superseded)

- Taper attempt caused tail blocks/spike — replaced by constant-width lock above

## 2026-11-29 — Top-move + connected snake + 1.5s ready (regression)

- Cosmetics commit reintroduced old bugs; undo those only
- Top-move chip next to direction label (not absolute over %)
- Connected tapered stroke body (not beads)
- Get-ready **1.5s** again (`055a5aa`) — not 3s / 3-2-1
- Locked in Milestones so future UI packs do not overwrite

## 2026-11-29 — Final cosmetic pass (UI chapter close)

- Board↔panel stretch align; simpler offline card (y ticks, less prose)
- Tail fade, head glow, trail, eat particles, fruit kinds + rare golden (cosmetic)
- Death fade, 3-2-1 ready, status badge, button icons, Top move, counters
- Skins + head styles (rainbow unlock @20); reduce-motion respected
- Footer: GitHub · Star · Built by Saad — **logic/ONNX unchanged**

## 2026-11-29 — Demo insights + fun chrome (professional)

- Tight board card (no stretch empty chrome)
- Themes (slate / forest / neon), WebAudio SFX + mute, share score, HS confetti
- Session stats (games / best / avg / wall·body·timeout) — browser only
- Offline training card: frozen-policy note + real 1M / 30.0±0.73 / greedy 17.7 + static curve
- **Not** live RL in the browser

## 2026-11-29 — High-speed smooth (agent + human)

- Single-flight ONNX (no stacked wasm); agent period floors to measured inference time
- Throttled prob-bar DOM writes; quadratic fillets on body turns
- Fixed-timestep phase + sync agent when prefetch ready

## 2026-11-29 — Pro movement loop (no jerk)

- Fixed-timestep `phase` with remainder keep; constant cell speed (no turn boost / snap)
- Human turn queue max 2 (reject vs last queued); input never changes slide speed
- Agent: sync step when prefetch settled (no await hitch); async hold only if late

## 2026-11-29 — Eat hitch + favicon

- Don’t drop a tick while ONNX is busy; prefetch agent action; human tip probs non-blocking
- Linear move ease + slightly faster grow tick; SVG favicon

## 2026-11-29 — Snake turn shear fix

- Body corners stay on grid; only head + tail tips slide (no diagonal chord at turns)

## 2026-11-29 — Pages UI polish pass 2

- High score bumps **live** on eat (not only on death) + localStorage
- Human mode: ONNX probs each tick as **Agent would play** (highlight top move)
- Snake drawn as **connected** thick rounded path (not beads)
- **3s get-ready** countdown before agent/human ticks; tip probs refresh during ready
- Board + side panel same outer card height (grid stretch + matching padding)

## 2026-11-29 — Smooth Pages demo UI

**Shipped (static `web/`)**
- RAF render loop; logic tick decoupled; eased segment interpolation
- Rounded snake + directional eyes + tapered tail; pulsing apple + eat burst
- Death shake + play-again overlay; speed slider; pause; high score (localStorage)
- Softmax action-prob bars from ONNX (re-export); HiDPI canvas; swipe controls
- Game / obs / PPO logic unchanged

**Next:** short write-up (death → 5 fixes → freespace), then park.

---

## 2026-11-28 — Free-space 1M resume number + Pages update

**1M × seeds 7/42/123 (vector_fs)**
| Seed | Mean apples |
|------|-------------|
| 7 | 30.66 |
| 42 | 29.20 |
| 123 | 30.04 |
| **Mean ± stdev** | **30.0 ± 0.73** |

vs old vector 1M **20.9 ± 0.75**; greedy **17.66**. All 3 beat greedy.

**Pages:** ONNX re-exported 17-dim from `ppo_snake_freespace_long`; `web/snake.js` matches flood-fill obs. Smoke 32/32.

**Next:** smooth UI, then short write-up, park.

---

## 2026-11-28 — Anti-trap study (self-collision fix)

**Protocol:** 200k steps × seeds 7/42/123, held-out n=50, one change at a time.

| Variant | Apples | Body death % | Keep |
|---------|--------|--------------|------|
| baseline | 19.88±2.82 | 93% | — |
| **freespace (flood fill + tail)** | **22.72±0.59** | **79%** | **yes** |
| bodydist | 18.14±3.25 | 78% | no |
| MaskablePPO | 18.11±1.92 | 80% | no |
| anti_trap reward | 20.16±0.11 | 94% | no |
| γ=0.995 | 18.94±1.63 | 92% | no |

**Also:** personalities — safe ≠ aggressive (safe timeouts 88%; aggressive body-dies 80%). Scores alone hid that.

**Docs:** `docs/phase6/anti_trap_study.md`, `personality_behavior.md`. Config: `configs/ppo_snake_freespace.yaml`.

**Next:** smooth Pages UI, then write-up / stop feature sprawl. Optional: GitHub Release for model zips.

---

## 2026-11-28 — Phase 6 complete (personalities + explain + death heatmap)

**Shipped**
- Reward personalities: `aggressive` / `safe` / `hunter` in `SnakeEnv` + 3 short PPO trains
- Zoo entries + `docs/phase6/personalities.json` (hunter 9.8 mean apples best of the three)
- `POST /v1/explain` — soft action probs + value (SB3); one-hot note for ONNX
- Dashboard prob bars via explain endpoint
- Death heatmap: `death_cell` in env info → `assets/death_heatmap.png` + JSON (78 body / 18 wall / 4 timeout @ 100 eps)
- Docs: `docs/phase6/README.md`; package `0.4.0`; 20 pytest green

**Run**
```powershell
python scripts/train_personalities.py
python -m rlgamelab.evaluation.death_heatmap --episodes 100
python -m rlgamelab.api.app   # explain bars on dashboard
```

**Parked (later Phase 6 picks)**
- Multi-snake self-play, imitation from human GIFs, adaptive difficulty

**Next**
- Optional public API host; or more Phase 6 fun picks when asked

---

## 2026-11-28 — Phase 5 complete (API + dashboard + zoo + suite)

**Shipped**
- FastAPI: `/health`, `/v1/models`, `/v1/predict` (state or 12-dim obs); ONNX backend works without local SB3 zips
- Dashboard at `/` — watch agent via API + human vs AI same-seed replay
- Model zoo: `model_zoo/catalog.yaml`
- Benchmark suite → `docs/phase5/leaderboard.md` (long PPO 22.07 > greedy 17.00)
- 20 pytest green

**Run:** `python -m rlgamelab.api.app` → http://127.0.0.1:8000/

**Next**
- Optional: public API host; Phase 6 when asked

---

## 2026-11-28 — GitHub Pages live demo

**Live:** https://saadamir1.github.io/rl-game-lab/

---

## 2026-11-28 — 3-seed check + Phase 5 ONNX browser

**3-seed PPO** — 20.9±0.75 vs greedy 17.66 (3/3 beat).
**ONNX web** — `web/` + export; now on Pages above.

---

## 2026-11-28 — Post Phase 4 checks (Claude)

**Scratch DQN** — seed overlap; honest ~16 vs greedy 17.7 (not 18.56).
**Long PPO** — 1M beat greedy once (21.7 vs 17.66); confirmed across 3 seeds above.

---

## 2026-11-28 — Phase 4: RL depth

**Done**
- Multi-algo, Optuna, reward/obs, curriculum, scratch DQN, `docs/phase4/REPORT.md`.
- CNN: uint8 grid + `SmallCNN`.

---

## 2026-11-28 — Phase 3: engineering foundation

**Done**
- Config deep-merge; vec envs; MLflow; ruff/pre-commit; GHA CI; Docker; Maze + add-game guide.

**Next**
- Phase 4 (done above).

---

## 2026-11-28 — Phase 2: viewer, plot, GIFs

**Done**
- `viewer/play.py` — pygame window, score/len/step HUD, pause/quit, optional `--gif`.
- `viewer/compare.py` — early (10k) vs best side-by-side + GIF.
- `evaluation/plot.py` — smoothed eval curve from `evaluations.npz` → `assets/learning_curve.png`.
- Demo assets: `snake_demo.gif` (score 26), `compare_early_vs_final.gif` (seed 23), learning curve.
- README embeds GIFs + curve; `scripts/make_phase2_assets.py` regenerates them.

**Key decisions**
- Pillow GIF (no extra dep). Shared `render_pygame.py` for play + compare.
- Commit small assets; keep `models/` gitignored.

**Next**
- Phase 3 when asked (YAML polish already started; CI/Docker/tests expansion).

---

## 2026-11-28 — Moved project Desktop → D: (C: nearly full)

**Done**
- Copied repo to `D:\MYAPPS\rl-game-lab` (git history + models kept).
- Deleted `C:\Users\DELL\Desktop\rl-game-lab` (~855 MB was almost all `.venv`).
- Recreated `.venv` on D: with pip cache at `D:\MYAPPS\caches\pip`.
- Updated README / milestones / terminal-trace paths.

**Why**
- C: had ~4.7 GB free; D: had ~211 GB free.

**Next**
- Open this folder in Cursor from `D:\MYAPPS\rl-game-lab` (old Desktop path is gone).
- Phase 2 still waiting for ask.

---

## 2026-11-28 — Phase 1 complete (env + PPO beats random)

**Done**
- `SnakeEnv` (Gymnasium): 12-dim vector obs, Discrete(4), rewards +1 food / −1 death, reverse ignored.
- `register_envs()` → `Snake-v0`.
- `check_env` + 8 pytest cases (all passed).
- Random smoke script; PPO `train.py` + `evaluate.py`; YAML configs.
- Quick train 40k steps (grid 12, CPU, ~70s): eval mean reward −0.6 → **17.6**.
- Held-out eval 30 eps: random mean apples **0.43** (max 3) vs PPO best **18.7** (max 30).
- `.cursor/rules/rl-game-lab.mdc` added.

**Key decisions**
- Vector obs (not grid image) for Phase 1 MLP — simpler + CPU-friendly.
- Truncation via env `max_steps` (not gym wrapper) so info stays consistent.
- Models gitignored; only code/configs committed.

**RL notes for learning**
- Env = step loop returning obs, reward, terminated, truncated, info.
- PPO = clipped policy updates (SB3); stable default for continuous training on discrete actions.

**Next (Phase 2 — wait for ask)**
- `play.py` pygame viewer, plots, GIF, README polish.

---

## 2026-11-28 — Phase 1 step 1: project scaffold

**Done**
- Created project at `C:\Users\DELL\Desktop\rl-game-lab` (Desktop, not MYAPPS).
- Folder layout per `PROJECT.md` (envs/agents/training/evaluation/viewer/utils, configs, tests, models, logs, assets, docs).
- Copied `PROJECT.md` from Downloads.
- Added `pyproject.toml`, `requirements.txt`, `.gitignore`, README.
- Device helper (`utils/device.py`) + logging helper (`utils/logging_setup.py`) from day one.
- Git init with local personal identity for this repo; public GitHub under **@saadamir1**.
- Discussion Area + Milestones + terminal-trace started.

**Key decisions**
- Desktop location (user request) instead of `D:\MYAPPS`.
- Pip cache directed to `D:\MYAPPS\caches\pip` to spare C: drive.
- YAML configs later (Phase 3); no Hydra yet — keep Phase 1 simple.
- Python 3.11.9 on this machine (meets ≥3.10).

**Results**
- Import OK: gymnasium 1.0.0, SB3, pygame, torch **2.15.0+cpu**, package `rlgamelab` 0.1.0.
- Device helper: `auto` → **cpu** (pip installed CPU torch wheel; CUDA build can be added later for RTX A2000).
- Remote: https://github.com/saadamir1/rl-game-lab (public) · commit `b75b6a9`.

**Problems**
- Slow pip (torch ~127 MB) + a couple resume retries — OK eventually.
- Machine-private tool/account notes kept under gitignored `local/` (not in the public tree).

**Next**
- Phase 1 step 2: build `snake_env.py`, random-action smoke test.
- Then Gymnasium `check_env`, then PPO `train.py`.
