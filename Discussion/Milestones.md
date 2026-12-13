# Milestones — RL Game Lab

Numbered history. Keep short. Newest work continues the sequence.

## Done

1. **2026-11-28** — Claude roadmap accepted (`PROJECT.md`). Vision: Snake first → reusable RL platform.
2. **2026-11-28** — Public repo under personal GitHub `@saadamir1`.
3. **2026-11-28** — Project first created on Desktop (`rl-game-lab`).
4. **2026-11-28** — Phase 1 step 1 scaffold: layout, deps files, device/logging utils, git + remote under personal account.
5. **2026-11-28** — Snake Gymnasium env + registry + random smoke.
6. **2026-11-28** — `check_env` + 8 unit tests green.
7. **2026-11-28** — PPO train/eval; **beats random** (18.7 vs 0.43 mean apples / 30 eps).
8. **2026-11-28** — Phase 1 cursor rules shipped. **Phase 1 done.**
9. **2026-11-28** — **Moved to `D:\MYAPPS\rl-game-lab`** (C: almost full). Desktop copy removed. Venv recreated on D.
10. **2026-11-28** — **Phase 2 done:** pygame play/compare, learning-curve plot, demo GIFs, README polish.
11. **2026-11-28** — **Phase 3 done:** vec envs, MLflow, ruff/pre-commit, GHA CI, Docker, Maze + add-game guide.
12. **2026-11-28** — **Phase 4 done:** PPO≈DQN≫A2C; Optuna; reward/obs; curriculum (+7.9); scratch DQN; `docs/phase4/REPORT.md`.
13. **2026-11-28** — Scratch DQN explained (seed overlap); honest ~16 vs greedy 17.7. Long PPO **1M** beats greedy **21.7 > 17.7**.
14. **2026-11-28** — **3-seed OK:** 20.2 / 21.7 / 20.9 vs greedy 17.66 (all beat; mean 20.9±0.75).
15. **2026-11-28** — **Phase 5 ONNX browser** shipped (`web/` + `snake_ppo.onnx`).
16. **2026-11-28** — GitHub Pages live demo: https://saadamir1.github.io/rl-game-lab/
17. **2026-11-28** — **Phase 5 done:** FastAPI `/v1/predict`, dashboard, model zoo, benchmark suite, human vs AI.
18. **2026-11-28** — **Phase 6 done:** personalities (agg/safe/hunter), `/v1/explain` + dashboard probs, death heatmap (body deaths dominate).

## In progress / next

19. **2026-11-28** — **Anti-trap study done:** freespace obs wins (+2.8 apples, body deaths 93%→79%). Dropped bodydist / mask / trap-penalty / high-γ. Personalities real on behavior (safe timeouts vs aggressive self-collide).
20. **2026-11-28** — **Free-space 1M:** **30.0 ± 0.73** vs old vector 20.9 ± 0.75 (3/3 beat greedy). Pages ONNX = 17-dim freespace agent.
21. **2026-11-29** — **Smooth Pages UI:** RAF + eased motion, rounded snake, apple pulse, death/overlay, speed/pause, prob bars, HiDPI + swipe.
22. **2026-11-29** — UI fix: live high score, connected body, human “agent would play” probs, 3s ready, panel align.
23. **2026-11-29** — Demo polish: tight board, themes, mute/SFX, session stats, honest offline-train card + curve, share, confetti. **No live learning** (frozen ONNX).
24. **2026-11-29** — **UI chapter closed:** final cosmetics (skins/fruits/FX/badge/align/footer). Next = short write-up, then park.
25. **2026-11-29** — **UI regression fix:** Top-move badge inline (no % overlap); connected snake body restored (cosmetics had reintroduced beads).
26. **2026-11-29** — Restored **1.5s** get-ready (cosmetics had put 3s / 3-2-1 back).
27. **2026-11-29** — **Last visual:** continuous opaque snake path (outline/fill/highlight, tail taper, no trail).
28. **2026-11-29** — **Write-up shipped** (`docs/writeup-snake-antitrap.md`) · UI chapter closed · **park** unless asked.
29. **2026-11-29** — Mobile polish: pad under board, hide in agent, probs under board (agent+human).
30. **Paused for sleep (29 Nov)** — next session: deeper AI/ML (not more UI chrome). Candidates: imitation, checkpoint A/B ONNX, multi-seed analysis, second env/algo depth.
31. Night polish shipped: mobile pad/probs under board; smooth speed-aware prob bars (`c9e714b`).
32. **2026-11-29 evening** — `docs/HOW_IT_WORKS.md` learner guide (+ quiz). Next: Brain dropdown — retrain personalities on `vector_fs` 1M + checkpoint ONNX.
33. **2026-11-29 night** — Brain dropdown live: Final / Early / Mid ONNX + offline scores. Personalities (hunter/safe/aggressive) 1M `vector_fs` training in progress → merge when done.
34. **2026-11-29 night** — `docs/learn/` 00–06 learner set (Claude structure). Personalities finished & added to Brain zoo (safe timeouts vs aggressive body deaths; apples ~28–29).
35. **2026-11-30** — **Phase 7 AIML depth done & parked:** BC≈greedy 17.3; scratch DQN 29.7; PPO 29.2 (held-out). Docs + Brain ONNX. No more Snake AIML expansion planned.
36. **2026-12-10** — **Second showcase game: Lunar Lander** — switch gh → `saadamir1`; `Box2D==2.3.10` wheels (skip `box2d-py`/SWIG); configs `ppo_lunar*`; PPO 500k train → eval + GIF. Pipeline proof: Farama env via YAML only.
37. **2026-12-10** — **Lunar live UI** — `web/lunar.html` + `/v1/lunar/reset|step`; agent/human; open via `python -m rlgamelab.api.app`.
38. **2026-12-10** — **Starfall + robust hard PPO** — domain-rand + VecNormalize + tight pad; held-out land **88%**; cinematic UI for LinkedIn.
39. **2026-12-10** — **Landing polish** — pad/feet align (LEG_DOWN); rAF lerp motion; settle → force end after ~18 still frames (no Fuel-clock thrash).
40. **2026-12-10** — **Contact accuracy + Place drop** — feet sit on deck (no sink); AGL HUD; optional click-to-spawn stress test.
41. **2026-12-11** — **Starfall chapter closed (demo-ready)** — Reel chrome, Showcase + Duel drop, fuel bar, streak, slow-mo, big outcomes; no marketing words in UI. Storyboard: `docs/lunar/DEMO_REEL.md`.
42. **2026-12-11** — **Starfall UI simplify** — one clean UI; no Studio/Reel chrome; thrusters mobile-only; less text (`starfall9`).
43. **2026-12-11** — **Snake UI lean** — short header, Next move bars, compact session/training, icon tools.
44. **2026-12-11** — **Snake = Starfall shell** — SN brand, stage+rail, Pilot Agent/You, mobile D-pad before Next move (`?v=snake2`). Mobile smoke OK both games.
45. **2026-12-11** — **Starfall Pages-only** — `lunar_ppo_hard.onnx` + VecNorm JSON + Planck `lunar_env.js`; play without FastAPI. Doc: `docs/lunar/PAGES_ONLY.md`. Planck ≈ Gym, not bit-identical.
46. **2026-12-11** — **Pages lean notes** — industry ORT (wasm-only, no WebGPU for tiny MLP); API cost = one PPO + capped Box2D sessions; no Pyodide.
47. **2026-12-11** — **Starfall SFX** — own lander palette (noise plume + sub rumble, contact thud, impact layers) — not Snake arcade beeps. Mute in nav.
48. **2026-12-11** — **Snake SFX pro** — filtered pluck eat, muffled wall/body, quiet high-score / clear — no toy chirps.
49. **2026-12-13** — **Starfall look** — realistic lander + deep-space backdrop. Foot/pad contact math unchanged.
50. **2026-12-13** — **Starfall Tesla/SpaceX pass** — Starship-cued stainless + heat tiles + flaps; page chrome #171A20 / #3E6AE1; pad beacons FAA-style ~30 FPM sync flash (not steady red).
51. **2026-12-13** — **Starfall body v2** — taller slim stainless + hex TPS; pad: blink red on approach → steady green on land → amber on fail.
52. **2026-12-13** — **Touchdown UX** — ~1.1s green-pad glance before overlay; landed overlay/title/button green (not blue).
53. **2026-12-13** — **Thruster audit** — Gym left=+angle (nose left), right=−angle; Planck matches; canvas lean was mirrored → `rotate(-angle)`; RCS plume stays Gym-side (+x for left). Tests: `scripts/test_lunar_thrusters.py`. Storm agent pad-swing = hard policy/wind (~78% land), not inverted thrusters.
54. **2026-12-13** — **False TOUCHDOWN fix** — resting on side hills/walls no longer counts as landed; need pad + upright + both feet (else OFF PAD / IMPACT). Manual: Storm is hard by design — use Calm to practice.
55. **2026-12-13** — **False IMPACT fix** — clean pad rest wins even if hull briefly kissed (Gym `game_over`). WIND N = Storm push strength that run (~8–18), not km/h.
56. **2026-12-13** — **Storm PPO fine-tune** — continue from hard best + VecNorm, LR 1e-4, +1M; multi-point land-rate curve (`track_lunar_ft_curve.py`).
57. **2026-12-13** — **Shipped FT +100k** — held-out land **87.5%** (vs 82.5% start). Final 77.5% discarded. Pages ONNX `?v=ft1100`. Old best kept as `agent_best_pre_ft.zip`.

## Guides from user (keep)

- This repo = personal portfolio only. Do not touch other work GitHub accounts/repos from this project.
- Project folder = **`D:\MYAPPS\rl-game-lab`** (moved off Desktop because C: was full).
- Prefer D: for caches/temps/venvs — keep C: light.
- **Do not regress locked UI fixes** when shipping cosmetics / Claude packs:
  1. Body = **one constant-width** Path2D (round caps/joins, outline/fill/highlight) — **no taper**, no beads, no trail
  2. Get-ready = **1.5s** (2→1), not 3s / 3-2-1
  3. Top-move chip beside **direction label** (Left/Up…) — never on `%`
  4. Prob bar width **===** displayed % (no CSS width transition, no min-2% floor)
  5. Red eat FX only on apple eat, brief; mobile = swipe board + on-screen pad
- Work phase-by-phase; do not jump ahead until asked.
- Learn-while-building: brief RL explanations when introducing concepts.
- Dual-login / tool-path tips: gitignored `local/gh-and-machine.md` only.
