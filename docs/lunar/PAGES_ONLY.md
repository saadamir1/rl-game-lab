# Starfall Pages-only (browser ONNX)

## How it works

| Piece | Where | Size |
|-------|--------|------|
| Policy | `web/models/lunar_ppo_hard.onnx` via ONNX Runtime Web | ~22 KB |
| Obs norm | `lunar_ppo_hard.json` VecNormalize mean/var | tiny |
| Physics | Planck.js port of Gymnasium LunarLander-v3 (`lunar_env.js`) | CDN ESM |

Same idea as Snake: **frozen brain in the tab**, no FastAPI required for play.

## Industry patterns used

1. **ONNX Runtime Web (WASM)** — ship policy, not training stack (Snake, Hugging Face edge demos, mjswan).
2. **Light JS Box2D (Planck)** — physics in-page without Pyodide (~15MB+ cold start). Prefer over Pyodide when quality can be ported.
3. **Lazy CDN WASM** — ORT wasm paths from jsDelivr; cache after first load.
4. **Separate pages** — `lunar.html` does not load Snake assets; Snake does not load Planck.

## If the page feels heavy — optimize these (quality-safe)

| Area | Do | Don’t |
|------|----|--------|
| Pyodide / full Python in browser | Skip (we did) | Reintroduce for “exact Box2D” unless needed |
| ORT | Keep WASM CPU; model already tiny | Don’t pull WebGPU build unless measured win |
| Physics step | Already skip decorative particles | Don’t cut velocity/position iters without A/B vs Gym |
| FastAPI path | Keep for train/eval / A/B fidelity | Don’t require it for Pages |
| API sessions | Cap + close idle (already) | Don’t spawn envs per paint frame |

## Backend (optional API) lean tips

When using `python -m rlgamelab.api.app` for A/B:

- One PPO load + VecNormalize per process (already cached).
- Soft-fail status; don’t block UI.
- Prefer browser path for demos so Pages and local match.

## Limits

Planck ≠ bit-identical to `box2d-py`. Expect small behavior drift vs Gym. Showcase seed 41 should still be smoke-checked after ports. Re-export ONNX after any hard retrain.
