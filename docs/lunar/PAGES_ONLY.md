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
| ORT | Keep WASM CPU; model ~22 KB | Don’t pull WebGPU/JSEP wasm for this tiny MLP |
| ORT load | Import wasm-only build; CDN `wasmPaths` (industry) | Bundle full ORT + unused EPs |
| UI jank | Optional `ort.env.wasm.proxy = true` (worker) | Block main thread on big models (N/A here) |
| Physics step | Skip decorative particles; keep Gym iters | Don’t cut velocity/position iters without A/B vs Gym |
| Draw | One craft + pad; no particle systems unless asked | Extra canvas layers / full-scene redraw thrash |
| FastAPI path | Train/eval / A/B fidelity only | Don’t require it for Pages play |
| API sessions | Cap 8 + close idle (already in `lunar_play`) | Don’t spawn Box2D envs per paint frame |

Industry refs (ORT Web): wasm EP for tiny models; uint8 quant only if measured; prefer not FP16-on-CPU; serve only `ort-wasm-simd-threaded.wasm` (not training/JSEP); profile with `enableProfiling` if something feels slow.

## Backend (optional API) — where cost lives (quality-safe cuts)

`src/rlgamelab/api/lunar_play.py` when API is used for A/B:

| Cost | Already / safe lean | Do not |
|------|---------------------|--------|
| SB3 zip + VecNorm | Load **once** per process | Reload model every reset/step |
| Box2D env | One env per session; max **8** sessions | Unbounded session map |
| Step loop | One `env.step` per client tick | Predict N futures / rollouts for HUD |
| Status | Soft-fail; UI plays ONNX anyway | Block Engage on `/v1/lunar/status` |
| Train stack | Stay offline (`train` CLI) | Never serve Optuna/MLflow from play API |

Pages demos should stay on browser ONNX so GitHub Pages and local match without a server.

## Limits

Planck ≠ bit-identical to `box2d-py`. Expect small behavior drift vs Gym. Showcase seed 41 should still be smoke-checked after ports. Re-export ONNX after any hard retrain.
