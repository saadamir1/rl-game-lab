# How this Snake agent works (learner guide)

Plain-language tour of the **resume** path: free-space PPO → ONNX browser demo.  
Full learner set: [`docs/learn/`](learn/00-overview.md).  
Deeper numbers: [`writeup-snake-antitrap.md`](writeup-snake-antitrap.md) · [`phase6/`](phase6/).

---

## Glossary (plain words)

| Term | Meaning here |
|------|----------------|
| **Environment** | The Snake game rules: grid, apple, collisions, time limit. Code: `SnakeEnv`. |
| **Observation** | A short list of numbers the agent “sees” each step (not the raw pixels). |
| **Action** | One of four moves: up, right, down, left. |
| **Reward** | A score signal after each move (eat apple, die, or tiny shaping). |
| **Episode** | One full game from start until wall/body hit, timeout, or win. |
| **Policy** | The neural net that maps observation → action probabilities. |
| **PPO** | Proximal Policy Optimization — the training algorithm (Stable-Baselines3). |
| **Gamma (γ)** | How much the agent values future reward vs immediate reward. |
| **ONNX** | A frozen copy of the trained net for the browser. **No learning** in the tab. |
| **Held-out eval** | Test games with seeds the agent did not train on (fair score). |
| **Personality** | Same PPO + same obs, but a **different reward** → different habits. |

---

## 1. Observation vector (`vector_fs`, 17 numbers)

**Prod / Pages demo** uses `obs_mode=vector_fs` (17 floats).  
Defined in [`src/rlgamelab/envs/snake_env.py`](../src/rlgamelab/envs/snake_env.py) (`_base_vector_obs`, `_free_space_per_action`, `_tail_distance_frac`).  
Browser rebuild: [`web/snake.js`](../web/snake.js) + API mirror [`src/rlgamelab/api/obs_from_state.py`](../src/rlgamelab/api/obs_from_state.py).

| Index | What | Why |
|-------|------|-----|
| 0–3 | Danger one-hot for up/right/down/left | Next cell is wall or body? |
| 4–7 | Current facing direction (one-hot) | Which way am I going? |
| 8–9 | Food Δx, Δy (normalized) | Where is the apple? |
| 10 | Length / grid cells | How big am I? |
| 11 | Steps left / max_steps | How much time left? |
| 12–15 | Free-space fraction after each move | Flood-fill: how much board stays reachable if I go that way? |
| 16 | Tail distance (normalized) | How far is my tail? |

**Lesson:** free-space (12–15) was the anti-trap win — the agent can “see” a pocket before it enters.

Older `vector` mode is **12** dims (no free-space / tail). Configs that still say `obs_mode: vector` are not the Pages demo.

---

## 2. Reward function

Default **sparse** (main agent / fair apple compare):

| Event | Reward |
|-------|--------|
| Eat apple | `+1` |
| Die (wall/body) | `−1` |
| Other steps | `0` |

Code: `_food_reward`, `_death_penalty`, `_shaping_reward` in `snake_env.py`.

**Personalities** change only the reward (same algorithm):

| Mode | Food | Death | Extra |
|------|------|-------|--------|
| `aggressive` | +2 | −0.5 | — |
| `safe` | +0.5 | −3 | +0.01 each step alive |
| `hunter` | +1 | −1 | Strong pull toward food (`0.25 ×` distance improvement) |

Configs: `configs/ppo_snake_{aggressive,safe,hunter}.yaml`.  
Behavior notes: [`phase6/personality_behavior.md`](phase6/personality_behavior.md).

Eval of personalities often uses **sparse** scoring so apple counts stay comparable even if they trained on another reward.

---

## 3. Network size

Training uses SB3 **`MlpPolicy`** (no custom `net_arch` in the long free-space config).

Default MLP (Stable-Baselines3):

- Shared-style MLP extractor → actor & critic heads  
- Typical hidden size: **two layers of 64 units** each for policy and value  
- Output: **4 logits** (actions) → softmax in ONNX export for the demo bars  

Export wrapper: [`src/rlgamelab/export/onnx_export.py`](../src/rlgamelab/export/onnx_export.py)  
(`OnnxablePPOPolicy` → features → MLP → `action_net` → softmax).

Input length must match obs: **17** for `vector_fs`, **12** for `vector`.

---

## 4. PPO hyperparameters (resume / 1M free-space)

From [`configs/ppo_snake_freespace_long.yaml`](../configs/ppo_snake_freespace_long.yaml):

| Setting | Value | Role |
|---------|-------|------|
| Algorithm | PPO | On-policy actor-critic |
| `total_timesteps` | 1_000_000 | How long to train |
| `n_envs` | 8 | Parallel Snake games |
| `learning_rate` | 0.0005 | Step size |
| `n_steps` | 1024 | Rollout length per env before update |
| `batch_size` | 64 | Minibatch size |
| `gamma` | 0.979 | Discount factor |
| Env | grid 10, `max_steps` 300 | Episode length cap |
| `reward_mode` | sparse | Fair apple objective |
| `obs_mode` | vector_fs | 17-dim free-space obs |

Trainer entry: [`src/rlgamelab/training/train.py`](../src/rlgamelab/training/train.py)  
(`python -m rlgamelab.training.train --config …`).

Unspecified PPO knobs (epochs, clip, entropy, GAE λ, …) use **SB3 defaults**.

Multi-seed resume number: [`docs/phase6/multi_seed_freespace_long.md`](phase6/multi_seed_freespace_long.md) → **30.0 ± 0.73** apples vs greedy **17.7**.

---

## 5. How evaluation works

### Held-out episode eval

[`src/rlgamelab/evaluation/evaluate.py`](../src/rlgamelab/evaluation/evaluate.py)

```text
python -m rlgamelab.evaluation.evaluate \
  --model models/.../agent_best.zip \
  --obs-mode vector_fs --reward-mode sparse \
  --grid-size 10 --max-steps 300 \
  --episodes 50 --seed 50000
```

- Loads PPO (or DQN/A2C) zip  
- Runs `N` episodes with `seed + ep` (use a large base like `50_000` so train seeds do not overlap)  
- Reports **mean_score** (apples), max, mean length, mean return  
- Prefer **deterministic** actions for stable numbers  

### Vs greedy baseline

[`scripts/eval_vs_greedy.py`](../scripts/eval_vs_greedy.py) · multi-seed: [`scripts/multi_seed_freespace_long.py`](../scripts/multi_seed_freespace_long.py).

### Behavior (how games end)

[`src/rlgamelab/evaluation/behavior_metrics.py`](../src/rlgamelab/evaluation/behavior_metrics.py) · [`scripts/compare_personality_behavior.py`](../scripts/compare_personality_behavior.py)  
→ wall % / body % / timeout % / mean steps (see personality table above).

### Death heatmap

`python -m rlgamelab.evaluation.death_heatmap` — where deaths cluster on the grid.

### Browser “eval”

The Pages demo does **not** retrain. It runs the frozen ONNX policy and shows live action probabilities. That is a **demo**, not a held-out scientific score.

**Brain dropdown** (`web/models/brains.json`): Final / Early / Mid, personalities, **BC (greedy)**, **Scratch DQN**. Meta line shows held-out apples (+ death mix or greedy-agree); bars use the **selected** model. Zoo: [`scripts/build_brain_zoo.py`](../scripts/build_brain_zoo.py) · depth: [`scripts/run_phase7_aiml_depth.py`](../scripts/run_phase7_aiml_depth.py).

---

## File map (start here)

| Topic | Path |
|-------|------|
| Env + obs + reward | `src/rlgamelab/envs/snake_env.py` |
| Train loop | `src/rlgamelab/training/train.py` |
| Long free-space config | `configs/ppo_snake_freespace_long.yaml` |
| Evaluate | `src/rlgamelab/evaluation/evaluate.py` |
| ONNX export | `src/rlgamelab/export/onnx_export.py` |
| Browser demo | `web/snake.js`, `web/index.html` |
| Brain zoo catalog | `web/models/brains.json` · `scripts/build_brain_zoo.py` |
| Anti-trap story | `docs/writeup-snake-antitrap.md` |
| Project vision | `PROJECT.md` |

---

## 5 questions (check your understanding)

1. What is the difference between **observation** and **reward** in this Snake setup?  
2. Why is the free-space vector **17** numbers instead of **12**, and which part fights self-trapping?  
3. If two agents use the same PPO code but `aggressive` vs `safe` rewards, what is allowed to change, and what stays the same?  
4. What does **gamma ≈ 0.979** encourage the agent to care about, compared to a much smaller gamma?  
5. Why do we evaluate with **held-out seeds** (e.g. `50_000`) instead of only the seeds used in training?

*(Answers live in the sections above — try without scrolling first.)*
