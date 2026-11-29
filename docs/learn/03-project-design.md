# 03 — Project design

**In short:** Snake is a Gymnasium env with configurable observation and reward. The Pages demo uses **17-dim free-space** obs and the **sparse** apple objective for the main agent.

## Environment

[`src/rlgamelab/envs/snake_env.py`](../../src/rlgamelab/envs/snake_env.py)

| Setting | Resume / Pages default |
|---------|------------------------|
| Grid | 10×10 |
| `max_steps` | 300 |
| Actions | 4 (up / right / down / left) |
| `obs_mode` | `vector_fs` |
| `reward_mode` | `sparse` (main agent) |

## Observation: 12 vs 17

| Mode | Dim | Contents |
|------|-----|----------|
| `vector` | 12 | Danger (4), facing (4), food Δ (2), length, steps left |
| **`vector_fs`** | **17** | Above + **free-space fraction for each move (4)** + **tail distance (1)** |

Free-space is a **flood-fill** in the env code, not a search inside the neural net. The agent only *reads* those numbers.

**Self-trapping:** the snake coils into a pocket where every next cell is body/wall. Free-space features let the policy see that a move leaves almost no reachable board *before* it commits.

Browser rebuilds the same vector in [`web/snake.js`](../../web/snake.js); API mirror: [`src/rlgamelab/api/obs_from_state.py`](../../src/rlgamelab/api/obs_from_state.py).

## Rewards

| Mode | Food | Death | Extra |
|------|------|-------|--------|
| `sparse` | +1 | −1 | — |
| `aggressive` | +2 | −0.5 | — |
| `safe` | +0.5 | −3 | +0.01 per alive step |
| `hunter` | +1 | −1 | `0.25 ×` distance improvement toward food |

Verified in `_food_reward` / `_death_penalty` / `_shaping_reward` in `snake_env.py`.

**Personalities** = same PPO + same obs, **only reward changes**.

## Configs and folders

| Path | Role |
|------|------|
| `configs/ppo_snake_freespace_long.yaml` | Main 1M free-space train |
| `configs/ppo_snake_{hunter,safe,aggressive}_fs.yaml` | Personality 1M on `vector_fs` |
| `models/…/agent_best.zip` | SB3 checkpoint |
| `web/models/*.onnx` | Browser policies |
| `web/models/brains.json` | Demo Brain dropdown catalog |
| `scripts/build_brain_zoo.py` | Export + personality train helper |

## Data flow (demo)

1. Train in Python → `agent_best.zip`  
2. Export → `snake_ppo.onnx` (policy + softmax)  
3. Pages loads ONNX; JS runs the same game + 17-dim obs  
4. Prob bars = selected brain’s action probabilities  

Training does **not** happen in the browser.
