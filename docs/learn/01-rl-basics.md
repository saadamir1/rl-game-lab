# 01 — RL basics

**In short:** The agent sees an **observation**, picks an **action**, gets a **reward**, and repeats until the **episode** ends. Nobody labels the “correct” move.

## Compared to other ML

| Type | Data | Goal | Snake example |
|------|------|------|----------------|
| Supervised | Features + labels | Predict the answer | “Was this move correct?” (we do **not** have that) |
| Unsupervised | Features only | Find structure | Cluster board states (not this project) |
| **Reinforcement** | Agent creates data by playing | Maximize reward over time | Play Snake; eat apples; avoid death |

In RL the observation is the **features**. There is no separate label column.

## Core terms (Snake)

| Term | Plain meaning | Here |
|------|---------------|------|
| **Environment** | The world / rules | `SnakeEnv` — grid, apple, collisions, time limit |
| **Observation** | Numbers describing the situation | 17 floats (`vector_fs`) |
| **Action** | What the agent can do | Up, right, down, left |
| **Reward** | Score signal after a step | e.g. +1 apple, −1 death (sparse) |
| **Episode** | One full game | Until wall, body, timeout, or rare win |
| **Policy** | Mapping obs → action probabilities | The trained neural net |

**Example:** Head at (3,4), apple at (7,4), open board. Observation encodes danger, facing, food Δ, free space, … Policy outputs four probabilities; agent samples or takes the top action.

## Observation ≠ action

- **Actions** = the four moves.  
- **Observation** = the dashboard used to *choose* among those moves.

Saying “obs means possible moves” mixes the two. Moves are actions; obs is the input.

## Policy vs training

While **playing**, the policy does one forward pass: 17 numbers → 4 probabilities. No search tree of futures.

While **training**, the algorithm (PPO) adjusts weights using recorded rewards so better moves become more likely. That is where foresight (via gamma) enters — see next file.

## Code

- Env: [`src/rlgamelab/envs/snake_env.py`](../../src/rlgamelab/envs/snake_env.py)  
- Train: [`src/rlgamelab/training/train.py`](../../src/rlgamelab/training/train.py)
