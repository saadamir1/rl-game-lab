# Add a new game

Goal: plug a new Gymnasium env into the same train / eval / viewer pipeline.

## Steps

1. **Create** `src/rlgamelab/envs/my_game_env.py`
   - Subclass `gymnasium.Env`
   - Define `action_space`, `observation_space`
   - Implement `reset` and `step` → `(obs, reward, terminated, truncated, info)`
   - Keep rewards honest and documented in the module docstring

2. **Register** in `src/rlgamelab/envs/registry.py`
   - Add `"MyGame-v0"` to `LAB_ENV_IDS`
   - Add `register(id=..., entry_point="rlgamelab.envs.my_game_env:MyGameEnv")`

3. **Export** from `src/rlgamelab/envs/__init__.py`

4. **Config** — add `configs/ppo_mygame_quick.yaml`:
   ```yaml
   experiment_name: ppo_mygame_quick
   env:
     id: MyGame-v0
     # env-specific kwargs (grid_size, max_steps, ...)
   total_timesteps: 20000
   n_envs: 4
   ```

5. **Test**
   - `tests/test_registry_envs.py` already parametrizes `LAB_ENV_IDS` + `check_env`
   - Add a small unit test for your game rules (like `tests/test_maze_env.py`)

6. **Train**
   ```powershell
   python -m rlgamelab.training.train --config configs/ppo_mygame_quick.yaml
   ```

## Farama built-ins (no custom env class)

Some showcase games are already in Gymnasium — e.g. **`LunarLander-v3`** (needs `Box2D==2.3.10` on Windows; prefer that package over `box2d-py`).

1. Add a YAML with `env.id: LunarLander-v3` (no lab kwargs).
2. Train / eval with the same entrypoints; GIF via `scripts/record_lunar_gif.py`.
3. Do **not** put Farama ids in `LAB_ENV_IDS` (those are custom lab envs only).

## Templates in this repo

| File | Role |
|------|------|
| `envs/example_env.py` | Tiny 1D Catch — copy-paste skeleton |
| `envs/maze_env.py` | Second real game proving the pipeline |
| `envs/snake_env.py` | Full example with richer obs |
| `configs/ppo_lunar*.yaml` | Farama LunarLander via config only |

## Checklist

- [ ] `check_env` passes
- [ ] Random agent can finish without crashing
- [ ] Config uses `env.id` (no hard-coded Snake in train)
- [ ] README / PROGRESS mention the new game if it is demo-worthy
