from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from rlgamelab.api.app import app
from rlgamelab.api.obs_from_state import vector_obs_from_state
from rlgamelab.envs.snake_env import SnakeEnv
from rlgamelab.zoo.catalog import list_models


def test_vector_obs_matches_env() -> None:
    env = SnakeEnv(grid_size=10, max_steps=300)
    obs, _info = env.reset(seed=0)
    built = vector_obs_from_state(
        10,
        [list(p) for p in env.unwrapped._snake],
        list(env.unwrapped._food),
        int(env.unwrapped._direction),
        int(env.unwrapped._steps),
        300,
        obs_mode="vector",
    )
    assert built.shape == (12,)
    np.testing.assert_allclose(built, obs, atol=1e-5)
    env.close()

    fs = SnakeEnv(grid_size=10, max_steps=300, obs_mode="vector_fs")
    obs_fs, _ = fs.reset(seed=0)
    built_fs = vector_obs_from_state(
        10,
        [list(p) for p in fs.unwrapped._snake],
        list(fs.unwrapped._food),
        int(fs.unwrapped._direction),
        int(fs.unwrapped._steps),
        300,
        obs_mode="vector_fs",
    )
    assert built_fs.shape == (17,)
    np.testing.assert_allclose(built_fs, obs_fs, atol=1e-5)
    fs.close()


def test_zoo_catalog_has_default() -> None:
    models = list_models()
    assert any(m.id == "ppo_snake_freespace_long" for m in models)
    assert any(m.default and m.id == "ppo_snake_freespace_long" for m in models)


def test_health_and_predict_onnx() -> None:
    client = TestClient(app)
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    models = client.get("/v1/models").json()
    assert isinstance(models, list)
    assert len(models) >= 1

    # Default showcase = free-space ONNX (17-dim)
    mid = 5
    snake = [[mid, mid - 1], [mid, mid], [mid, mid + 1]]
    r = client.post(
        "/v1/predict",
        json={
            "model_id": "ppo_snake_freespace_long",
            "state": {
                "grid_size": 10,
                "snake": snake,
                "food": [2, 2],
                "direction": 1,
                "steps": 0,
                "max_steps": 300,
            },
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["action"] in (0, 1, 2, 3)
    assert body["action_name"] in ("up", "right", "down", "left")
    assert body["backend"] in ("onnx", "sb3")

    ex = client.post(
        "/v1/explain",
        json={
            "model_id": "ppo_snake_freespace_long",
            "state": {
                "grid_size": 10,
                "snake": snake,
                "food": [2, 2],
                "direction": 1,
                "steps": 0,
                "max_steps": 300,
            },
        },
    )
    assert ex.status_code == 200, ex.text
    expl = ex.json()
    assert set(expl["action_probs"]) == {"up", "right", "down", "left"}
    assert abs(sum(expl["action_probs"].values()) - 1.0) < 1e-5
