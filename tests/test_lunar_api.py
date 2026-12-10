"""Lunar live-play API smoke (needs trained model + Box2D)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from rlgamelab.api.app import app
from rlgamelab.api.lunar_play import EASY_MODEL, HARD_MODEL, lunar_play


pytestmark = pytest.mark.skipif(
    not (HARD_MODEL.exists() or EASY_MODEL.exists()),
    reason="no lunar checkpoint trained yet",
)


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


def test_lunar_status(client: TestClient) -> None:
    r = client.get("/v1/lunar/status")
    assert r.status_code == 200
    body = r.json()
    assert body["available"] is True
    assert body["env_id"] == "LunarLander-v3"


def test_lunar_reset_and_agent_step(client: TestClient) -> None:
    r = client.post("/v1/lunar/reset", json={"seed": 7, "difficulty": "standard"})
    assert r.status_code == 200
    s = r.json()
    assert s["outcome"] == "flying"
    assert s["difficulty"] == "standard"
    assert len(s["observation"]) == 8
    sid = s["session_id"]

    r2 = client.post(
        "/v1/lunar/step",
        json={"session_id": sid, "mode": "agent", "deterministic": True},
    )
    assert r2.status_code == 200
    s2 = r2.json()
    assert s2["steps"] == 1
    assert s2["action_name"] in ("noop", "left", "main", "right")
    lunar_play.close(sid)


def test_lunar_hard_reset_has_tight_pad(client: TestClient) -> None:
    r = client.post("/v1/lunar/reset", json={"seed": 3, "difficulty": "hard"})
    assert r.status_code == 200
    s = r.json()
    assert s["difficulty"] == "hard"
    assert abs(s["pad_x1"]) <= 0.11
    lunar_play.close(s["session_id"])
