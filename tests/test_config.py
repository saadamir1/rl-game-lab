from rlgamelab.utils.config import deep_merge


def test_deep_merge_nested() -> None:
    base = {"env": {"id": "Snake-v0", "grid_size": 16}, "seed": 1}
    over = {"env": {"grid_size": 12}, "seed": None, "n_envs": 4}
    out = deep_merge(base, over)
    assert out["env"]["id"] == "Snake-v0"
    assert out["env"]["grid_size"] == 12
    assert out["seed"] == 1  # None skipped
    assert out["n_envs"] == 4
