"""Smoke: BC collect tiny dataset, train 1 epoch, predict."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rlgamelab.imitation.bc import BCConfig, collect_greedy_dataset, eval_bc, train_bc


def test_bc_smoke(tmp_path: Path) -> None:
    cfg = BCConfig(collect_steps=400, epochs=1, batch_size=64, seed=3)
    x, y = collect_greedy_dataset(cfg, out_path=tmp_path / "d.npz")
    assert x.shape[0] == 400
    assert x.shape[1] == 17
    assert y.shape == (400,)
    net = train_bc(x, y, cfg, tmp_path / "bc.pt")
    stats = eval_bc(net, episodes=3, seed=50_000)
    assert "mean_score" in stats
    assert stats["mean_score"] >= 0
