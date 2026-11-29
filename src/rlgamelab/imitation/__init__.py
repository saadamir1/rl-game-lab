"""Imitation learning (behavioral cloning) for Snake."""

from rlgamelab.imitation.bc import (
    BCConfig,
    collect_greedy_dataset,
    eval_bc,
    export_bc_onnx,
    train_bc,
)

__all__ = [
    "BCConfig",
    "collect_greedy_dataset",
    "train_bc",
    "eval_bc",
    "export_bc_onnx",
]
