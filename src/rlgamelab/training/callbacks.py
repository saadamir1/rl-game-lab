"""Training callbacks (MLflow metric bridge)."""

from __future__ import annotations

from stable_baselines3.common.callbacks import BaseCallback

from rlgamelab.training.tracking import Tracker


class EvalMetricsBridge(BaseCallback):
    """Log SB3 eval metrics into MLflow when tracking is enabled."""

    def __init__(self, tracker: Tracker, verbose: int = 0):
        super().__init__(verbose)
        self.tracker = tracker

    def _on_step(self) -> bool:
        if not self.tracker.enabled:
            return True
        values = getattr(self.logger, "name_to_value", {}) or {}
        if "eval/mean_reward" in values:
            self.tracker.log_metrics(
                {
                    "eval_mean_reward": float(values["eval/mean_reward"]),
                    "eval_mean_ep_length": float(values.get("eval/mean_ep_length", 0.0)),
                },
                step=int(self.num_timesteps),
            )
        return True
