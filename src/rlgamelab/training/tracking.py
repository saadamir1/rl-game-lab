"""Optional experiment tracking (MLflow). Disabled unless config enables it."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class Tracker:
    """Thin wrapper so train.py stays clean when tracking is off."""

    def __init__(self, enabled: bool, experiment_name: str, tracking_uri: str | None):
        self.enabled = enabled
        self._run = None
        if not enabled:
            return
        try:
            import mlflow

            if tracking_uri:
                mlflow.set_tracking_uri(tracking_uri)
            else:
                # Local file store under logs/mlruns (gitignored via logs/)
                Path("logs/mlruns").mkdir(parents=True, exist_ok=True)
                mlflow.set_tracking_uri(Path("logs/mlruns").resolve().as_uri())
            mlflow.set_experiment(experiment_name)
            self._run = mlflow.start_run(run_name=experiment_name)
            logger.info("MLflow run started — uri=%s", mlflow.get_tracking_uri())
        except ImportError:
            logger.warning("mlflow not installed; tracking disabled (pip install mlflow)")
            self.enabled = False
        except Exception as exc:  # noqa: BLE001 — soft-fail tracking
            logger.warning("MLflow failed to start: %s", exc)
            self.enabled = False

    def log_params(self, params: dict[str, Any]) -> None:
        if not self.enabled:
            return
        import mlflow

        safe: dict[str, Any] = {}
        for key, value in params.items():
            if isinstance(value, (int, float, bool)):
                safe[key] = value
            else:
                safe[key] = str(value)[:250]
        mlflow.log_params(safe)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        if not self.enabled:
            return
        import mlflow

        mlflow.log_metrics(metrics, step=step)

    def log_artifact(self, path: Path) -> None:
        if not self.enabled or not path.exists():
            return
        import mlflow

        mlflow.log_artifact(str(path))

    def close(self) -> None:
        if not self.enabled:
            return
        try:
            import mlflow

            mlflow.end_run()
        except Exception:  # noqa: BLE001
            pass
