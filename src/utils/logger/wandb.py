import os
from collections.abc import Mapping, Sequence
from typing import Any, Optional, Self

from etils import epath

from src.utils.logger.base import Logger
from src.utils.pylogger import rank_zero_only


def _normalize_optional_str(value: str | None) -> str | None:
    if value is None or value == "":
        return None
    return str(value)


class WandbLogger(Logger):
    """Weights & Biases experiment logger with lazy rank-zero initialization."""

    def __init__(
        self,
        project: str,
        save_dir: str | epath.Path = ".",
        name: str | None = None,
        offline: bool = False,
        id: str | None = None,
        anonymous: str | None = None,
        prefix: str = "",
        entity: str | None = None,
        group: str | None = None,
        tags: Sequence[str] | None = None,
        job_type: str | None = None,
        **kwargs: Any,
    ) -> None:
        self.project = _normalize_optional_str(project)
        self.save_dir = epath.Path(save_dir).expanduser().resolve()
        self.name = _normalize_optional_str(name)
        self.offline = bool(offline)
        self.id = _normalize_optional_str(id)
        self.anonymous = _normalize_optional_str(anonymous)
        self.prefix = prefix
        self.entity = _normalize_optional_str(entity)
        self.group = _normalize_optional_str(group)
        self.tags = [str(t) for t in tags] if tags else None
        self.job_type = _normalize_optional_str(job_type)
        self._kwargs = dict(kwargs)
        self._run: Any | None = None

    @property
    def experiment(self) -> Any:
        if getattr(rank_zero_only, "rank", 0) != 0:
            return None
        if self._run is None:
            try:
                import wandb
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError(
                    "wandb is required for WandbLogger. Install it with `uv sync --extra wandb`."
                ) from exc

            for env_key in list(os.environ):
                if env_key.startswith("WANDB_") and os.environ[env_key].strip() == "":
                    os.environ.pop(env_key, None)

            self.save_dir.mkdir(parents=True, exist_ok=True)
            init_kwargs: dict[str, Any] = {
                "project": self.project,
                "dir": str(self.save_dir),
                "name": self.name,
                "id": self.id,
                "resume": "allow" if self.id is not None else None,
                "anonymous": self.anonymous,
                "entity": self.entity,
                "group": self.group,
                "tags": self.tags,
                "job_type": self.job_type,
                "mode": "offline" if self.offline else None,
                **self._kwargs,
            }
            self._run = wandb.init(**init_kwargs)
        return self._run

    def __enter__(self) -> Self:
        _ = self.experiment
        return self

    @rank_zero_only
    def log_hyperparams(self, params: Mapping[str, Any]) -> None:
        experiment = self.experiment
        if experiment is not None:
            experiment.config.update(dict(params), allow_val_change=True)

    @rank_zero_only
    def log_metrics(
        self,
        metrics: Mapping[str, float],
        step: int | None = None,
    ) -> None:
        experiment = self.experiment
        if experiment is not None:
            prefixed_metrics = self._apply_prefix(metrics, separator="/")
            if step is not None:
                experiment.log(prefixed_metrics, step=step)
            else:
                experiment.log(prefixed_metrics)

    @rank_zero_only
    def finalize(self, status: str = "success") -> None:
        if self._run is not None:
            exit_code = 0 if status == "success" else 1
            self._run.finish(exit_code=exit_code)
            self._run = None
