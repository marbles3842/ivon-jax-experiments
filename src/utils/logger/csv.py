import csv
from collections.abc import Mapping
from typing import Any, Optional, Self

from etils import epath
from omegaconf import OmegaConf

from src.utils.logger.base import Logger
from src.utils.pylogger import rank_zero_only


class CSVLogger(Logger):
    """Local filesystem logger writing hyperparameters to YAML and metrics to CSV."""

    def __init__(
        self,
        save_dir: str | epath.Path,
        name: str = "csv",
        prefix: str = "",
    ) -> None:
        self.save_dir = epath.Path(save_dir).expanduser().resolve()
        self.name = name
        self.prefix = prefix
        self.log_dir = self.save_dir / name
        self.hparams_file = self.log_dir / "hparams.yaml"
        self.metrics_file = self.log_dir / "metrics.csv"
        self._rows: list[dict[str, Any]] = []
        self._fieldnames: list[str] = []

    @rank_zero_only
    def _ensure_log_dir(self) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def __enter__(self) -> Self:
        self._ensure_log_dir()
        return self

    @rank_zero_only
    def log_hyperparams(self, params: Mapping[str, Any]) -> None:
        self._ensure_log_dir()
        with self.hparams_file.open("w", encoding="utf-8") as f:
            OmegaConf.save(OmegaConf.create(dict(params)), f)

    @rank_zero_only
    def log_metrics(
        self,
        metrics: Mapping[str, float],
        step: int | None = None,
    ) -> None:
        self._ensure_log_dir()
        row: dict[str, Any] = dict(self._apply_prefix(metrics))
        row["step"] = step
        self._rows.append(row)

        if not self._fieldnames:
            self._fieldnames = ["step"]

        new_keys = [k for k in row.keys() if k not in self._fieldnames]
        if new_keys or not self.metrics_file.exists():
            self._fieldnames.extend(new_keys)
            with self.metrics_file.open("w", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self._fieldnames, lineterminator="\n")
                writer.writeheader()
                writer.writerows(self._rows)
                f.flush()
        else:
            with self.metrics_file.open("a", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self._fieldnames, lineterminator="\n")
                writer.writerow(row)
                f.flush()
