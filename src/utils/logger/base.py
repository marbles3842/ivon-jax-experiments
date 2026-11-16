from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, Optional, Self


class Logger(ABC):
    """Abstract base class for experiment loggers."""

    prefix: str = ""

    def _apply_prefix(
        self,
        metrics: Mapping[str, float],
        separator: str = "/",
    ) -> dict[str, float]:
        if self.prefix:
            return {f"{self.prefix}{separator}{k}": float(v) for k, v in metrics.items()}
        return {str(k): float(v) for k, v in metrics.items()}

    @abstractmethod
    def log_hyperparams(self, params: Mapping[str, Any]) -> None:
        """Record experiment hyperparameters."""

    @abstractmethod
    def log_metrics(
        self,
        metrics: Mapping[str, float],
        step: int | None = None,
    ) -> None:
        """Record scalar metrics at an optional step."""

    def finalize(self, status: str = "success") -> None:
        """Flush and close underlying logging resources."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        status = "failed" if exc_type is not None else "success"
        self.finalize(status=status)
