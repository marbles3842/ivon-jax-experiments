from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Optional, Self

from src.utils.logger.base import Logger
from src.utils.pylogger import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)


class LoggerCollection(Logger):
    """Composite logger that fans out calls across multiple child loggers."""

    def __init__(
        self,
        loggers: Sequence[Logger] | Logger | None = None,
    ) -> None:
        self.prefix = ""
        if loggers is None:
            self._loggers: list[Logger] = []
        elif isinstance(loggers, LoggerCollection):
            self._loggers = list(loggers._loggers)
        elif isinstance(loggers, Logger):
            self._loggers = [loggers]
        else:
            self._loggers = list(loggers)

    def __bool__(self) -> bool:
        return bool(self._loggers)

    def __len__(self) -> int:
        return len(self._loggers)

    def __iter__(self) -> Iterator[Logger]:
        return iter(self._loggers)

    def __getitem__(self, index: int) -> Logger:
        return self._loggers[index]

    def __enter__(self) -> Self:
        for logger in self._loggers:
            logger.__enter__()
        return self

    def log_hyperparams(self, params: Mapping[str, Any]) -> None:
        for logger in self._loggers:
            logger.log_hyperparams(params)

    def log_metrics(
        self,
        metrics: Mapping[str, float],
        step: int | None = None,
    ) -> None:
        for logger in self._loggers:
            logger.log_metrics(metrics, step=step)

    def finalize(self, status: str = "success") -> None:
        first_exc: BaseException | None = None
        for logger in self._loggers:
            try:
                logger.finalize(status=status)
            except Exception as exc:  # noqa: BLE001
                log.error(f"Error finalizing logger {logger!r}: {exc}")
                if first_exc is None:
                    first_exc = exc
        if first_exc is not None:
            raise first_exc
