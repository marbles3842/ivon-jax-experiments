import contextlib
import itertools
from collections.abc import Callable, Sequence
from typing import Any, Dict, Optional

from flax import nnx

from src.training.checkpointer import Checkpointer
from src.utils import RankedLogger
from src.utils.logger import Logger, LoggerCollection

log = RankedLogger(__name__, rank_zero_only=True)


class Trainer:
    """Custom JAX / Flax NNX Trainer with injectable train, eval, and metric functions."""

    def __init__(
        self,
        max_epochs: int,
        check_val_every_n_epoch: int,
        default_root_dir: str,
        train_step_fn: Callable,
        eval_step_fn: Callable,
        metrics_fn: Callable[[], nnx.MultiMetric],
        logger: Sequence[Logger] | Logger | None = None,
        checkpointer: Checkpointer | None = None,
        fast_dev_run: bool = False,
    ) -> None:
        self.max_epochs = max_epochs
        self.check_val_every_n_epoch = check_val_every_n_epoch
        self.default_root_dir = default_root_dir
        self.fast_dev_run = fast_dev_run
        self.train_step_fn = train_step_fn
        self.eval_step_fn = eval_step_fn
        self.metrics_fn = metrics_fn
        self._logger_collection = (
            logger if isinstance(logger, LoggerCollection) else LoggerCollection(logger)
        )
        self.loggers = list(self._logger_collection)
        self.checkpointer = checkpointer
        self.callback_metrics: dict[str, float] = {}

    @property
    def logger(self) -> LoggerCollection:
        return self._logger_collection

    def fit(
        self,
        model: nnx.Module,
        optimizer: nnx.Optimizer,
        train_dataset: Any,
        val_dataset: Any | None = None,
        ckpt_path: str | None = None,
    ) -> dict[str, float]:
        """Run the training and validation loop."""
        model.train()
        train_metrics = self.metrics_fn()

        epochs = 1 if self.fast_dev_run else self.max_epochs

        train_loader = (
            train_dataset.loader() if hasattr(train_dataset, "loader") else train_dataset
        )

        scan_steps = getattr(train_dataset, "scan_steps", 1)
        chunks_per_epoch = (
            1
            if self.fast_dev_run
            else getattr(train_dataset, "chunks_per_epoch", train_dataset.steps_per_epoch)
        )

        use_checkpointer = self.checkpointer is not None and not self.fast_dev_run
        ckpt_ctx = self.checkpointer if use_checkpointer else contextlib.nullcontext()

        with ckpt_ctx:
            last_step = 0
            if use_checkpointer and self.checkpointer is not None:
                model, optimizer, last_step = self.checkpointer.init_or_restore(
                    model=model,
                    optimizer=optimizer,
                    ckpt_path=ckpt_path,
                )

            last_chunk = last_step // scan_steps
            if last_chunk // chunks_per_epoch >= epochs:
                return self.callback_metrics

            graphdef, state = nnx.split((model, optimizer, train_metrics))

            sliced_loader = itertools.islice(train_loader, last_chunk, None)
            for chunk_idx, batch in enumerate(sliced_loader, start=last_chunk):
                data, labels = batch
                state = self.train_step_fn(graphdef, state, data, labels)

                epoch = chunk_idx // chunks_per_epoch + 1
                if (chunk_idx + 1) % chunks_per_epoch == 0:
                    nnx.update((model, optimizer, train_metrics), state)
                    for name, value in train_metrics.compute().items():
                        self.callback_metrics[f"train/{name}"] = float(value)
                    train_metrics.reset()

                    if val_dataset is not None and epoch % self.check_val_every_n_epoch == 0:
                        self.validation(model=model, val_dataset=val_dataset)
                        model.train()

                    if not self.fast_dev_run and self.logger:
                        epoch_metrics = {
                            "epoch": epoch,
                            **{
                                k: v
                                for k, v in self.callback_metrics.items()
                                if k.startswith(("train/", "val/"))
                            },
                        }
                        self.logger.log_metrics(epoch_metrics, step=epoch)

                    if use_checkpointer and self.checkpointer is not None:
                        self.checkpointer.save(
                            step=epoch,
                            model=model,
                            optimizer=optimizer,
                            metrics=dict(self.callback_metrics),
                            force=(epoch >= epochs),
                        )

                    log_parts = [f"Epoch {epoch}/{epochs}"]
                    for k, v in self.callback_metrics.items():
                        if k.startswith(("train/", "val/")):
                            log_parts.append(f"{k}: {v:.4f}")
                    log.info(" | ".join(log_parts))

                    if epoch >= epochs:
                        break

                    graphdef, state = nnx.split((model, optimizer, train_metrics))

        return self.callback_metrics

    def validation(self, model: nnx.Module, val_dataset: Any):
        model.eval()
        val_metrics = self.metrics_fn()

        val_loader = val_dataset.loader() if hasattr(val_dataset, "loader") else val_dataset
        graphdef, state = nnx.split((model, val_metrics))

        for data, labels in val_loader:
            state = self.eval_step_fn(graphdef, state, data, labels)
            if self.fast_dev_run:
                break
        nnx.update((model, val_metrics), state)
        for name, value in val_metrics.compute().items():
            self.callback_metrics[f"val/{name}"] = float(value)

    def test(
        self,
        model: nnx.Module,
        test_dataset: Any,
        ckpt_path: str | None = None,
    ) -> dict[str, float]:
        """Run the evaluation loop on the test dataset."""
        if (
            not self.fast_dev_run
            and self.checkpointer is not None
            and (ckpt_path is not None or self.checkpointer.ckptr_dir.exists())
        ):
            model = self.checkpointer.restore_model(model=model, ckpt_path=ckpt_path)

        test_metrics = self.metrics_fn()
        model.eval()
        test_loader = test_dataset.loader() if hasattr(test_dataset, "loader") else test_dataset
        graphdef, state = nnx.split((model, test_metrics))
        for data, labels in test_loader:
            state = self.eval_step_fn(graphdef, state, data, labels)
            if self.fast_dev_run:
                break
        nnx.update((model, test_metrics), state)

        for name, value in test_metrics.compute().items():
            self.callback_metrics[f"test/{name}"] = float(value)

        if not self.fast_dev_run and self.logger:
            test_metrics_dict = {
                k: v for k, v in self.callback_metrics.items() if k.startswith("test/")
            }
            self.logger.log_metrics(test_metrics_dict)

        log_parts = ["Test results"]
        for k, v in self.callback_metrics.items():
            if k.startswith("test/"):
                log_parts.append(f"{k}: {v:.4f}")
        log.info(" | ".join(log_parts))

        return self.callback_metrics
