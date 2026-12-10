import contextlib
from collections.abc import Callable, Sequence
from typing import Any

import jax.random as jr
from flax import nnx

from src.training.checkpointer import Checkpointer
from src.training.steps import make_eval_epoch_fn, make_train_epoch_fn
from src.utils import RankedLogger
from src.utils.logger import Logger, LoggerCollection

log = RankedLogger(__name__, rank_zero_only=True)


class Trainer:
    """JAX / Flax NNX Trainer over HBM-resident datasets."""

    def __init__(
        self,
        max_epochs: int,
        check_val_every_n_epoch: int,
        default_root_dir: str,
        metrics_fn: Callable[[], nnx.MultiMetric],
        make_train_epoch_fn: Callable[..., Callable] = make_train_epoch_fn,
        make_eval_epoch_fn: Callable[..., Callable] = make_eval_epoch_fn,
        logger: Sequence[Logger] | Logger | None = None,
        checkpointer: Checkpointer | None = None,
        fast_dev_run: bool = False,
    ) -> None:
        self.max_epochs = max_epochs
        self.check_val_every_n_epoch = check_val_every_n_epoch
        self.default_root_dir = default_root_dir
        self.fast_dev_run = fast_dev_run
        self.make_train_epoch_fn = make_train_epoch_fn
        self.make_eval_epoch_fn = make_eval_epoch_fn
        self.metrics_fn = metrics_fn
        self._logger_collection = (
            logger if isinstance(logger, LoggerCollection) else LoggerCollection(logger)
        )
        self.loggers = list(self._logger_collection)
        self.checkpointer = checkpointer
        self.callback_metrics: dict[str, float] = {}
        self._eval_fns: dict[Callable, Callable] = {}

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
        train_metrics = self.metrics_fn()
        epochs = 1 if self.fast_dev_run else self.max_epochs
        steps_per_epoch = 1 if self.fast_dev_run else train_dataset.steps_per_epoch

        train_epoch_fn = self.make_train_epoch_fn(
            preprocess_fn=train_dataset.preprocess_fn,
            augment_fn=train_dataset.augment_fn,
        )

        base_key = jr.key(train_dataset.seed)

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

            start_epoch, start_step = divmod(last_step, steps_per_epoch)

            for epoch_idx in range(start_epoch, epochs):
                epoch = epoch_idx + 1
                model.train()
                graphdef, state = nnx.split((model, optimizer, train_metrics))
                state = train_epoch_fn(
                    graphdef,
                    state,
                    train_dataset.images,
                    train_dataset.labels,
                    jr.fold_in(base_key, epoch_idx),
                    steps_per_epoch=steps_per_epoch,
                    batch_size=train_dataset.batch_size,
                    start_step=start_step if epoch_idx == start_epoch else 0,
                )
                nnx.update((model, optimizer, train_metrics), state)
                for name, value in train_metrics.compute().items():
                    self.callback_metrics[f"train/{name}"] = float(value)
                train_metrics.reset()

                if val_dataset is not None and epoch % self.check_val_every_n_epoch == 0:
                    self._store(
                        self._evaluate(model, val_dataset, optimizer=optimizer), prefix="val"
                    )

                if not self.fast_dev_run and self.logger:
                    self.logger.log_metrics(
                        {"epoch": epoch, **self._metrics_with_prefix("train/", "val/")},
                        step=epoch,
                    )

                if use_checkpointer and self.checkpointer is not None:
                    self.checkpointer.save(
                        step=epoch,
                        model=model,
                        optimizer=optimizer,
                        metrics=dict(self.callback_metrics),
                        force=(epoch >= epochs),
                    )

                self._log_line(f"Epoch {epoch}/{epochs}", "train/", "val/")

        return self.callback_metrics

    def validation(
        self,
        model: nnx.Module,
        val_dataset: Any,
        optimizer: nnx.Optimizer | None = None,
    ) -> None:
        self._store(self._evaluate(model, val_dataset, optimizer=optimizer), prefix="val")

    def test(
        self,
        model: nnx.Module,
        test_dataset: Any,
        optimizer: nnx.Optimizer | None = None,
        ckpt_path: str | None = None,
    ) -> dict[str, float]:
        """Run the evaluation loop on the test dataset."""
        if (
            not self.fast_dev_run
            and self.checkpointer is not None
            and (ckpt_path is not None or self.checkpointer.ckptr_dir.exists())
        ):
            if optimizer is not None:
                model, optimizer, _ = self.checkpointer.init_or_restore(
                    model=model, optimizer=optimizer, ckpt_path=ckpt_path
                )
            else:
                model = self.checkpointer.restore_model(model=model, ckpt_path=ckpt_path)

        self._store(self._evaluate(model, test_dataset, optimizer=optimizer), prefix="test")

        if not self.fast_dev_run and self.logger:
            self.logger.log_metrics(self._metrics_with_prefix("test/"))

        self._log_line("Test results", "test/")
        return self.callback_metrics

    def _evaluate(
        self,
        model: nnx.Module,
        dataset: Any,
        optimizer: nnx.Optimizer | None = None,
    ) -> dict[str, float]:
        """Evaluate on every example of ``dataset`` (never drops a remainder batch)."""
        eval_fn = self._eval_fns.get(dataset.preprocess_fn)
        if eval_fn is None:
            eval_fn = self.make_eval_epoch_fn(preprocess_fn=dataset.preprocess_fn)
            self._eval_fns[dataset.preprocess_fn] = eval_fn

        images, labels = dataset.images, dataset.labels
        if self.fast_dev_run:
            images, labels = images[: dataset.batch_size], labels[: dataset.batch_size]

        model.eval()
        metrics = self.metrics_fn()
        graphdef, state = nnx.split((model, metrics))
        opt_state = nnx.as_pure(optimizer.opt_state) if optimizer is not None else None
        state = eval_fn(
            graphdef,
            state,
            images,
            labels,
            batch_size=dataset.batch_size,
            drop_remainder=False,
            opt_state=opt_state,
        )
        nnx.update((model, metrics), state)
        return {name: float(value) for name, value in metrics.compute().items()}

    def _store(self, metrics: dict[str, float], prefix: str) -> None:
        for name, value in metrics.items():
            self.callback_metrics[f"{prefix}/{name}"] = value

    def _metrics_with_prefix(self, *prefixes: str) -> dict[str, float]:
        return {k: v for k, v in self.callback_metrics.items() if k.startswith(prefixes)}

    def _log_line(self, header: str, *prefixes: str) -> None:
        parts = [header] + [
            f"{k}: {v:.4f}" for k, v in self._metrics_with_prefix(*prefixes).items()
        ]
        log.info(" | ".join(parts))
