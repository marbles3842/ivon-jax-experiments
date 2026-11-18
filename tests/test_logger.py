import csv
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Optional, Tuple
from unittest.mock import MagicMock

import jax
import jax.numpy as jnp
import optax
import pytest
import wandb
from etils import epath
from flax import nnx
from hydra import compose, initialize
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from src.models.components.simple_dense_net import SimpleDenseNet
from src.training import Trainer
from src.training.metrics import create_metrics
from src.training.steps import eval_step, train_step
from src.utils import instantiate_loggers, log_hyperparameters
from src.utils.logger import CSVLogger, Logger, LoggerCollection, WandbLogger

_INPUT_SIZE = 16
_NUM_CLASSES = 4
_BATCH_SIZE = 4


class _SyntheticDataset:
    """Deterministic in-memory dataset matching the loader/steps_per_epoch interface."""

    def __init__(
        self,
        steps_per_epoch: int,
        num_epochs: int = 1,
        seed: int = 0,
    ) -> None:
        self.steps_per_epoch = steps_per_epoch
        total_steps = steps_per_epoch * num_epochs
        base_key = jax.random.key(seed)
        batches: list[tuple[jax.Array, jax.Array]] = []
        for step in range(total_steps):
            step_key = jax.random.fold_in(base_key, step)
            x_key, y_key = jax.random.split(step_key)
            x = jax.random.normal(x_key, (_BATCH_SIZE, _INPUT_SIZE), dtype=jnp.float32)
            y = jax.random.randint(
                y_key, (_BATCH_SIZE,), minval=0, maxval=_NUM_CLASSES, dtype=jnp.int32
            )
            batches.append((x, y))
        self._batches = batches

    def loader(self) -> Iterator[tuple[jax.Array, jax.Array]]:
        return iter(self._batches)


class _RecordingLogger(Logger):
    """In-memory test double recording all Logger lifecycle and logging calls."""

    def __init__(self, fail_on_finalize: bool = False) -> None:
        self.entered: int = 0
        self.hparams: list[dict[str, Any]] = []
        self.metrics: list[tuple[dict[str, float], int | None]] = []
        self.finalized_statuses: list[str] = []
        self.fail_on_finalize = fail_on_finalize

    def __enter__(self) -> "_RecordingLogger":
        self.entered += 1
        return self

    def log_hyperparams(self, params: Mapping[str, Any]) -> None:
        self.hparams.append(dict(params))

    def log_metrics(
        self,
        metrics: Mapping[str, float],
        step: int | None = None,
    ) -> None:
        self.metrics.append((dict(metrics), step))

    def finalize(self, status: str = "success") -> None:
        self.finalized_statuses.append(status)
        if self.fail_on_finalize:
            raise RuntimeError("boom during finalize")


def _make_model(seed: int = 0) -> SimpleDenseNet:
    return SimpleDenseNet(
        rngs=nnx.Rngs(seed),
        input_size=_INPUT_SIZE,
        lin1_size=8,
        lin2_size=8,
        lin3_size=8,
        output_size=_NUM_CLASSES,
    )


def _make_model_and_optimizer(
    seed: int = 0, lr: float = 1e-2
) -> tuple[SimpleDenseNet, nnx.Optimizer]:
    model = _make_model(seed=seed)
    optimizer = nnx.Optimizer(model, optax.adam(lr), wrt=nnx.Param)
    return model, optimizer


def _make_trainer(
    max_epochs: int,
    root_dir: Path,
    logger: Sequence[Logger] | Logger | None = None,
    fast_dev_run: bool = False,
) -> Trainer:
    return Trainer(
        max_epochs=max_epochs,
        check_val_every_n_epoch=1,
        default_root_dir=str(root_dir),
        train_step_fn=train_step,
        eval_step_fn=eval_step,
        metrics_fn=create_metrics,
        logger=logger,
        fast_dev_run=fast_dev_run,
    )


def test_logger_collection_fanout_and_exception_teardown() -> None:
    empty = LoggerCollection(None)
    assert not empty
    assert len(empty) == 0

    rec1 = _RecordingLogger()
    rec2 = _RecordingLogger()
    collection = LoggerCollection([rec1, rec2])

    assert bool(collection) is True
    assert len(collection) == 2
    assert list(collection) == [rec1, rec2]
    assert collection[0] is rec1
    assert collection[1] is rec2

    with collection as entered:
        assert entered is collection
        collection.log_hyperparams({"lr": 1e-3})
        collection.log_metrics({"train/loss": 0.5}, step=1)

    for rec in (rec1, rec2):
        assert rec.entered == 1
        assert rec.hparams == [{"lr": 1e-3}]
        assert rec.metrics == [({"train/loss": 0.5}, 1)]
        assert rec.finalized_statuses == ["success"]

    # Exception inside context block passes status="failed" to all children
    err_rec1 = _RecordingLogger()
    err_rec2 = _RecordingLogger()
    err_collection = LoggerCollection([err_rec1, err_rec2])
    with pytest.raises(ValueError, match="training failed"):
        with err_collection:
            raise ValueError("training failed")

    assert err_rec1.finalized_statuses == ["failed"]
    assert err_rec2.finalized_statuses == ["failed"]

    # If one logger raises in finalize(), remaining loggers still finalize
    bad_rec = _RecordingLogger(fail_on_finalize=True)
    good_rec = _RecordingLogger()
    mixed_collection = LoggerCollection([bad_rec, good_rec])
    with pytest.raises(RuntimeError, match="boom during finalize"):
        mixed_collection.finalize(status="success")

    assert bad_rec.finalized_statuses == ["success"]
    assert good_rec.finalized_statuses == ["success"]


def test_csv_logger_writes_hparams_and_metrics(tmp_path: Path) -> None:
    csv_logger = CSVLogger(save_dir=tmp_path, name="csv", prefix="exp")
    assert not csv_logger.log_dir.exists()

    with csv_logger:
        assert csv_logger.log_dir.exists()
        csv_logger.log_hyperparams({"lr": 0.01, "model": {"hidden": 32}})
        csv_logger.log_metrics({"epoch": 1, "train/loss": 0.8, "val/loss": 0.7}, step=1)
        csv_logger.log_metrics({"epoch": 2, "train/loss": 0.4, "val/loss": 0.5}, step=2)
        csv_logger.log_metrics({"test/loss": 0.35, "test/accuracy": 0.9}, step=None)

    assert csv_logger.hparams_file.exists()
    loaded_hparams = OmegaConf.load(str(csv_logger.hparams_file))
    assert loaded_hparams.lr == pytest.approx(0.01)
    assert loaded_hparams.model.hidden == 32

    assert csv_logger.metrics_file.exists()
    with csv_logger.metrics_file.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames

    assert fieldnames == [
        "step",
        "exp/epoch",
        "exp/train/loss",
        "exp/val/loss",
        "exp/test/loss",
        "exp/test/accuracy",
    ]
    assert len(rows) == 3
    assert rows[0]["step"] == "1"
    assert float(rows[0]["exp/train/loss"]) == pytest.approx(0.8)
    assert float(rows[0]["exp/val/loss"]) == pytest.approx(0.7)
    assert rows[0]["exp/test/loss"] == ""

    assert rows[1]["step"] == "2"
    assert float(rows[1]["exp/train/loss"]) == pytest.approx(0.4)

    assert rows[2]["step"] == ""
    assert rows[2]["exp/train/loss"] == ""
    assert float(rows[2]["exp/test/loss"]) == pytest.approx(0.35)
    assert float(rows[2]["exp/test/accuracy"]) == pytest.approx(0.9)


def test_wandb_logger_lazy_init_prefix_and_finalize_mocked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mock_run = MagicMock()
    mock_init = MagicMock(return_value=mock_run)
    monkeypatch.setattr(wandb, "init", mock_init)

    wb_logger = WandbLogger(
        project="test-proj",
        save_dir=tmp_path,
        name="",
        offline=True,
        id="run-123",
        anonymous="",
        prefix="fold0",
        entity="",
        group="grp",
        tags=["t1", "t2"],
        job_type="",
    )

    # Lazy: wandb.init must not be called in __init__
    mock_init.assert_not_called()
    assert wb_logger._run is None

    with wb_logger:
        mock_init.assert_called_once_with(
            project="test-proj",
            dir=str(epath.Path(tmp_path).expanduser().resolve()),
            name=None,
            id="run-123",
            resume="allow",
            anonymous=None,
            entity=None,
            group="grp",
            tags=["t1", "t2"],
            job_type=None,
            mode="offline",
        )
        wb_logger.log_hyperparams({"batch_size": 64})
        mock_run.config.update.assert_called_once_with({"batch_size": 64}, allow_val_change=True)

        wb_logger.log_metrics({"train/loss": 0.25}, step=3)
        mock_run.log.assert_called_once_with({"fold0/train/loss": 0.25}, step=3)

        mock_run.log.reset_mock()
        wb_logger.log_metrics({"test/accuracy": 0.95})
        mock_run.log.assert_called_once_with({"fold0/test/accuracy": 0.95})

    mock_run.finish.assert_called_once_with(exit_code=0)
    assert wb_logger._run is None

    # Exception teardown passes exit_code=1
    mock_run.reset_mock()
    mock_init.reset_mock()
    wb_logger_fail = WandbLogger(project="test-proj", save_dir=tmp_path, offline=True)
    with pytest.raises(RuntimeError, match="crash"):
        with wb_logger_fail:
            raise RuntimeError("crash")

    mock_run.finish.assert_called_once_with(exit_code=1)
    assert wb_logger_fail._run is None


def test_wandb_logger_offline_integration(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    monkeypatch.delenv("WANDB_ENTITY", raising=False)
    monkeypatch.delenv("WANDB_RUN_ID", raising=False)
    train_dataset = _SyntheticDataset(steps_per_epoch=2, num_epochs=2, seed=101)
    val_dataset = _SyntheticDataset(steps_per_epoch=2, num_epochs=1, seed=102)
    test_dataset = _SyntheticDataset(steps_per_epoch=2, num_epochs=1, seed=103)

    csv_logger = CSVLogger(save_dir=tmp_path, name="csv")
    wb_logger = WandbLogger(
        project="test-jax-hydra-template",
        save_dir=tmp_path,
        offline=True,
        prefix="exp",
        tags=["unit"],
    )
    model, optimizer = _make_model_and_optimizer(seed=7)
    trainer = _make_trainer(
        max_epochs=2,
        root_dir=tmp_path,
        logger=[csv_logger, wb_logger],
    )

    cfg = OmegaConf.create(
        {
            "model": {"name": "simple_dense"},
            "data": {"batch_size": _BATCH_SIZE},
            "trainer": {"max_epochs": 2},
            "task_name": "train",
            "tags": ["unit"],
            "ckpt_path": None,
            "seed": 7,
        }
    )

    with trainer.logger:
        log_hyperparameters({"cfg": cfg, "model": model, "trainer": trainer})
        trainer.fit(
            model=model,
            optimizer=optimizer,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
        )
        trainer.test(model=model, test_dataset=test_dataset)

    assert wandb.run is None
    assert wb_logger._run is None

    wandb_dir = tmp_path / "wandb"
    assert wandb_dir.exists()
    offline_runs = list(wandb_dir.glob("offline-run-*"))
    assert len(offline_runs) == 1

    assert csv_logger.hparams_file.exists()
    hparams_saved = OmegaConf.load(str(csv_logger.hparams_file))
    assert hparams_saved["model/params/total"] > 0

    assert csv_logger.metrics_file.exists()
    with csv_logger.metrics_file.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # 2 training epochs + 1 test row
    assert len(rows) == 3
    assert rows[0]["step"] == "1"
    assert rows[0]["train/loss"] != ""
    assert rows[0]["val/loss"] != ""
    assert rows[1]["step"] == "2"
    assert rows[2]["step"] == ""
    assert rows[2]["test/loss"] != ""
    assert rows[2]["test/accuracy"] != ""


def test_trainer_fast_dev_run_skips_loggers(tmp_path: Path) -> None:
    train_dataset = _SyntheticDataset(steps_per_epoch=3, num_epochs=2, seed=201)
    val_dataset = _SyntheticDataset(steps_per_epoch=2, num_epochs=1, seed=202)
    test_dataset = _SyntheticDataset(steps_per_epoch=2, num_epochs=1, seed=203)

    rec_logger = _RecordingLogger()
    csv_logger = CSVLogger(save_dir=tmp_path, name="csv")
    model, optimizer = _make_model_and_optimizer(seed=9)
    trainer = _make_trainer(
        max_epochs=2,
        root_dir=tmp_path,
        logger=[rec_logger, csv_logger],
        fast_dev_run=True,
    )

    cfg = OmegaConf.create(
        {
            "model": {"name": "simple_dense"},
            "data": {"batch_size": _BATCH_SIZE},
            "trainer": {"max_epochs": 2},
        }
    )

    log_hyperparameters({"cfg": cfg, "model": model, "trainer": trainer})
    trainer.fit(
        model=model,
        optimizer=optimizer,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
    )
    trainer.test(model=model, test_dataset=test_dataset)

    assert rec_logger.entered == 0
    assert rec_logger.hparams == []
    assert rec_logger.metrics == []
    assert rec_logger.finalized_statuses == []
    assert not (tmp_path / "csv").exists()


def test_hydra_logger_configs_instantiation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    GlobalHydra.instance().clear()
    try:
        monkeypatch.delenv("WANDB_PROJECT", raising=False)
        monkeypatch.delenv("WANDB_RUN_ID", raising=False)
        monkeypatch.delenv("WANDB_ENTITY", raising=False)

        with initialize(version_base="1.3", config_path="../configs"):
            base_overrides = [
                f"paths.root_dir={tmp_path}",
                f"paths.output_dir={tmp_path}",
            ]

            cfg_default = compose(
                config_name="train.yaml",
                overrides=base_overrides,
            )
            loggers_default = instantiate_loggers(cfg_default.get("logger"))
            assert len(loggers_default) == 1
            assert isinstance(loggers_default[0], CSVLogger)
            assert loggers_default[0].log_dir == epath.Path(tmp_path / "csv")

            cfg_wandb = compose(
                config_name="train.yaml",
                overrides=[*base_overrides, "logger=wandb"],
            )
            loggers_wandb = instantiate_loggers(cfg_wandb.get("logger"))
            assert len(loggers_wandb) == 1
            assert isinstance(loggers_wandb[0], WandbLogger)
            assert loggers_wandb[0].project == "jax-hydra-template"
            assert loggers_wandb[0].id is None
            assert loggers_wandb[0].entity is None
            assert loggers_wandb[0]._run is None

            # Verify .env / environment variable overrides for W&B
            monkeypatch.setenv("WANDB_PROJECT", "custom-env-project")
            monkeypatch.setenv("WANDB_RUN_ID", "env-run-42")
            monkeypatch.setenv("WANDB_ENTITY", "env-team")
            cfg_wandb_env = compose(
                config_name="train.yaml",
                overrides=[*base_overrides, "logger=wandb"],
            )
            loggers_wandb_env = instantiate_loggers(cfg_wandb_env.get("logger"))
            assert len(loggers_wandb_env) == 1
            assert isinstance(loggers_wandb_env[0], WandbLogger)
            assert loggers_wandb_env[0].project == "custom-env-project"
            assert loggers_wandb_env[0].id == "env-run-42"
            assert loggers_wandb_env[0].entity == "env-team"

            cfg_many = compose(
                config_name="train.yaml",
                overrides=[*base_overrides, "logger=many_loggers"],
            )
            loggers_many = instantiate_loggers(cfg_many.get("logger"))
            assert len(loggers_many) == 2
            assert isinstance(loggers_many[0], CSVLogger)
            assert isinstance(loggers_many[1], WandbLogger)

            cfg_none = compose(
                config_name="train.yaml",
                overrides=[*base_overrides, "logger=none"],
            )
            assert instantiate_loggers(cfg_none.get("logger")) == []

            cfg_debug = compose(
                config_name="train.yaml",
                overrides=[*base_overrides, "debug=default"],
            )
            assert instantiate_loggers(cfg_debug.get("logger")) == []
    finally:
        GlobalHydra.instance().clear()
