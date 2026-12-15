import contextlib
from typing import Any

import hydra
import rootutils
from flax import nnx
from omegaconf import DictConfig

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.training import Checkpointer, Trainer
from src.utils import (
    RankedLogger,
    extras,
    instantiate_loggers,
    log_hyperparameters,
    task_wrapper,
)

log = RankedLogger(__name__, rank_zero_only=True)


@task_wrapper
def evaluate(cfg: DictConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluates given checkpoint on a test dataset.

    This method is wrapped in optional @task_wrapper decorator, that controls the behavior during
    failure. Useful for multiruns, saving info about the crash, etc.

    :param cfg: DictConfig configuration composed by Hydra.
    :return: Tuple[dict, dict] with metrics and dict with all instantiated objects.
    """
    assert cfg.ckpt_path

    rngs = nnx.Rngs(cfg.get("seed") or 0)

    log.info(f"Instantiating datasets <{cfg.data._target_}>")
    dataset_factory = hydra.utils.instantiate(cfg.data)
    test_dataset = dataset_factory(split="test")

    log.info(f"Instantiating model <{cfg.model.net._target_}>")
    model: nnx.Module = hydra.utils.instantiate(cfg.model.net, rngs=rngs)

    optimizer: nnx.Optimizer | None = None
    if cfg.model.get("optimizer"):
        log.info(f"Instantiating optimizer <{cfg.model.optimizer._target_}>")
        tx = hydra.utils.instantiate(cfg.model.optimizer)
        optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)

    log.info("Instantiating loggers...")
    logger: list[Any] = instantiate_loggers(cfg.get("logger"))

    checkpointer: Checkpointer | None = (
        hydra.utils.instantiate(cfg.checkpointer) if cfg.get("checkpointer") else None
    )

    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(
        cfg.trainer, logger=logger, checkpointer=checkpointer
    )

    object_dict = {
        "cfg": cfg,
        "test_dataset": test_dataset,
        "model": model,
        "optimizer": optimizer,
        "checkpointer": checkpointer,
        "logger": logger,
        "trainer": trainer,
    }

    logger_ctx = (
        trainer.logger
        if (trainer.logger and not trainer.fast_dev_run)
        else contextlib.nullcontext()
    )

    with logger_ctx:
        if logger and not trainer.fast_dev_run:
            log.info("Logging hyperparameters!")
            log_hyperparameters(object_dict)

        log.info("Starting testing!")
        trainer.test(
            model=model,
            test_dataset=test_dataset,
            optimizer=optimizer,
            ckpt_path=cfg.ckpt_path,
        )

    metric_dict = dict(trainer.callback_metrics)

    return metric_dict, object_dict


@hydra.main(version_base="1.3", config_path="../configs", config_name="eval.yaml")
def main(cfg: DictConfig) -> None:
    """Main entry point for evaluation.

    :param cfg: DictConfig configuration composed by Hydra.
    """
    extras(cfg)

    evaluate(cfg)


if __name__ == "__main__":
    main()
