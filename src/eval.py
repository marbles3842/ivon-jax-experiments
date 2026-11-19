import contextlib
from typing import Any, Dict, List, Optional, Tuple

import hydra
import rootutils
from flax import nnx
from omegaconf import DictConfig

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
# ------------------------------------------------------------------------------------ #
# the setup_root above is equivalent to:
# - adding project root dir to PYTHONPATH
#       (so you don't need to force user to install project as a package)
#       (necessary before importing any local modules e.g. `from src import utils`)
# - setting up PROJECT_ROOT environment variable
#       (which is used as a base for paths in "configs/paths/default.yaml")
#       (this way all filepaths are the same no matter where you run the code)
# - loading environment variables from ".env" in root dir
#
# you can remove it if you:
# 1. either install project as a package or move entry files to project root dir
# 2. set `root_dir` to "." in "configs/paths/default.yaml"
#
# more info: https://github.com/ashleve/rootutils
# ------------------------------------------------------------------------------------ #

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
        trainer.test(model=model, test_dataset=test_dataset, ckpt_path=cfg.ckpt_path)

    metric_dict = dict(trainer.callback_metrics)

    return metric_dict, object_dict


@hydra.main(version_base="1.3", config_path="../configs", config_name="eval.yaml")
def main(cfg: DictConfig) -> None:
    """Main entry point for evaluation.

    :param cfg: DictConfig configuration composed by Hydra.
    """
    # apply extra utilities
    # (e.g. ask for tags if none are provided in cfg, print cfg tree, etc.)
    extras(cfg)

    evaluate(cfg)


if __name__ == "__main__":
    main()
