from typing import Any, Dict

import jax
from flax import nnx
from omegaconf import OmegaConf

from src.utils import pylogger
from src.utils.pylogger import rank_zero_only

log = pylogger.RankedLogger(__name__, rank_zero_only=True)


@rank_zero_only
def log_hyperparameters(object_dict: dict[str, Any]) -> None:
    """Controls which config parts are saved by loggers.

    Additionally saves:
        - Number of model parameters

    :param object_dict: A dictionary containing the following objects:
        - `"cfg"`: A DictConfig object containing the main config.
        - `"model"`: The Flax NNX model.
        - `"trainer"`: The Trainer.
    """
    hparams = {}

    cfg = OmegaConf.to_container(object_dict["cfg"])
    model = object_dict["model"]
    trainer = object_dict["trainer"]

    if getattr(trainer, "fast_dev_run", False):
        return

    if not getattr(trainer, "logger", None):
        log.warning("Logger not found! Skipping hyperparameter logging...")
        return

    hparams["model"] = cfg["model"]

    # save number of model parameters
    param_leaves = jax.tree_util.tree_leaves(nnx.state(model, nnx.Param))
    total_params = sum(p.size for p in param_leaves)
    hparams["model/params/total"] = total_params
    hparams["model/params/trainable"] = total_params
    hparams["model/params/non_trainable"] = 0

    hparams["data"] = cfg["data"]
    hparams["trainer"] = cfg["trainer"]

    hparams["extras"] = cfg.get("extras")

    hparams["task_name"] = cfg.get("task_name")
    hparams["tags"] = cfg.get("tags")
    hparams["ckpt_path"] = cfg.get("ckpt_path")
    hparams["seed"] = cfg.get("seed")

    # send hparams to all loggers
    if hasattr(trainer.logger, "log_hyperparams"):
        trainer.logger.log_hyperparams(hparams)
    else:
        for logger in trainer.loggers:
            logger.log_hyperparams(hparams)
