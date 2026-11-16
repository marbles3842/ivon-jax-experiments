"""The supported Hydra objects instantiate as the entry points construct them."""

import hydra
import pytest
from flax import nnx
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from src.training import Checkpointer, Trainer
from tests.helpers.synthetic_data import SyntheticDataset


@pytest.mark.parametrize("fixture_name", ["cfg_train", "cfg_eval"])
def test_config_contract(fixture_name: str, request: pytest.FixtureRequest) -> None:
    cfg: DictConfig = request.getfixturevalue(fixture_name)
    HydraConfig().set_config(cfg)

    factory = hydra.utils.instantiate(cfg.data)
    dataset = factory(split="train" if fixture_name == "cfg_train" else "test")
    assert isinstance(dataset, SyntheticDataset)
    assert dataset.steps_per_epoch == 2

    model = hydra.utils.instantiate(cfg.model.net, rngs=nnx.Rngs(0))
    tx = hydra.utils.instantiate(cfg.model.optimizer)
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    assert isinstance(optimizer, nnx.Optimizer)

    checkpointer = hydra.utils.instantiate(cfg.checkpointer)
    trainer = hydra.utils.instantiate(cfg.trainer, logger=None, checkpointer=checkpointer)
    assert isinstance(checkpointer, Checkpointer)
    assert isinstance(trainer, Trainer)
    assert str(checkpointer.ckptr_dir) == cfg.paths.ckpt_dir


def test_unknown_trainer_option_is_rejected(cfg_train: DictConfig) -> None:
    HydraConfig().set_config(cfg_train)
    with pytest.raises(Exception, match="unexpected keyword argument"):
        hydra.utils.instantiate(cfg_train.trainer, unsupported_option=True)
