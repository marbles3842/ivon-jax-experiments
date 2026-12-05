"""Isolated Hydra configurations for JAX integration tests."""

from pathlib import Path

import pytest
from hydra import compose, initialize
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig, open_dict


def _config(name: str, tmp_path: Path) -> DictConfig:
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(config_name=name, return_hydra_config=True, overrides=[])
    with open_dict(cfg):
        cfg.paths.root_dir = str(Path(__file__).resolve().parents[1])
        cfg.paths.output_dir = str(tmp_path)
        cfg.paths.log_dir = str(tmp_path)
        cfg.extras.print_config = False
        cfg.extras.enforce_tags = False
        cfg.logger = None
        cfg.data._target_ = "tests.helpers.synthetic_data.make_dataset"
        cfg.model.net = {
            "_target_": "tests.helpers.models.SimpleMLP",
            "lin1_size": 8,
            "lin2_size": 8,
            "lin3_size": 8,
        }
        cfg.data.batch_size = 4
        cfg.data.train_val_test_split = [8, 8, 8]  # non-empty val so fit() validates
        cfg.data.seed = 7
        cfg.data.steps_per_epoch = 2
        cfg.trainer.max_epochs = 1
        cfg.seed = 7
    return cfg


@pytest.fixture
def cfg_train(tmp_path: Path) -> DictConfig:
    cfg = _config("train.yaml", tmp_path)
    yield cfg
    GlobalHydra.instance().clear()


@pytest.fixture
def cfg_eval(tmp_path: Path) -> DictConfig:
    cfg = _config("eval.yaml", tmp_path)
    cfg.ckpt_path = str(tmp_path / "checkpoints")
    yield cfg
    GlobalHydra.instance().clear()
