"""Saved Orbax state gives the same test metrics through both entry points."""

from pathlib import Path

import pytest
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, open_dict

from src.eval import evaluate
from src.train import train


def test_train_eval_agree(cfg_train: DictConfig, cfg_eval: DictConfig, tmp_path: Path) -> None:
    HydraConfig().set_config(cfg_train)
    train_metrics, _ = train(cfg_train)
    checkpoint_root = tmp_path / "checkpoints"
    assert checkpoint_root.is_dir()
    with open_dict(cfg_eval):
        cfg_eval.ckpt_path = str(checkpoint_root)
    HydraConfig().set_config(cfg_eval)
    eval_metrics, _ = evaluate(cfg_eval)

    for name in ("test/loss", "test/accuracy"):
        assert isinstance(train_metrics[name], float)
        assert isinstance(eval_metrics[name], float)
        assert eval_metrics[name] == pytest.approx(train_metrics[name], abs=1e-6)
