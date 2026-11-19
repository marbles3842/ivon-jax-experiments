"""End-to-end training against a deterministic local dataset."""

from pathlib import Path

from hydra import compose, initialize
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf, open_dict

from src.train import train


def test_fdr_runs_one_batch_per_stage_without_persistence(
    cfg_train: DictConfig, tmp_path: Path
) -> None:
    with initialize(version_base="1.3", config_path="../configs"):
        fdr_cfg = compose(config_name="train.yaml", overrides=["debug=fdr"])
    assert fdr_cfg.trainer.fast_dev_run is True
    HydraConfig().set_config(cfg_train)
    with open_dict(cfg_train):
        cfg_train.trainer.fast_dev_run = True
        cfg_train.logger = OmegaConf.create(
            {
                "csv": {
                    "_target_": "src.utils.logger.CSVLogger",
                    "save_dir": str(tmp_path),
                    "name": "csv",
                }
            }
        )
    metrics, objects = train(cfg_train)

    assert int(objects["optimizer"].step.get_value()) == 1
    for split in ("train", "val", "test"):
        assert objects[f"{split}_dataset"].batches_yielded == 1
        assert isinstance(metrics[f"{split}/loss"], float)
        assert isinstance(metrics[f"{split}/accuracy"], float)
    assert not (tmp_path / "checkpoints").exists()
    assert not (tmp_path / "csv").exists()


def test_train_saves_orbax_root_and_resumes(cfg_train: DictConfig, tmp_path: Path) -> None:
    HydraConfig().set_config(cfg_train)
    first_metrics, first_objects = train(cfg_train)
    ckpt_root = tmp_path / "checkpoints"
    assert ckpt_root.is_dir()
    assert first_objects["checkpointer"].ckptr_dir.exists()
    assert any(ckpt_root.iterdir())
    assert isinstance(first_metrics["train/accuracy"], float)
    assert isinstance(first_metrics["val/loss"], float)
    assert int(first_objects["optimizer"].step.get_value()) == 2

    with open_dict(cfg_train):
        cfg_train.ckpt_path = str(ckpt_root)
        cfg_train.trainer.max_epochs = 2
    second_metrics, second_objects = train(cfg_train)
    assert int(second_objects["optimizer"].step.get_value()) == 4
    assert isinstance(second_metrics["train/loss"], float)
    assert isinstance(second_metrics["val/accuracy"], float)
