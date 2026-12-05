"""CLI experiments and bounded Hydra sweeps use local test data."""

from pathlib import Path

import pytest

from tests.helpers.run_command import run_command


def _base_overrides(tmp_path: Path, *, fixed_batch_size: bool = True) -> list[str]:
    return [
        "data._target_=tests.helpers.synthetic_data.make_dataset",
        *(["data.batch_size=4"] if fixed_batch_size else []),
        "+data.steps_per_epoch=1",
        "trainer.max_epochs=1",
        # small MLP instead of ResNet20 so CLI runs stay fast on CPU
        "~model.net",
        "+model.net={_target_:tests.helpers.models.SimpleMLP,lin1_size:8,lin2_size:8,lin3_size:8}",
        "logger=none",
        "checkpointer=none",
        "extras.enforce_tags=false",
        f"paths.log_dir={tmp_path}",
        f"paths.output_dir={tmp_path}",
    ]


@pytest.mark.parametrize("experiment", ["cifar10_resnet20_adamw"])
def test_retained_experiment(experiment: str, tmp_path: Path) -> None:
    run_command(
        [
            "src/train.py",
            f"experiment={experiment}",
            "hydra.mode=RUN",
            *_base_overrides(tmp_path),
            # the experiment sets keys under logger.wandb / checkpointer that survive
            # logger=none / checkpointer=none as bare dicts
            "~logger.wandb",
            "~checkpointer.save_decision_policy",
        ]
    )


def test_two_job_learning_rate_sweep(tmp_path: Path) -> None:
    run_command(
        [
            "src/train.py",
            "-m",
            "model.optimizer.learning_rate=0.005,0.01",
            f"hydra.sweep.dir={tmp_path}",
            *_base_overrides(tmp_path),
        ]
    )
    assert (tmp_path / "0").is_dir()
    assert (tmp_path / "1").is_dir()
