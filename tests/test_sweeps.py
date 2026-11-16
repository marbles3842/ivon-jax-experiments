"""CLI experiments and bounded Hydra sweeps use local test data."""

from pathlib import Path

import pytest

from tests.helpers.run_command import run_command


def _base_overrides(tmp_path: Path, *, fixed_batch_size: bool = True) -> list[str]:
    return [
        "data._target_=tests.helpers.synthetic_data.make_dataset",
        *(["data.batch_size=4"] if fixed_batch_size else []),
        "data.num_epochs=1",
        "data.worker_count=0",
        "+data.steps_per_epoch=1",
        "trainer.max_epochs=1",
        "model.net.lin1_size=8",
        "model.net.lin2_size=8",
        "model.net.lin3_size=8",
        "logger=none",
        "checkpointer=none",
        "extras.enforce_tags=false",
        f"paths.log_dir={tmp_path}",
        f"paths.output_dir={tmp_path}",
    ]


@pytest.mark.parametrize("experiment", ["example", "mnist_adam", "mnist_sgd"])
def test_retained_experiment(experiment: str, tmp_path: Path) -> None:
    run_command(
        [
            "src/train.py",
            f"experiment={experiment}",
            "hydra.mode=RUN",
            *_base_overrides(tmp_path),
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


def test_two_trial_optuna_sweep(tmp_path: Path) -> None:
    run_command(
        [
            "src/train.py",
            "-m",
            "hparams_search=mnist_optuna",
            "hydra.sweeper.n_trials=2",
            "hydra.sweeper.sampler.n_startup_trials=1",
            f"hydra.sweep.dir={tmp_path}",
            *_base_overrides(tmp_path, fixed_batch_size=False),
        ],
        timeout=180,
    )
    assert (tmp_path / "0").is_dir()
    assert (tmp_path / "1").is_dir()
