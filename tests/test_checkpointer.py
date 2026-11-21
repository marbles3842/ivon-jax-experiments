from collections.abc import Iterator
from pathlib import Path
from typing import Tuple

import hydra
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from etils import epath
from flax import nnx
from hydra import compose, initialize
from hydra.core.global_hydra import GlobalHydra

from src.models.components.simple_dense_net import SimpleDenseNet
from src.training import Checkpointer, Trainer
from src.training.checkpointer import (
    default_preservation_policy,
    default_save_decision_policy,
)
from src.training.metrics import create_metrics
from src.training.steps import eval_step, train_step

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
    checkpointer: Checkpointer | None = None,
    fast_dev_run: bool = False,
) -> Trainer:
    return Trainer(
        max_epochs=max_epochs,
        check_val_every_n_epoch=1,
        default_root_dir=str(root_dir),
        train_step_fn=train_step,
        eval_step_fn=eval_step,
        metrics_fn=create_metrics,
        checkpointer=checkpointer,
        fast_dev_run=fast_dev_run,
    )


def _assert_trees_allclose(tree_a: object, tree_b: object) -> None:
    leaves_a = jax.tree.leaves(tree_a)
    leaves_b = jax.tree.leaves(tree_b)
    assert len(leaves_a) == len(leaves_b)
    for a, b in zip(leaves_a, leaves_b):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-6, atol=1e-6)


def test_checkpointer_lazy_lifecycle_and_policies(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "checkpoints"
    model, optimizer = _make_model_and_optimizer(seed=0)

    ckptr = Checkpointer(
        ckptr_dir=ckpt_dir,
        save_decision_policy=default_save_decision_policy(save_interval=2),
        preservation_policy=default_preservation_policy(latest_n=2),
    )

    assert ckptr.ckptr is None
    assert not ckpt_dir.exists()

    with pytest.raises(RuntimeError, match="Checkpointer is not open"):
        ckptr.save(step=1, model=model, optimizer=optimizer)

    saved_flags: dict[int, bool] = {}
    with ckptr as entered:
        assert entered is ckptr
        assert ckptr.ckptr is not None
        assert ckpt_dir.exists()

        for step in range(1, 7):
            saved_flags[step] = ckptr.save(
                step=step,
                model=model,
                optimizer=optimizer,
                metrics={"train/loss": float(step)},
            )

    assert ckptr.ckptr is None
    assert saved_flags == {
        1: False,
        2: True,
        3: False,
        4: True,
        5: False,
        6: True,
    }

    preserved_steps = sorted(
        int(p.name) for p in ckpt_dir.iterdir() if p.is_dir() and p.name.isdigit()
    )
    assert preserved_steps == [4, 6]


def test_checkpointer_init_or_restore_and_restore_model(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_ckpts"
    model_empty, opt_empty = _make_model_and_optimizer(seed=0)
    with Checkpointer(ckptr_dir=empty_dir) as empty_ckptr:
        _, _, last_step = empty_ckptr.init_or_restore(model_empty, opt_empty)
        assert last_step == 0

    # Mutate model (both Param and BatchStat) and optimizer state across 3 steps
    trained_model, trained_opt = _make_model_and_optimizer(seed=1)
    trained_model.train()
    metrics = create_metrics()
    dataset = _SyntheticDataset(steps_per_epoch=3, num_epochs=1, seed=10)
    graphdef, state = nnx.split((trained_model, trained_opt, metrics))
    for data, labels in dataset.loader():
        state = train_step(graphdef, state, data, labels)
    nnx.update((trained_model, trained_opt, metrics), state)

    assert int(trained_opt.step.get_value()) == 3
    expected_params = jax.tree.map(jnp.copy, nnx.state(trained_model, nnx.Param))
    expected_batch_stats = jax.tree.map(jnp.copy, nnx.state(trained_model, nnx.BatchStat))
    expected_opt_state = jax.tree.map(jnp.copy, nnx.state(trained_opt, nnx.optimizer.OptState))

    source_dir = tmp_path / "source_ckpts"
    with Checkpointer(ckptr_dir=source_dir) as source_ckptr:
        assert source_ckptr.save(step=1, model=trained_model, optimizer=trained_opt, force=True)

    # Restore in-place from self.ckptr_dir
    in_place_model, in_place_opt = _make_model_and_optimizer(seed=99)
    with Checkpointer(ckptr_dir=source_dir) as restore_ckptr:
        in_place_model, in_place_opt, restored_step = restore_ckptr.init_or_restore(
            in_place_model, in_place_opt
        )
    assert restored_step == 3
    _assert_trees_allclose(nnx.state(in_place_model, nnx.Param), expected_params)
    _assert_trees_allclose(nnx.state(in_place_model, nnx.BatchStat), expected_batch_stats)
    _assert_trees_allclose(nnx.state(in_place_opt, nnx.optimizer.OptState), expected_opt_state)

    # Restore from external ckpt_path into a new checkpointer directory
    ext_model, ext_opt = _make_model_and_optimizer(seed=123)
    new_dir = tmp_path / "new_ckpts"
    with Checkpointer(ckptr_dir=new_dir) as ext_ckptr:
        ext_model, ext_opt, ext_step = ext_ckptr.init_or_restore(
            ext_model, ext_opt, ckpt_path=source_dir
        )
    assert ext_step == 3
    _assert_trees_allclose(nnx.state(ext_model, nnx.Param), expected_params)
    _assert_trees_allclose(nnx.state(ext_model, nnx.BatchStat), expected_batch_stats)
    _assert_trees_allclose(nnx.state(ext_opt, nnx.optimizer.OptState), expected_opt_state)

    # Restore model weights only without an optimizer
    model_only = _make_model(seed=456)
    eval_ckptr = Checkpointer(ckptr_dir=tmp_path / "eval_ckpts")
    eval_ckptr.restore_model(model_only, ckpt_path=source_dir)
    _assert_trees_allclose(nnx.state(model_only, nnx.Param), expected_params)
    _assert_trees_allclose(nnx.state(model_only, nnx.BatchStat), expected_batch_stats)

    with pytest.raises(FileNotFoundError):
        eval_ckptr.restore_model(model_only, ckpt_path=tmp_path / "nonexistent")


def test_trainer_fit_resume_matches_uninterrupted(tmp_path: Path) -> None:
    steps_per_epoch = 3
    max_epochs = 4
    train_dataset = _SyntheticDataset(
        steps_per_epoch=steps_per_epoch, num_epochs=max_epochs, seed=42
    )
    val_dataset = _SyntheticDataset(steps_per_epoch=2, num_epochs=1, seed=43)

    # Uninterrupted 4-epoch training run
    full_root = tmp_path / "full_run"
    full_ckptr = Checkpointer(ckptr_dir=full_root / "checkpoints")
    full_model, full_opt = _make_model_and_optimizer(seed=7)
    full_trainer = _make_trainer(
        max_epochs=max_epochs, root_dir=full_root, checkpointer=full_ckptr
    )
    full_metrics = full_trainer.fit(
        model=full_model,
        optimizer=full_opt,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
    )
    assert int(full_opt.step.get_value()) == max_epochs * steps_per_epoch

    # First 2 epochs in initial run directory
    part1_root = tmp_path / "part1_run"
    part1_ckpt_dir = part1_root / "checkpoints"
    part1_ckptr = Checkpointer(ckptr_dir=part1_ckpt_dir)
    part1_model, part1_opt = _make_model_and_optimizer(seed=7)
    part1_trainer = _make_trainer(max_epochs=2, root_dir=part1_root, checkpointer=part1_ckptr)
    part1_trainer.fit(
        model=part1_model,
        optimizer=part1_opt,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
    )
    assert int(part1_opt.step.get_value()) == 2 * steps_per_epoch

    # Resume from part1 checkpoint in a new run directory up to max_epochs=4
    part2_root = tmp_path / "part2_run"
    part2_ckpt_dir = part2_root / "checkpoints"
    part2_ckptr = Checkpointer(ckptr_dir=part2_ckpt_dir)
    resumed_model, resumed_opt = _make_model_and_optimizer(seed=999)
    part2_trainer = _make_trainer(
        max_epochs=max_epochs, root_dir=part2_root, checkpointer=part2_ckptr
    )
    resumed_metrics = part2_trainer.fit(
        model=resumed_model,
        optimizer=resumed_opt,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        ckpt_path=str(part1_ckpt_dir),
    )

    assert int(resumed_opt.step.get_value()) == max_epochs * steps_per_epoch
    _assert_trees_allclose(nnx.state(resumed_model, nnx.Param), nnx.state(full_model, nnx.Param))
    _assert_trees_allclose(
        nnx.state(resumed_model, nnx.BatchStat), nnx.state(full_model, nnx.BatchStat)
    )
    for key, val in full_metrics.items():
        assert resumed_metrics[key] == pytest.approx(val, rel=1e-5, abs=1e-6)

    saved_part2_steps = sorted(
        int(p.name) for p in part2_ckpt_dir.iterdir() if p.is_dir() and p.name.isdigit()
    )
    assert saved_part2_steps == [3, 4]


def test_trainer_test_restores_from_ckpt_path(tmp_path: Path) -> None:
    train_dataset = _SyntheticDataset(steps_per_epoch=2, num_epochs=2, seed=11)
    test_dataset = _SyntheticDataset(steps_per_epoch=2, num_epochs=1, seed=12)

    train_root = tmp_path / "train_run"
    ckpt_dir = train_root / "checkpoints"
    trained_model, trained_opt = _make_model_and_optimizer(seed=3)
    trainer = _make_trainer(
        max_epochs=2,
        root_dir=train_root,
        checkpointer=Checkpointer(ckptr_dir=ckpt_dir),
    )
    trainer.fit(model=trained_model, optimizer=trained_opt, train_dataset=train_dataset)
    expected_test_metrics = trainer.test(model=trained_model, test_dataset=test_dataset)

    # Freshly initialized model with different seed
    fresh_model = _make_model(seed=555)
    eval_root = tmp_path / "eval_run"
    eval_trainer = _make_trainer(
        max_epochs=1,
        root_dir=eval_root,
        checkpointer=Checkpointer(ckptr_dir=eval_root / "checkpoints"),
    )
    restored_test_metrics = eval_trainer.test(
        model=fresh_model,
        test_dataset=test_dataset,
        ckpt_path=str(ckpt_dir),
    )

    _assert_trees_allclose(nnx.state(fresh_model, nnx.Param), nnx.state(trained_model, nnx.Param))
    _assert_trees_allclose(
        nnx.state(fresh_model, nnx.BatchStat), nnx.state(trained_model, nnx.BatchStat)
    )
    assert restored_test_metrics["test/loss"] == pytest.approx(
        expected_test_metrics["test/loss"], rel=1e-6, abs=1e-6
    )
    assert restored_test_metrics["test/accuracy"] == pytest.approx(
        expected_test_metrics["test/accuracy"], rel=1e-6, abs=1e-6
    )


def test_trainer_fast_dev_run_skips_checkpointing(tmp_path: Path) -> None:
    train_dataset = _SyntheticDataset(steps_per_epoch=4, num_epochs=3, seed=21)
    val_dataset = _SyntheticDataset(steps_per_epoch=3, num_epochs=1, seed=22)

    fdr_root = tmp_path / "fdr_run"
    ckpt_dir = fdr_root / "checkpoints"
    checkpointer = Checkpointer(ckptr_dir=ckpt_dir)
    model, optimizer = _make_model_and_optimizer(seed=5)
    trainer = _make_trainer(
        max_epochs=3,
        root_dir=fdr_root,
        checkpointer=checkpointer,
        fast_dev_run=True,
    )

    metrics = trainer.fit(
        model=model,
        optimizer=optimizer,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
    )

    assert int(optimizer.step.get_value()) == 1
    assert "train/loss" in metrics
    assert "val/loss" in metrics
    assert not ckpt_dir.exists()
    assert checkpointer.ckptr is None


def test_checkpointer_async_wait_and_sync_fallback(tmp_path: Path) -> None:
    model, optimizer = _make_model_and_optimizer(seed=11)
    model.train()
    metrics = create_metrics()
    dataset = _SyntheticDataset(steps_per_epoch=2, num_epochs=1, seed=12)
    graphdef, state = nnx.split((model, optimizer, metrics))
    for data, labels in dataset.loader():
        state = train_step(graphdef, state, data, labels)
    nnx.update((model, optimizer, metrics), state)

    # Async save followed immediately by restore while checkpointer is still open
    async_dir = tmp_path / "async_ckpts"
    with Checkpointer(ckptr_dir=async_dir, async_save=True) as ckptr:
        assert ckptr.save(step=1, model=model, optimizer=optimizer, force=True)
        restored_model, restored_opt = _make_model_and_optimizer(seed=99)
        restored_model, restored_opt, restored_step = ckptr.init_or_restore(
            restored_model, restored_opt
        )
        assert restored_step == 2
        _assert_trees_allclose(nnx.state(restored_model, nnx.Param), nnx.state(model, nnx.Param))

    # Sync save fallback (async_save=False)
    sync_dir = tmp_path / "sync_ckpts"
    with Checkpointer(ckptr_dir=sync_dir, async_save=False) as ckptr:
        assert ckptr.save(step=1, model=model, optimizer=optimizer, force=True)
    sync_model = _make_model(seed=77)
    Checkpointer(ckptr_dir=sync_dir).restore_model(sync_model)
    _assert_trees_allclose(nnx.state(sync_model, nnx.Param), nnx.state(model, nnx.Param))


def test_trainer_forces_final_epoch_checkpoint(tmp_path: Path) -> None:
    train_dataset = _SyntheticDataset(steps_per_epoch=2, num_epochs=3, seed=31)
    ckpt_dir = tmp_path / "checkpoints"
    ckptr = Checkpointer(
        ckptr_dir=ckpt_dir,
        save_decision_policy=default_save_decision_policy(save_interval=2),
        preservation_policy=default_preservation_policy(latest_n=3),
        async_save=True,
    )
    model, optimizer = _make_model_and_optimizer(seed=8)
    trainer = _make_trainer(max_epochs=3, root_dir=tmp_path, checkpointer=ckptr)
    trainer.fit(model=model, optimizer=optimizer, train_dataset=train_dataset)

    saved_steps = sorted(
        int(p.name) for p in ckpt_dir.iterdir() if p.is_dir() and p.name.isdigit()
    )
    assert saved_steps == [2, 3]


def test_hydra_checkpointer_config_instantiation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("EVAL_CKPT_PATH", raising=False)
    GlobalHydra.instance().clear()
    try:
        with initialize(version_base="1.3", config_path="../configs"):
            cfg_default = compose(
                config_name="train.yaml",
                overrides=[
                    f"paths.root_dir={tmp_path}",
                    f"paths.output_dir={tmp_path}",
                    "checkpointer=default",
                ],
            )
            ckptr_default = (
                hydra.utils.instantiate(cfg_default.checkpointer)
                if cfg_default.get("checkpointer")
                else None
            )
            assert isinstance(ckptr_default, Checkpointer)
            assert ckptr_default.ckptr_dir == epath.Path(tmp_path / "checkpoints")
            assert ckptr_default.ckptr is None

            cfg_none = compose(
                config_name="train.yaml",
                overrides=[
                    f"paths.root_dir={tmp_path}",
                    f"paths.output_dir={tmp_path}",
                    "checkpointer=none",
                ],
            )
            ckptr_none = (
                hydra.utils.instantiate(cfg_none.checkpointer)
                if cfg_none.get("checkpointer")
                else None
            )
            assert ckptr_none is None

            cfg_eval_fallback = compose(
                config_name="eval.yaml",
                overrides=[
                    f"paths.root_dir={tmp_path}",
                    f"paths.output_dir={tmp_path}",
                ],
            )
            assert cfg_eval_fallback.ckpt_path == str(tmp_path / "checkpoints")

            monkeypatch_env = str(tmp_path / "custom_eval_ckpts")
            import os

            old_env = os.environ.get("EVAL_CKPT_PATH")
            try:
                os.environ["EVAL_CKPT_PATH"] = monkeypatch_env
                cfg_eval_env = compose(
                    config_name="eval.yaml",
                    overrides=[
                        f"paths.root_dir={tmp_path}",
                        f"paths.output_dir={tmp_path}",
                    ],
                )
                assert cfg_eval_env.ckpt_path == monkeypatch_env
            finally:
                if old_env is None:
                    os.environ.pop("EVAL_CKPT_PATH", None)
                else:
                    os.environ["EVAL_CKPT_PATH"] = old_env
    finally:
        GlobalHydra.instance().clear()
