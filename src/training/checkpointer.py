from typing import Any, Optional

import flax.nnx as nnx
from etils import epath
from orbax.checkpoint import v1 as ocp

from src.utils import RankedLogger

training = ocp.training

log = RankedLogger(__name__, rank_zero_only=True)

_PARAMS_KEY = "params"
_OPTIMIZER_KEY = "optimizer"
_REMOTE_PREFIXES = ("gs://", "s3://", "az://", "hf://")


def _to_path(path: str | epath.Path) -> epath.Path:
    """Build an epath, resolving only local paths.

    `epath.Path("gs://b/x").resolve()` treats the URI as relative and returns `<cwd>/gs:/b/x`, so
    remote URIs must be passed through untouched.
    """
    if str(path).startswith(_REMOTE_PREFIXES):
        return epath.Path(path)
    return epath.Path(path).expanduser().resolve()


def default_save_decision_policy(
    save_interval: int = 1,
) -> training.save_decision_policies.SaveDecisionPolicy:
    return training.save_decision_policies.FixedIntervalPolicy(save_interval)


def default_preservation_policy(
    latest_n: int = 3,
) -> training.preservation_policies.PreservationPolicy:
    return training.preservation_policies.LatestN(n=latest_n)


class Checkpointer:
    """Orbax v1 training Checkpointer wrapper for Flax NNX models and optimizers."""

    def __init__(
        self,
        ckptr_dir: str | epath.Path,
        save_decision_policy: Any | None = None,
        preservation_policy: Any | None = None,
        async_save: bool = True,
    ) -> None:
        self.ckptr_dir = _to_path(ckptr_dir)
        self.save_decision_policy = save_decision_policy
        self.preservation_policy = preservation_policy
        self.async_save = async_save
        self.ckptr: training.Checkpointer | None = None

    def wait(self) -> None:
        """Wait for any pending asynchronous checkpoint operations to complete."""
        if self.ckptr is not None:
            self.ckptr.wait()

    def init_or_restore(
        self,
        model: nnx.Module,
        optimizer: nnx.Optimizer,
        ckpt_path: str | epath.Path | None = None,
    ) -> tuple[nnx.Module, nnx.Optimizer, int]:
        abs_state = self._create_state(model=model, optimizer=optimizer)
        loaded_state = None

        if ckpt_path is not None:
            target_dir = _to_path(ckpt_path)
            if not target_dir.exists():
                raise FileNotFoundError(f"Checkpoint path does not exist: {target_dir}")
            with training.Checkpointer(
                directory=target_dir,
                cleanup_tmp_directories=False,
            ) as source_ckptr:
                if source_ckptr.latest is None:
                    raise FileNotFoundError(f"No checkpoint found in {target_dir}")
                log.info(
                    f"Restoring model and optimizer from {target_dir} (step {source_ckptr.latest.step})"
                )
                loaded_state = source_ckptr.load_checkpointables(
                    abstract_checkpointables=abs_state
                )
        elif self.ckptr is not None:
            self.wait()
            if self.ckptr.latest is not None:
                log.info(
                    f"Restoring model and optimizer from {self.ckptr_dir} (step {self.ckptr.latest.step})"
                )
                loaded_state = self.ckptr.load_checkpointables(abstract_checkpointables=abs_state)
        elif self.ckptr_dir.exists():
            with training.Checkpointer(
                directory=self.ckptr_dir,
                cleanup_tmp_directories=False,
            ) as source_ckptr:
                if source_ckptr.latest is not None:
                    log.info(
                        f"Restoring model and optimizer from {self.ckptr_dir} (step {source_ckptr.latest.step})"
                    )
                    loaded_state = source_ckptr.load_checkpointables(
                        abstract_checkpointables=abs_state
                    )

        if loaded_state is not None:
            nnx.update(model, loaded_state[_PARAMS_KEY])
            nnx.update(optimizer, loaded_state[_OPTIMIZER_KEY])
            last_step = int(loaded_state[_OPTIMIZER_KEY]["step"].get_value())
        else:
            last_step = 0

        return model, optimizer, last_step

    def restore_model(
        self,
        model: nnx.Module,
        ckpt_path: str | epath.Path | None = None,
    ) -> nnx.Module:
        abs_checkpointables = {_PARAMS_KEY: nnx.state(model)}
        loaded_state = None

        if ckpt_path is not None:
            target_dir = _to_path(ckpt_path)
            if not target_dir.exists():
                raise FileNotFoundError(f"Checkpoint path does not exist: {target_dir}")
            with training.Checkpointer(
                directory=target_dir,
                cleanup_tmp_directories=False,
            ) as source_ckptr:
                if source_ckptr.latest is None:
                    raise FileNotFoundError(f"No checkpoint found in {target_dir}")
                log.info(
                    f"Restoring model weights from {target_dir} (step {source_ckptr.latest.step})"
                )
                loaded_state = source_ckptr.load_checkpointables(
                    abstract_checkpointables=abs_checkpointables
                )
        elif self.ckptr is not None:
            self.wait()
            if self.ckptr.latest is not None:
                log.info(
                    f"Restoring model weights from {self.ckptr_dir} (step {self.ckptr.latest.step})"
                )
                loaded_state = self.ckptr.load_checkpointables(
                    abstract_checkpointables=abs_checkpointables
                )
        elif self.ckptr_dir.exists():
            with training.Checkpointer(
                directory=self.ckptr_dir,
                cleanup_tmp_directories=False,
            ) as source_ckptr:
                if source_ckptr.latest is not None:
                    log.info(
                        f"Restoring model weights from {self.ckptr_dir} (step {source_ckptr.latest.step})"
                    )
                    loaded_state = source_ckptr.load_checkpointables(
                        abstract_checkpointables=abs_checkpointables
                    )

        if loaded_state is not None:
            nnx.update(model, loaded_state[_PARAMS_KEY])

        return model

    def save(
        self,
        step: int,
        model: nnx.Module,
        optimizer: nnx.Optimizer,
        metrics: dict[str, float] | None = None,
        force: bool = False,
    ) -> bool:
        if self.ckptr is None:
            raise RuntimeError(
                "Checkpointer is not open. Use `with checkpointer:` before calling `save()`."
            )
        state = self._create_state(model=model, optimizer=optimizer)
        if self.async_save:
            response = self.ckptr.save_checkpointables_async(
                step=step,
                checkpointables=state,
                overwrite=True,
                force=force,
                metrics=metrics,
            )
            is_saved = response is not None
        else:
            is_saved = bool(
                self.ckptr.save_checkpointables(
                    step=step,
                    checkpointables=state,
                    overwrite=True,
                    force=force,
                    metrics=metrics,
                )
            )
        if is_saved:
            log.info(f"Saved checkpoint at step {step} to {self.ckptr_dir}")
        return is_saved

    def _create_state(self, model: nnx.Module, optimizer: nnx.Optimizer) -> dict[str, Any]:
        return {
            _PARAMS_KEY: nnx.state(model),
            _OPTIMIZER_KEY: nnx.state(optimizer, nnx.optimizer.OptState),
        }

    def __enter__(self) -> "Checkpointer":
        if self.ckptr is None:
            self.ckptr = training.Checkpointer(
                directory=self.ckptr_dir,
                save_decision_policy=self.save_decision_policy,
                preservation_policy=self.preservation_policy,
                cleanup_tmp_directories=True,
            )
        self.ckptr.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self.ckptr is not None:
            self.ckptr.__exit__(exc_type, exc_val, exc_tb)
            self.ckptr = None
