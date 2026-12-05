"""Small deterministic HBM-style datasets for exercising Trainer and the training entry points."""

from collections.abc import Iterator

import jax
import jax.numpy as jnp
import numpy as np


def identity(x: jax.Array) -> jax.Array:
    """Module-level so Trainer can use it as a stable cache key."""
    return x


class SyntheticDataset:
    """Device-resident float32 features and int32 labels with the interface Trainer consumes:
    ``images``, ``labels``, ``batch_size``, ``steps_per_epoch``, ``seed``, ``preprocess_fn``
    and ``augment_fn``.
    """

    def __init__(
        self,
        steps_per_epoch: int,
        batch_size: int = 4,
        input_size: int = 784,
        num_classes: int = 10,
        seed: int = 0,
    ) -> None:
        rng = np.random.default_rng(seed)
        n = steps_per_epoch * batch_size
        self.images = jnp.asarray(rng.normal(size=(n, input_size)).astype(np.float32))
        self.labels = jnp.asarray(rng.integers(0, num_classes, size=n, dtype=np.int32))
        self.batch_size = batch_size
        self.steps_per_epoch = steps_per_epoch
        self.seed = seed
        self.drop_remainder = True
        self.preprocess_fn = identity
        self.augment_fn = None

    def __len__(self) -> int:
        return self.images.shape[0]

    def batches(self) -> Iterator[tuple[jax.Array, jax.Array]]:
        """Sequential batches, for driving single train/eval steps directly."""
        for start in range(0, len(self), self.batch_size):
            stop = start + self.batch_size
            yield self.images[start:stop], self.labels[start:stop]


def make_dataset(
    split: str,
    batch_size: int = 4,
    seed: int = 0,
    steps_per_epoch: int = 2,
    **_unused_settings: object,
) -> SyntheticDataset:
    """Hydra-selectable factory with the dataset interface consumed by Trainer."""
    split_offset = {"train": 0, "val": 1, "test": 2}[split]
    return SyntheticDataset(
        steps_per_epoch=steps_per_epoch, batch_size=batch_size, seed=seed + split_offset
    )
