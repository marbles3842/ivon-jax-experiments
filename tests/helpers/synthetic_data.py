"""Small deterministic datasets for exercising the real training entry points."""

from collections.abc import Iterator

import numpy as np


class SyntheticDataset:
    def __init__(
        self, split: str, batch_size: int, steps_per_epoch: int, num_epochs: int, seed: int
    ) -> None:
        self.split = split
        self.batch_size = batch_size
        self.steps_per_epoch = steps_per_epoch
        self.num_epochs = num_epochs if split == "train" else 1
        self.seed = seed
        self.batches_yielded = 0

    def loader(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        rng = np.random.default_rng(self.seed + {"train": 0, "val": 1, "test": 2}[self.split])
        for _ in range(self.steps_per_epoch * self.num_epochs):
            data = rng.normal(size=(self.batch_size, 784)).astype(np.float32)
            labels = rng.integers(0, 10, size=self.batch_size, dtype=np.int32)
            self.batches_yielded += 1
            yield data, labels


def make_dataset(
    split: str,
    batch_size: int = 4,
    num_epochs: int = 2,
    seed: int = 0,
    steps_per_epoch: int = 2,
    **_unused_mnist_settings: object,
) -> SyntheticDataset:
    """Hydra-selectable factory with the dataset interface consumed by Trainer."""
    return SyntheticDataset(split, batch_size, steps_per_epoch, num_epochs, seed)
