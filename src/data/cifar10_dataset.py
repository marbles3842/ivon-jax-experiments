from collections.abc import Callable, Sequence
from typing import Literal

import jax
import numpy as np

from .components.inmemory_source import load_to_memory
from .components.transforms import augment_prepadded, normalize

SplitName = Literal["train", "val", "test"]

_PAD = 4


def _host_shard(n: int) -> slice:
    """Equal-size contiguous shard for this JAX process (remainder dropped so all hosts run the
    same number of steps)."""
    shard_count = jax.process_count()
    if shard_count == 1:
        return slice(0, n)
    per_shard = n // shard_count
    start = jax.process_index() * per_shard
    return slice(start, start + per_shard)


class CIFAR10Dataset:
    """CIFAR-10 split held in device memory as uint8 images and int32 labels.

    Train with `augment=True` stores reflect-pre-padded (N, 40, 40, 3) images and exposes
    `augment_fn`; otherwise images are (N, 32, 32, 3) and `augment_fn` is None. `preprocess_fn`
    normalizes un-augmented batches.
    """

    def __init__(
        self,
        images: jax.Array,
        labels: jax.Array,
        batch_size: int,
        seed: int = 0,
        drop_remainder: bool = True,
        augment_fn: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
    ) -> None:
        self.images = images
        self.labels = labels
        self.batch_size = batch_size
        self.seed = seed
        self.drop_remainder = drop_remainder
        self.augment_fn = augment_fn
        self.preprocess_fn: Callable[[jax.Array], jax.Array] = normalize

    @staticmethod
    def _resolve_hf_split(split: SplitName, train_val_test_split: Sequence[int]) -> str:
        if len(train_val_test_split) != 3:
            raise ValueError(
                f"`train_val_test_split` must have 3 elements, got {train_val_test_split}."
            )
        train_size, val_size, test_size = train_val_test_split
        split_map: dict[str, str] = {
            "train": f"train[:{train_size}]",
            "val": f"train[{train_size}:{train_size + val_size}]",
            "test": f"test[:{test_size}]",
        }
        if split not in split_map:
            raise ValueError(f"Unsupported split '{split}'. Expected 'train', 'val', or 'test'.")
        return split_map[split]

    @classmethod
    def from_split(
        cls,
        split: SplitName,
        path: str,
        data_dir: str,
        keep_in_memory: bool,
        train_val_test_split: Sequence[int],
        batch_size: int,
        seed: int = 0,
        augment: bool = True,
        drop_remainder: bool = True,
        format: str = "numpy",
    ) -> "CIFAR10Dataset":
        source = load_to_memory(
            path=path,
            data_dir=data_dir,
            split=cls._resolve_hf_split(split, train_val_test_split),
            keep_in_memory=keep_in_memory,
            format=format,
        )
        shard = _host_shard(len(source))
        images = source._images[shard]
        labels = source._labels[shard]

        use_augment = split == "train" and augment
        if use_augment:
            images = np.pad(images, ((0, 0), (_PAD, _PAD), (_PAD, _PAD), (0, 0)), mode="reflect")

        return cls(
            images=jax.device_put(images),
            labels=jax.device_put(labels),
            batch_size=batch_size,
            seed=seed,
            drop_remainder=drop_remainder,
            augment_fn=augment_prepadded if use_augment else None,
        )

    def __len__(self) -> int:
        return self.images.shape[0]

    @property
    def num_classes(self) -> int:
        return 10

    @property
    def steps_per_epoch(self) -> int:
        if self.drop_remainder:
            return len(self) // self.batch_size
        return -(-len(self) // self.batch_size)
