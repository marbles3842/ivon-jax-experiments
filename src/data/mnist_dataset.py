from collections.abc import Iterator, Sequence
from typing import Any, Literal

import grain
from datasets import load_dataset

SplitName = Literal["train", "val", "test"]


class ReshapeAndNormalize(grain.transforms.Map):
    def map(self, element: dict):
        image = element["image"]
        reshaped = image.reshape(-1) if image.ndim == 2 else image.reshape(image.shape[0], -1)
        return (
            reshaped.astype("float32") / 255.0,
            element["label"],
        )


class _MaterializedSource:
    """In-memory record store that avoids per-item Arrow/PNG decoding across epochs."""

    def __init__(self, source: Any) -> None:
        self.format = getattr(source, "format", None)
        cols = source[:]
        self._records = [
            {"image": image, "label": label} for image, label in zip(cols["image"], cols["label"])
        ]

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._records[index]


class MnistDataset:
    """MNIST dataset wrapper around a Hugging Face dataset split and Grain MapDataset."""

    def __init__(
        self,
        source: Any,
        batch_size: int,
        num_epochs: int,
        worker_count: int,
        shard_options: grain.sharding.ShardOptions,
        seed: int | None = None,
        drop_remainder: bool = True,
    ) -> None:
        self.source = source
        self.batch_size = batch_size
        self.seed = seed
        self.num_epochs = num_epochs
        self.shard_options = shard_options
        self.drop_remainder = drop_remainder
        self.worker_count = worker_count

    @classmethod
    def _resolve_hf_split(
        cls,
        split: SplitName,
        train_val_test_split: Sequence[int],
    ) -> str:
        if len(train_val_test_split) != 3:
            raise ValueError(
                f"`train_val_test_split` must have 3 elements, got {train_val_test_split}."
            )
        train_size, val_size, test_size = train_val_test_split
        if split == "train":
            return f"train[:{train_size}]"
        if split == "val":
            return f"train[{train_size}:{train_size + val_size}]"
        if split == "test":
            return f"test[:{test_size}]"
        raise ValueError(f"Unsupported split '{split}'. Expected 'train', 'val', or 'test'.")

    @classmethod
    def from_split(
        cls,
        split: SplitName,
        path: str,
        data_dir: str,
        batch_size: int,
        keep_in_memory: bool,
        train_val_test_split: Sequence[int],
        worker_count: int,
        shard_options: grain.sharding.ShardOptions,
        seed: int | None = None,
        num_epochs: int = 1,
        drop_remainder: bool = True,
        format: str = "numpy",
    ) -> "MnistDataset":
        # Keep `format` as "numpy": Grain workers are separate processes, and "jax"
        # makes each one initialize the JAX backend. On TPU only one process may hold
        # the device, so workers crash with "TPU is already in use".
        hf_split = cls._resolve_hf_split(split, train_val_test_split)
        # Dataset path comes from the user's Hydra config; revision pinning is left to the user.
        source = load_dataset(  # nosec B615
            path=path,
            cache_dir=data_dir,
            split=hf_split,
            keep_in_memory=keep_in_memory,
        ).with_format(format)
        if keep_in_memory:
            source = _MaterializedSource(source)

        effective_seed = seed if split == "train" else None
        effective_num_epochs = num_epochs if split == "train" else 1
        return cls(
            source=source,
            batch_size=batch_size,
            num_epochs=effective_num_epochs,
            worker_count=worker_count,
            seed=effective_seed,
            shard_options=shard_options,
            drop_remainder=drop_remainder,
        )

    @classmethod
    def train(
        cls,
        path: str,
        data_dir: str,
        batch_size: int,
        seed: int | None,
        keep_in_memory: bool,
        train_val_test_split: Sequence[int],
        num_epochs: int,
        worker_count: int,
        shard_options: grain.sharding.ShardOptions,
        drop_remainder: bool = True,
        format: str = "numpy",
    ) -> "MnistDataset":
        return cls.from_split(
            split="train",
            path=path,
            data_dir=data_dir,
            batch_size=batch_size,
            seed=seed,
            keep_in_memory=keep_in_memory,
            train_val_test_split=train_val_test_split,
            num_epochs=num_epochs,
            worker_count=worker_count,
            shard_options=shard_options,
            drop_remainder=drop_remainder,
            format=format,
        )

    @classmethod
    def val(
        cls,
        path: str,
        data_dir: str,
        batch_size: int,
        keep_in_memory: bool,
        train_val_test_split: Sequence[int],
        worker_count: int,
        shard_options: grain.sharding.ShardOptions,
        drop_remainder: bool = False,
        format: str = "numpy",
    ) -> "MnistDataset":
        return cls.from_split(
            split="val",
            path=path,
            data_dir=data_dir,
            batch_size=batch_size,
            seed=None,
            keep_in_memory=keep_in_memory,
            train_val_test_split=train_val_test_split,
            num_epochs=1,
            worker_count=worker_count,
            shard_options=shard_options,
            drop_remainder=drop_remainder,
            format=format,
        )

    @classmethod
    def test(
        cls,
        path: str,
        data_dir: str,
        batch_size: int,
        keep_in_memory: bool,
        train_val_test_split: Sequence[int],
        worker_count: int,
        shard_options: grain.sharding.ShardOptions,
        drop_remainder: bool = False,
        format: str = "numpy",
    ) -> "MnistDataset":
        return cls.from_split(
            split="test",
            path=path,
            data_dir=data_dir,
            batch_size=batch_size,
            seed=None,
            keep_in_memory=keep_in_memory,
            train_val_test_split=train_val_test_split,
            num_epochs=1,
            worker_count=worker_count,
            shard_options=shard_options,
            drop_remainder=drop_remainder,
            format=format,
        )

    def __len__(self) -> int:
        return len(self.source)

    @property
    def num_classes(self) -> int:
        return 10

    @property
    def steps_per_epoch(self) -> int:
        shard_count = self.shard_options.shard_count
        if self.shard_options.drop_remainder:
            records_per_shard = len(self) // shard_count
        else:
            records_per_shard = (
                len(self) - self.shard_options.shard_index + shard_count - 1
            ) // shard_count

        if self.drop_remainder:
            return records_per_shard // self.batch_size
        return (records_per_shard + self.batch_size - 1) // self.batch_size

    def _index_sampler(self, seed: int | None, shuffle: bool) -> grain.samplers.Sampler:
        effective_seed = seed if seed is not None else self.seed

        return grain.samplers.IndexSampler(
            num_records=len(self),
            num_epochs=self.num_epochs,
            shard_options=self.shard_options,
            shuffle=shuffle,
            seed=effective_seed,
        )

    def loader(self, seed: int | None = None) -> grain.DataLoader:
        source = grain.MapDataset.source(self.source)
        effective_seed = seed if seed is not None else self.seed
        sampler = self._index_sampler(seed=effective_seed, shuffle=effective_seed is not None)
        return grain.DataLoader(
            data_source=source,
            sampler=sampler,
            operations=[self._batch_transform(), ReshapeAndNormalize()],
            worker_count=self.worker_count,
        )

    def _batch_transform(self):
        return grain.transforms.Batch(
            batch_size=self.batch_size, drop_remainder=self.drop_remainder
        )

    def __iter__(self) -> Iterator[tuple[Any, Any]]:
        return iter(self.loader())
