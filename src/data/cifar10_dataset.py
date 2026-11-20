from collections.abc import Iterator, Sequence
from typing import Any, Literal

import grain
import jax
import numpy as np

from .components.inmemory_source import load_to_memory

SplitName = Literal["train", "val", "test"]


class Normalize(grain.transforms.Map):
    def __init__(self) -> None:
        self.mean = np.array((0.4914, 0.4822, 0.4465), dtype=np.float32)
        self.std = np.array((0.2470, 0.2435, 0.2616), dtype=np.float32)

    def map(self, element: dict[str, Any]) -> dict[str, Any]:
        img = element["img"].astype(np.float32)
        img = img / np.float32(255.0)
        img = (img - self.mean) / self.std
        return {"img": img, "label": element["label"]}


class Augment(grain.transforms.RandomMap):
    def random_map(self, element: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
        img = element["img"]
        if rng.random() > 0.5:
            img = np.fliplr(img)
        padded = np.pad(img, ((4, 4), (4, 4), (0, 0)), mode="reflect")
        y = int(rng.integers(0, 9))
        x = int(rng.integers(0, 9))
        img = padded[y : y + 32, x : x + 32]
        return {"img": img, "label": element["label"]}


class AsTuple(grain.transforms.Map):
    def map(self, element: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        return (element["img"], element["label"])


class CIFAR10Dataset:
    """CIFAR-10 dataset wrapper around an in-memory Grain MapDataset with split-specific
    pipelines."""

    def __init__(
        self,
        dataset: grain.MapDataset,
        num_records: int,
        batch_size: int,
        worker_count: int,
        shard_options: grain.sharding.ShardOptions,
        drop_remainder: bool = True,
        scan_steps: int = 10,
    ) -> None:
        self.dataset = dataset
        self.num_records = num_records
        self.batch_size = batch_size
        self.shard_options = shard_options
        self.drop_remainder = drop_remainder
        self.worker_count = worker_count
        self.scan_steps = scan_steps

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
        split_map: dict[str, str] = {
            "train": f"train[:{train_size}]",
            "val": f"train[{train_size}:{train_size + val_size}]",
            "test": f"test[:{test_size}]",
        }
        if split not in split_map:
            raise ValueError(f"Unsupported split '{split}'. Expected 'train', 'val', or 'test'.")
        return split_map[split]

    @classmethod
    def _load_map_dataset(
        cls,
        split: SplitName,
        path: str,
        data_dir: str,
        keep_in_memory: bool,
        train_val_test_split: Sequence[int],
        shard_options: grain.sharding.ShardOptions,
        format: str = "numpy",
    ) -> tuple[grain.MapDataset, int]:
        hf_split = cls._resolve_hf_split(split, train_val_test_split)
        source = load_to_memory(
            path=path,
            data_dir=data_dir,
            split=hf_split,
            keep_in_memory=keep_in_memory,
            format=format,
        )
        ds = grain.MapDataset.source(source)
        if shard_options.shard_count > 1:
            n = len(source)
            shard_count = shard_options.shard_count
            shard_index = shard_options.shard_index
            if shard_options.drop_remainder:
                per_shard = n // shard_count
                start = shard_index * per_shard
                end = start + per_shard
            else:
                base = n // shard_count
                rem = n % shard_count
                start = shard_index * base + min(shard_index, rem)
                end = start + base + (1 if shard_index < rem else 0)
            ds = ds.slice(slice(start, end))
        return ds, len(source)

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
        scan_steps: int = 10,
    ) -> "CIFAR10Dataset":
        if split == "train":
            return cls.train(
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
                scan_steps=scan_steps,
            )
        if split == "val":
            return cls.val(
                path=path,
                data_dir=data_dir,
                batch_size=batch_size,
                keep_in_memory=keep_in_memory,
                train_val_test_split=train_val_test_split,
                worker_count=worker_count,
                shard_options=shard_options,
                drop_remainder=drop_remainder,
                format=format,
                scan_steps=scan_steps,
            )
        if split == "test":
            return cls.test(
                path=path,
                data_dir=data_dir,
                batch_size=batch_size,
                keep_in_memory=keep_in_memory,
                train_val_test_split=train_val_test_split,
                worker_count=worker_count,
                shard_options=shard_options,
                drop_remainder=drop_remainder,
                format=format,
                scan_steps=scan_steps,
            )
        raise ValueError(f"Unsupported split '{split}'. Expected 'train', 'val', or 'test'.")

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
        scan_steps: int = 10,
    ) -> "CIFAR10Dataset":
        ds, num_records = cls._load_map_dataset(
            split="train",
            path=path,
            data_dir=data_dir,
            keep_in_memory=keep_in_memory,
            train_val_test_split=train_val_test_split,
            shard_options=shard_options,
            format=format,
        )
        effective_seed = 0 if seed is None else seed
        ds = (
            ds.seed(effective_seed)
            .shuffle()
            .repeat(num_epochs)
            .apply([Augment(), Normalize(), AsTuple()])
        )
        return cls(
            dataset=ds,
            num_records=num_records,
            batch_size=batch_size,
            worker_count=worker_count,
            shard_options=shard_options,
            drop_remainder=drop_remainder,
            scan_steps=scan_steps,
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
        scan_steps: int = 10,
    ) -> "CIFAR10Dataset":
        ds, num_records = cls._load_map_dataset(
            split="val",
            path=path,
            data_dir=data_dir,
            keep_in_memory=keep_in_memory,
            train_val_test_split=train_val_test_split,
            shard_options=shard_options,
            format=format,
        )
        ds = ds.apply([Normalize(), AsTuple()])
        return cls(
            dataset=ds,
            num_records=num_records,
            batch_size=batch_size,
            worker_count=worker_count,
            shard_options=shard_options,
            drop_remainder=drop_remainder,
            scan_steps=scan_steps,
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
        scan_steps: int = 10,
    ) -> "CIFAR10Dataset":
        ds, num_records = cls._load_map_dataset(
            split="test",
            path=path,
            data_dir=data_dir,
            keep_in_memory=keep_in_memory,
            train_val_test_split=train_val_test_split,
            shard_options=shard_options,
            format=format,
        )
        ds = ds.apply([Normalize(), AsTuple()])
        return cls(
            dataset=ds,
            num_records=num_records,
            batch_size=batch_size,
            worker_count=worker_count,
            shard_options=shard_options,
            drop_remainder=drop_remainder,
            scan_steps=scan_steps,
        )

    def __len__(self) -> int:
        return self.num_records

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

    @property
    def chunks_per_epoch(self) -> int:
        if self.drop_remainder:
            return self.steps_per_epoch // self.scan_steps
        return (self.steps_per_epoch + self.scan_steps - 1) // self.scan_steps

    def loader(self) -> grain.IterDataset:
        ds = (
            self.dataset.batch(batch_size=self.batch_size, drop_remainder=self.drop_remainder)
            .batch(batch_size=self.scan_steps, drop_remainder=self.drop_remainder)
            .to_iter_dataset()
            .mp_prefetch(grain.MultiprocessingOptions(num_workers=self.worker_count))
        )
        return grain.experimental.device_put(ds=ds, device=jax.devices()[0])

    def __iter__(self) -> Iterator[tuple[jax.Array, jax.Array]]:
        return iter(self.loader())
