"""Exercise the real MNIST adapter and Grain loader with a local download boundary."""

import grain
import numpy as np
import pytest

from src.data import mnist_dataset


class _LocalHFData:
    def __init__(self, length: int) -> None:
        self.records = [
            {"image": np.full((28, 28), index, dtype=np.uint8), "label": index}
            for index in range(length)
        ]
        self.format = None

    def with_format(self, format: str) -> "_LocalHFData":
        self.format = format
        return self

    def __getitem__(self, index: int | slice) -> dict:
        if isinstance(index, slice):
            sliced = self.records[index]
            return {
                "image": np.stack([r["image"] for r in sliced]),
                "label": np.asarray([r["label"] for r in sliced]),
            }
        return self.records[index]

    def __len__(self) -> int:
        return len(self.records)


@pytest.fixture
def local_download(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    calls: list[dict] = []

    def fake_load_dataset(**kwargs: object) -> _LocalHFData:
        calls.append(dict(kwargs))
        return _LocalHFData(
            {"train[:9]": 9, "train[9:12]": 3, "test[:5]": 5}[str(kwargs["split"])]
        )

    monkeypatch.setattr(mnist_dataset, "load_dataset", fake_load_dataset)
    return calls


def _dataset(split: str, *, drop_remainder: bool, seed: int = 4, num_epochs: int = 2):
    return mnist_dataset.MnistDataset.from_split(
        split=split,
        path="local/mnist",
        data_dir="unused-cache",
        batch_size=4,
        keep_in_memory=True,
        train_val_test_split=[9, 3, 5],
        worker_count=0,
        shard_options=grain.sharding.NoSharding(),
        seed=seed,
        num_epochs=num_epochs,
        drop_remainder=drop_remainder,
    )


def test_splits_normalization_and_integer_labels(local_download: list[dict]) -> None:
    train = _dataset("train", drop_remainder=True)
    val = _dataset("val", drop_remainder=False)
    test = _dataset("test", drop_remainder=False)
    assert [call["split"] for call in local_download] == ["train[:9]", "train[9:12]", "test[:5]"]
    assert all(call["path"] == "local/mnist" for call in local_download)
    assert train.source.format == val.source.format == test.source.format == "numpy"

    images, labels = next(iter(train.loader()))
    assert images.shape == (4, 784)
    assert images.dtype == np.float32
    assert np.issubdtype(labels.dtype, np.integer)
    assert np.allclose(images[:, 0], np.asarray(labels) / 255.0)
    assert np.all((images >= 0) & (images <= 1))


def test_train_only_seed_shuffle_repetition_and_remainder(local_download: list[dict]) -> None:
    train = _dataset("train", drop_remainder=True)
    same_seed = _dataset("train", drop_remainder=True)
    changed_seed = _dataset("train", drop_remainder=True, seed=19)
    val = _dataset("val", drop_remainder=False)
    test = _dataset("test", drop_remainder=False)

    def labels(dataset) -> list[int]:
        return [int(label) for _, batch_labels in dataset.loader() for label in batch_labels]

    train_labels = labels(train)
    assert train_labels == labels(same_seed)
    assert train_labels != labels(changed_seed)
    assert train.num_epochs == 2
    assert val.num_epochs == test.num_epochs == 1
    assert val.seed is None and test.seed is None
    assert labels(val) == [0, 1, 2]
    assert labels(test) == [0, 1, 2, 3, 4]
    assert train.steps_per_epoch == 2
    assert val.steps_per_epoch == 1
    assert test.steps_per_epoch == 2
    assert len(list(train.loader())) == 4
    assert len(list(val.loader())) == 1
    assert len(list(test.loader())) == 2

    keep_tail = _dataset("train", drop_remainder=False, num_epochs=1)
    assert keep_tail.steps_per_epoch == 3
    assert [len(batch_labels) for _, batch_labels in keep_tail.loader()] == [4, 4, 1]


def test_invalid_split_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported split"):
        mnist_dataset.MnistDataset._resolve_hf_split("other", [9, 3, 5])
