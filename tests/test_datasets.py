"""Exercise the CIFAR-10 device-memory dataset and its transforms with a local download
boundary."""

import itertools

import jax
import jax.random as jr
import numpy as np
import pytest

from src.data import cifar10_dataset
from src.data.cifar10_dataset import CIFAR10Dataset, _host_shard
from src.data.components import inmemory_source
from src.data.components.transforms import (
    CIFAR10_MEAN,
    CIFAR10_STD,
    augment_prepadded,
    normalize,
)

SPLIT_SIZES = {"train[:9]": 9, "train[9:12]": 3, "test[:5]": 5}


def _image(index: int) -> np.ndarray:
    """Deterministic, non-symmetric 32x32x3 uint8 image whose top-left pixel encodes `index`."""
    rng = np.random.default_rng(index)
    img = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    img[0, 0, 0] = index
    return img


class _LocalHFData:
    def __init__(self, length: int) -> None:
        self.images = np.stack([_image(i) for i in range(length)])
        self.labels = np.arange(length) % 10
        self.format = None

    def with_format(self, format: str) -> "_LocalHFData":
        self.format = format
        return self

    def __getitem__(self, index: slice) -> dict:
        return {"img": self.images[index], "label": self.labels[index]}


@pytest.fixture
def local_download(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    calls: list[dict] = []

    def fake_load_dataset(**kwargs: object) -> _LocalHFData:
        calls.append(dict(kwargs))
        return _LocalHFData(SPLIT_SIZES[str(kwargs["split"])])

    monkeypatch.setattr(inmemory_source, "load_dataset", fake_load_dataset)
    inmemory_source.load_to_memory.cache_clear()
    yield calls
    inmemory_source.load_to_memory.cache_clear()


def _dataset(split: str, *, augment: bool = True, drop_remainder: bool = True) -> CIFAR10Dataset:
    return CIFAR10Dataset.from_split(
        split=split,
        path="local/cifar10",
        data_dir="unused-cache",
        keep_in_memory=True,
        train_val_test_split=[9, 3, 5],
        batch_size=4,
        seed=3,
        augment=augment,
        drop_remainder=drop_remainder,
    )


def test_splits_shapes_dtypes_and_download_args(local_download: list[dict]) -> None:
    train = _dataset("train")
    val = _dataset("val")
    test = _dataset("test")

    assert [call["split"] for call in local_download] == ["train[:9]", "train[9:12]", "test[:5]"]
    assert all(call["path"] == "local/cifar10" for call in local_download)
    assert all(call["cache_dir"] == "unused-cache" for call in local_download)

    assert train.images.shape == (9, 40, 40, 3)
    assert val.images.shape == (3, 32, 32, 3)
    assert test.images.shape == (5, 32, 32, 3)
    for ds in (train, val, test):
        assert isinstance(ds.images, jax.Array) and isinstance(ds.labels, jax.Array)
        assert ds.images.dtype == np.uint8
        assert ds.labels.dtype == np.int32
        assert ds.num_classes == 10
        assert ds.preprocess_fn is normalize
    assert np.array_equal(np.asarray(test.labels), np.arange(5) % 10)
    assert train.seed == 3 and train.batch_size == 4


def test_augmentation_only_on_train(local_download: list[dict]) -> None:
    train = _dataset("train")
    assert train.augment_fn is augment_prepadded
    assert _dataset("val").augment_fn is None
    assert _dataset("test").augment_fn is None

    plain_train = _dataset("train", augment=False)
    assert plain_train.augment_fn is None
    assert plain_train.images.shape == (9, 32, 32, 3)


def test_train_images_are_reflect_prepadded(local_download: list[dict]) -> None:
    padded = np.asarray(_dataset("train").images)
    originals = np.stack([_image(i) for i in range(9)])
    assert np.array_equal(padded[:, 4:36, 4:36], originals)
    expected = np.pad(originals, ((0, 0), (4, 4), (4, 4), (0, 0)), mode="reflect")
    assert np.array_equal(padded, expected)


def test_split_is_loaded_once_and_cached(local_download: list[dict]) -> None:
    _dataset("train")
    _dataset("train", augment=False)
    assert len(local_download) == 1


@pytest.mark.parametrize(
    ("drop_remainder", "train_steps"),
    [(True, 2), (False, 3)],
)
def test_steps_per_epoch(
    local_download: list[dict], drop_remainder: bool, train_steps: int
) -> None:
    assert _dataset("train", drop_remainder=drop_remainder).steps_per_epoch == train_steps
    assert _dataset("val", drop_remainder=False).steps_per_epoch == 1
    assert _dataset("test", drop_remainder=False).steps_per_epoch == 2


def test_invalid_split_arguments_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported split"):
        CIFAR10Dataset._resolve_hf_split("other", [9, 3, 5])
    with pytest.raises(ValueError, match="3 elements"):
        CIFAR10Dataset._resolve_hf_split("train", [9, 3])


def test_normalize_matches_cifar10_statistics() -> None:
    batch = np.stack([_image(0), _image(1)])
    out = np.asarray(normalize(batch))
    expected = (batch.astype(np.float32) / 255.0 - CIFAR10_MEAN) / CIFAR10_STD
    assert out.dtype == np.float32
    assert out.shape == batch.shape
    np.testing.assert_allclose(out, expected, rtol=1e-6, atol=1e-6)


def test_augment_prepadded_is_a_normalized_crop_or_flip() -> None:
    originals = np.stack([_image(i) for i in range(6)])
    padded = np.pad(originals, ((0, 0), (4, 4), (4, 4), (0, 0)), mode="reflect")
    key = jr.key(0)

    out = np.asarray(augment_prepadded(padded, key))
    assert out.shape == (6, 32, 32, 3)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, np.asarray(augment_prepadded(padded, key)))
    assert not np.array_equal(out, np.asarray(augment_prepadded(padded, jr.key(1))))

    normalized = np.asarray(normalize(padded))
    for img, aug in zip(normalized, out, strict=True):
        candidates = (
            crop[:, ::-1] if flip else crop
            for y, x, flip in itertools.product(range(9), range(9), (False, True))
            for crop in [img[y : y + 32, x : x + 32]]
        )
        assert any(np.allclose(aug, c, atol=1e-6) for c in candidates)


def test_host_shard_single_and_multi_host(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _host_shard(10) == slice(0, 10)

    monkeypatch.setattr(jax, "process_count", lambda: 3)
    shards = []
    for index in range(3):
        monkeypatch.setattr(jax, "process_index", lambda index=index: index)
        shards.append(_host_shard(10))
    assert shards == [slice(0, 3), slice(3, 6), slice(6, 9)]


def test_from_split_keeps_only_this_hosts_shard(
    local_download: list[dict], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cifar10_dataset.jax, "process_count", lambda: 2)
    monkeypatch.setattr(cifar10_dataset.jax, "process_index", lambda: 1)
    test = _dataset("test")
    # 5 examples over 2 hosts -> 2 per host, remainder dropped; host 1 gets examples 2 and 3.
    assert len(test) == 2
    assert np.asarray(test.images)[:, 0, 0, 0].tolist() == [2, 3]
    assert np.asarray(test.labels).tolist() == [2, 3]
