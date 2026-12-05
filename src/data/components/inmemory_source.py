from functools import lru_cache

import grain
import numpy as np
from datasets import load_dataset


class InMemoryArraySource(grain.sources.RandomAccessDataSource):

    def __init__(self, images: np.ndarray, labels: np.ndarray) -> None:
        self._images = images
        self._labels = labels

    def __len__(self) -> int:
        return len(self._images)

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        return {"img": self._images[idx], "label": self._labels[idx]}


@lru_cache(maxsize=8)
def load_to_memory(path: str, data_dir, split: str, keep_in_memory: bool, format="numpy"):
    source = load_dataset(
        path=path,
        cache_dir=data_dir,
        split=split,
        keep_in_memory=keep_in_memory,
    ).with_format(format)

    batch = source[:]
    return InMemoryArraySource(
        images=np.ascontiguousarray(batch["img"], dtype=np.uint8),
        labels=np.ascontiguousarray(batch["label"], dtype=np.int32),
    )
