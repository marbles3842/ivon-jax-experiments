from collections.abc import Sequence
from functools import partial

import flax.nnx as nnx
import jax
import jax.numpy as jnp


class DevCNN(nnx.Module):
    """Small CNN for fast local CPU development and sanity checks."""

    def __init__(
        self,
        num_classes: int,
        rngs: nnx.Rngs,
        in_features: int = 3,
        channels: Sequence[int] = (16, 32),
    ):
        layers = []
        curr_features = in_features
        for out_features in channels:
            layers.extend(
                [
                    nnx.Conv(
                        in_features=curr_features,
                        out_features=out_features,
                        kernel_size=(3, 3),
                        strides=(2, 2),
                        padding="SAME",
                        rngs=rngs,
                    ),
                    nnx.relu,
                ]
            )
            curr_features = out_features
        layers.extend(
            [
                partial(jnp.mean, axis=(1, 2)),
                nnx.Linear(in_features=curr_features, out_features=num_classes, rngs=rngs),
            ]
        )
        self.layers = nnx.Sequential(*layers)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.layers(x)
