from collections.abc import Callable, Sequence
from functools import partial

import flax.nnx as nnx
import jax
import jax.numpy as jnp

from src.models.components.frn import FilterResponseNorm


class Block(nnx.Module):

    def __init__(
        self,
        in_features: int,
        out_features: int,
        activation: Callable[[jax.Array], jax.Array],
        rngs: nnx.Rngs,
        strides: int | Sequence[int] = 1,
        padding: str = "SAME",
        use_bias: bool = True,
    ):
        self.activation = activation
        strides = (strides, strides) if isinstance(strides, int) else tuple(strides)
        norm = partial(FilterResponseNorm, features=out_features)

        self.res_layer = nnx.Sequential(
            nnx.Conv(
                in_features=in_features,
                out_features=out_features,
                kernel_size=(3, 3),
                strides=strides,
                padding=padding,
                use_bias=use_bias,
                rngs=rngs,
            ),
            norm(),
            activation,
            nnx.Conv(
                in_features=out_features,
                out_features=out_features,
                kernel_size=(3, 3),
                strides=(1, 1),
                padding=padding,
                use_bias=use_bias,
                rngs=rngs,
            ),
            norm(),
        )

        needs_projection = strides != (1, 1) or in_features != out_features
        self.projection = (
            nnx.Sequential(
                nnx.Conv(
                    in_features=in_features,
                    out_features=out_features,
                    padding="SAME",
                    kernel_size=(1, 1),
                    strides=strides,
                    use_bias=use_bias,
                    rngs=rngs,
                ),
                norm(),
            )
            if needs_projection
            else nnx.identity
        )

    def __call__(self, x: jax.Array):
        residual = self.res_layer(x)
        x = self.projection(x)
        return self.activation(x + residual)


class ResNet(nnx.Module):

    def __init__(
        self,
        num_classes: int,
        in_features: int,
        out_features: int,
        stages: Sequence[int],
        activation: Callable[[jax.Array], jax.Array],
        rngs: nnx.Rngs,
    ):
        block = partial(Block, activation=activation, rngs=rngs)
        layers = [
            nnx.Conv(
                in_features=in_features,
                out_features=out_features,
                kernel_size=(3, 3),
                padding="SAME",
                strides=(1, 1),
                rngs=rngs,
            ),
            FilterResponseNorm(features=out_features),
            activation,
        ]
        curr_features = out_features
        for i, num_blocks in enumerate(stages):
            stage_features = out_features * (2**i)
            for j in range(num_blocks):
                layers.append(
                    block(
                        in_features=curr_features,
                        out_features=stage_features,
                        strides=2 if i > 0 and j == 0 else 1,
                    )
                )
                curr_features = stage_features
        layers.extend(
            [
                partial(jnp.mean, axis=(1, 2)),
                nnx.Linear(in_features=curr_features, out_features=num_classes, rngs=rngs),
            ]
        )
        self.layers = nnx.Sequential(*layers)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.layers(x)


# nnx.identity because Filter Response Norm already includes tlu()
ResNet20 = partial(
    ResNet, in_features=3, out_features=16, stages=[3, 3, 3], activation=nnx.identity
)
ResNet18 = partial(
    ResNet, in_features=3, out_features=64, stages=[2, 2, 2, 2], activation=nnx.identity
)
