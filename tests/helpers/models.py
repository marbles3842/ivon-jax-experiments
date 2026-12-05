import jax
from flax import nnx


class SimpleMLP(nnx.Module):
    """Lightweight MLP with BatchNorm for unit tests and local dev runs."""

    def __init__(
        self,
        rngs: nnx.Rngs,
        input_size: int = 784,
        lin1_size: int = 256,
        lin2_size: int = 256,
        lin3_size: int = 256,
        output_size: int = 10,
    ):
        self.model = nnx.Sequential(
            nnx.Linear(input_size, lin1_size, rngs=rngs),
            nnx.BatchNorm(lin1_size, rngs=rngs),
            nnx.relu,
            nnx.Linear(lin1_size, lin2_size, rngs=rngs),
            nnx.BatchNorm(lin2_size, rngs=rngs),
            nnx.relu,
            nnx.Linear(lin2_size, lin3_size, rngs=rngs),
            nnx.BatchNorm(lin3_size, rngs=rngs),
            nnx.relu,
            nnx.Linear(lin3_size, output_size, rngs=rngs),
        )

    def __call__(self, x: jax.Array):
        x = x.reshape(x.shape[0], -1)
        return self.model(x)
