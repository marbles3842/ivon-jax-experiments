import flax.nnx as nnx
import jax
import jax.numpy as jnp


class FilterResponseNorm(nnx.Module):
    """Filter Response Normalization (FRN) with TLU activation (Singh & Krishnan, 2020;
    arXiv:1911.09737)."""

    def __init__(self, features: int, eps: float = 1e-6):
        self.eps = eps
        shape = (1, 1, 1, features)
        self.tau = nnx.Param(jnp.zeros(shape=shape))
        self.beta = nnx.Param(jnp.zeros(shape=shape))
        self.gamma = nnx.Param(jnp.ones(shape=shape))

    def __call__(self, x: jax.Array) -> jax.Array:
        msn = jnp.mean(jnp.square(x), axis=(1, 2), keepdims=True)
        z = self.gamma * x * jax.lax.rsqrt(msn + self.eps) + self.beta
        return self._tlu(z)

    def _tlu(self, z: jax.Array) -> jax.Array:
        return jnp.maximum(z, self.tau)
