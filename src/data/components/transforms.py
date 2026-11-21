import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

CIFAR10_MEAN = np.array((0.4914, 0.4822, 0.4465), dtype=np.float32)
CIFAR10_STD = np.array((0.2470, 0.2435, 0.2616), dtype=np.float32)
IMG_SIZE = 32


def normalize(img_batch: jax.Array) -> jax.Array:
    """Uint8 (..., H, W, 3) -> normalized float32."""
    x = img_batch.astype(jnp.float32) * jnp.float32(1.0 / 255.0)
    return (x - CIFAR10_MEAN) / CIFAR10_STD


def augment_prepadded(img_batch: jax.Array, key: jax.Array) -> jax.Array:
    """Random crop + horizontal flip on a reflect-pre-padded uint8 batch.

    (B, 32 + 2*pad, 32 + 2*pad, 3) uint8 -> (B, 32, 32, 3) normalized float32.
    """
    batch_size = img_batch.shape[0]
    max_offset = img_batch.shape[1] - IMG_SIZE + 1
    key_y, key_x, key_flip = jr.split(key, 3)
    ys = jr.randint(key_y, (batch_size,), 0, max_offset)
    xs = jr.randint(key_x, (batch_size,), 0, max_offset)

    def crop(img: jax.Array, y: jax.Array, x: jax.Array) -> jax.Array:
        return jax.lax.dynamic_slice(img, (y, x, 0), (IMG_SIZE, IMG_SIZE, img.shape[-1]))

    cropped = jax.vmap(crop)(img_batch, ys, xs)
    x = normalize(cropped)
    flip = jr.bernoulli(key_flip, 0.5, (batch_size,))
    return jnp.where(flip[:, None, None, None], x[:, :, ::-1, :], x)
