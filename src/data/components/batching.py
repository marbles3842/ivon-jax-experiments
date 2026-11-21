import jax
import jax.random as jr


def shuffled_batch_indices(
    key: jax.Array,
    num_examples: int,
    steps_per_epoch: int,
    batch_size: int,
    start_step: int = 0,
) -> jax.Array:
    """Shuffled example indices for one epoch, shaped (steps_per_epoch - start_step, batch_size)"""
    perm = jr.permutation(key, num_examples)
    batches = perm[: steps_per_epoch * batch_size].reshape(steps_per_epoch, batch_size)
    return batches[start_step:]


def split_batches(array: jax.Array, batch_size: int) -> tuple[jax.Array, jax.Array]:
    """Sequential batches without a gather: (full_batches, B, ...) plus the (N % B, ...) tail."""
    num_full = array.shape[0] // batch_size
    full = array[: num_full * batch_size].reshape(num_full, batch_size, *array.shape[1:])
    return full, array[num_full * batch_size :]
