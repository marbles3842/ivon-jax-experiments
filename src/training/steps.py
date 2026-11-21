from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from flax import nnx
from jax.lax import scan

from src.data.components.batching import shuffled_batch_indices, split_batches
from src.training.metrics import update_metrics

PreprocessFn = Callable[[jax.Array], jax.Array]
AugmentFn = Callable[[jax.Array, jax.Array], jax.Array]


def loss_fn(model: nnx.Module, data: jax.Array, labels: jax.Array) -> tuple[jax.Array, jax.Array]:
    logits = model(data)
    loss = optax.softmax_cross_entropy_with_integer_labels(logits=logits, labels=labels).mean()
    return loss, logits


def train_step_body(
    model: nnx.Module,
    optimizer: nnx.Optimizer,
    metrics: nnx.MultiMetric,
    data: jax.Array,
    labels: jax.Array,
) -> None:
    (loss, logits), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model, data, labels)
    optimizer.update(model, grads)
    update_metrics(metrics, loss=loss, logits=logits, labels=labels)


def eval_step_body(
    model: nnx.Module, metrics: nnx.MultiMetric, data: jax.Array, labels: jax.Array
) -> None:
    loss, logits = loss_fn(model, data, labels)
    update_metrics(metrics, loss=loss, logits=logits, labels=labels)


def make_train_epoch_fn(
    preprocess_fn: PreprocessFn,
    augment_fn: AugmentFn | None = None,
) -> Callable:
    """Build a jitted ``epoch_fn`` that runs the whole epoch in one lax.scan.

    Useful for faster training on CIFAR-10
    """

    @partial(
        jax.jit,
        static_argnames=("graphdef", "steps_per_epoch", "batch_size", "start_step"),
    )
    def epoch_fn(
        graphdef,
        state,
        images,
        labels,
        epoch_key,
        *,
        steps_per_epoch,
        batch_size,
        start_step=0,
    ):
        perm_key, aug_key = jr.split(epoch_key)
        batch_idx = shuffled_batch_indices(
            perm_key, images.shape[0], steps_per_epoch, batch_size, start_step
        )
        step_nums = jnp.arange(start_step, steps_per_epoch)

        def step(carry, xs):
            idx, step_num = xs
            model, optimizer, metrics = nnx.merge(graphdef, carry)
            batch = images[idx]
            if augment_fn is not None:
                data = augment_fn(batch, jr.fold_in(aug_key, step_num))
            else:
                data = preprocess_fn(batch)
            train_step_body(model, optimizer, metrics, data, labels[idx])
            return nnx.state((model, optimizer, metrics)), None

        state, _ = scan(step, state, (batch_idx, step_nums))
        return state

    return epoch_fn


def make_eval_epoch_fn(preprocess_fn: PreprocessFn) -> Callable:
    """Build a jitted ``eval_fn`` that runs the dataset in order in one lax.scan.

    Useful for faster eval on CIFAR-10
    """

    def step(graphdef, state, data, labels):
        model, metrics = nnx.merge(graphdef, state)
        eval_step_body(model, metrics, preprocess_fn(data), labels)
        return nnx.state((model, metrics))

    @partial(jax.jit, static_argnames=("graphdef", "batch_size", "drop_remainder"))
    def eval_fn(graphdef, state, images, labels, *, batch_size, drop_remainder=False):
        x_full, x_tail = split_batches(images, batch_size)
        y_full, y_tail = split_batches(labels, batch_size)

        state, _ = scan(
            lambda carry, xs: (step(graphdef, carry, *xs), None),
            state,
            (x_full, y_full),
        )
        if not drop_remainder and x_tail.shape[0] > 0:
            state = step(graphdef, state, x_tail, y_tail)
        return state

    return eval_fn
