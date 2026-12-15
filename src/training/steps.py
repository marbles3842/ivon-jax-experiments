from collections.abc import Callable
from functools import partial

import ivon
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


@jax.jit
def train_step(
    graphdef: nnx.GraphDef,
    state: nnx.State,
    data: jax.Array,
    labels: jax.Array,
) -> nnx.State:
    model, optimizer, metrics = nnx.merge(graphdef, state)
    (loss, logits), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model, data, labels)
    optimizer.update(model, grads)
    update_metrics(metrics, loss=loss, logits=logits, labels=labels)
    return nnx.state((model, optimizer, metrics))


@jax.jit
def eval_step(
    graphdef: nnx.GraphDef,
    state: nnx.State,
    data: jax.Array,
    labels: jax.Array,
    opt_state: optax.OptState | None = None,
) -> nnx.State:
    model, metrics = nnx.merge(graphdef, state)
    loss, logits = loss_fn(model, data, labels)
    update_metrics(metrics, loss=loss, logits=logits, labels=labels)
    return nnx.state((model, metrics))


@partial(jax.jit, static_argnames=("num_samples",))
def eval_step_ivon(
    graphdef: nnx.GraphDef,
    state: nnx.State,
    data: jax.Array,
    labels: jax.Array,
    opt_state: optax.OptState | None = None,
    key: jax.Array | None = None,
    num_samples: int = 64,
) -> nnx.State:
    if not isinstance(opt_state, ivon.IVONState):
        raise ValueError(f"eval_step_ivon requires an IVONState opt_state, got {type(opt_state)}")
    if num_samples < 0:
        raise ValueError(f"num_samples must be >= 0, got {num_samples}")

    model, metrics = nnx.merge(graphdef, state)
    model_graphdef, params, rest = nnx.split(model, nnx.Param, ...)
    pure_params = nnx.as_pure(params)

    if num_samples == 0:
        mean_params = ivon.ivon_mean_params(pure_params, opt_state)
        mean_model = nnx.merge(model_graphdef, mean_params, rest)
        loss, logits = loss_fn(mean_model, data, labels)
        update_metrics(metrics, loss=loss, logits=logits, labels=labels)
        return nnx.state((model, metrics))

    if key is None:
        raise ValueError("eval_step_ivon requires a PRNG key when num_samples > 0")

    keys = jr.split(key, num_samples)

    def sample_log_probs(_, sample_key):
        sampled_params = ivon.ivon_sample_params(sample_key, pure_params, opt_state)
        sampled_model = nnx.merge(model_graphdef, sampled_params, rest)
        logits = sampled_model(data)
        return None, jax.nn.log_softmax(logits, axis=-1)

    _, all_log_probs = scan(sample_log_probs, None, keys)
    mc_log_probs = jax.scipy.special.logsumexp(all_log_probs, axis=0) - jnp.log(num_samples)
    loss = optax.softmax_cross_entropy_with_integer_labels(
        logits=mc_log_probs, labels=labels
    ).mean()
    update_metrics(metrics, loss=loss, logits=mc_log_probs, labels=labels)
    return nnx.state((model, metrics))


def make_train_epoch_fn(
    preprocess_fn: PreprocessFn,
    augment_fn: AugmentFn | None = None,
    train_step_fn: Callable = train_step,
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
            batch = images[idx]
            if augment_fn is not None:
                data = augment_fn(batch, jr.fold_in(aug_key, step_num))
            else:
                data = preprocess_fn(batch)
            return train_step_fn(graphdef, carry, data, labels[idx]), None

        state, _ = scan(step, state, (batch_idx, step_nums))
        return state

    return epoch_fn


def make_eval_epoch_fn(
    preprocess_fn: PreprocessFn,
    eval_step_fn: Callable = eval_step,
) -> Callable:
    """Build a jitted ``eval_fn`` that runs the dataset in order in one lax.scan.

    Useful for faster eval on CIFAR-10
    """

    @partial(jax.jit, static_argnames=("graphdef", "batch_size", "drop_remainder"))
    def eval_fn(
        graphdef,
        state,
        images,
        labels,
        *,
        batch_size,
        drop_remainder=False,
        opt_state: optax.OptState | None = None,
    ):
        x_full, x_tail = split_batches(images, batch_size)
        y_full, y_tail = split_batches(labels, batch_size)

        state, _ = scan(
            lambda carry, xs: (
                eval_step_fn(graphdef, carry, preprocess_fn(xs[0]), xs[1], opt_state=opt_state),
                None,
            ),
            state,
            (x_full, y_full),
        )
        if not drop_remainder and x_tail.shape[0] > 0:
            state = eval_step_fn(
                graphdef, state, preprocess_fn(x_tail), y_tail, opt_state=opt_state
            )
        return state

    return eval_fn
