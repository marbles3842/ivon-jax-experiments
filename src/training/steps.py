from functools import partial

import jax
import optax
from flax import nnx
from jax.lax import scan

from src.training.metrics import update_metrics


def loss_fn(model: nnx.Module, data: jax.Array, labels: jax.Array) -> tuple[jax.Array, jax.Array]:
    logits = model(data)
    loss = optax.softmax_cross_entropy_with_integer_labels(logits=logits, labels=labels).mean()
    return loss, logits


@jax.jit
def train_step(graphdef, state, data, labels):
    model, optimizer, metrics = nnx.merge(graphdef, state)
    (loss, logits), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model, data, labels)
    optimizer.update(model, grads)
    update_metrics(metrics, loss=loss, logits=logits, labels=labels)
    state = nnx.state((model, optimizer, metrics))
    return state


@jax.jit
def eval_step(graphdef, state, data, labels):
    model, metrics = nnx.merge(graphdef, state)
    loss, logits = loss_fn(model, data, labels)
    update_metrics(metrics, loss=loss, logits=logits, labels=labels)
    state = nnx.state((model, metrics))
    return state


def step_scan(step_fn, graphdef, state, batch_data, batch_labels):
    """Apply ``step_fn`` sequentially over a chunk of micro-batches using ``jax.lax.scan``."""

    def step(state, x):
        data, labels = x
        new_state = step_fn(graphdef, state, data, labels)
        return new_state, None

    final_state, _ = scan(step, init=state, xs=(batch_data, batch_labels))
    return final_state


train_step_scan = jax.jit(partial(step_scan, train_step))
eval_step_scan = jax.jit(partial(step_scan, eval_step))
