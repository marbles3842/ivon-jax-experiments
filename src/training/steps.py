from typing import Tuple

import jax
import optax
from flax import nnx

from src.training.metrics import update_metrics


def loss_fn(model: nnx.Module, data: jax.Array, labels: jax.Array) -> tuple[jax.Array, jax.Array]:
    logits = model(data)
    loss = optax.softmax_cross_entropy_with_integer_labels(logits=logits, labels=labels).mean()
    return loss, logits


@nnx.jit
def train_step(
    model: nnx.Module,
    optimizer: nnx.Optimizer,
    metrics: nnx.MultiMetric,
    data: jax.Array,
    labels: jax.Array,
) -> None:
    (loss, logits), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model, data, labels)
    optimizer.update(model, grads)
    update_metrics(metrics, loss=loss, logits=logits, labels=labels)


@nnx.jit
def eval_step(
    model: nnx.Module,
    metrics: nnx.MultiMetric,
    data: jax.Array,
    labels: jax.Array,
) -> None:
    loss, logits = loss_fn(model, data, labels)
    update_metrics(metrics, loss=loss, logits=logits, labels=labels)
