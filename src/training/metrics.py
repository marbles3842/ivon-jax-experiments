import jax
from flax import nnx


def create_metrics() -> nnx.MultiMetric:
    return nnx.MultiMetric(
        accuracy=nnx.metrics.Accuracy(),
        loss=nnx.metrics.Average("loss"),
    )


def update_metrics(
    metrics: nnx.MultiMetric, loss: jax.Array, logits: jax.Array, labels: jax.Array
) -> None:
    metrics.update(loss=loss, logits=logits, labels=labels)
