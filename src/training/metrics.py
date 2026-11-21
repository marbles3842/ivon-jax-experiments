import jax
import jax.numpy as jnp
import optax
from flax import nnx


class BrierScore(nnx.metrics.Average):
    def __init__(self):
        super().__init__()

    def update(
        self,
        *,
        logits: jax.Array,
        labels: jax.Array,
        mask: jax.Array | None = None,
        **_,
    ) -> None:
        if logits.ndim != labels.ndim + 1:
            raise ValueError(
                f"Expected logits.ndim == labels.ndim + 1, got {logits.shape} and {labels.shape}."
            )
        probs = nnx.softmax(logits, axis=-1)
        labels_one_hot = nnx.one_hot(labels, num_classes=logits.shape[-1])
        per_sample_brier = jnp.sum((probs - labels_one_hot) ** 2, axis=-1)
        super().update(values=per_sample_brier, mask=mask)


def create_metrics() -> nnx.MultiMetric:
    return nnx.MultiMetric(
        accuracy=nnx.metrics.Accuracy(), loss=nnx.metrics.Average("loss"), brier_score=BrierScore()
    )


def update_metrics(
    metrics: nnx.MultiMetric, loss: jax.Array, logits: jax.Array, labels: jax.Array
) -> None:
    metrics.update(loss=loss, logits=logits, labels=labels)
