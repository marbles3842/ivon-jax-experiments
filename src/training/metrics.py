import jax
import jax.numpy as jnp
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


class ExpectedCalibrationError(nnx.Metric):
    def __init__(self, num_bins: int = 20):
        self.num_bins = num_bins
        zeros = jnp.zeros((num_bins,), dtype=jnp.float32)
        self.bin_counts = nnx.metrics.MetricState(zeros)
        self.bin_conf_sums = nnx.metrics.MetricState(zeros)
        self.bin_correct_sums = nnx.metrics.MetricState(zeros)

    def reset(self) -> None:
        zeros = jnp.zeros((self.num_bins,), dtype=jnp.float32)
        self.bin_counts.value = zeros
        self.bin_conf_sums.value = zeros
        self.bin_correct_sums.value = zeros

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
        confs = jnp.max(probs, axis=-1)
        correct = (jnp.argmax(probs, axis=-1) == labels).astype(jnp.float32)
        weights = jnp.ones_like(confs) if mask is None else mask.astype(jnp.float32)

        bin_edges = jnp.linspace(0.0, 1.0, self.num_bins + 1)
        bin_idx = jnp.clip(
            jnp.searchsorted(bin_edges, confs, side="left") - 1,
            0,
            self.num_bins - 1,
        )

        zeros = jnp.zeros((self.num_bins,), dtype=jnp.float32)
        self.bin_counts.value += zeros.at[bin_idx].add(weights)
        self.bin_conf_sums.value += zeros.at[bin_idx].add(confs * weights)
        self.bin_correct_sums.value += zeros.at[bin_idx].add(correct * weights)

    def compute(self) -> jax.Array:
        total = jnp.sum(self.bin_counts.value)
        abs_gaps = jnp.abs(self.bin_correct_sums.value - self.bin_conf_sums.value)
        return jnp.where(total > 0, jnp.sum(abs_gaps) / total, 0.0)


def create_metrics() -> nnx.MultiMetric:
    return nnx.MultiMetric(
        accuracy=nnx.metrics.Accuracy(),
        loss=nnx.metrics.Average("loss"),
        brier_score=BrierScore(),
        ece=ExpectedCalibrationError(),
    )


def update_metrics(
    metrics: nnx.MultiMetric, loss: jax.Array, logits: jax.Array, labels: jax.Array
) -> None:
    metrics.update(loss=loss, logits=logits, labels=labels)
