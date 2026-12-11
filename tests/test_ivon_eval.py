"""Tests for IVON mean and Monte Carlo evaluation steps."""

from functools import partial

import hydra
import ivon
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest
from flax import nnx
from omegaconf import OmegaConf

from src.models.components.dev_cnn import DevCNN
from src.training.metrics import create_metrics
from src.training.steps import eval_step_ivon, make_eval_epoch_fn, train_step


def _make_trained_ivon_state():
    model = DevCNN(num_classes=10, rngs=nnx.Rngs(0))
    tx = ivon.ivon(learning_rate=0.05, ess=100.0, key=jr.key(1))
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    metrics = create_metrics()

    x = jr.normal(jr.key(2), (8, 32, 32, 3))
    y = jr.randint(jr.key(3), (8,), 0, 10)

    # Run two train steps so IVON's perturbation is non-zero (model params != mean).
    graphdef, state = nnx.split((model, optimizer, metrics))
    state = train_step(graphdef, state, x, y)
    state = train_step(graphdef, state, x, y)
    nnx.update((model, optimizer, metrics), state)
    return model, optimizer, x, y


def test_eval_step_ivon_mean_matches_manual_and_preserves_params() -> None:
    model, optimizer, x, y = _make_trained_ivon_state()
    opt_state = nnx.as_pure(optimizer.opt_state)
    orig_params = jax.tree.map(jnp.copy, nnx.as_pure(nnx.state(model, nnx.Param)))

    model.eval()
    metrics = create_metrics()
    graphdef, state = nnx.split((model, metrics))
    new_state = eval_step_ivon(graphdef, state, x, y, opt_state=opt_state, num_samples=0)
    nnx.update((model, metrics), new_state)
    computed = metrics.compute()

    # Original perturbed params must remain untouched for subsequent training steps.
    after_params = nnx.as_pure(nnx.state(model, nnx.Param))
    for p_before, p_after in zip(
        jax.tree.leaves(orig_params), jax.tree.leaves(after_params), strict=True
    ):
        assert jnp.array_equal(p_before, p_after)

    # Metrics must match evaluating directly at the IVON posterior mean.
    model_graphdef, params, rest = nnx.split(model, nnx.Param, ...)
    mean_params = ivon.ivon_mean_params(nnx.as_pure(params), opt_state)
    mean_model = nnx.merge(model_graphdef, mean_params, rest)
    expected_logits = mean_model(x)
    expected_probs = nnx.softmax(expected_logits, axis=-1)
    expected_loss = -jnp.mean(jnp.log(expected_probs[jnp.arange(y.shape[0]), y]))

    assert float(computed["loss"]) == pytest.approx(float(expected_loss), abs=1e-5)


def test_eval_step_ivon_mc_averages_probabilities_and_preserves_params() -> None:
    model, optimizer, x, y = _make_trained_ivon_state()
    opt_state = nnx.as_pure(optimizer.opt_state)
    orig_params = jax.tree.map(jnp.copy, nnx.as_pure(nnx.state(model, nnx.Param)))

    num_samples = 64
    key = jr.key(99)

    model.eval()
    metrics = create_metrics()
    graphdef, state = nnx.split((model, metrics))
    new_state = eval_step_ivon(
        graphdef,
        state,
        x,
        y,
        opt_state=opt_state,
        key=key,
        num_samples=num_samples,
    )
    nnx.update((model, metrics), new_state)
    computed = metrics.compute()

    # Original perturbed params must remain untouched.
    after_params = nnx.as_pure(nnx.state(model, nnx.Param))
    for p_before, p_after in zip(
        jax.tree.leaves(orig_params), jax.tree.leaves(after_params), strict=True
    ):
        assert jnp.array_equal(p_before, p_after)

    # Manually average softmax probabilities over the exact same 64 posterior samples.
    model_graphdef, params, rest = nnx.split(model, nnx.Param, ...)
    pure_params = nnx.as_pure(params)
    probs_sum = jnp.zeros((x.shape[0], 10), dtype=jnp.float32)
    for k in jr.split(key, num_samples):
        sampled_params = ivon.ivon_sample_params(k, pure_params, opt_state)
        sampled_model = nnx.merge(model_graphdef, sampled_params, rest)
        probs_sum = probs_sum + nnx.softmax(sampled_model(x), axis=-1)
    avg_probs = probs_sum / num_samples
    expected_loss = -jnp.mean(jnp.log(avg_probs[jnp.arange(y.shape[0]), y]))
    expected_acc = jnp.mean((jnp.argmax(avg_probs, axis=-1) == y).astype(jnp.float32))
    expected_brier = jnp.mean(jnp.sum((avg_probs - nnx.one_hot(y, 10)) ** 2, axis=-1))

    assert float(computed["loss"]) == pytest.approx(float(expected_loss), abs=1e-5)
    assert float(computed["accuracy"]) == pytest.approx(float(expected_acc), abs=1e-6)
    assert float(computed["brier_score"]) == pytest.approx(float(expected_brier), abs=1e-5)


def test_make_eval_epoch_fn_with_ivon_consistent_across_batches() -> None:
    model, optimizer, x, y = _make_trained_ivon_state()
    opt_state = nnx.as_pure(optimizer.opt_state)
    key = jr.key(7)

    eval_fn = make_eval_epoch_fn(
        preprocess_fn=lambda batch: batch,
        eval_step_fn=partial(eval_step_ivon, key=key, num_samples=8),
    )

    # Full-dataset single batch vs. split into batches (3 + 3 + tail 2) must agree
    # because the same key is reused across batches (consistent posterior ensemble).
    model.eval()
    m_single = create_metrics()
    g1, s1 = nnx.split((model, m_single))
    s1 = eval_fn(g1, s1, x, y, batch_size=8, drop_remainder=False, opt_state=opt_state)
    nnx.update((model, m_single), s1)

    m_batched = create_metrics()
    g2, s2 = nnx.split((model, m_batched))
    s2 = eval_fn(g2, s2, x, y, batch_size=3, drop_remainder=False, opt_state=opt_state)
    nnx.update((model, m_batched), s2)

    c1, c2 = m_single.compute(), m_batched.compute()
    for name in ("accuracy", "brier_score", "ece"):
        assert float(c1[name]) == pytest.approx(float(c2[name]), abs=1e-5)


def test_eval_step_ivon_validation_errors() -> None:
    model, optimizer, x, y = _make_trained_ivon_state()
    opt_state = nnx.as_pure(optimizer.opt_state)
    metrics = create_metrics()
    graphdef, state = nnx.split((model, metrics))

    with pytest.raises(ValueError, match="IVONState"):
        eval_step_ivon(graphdef, state, x, y, opt_state=None, key=jr.key(0), num_samples=4)

    with pytest.raises(ValueError, match="PRNG key"):
        eval_step_ivon(graphdef, state, x, y, opt_state=opt_state, key=None, num_samples=4)

    with pytest.raises(ValueError, match="num_samples"):
        eval_step_ivon(graphdef, state, x, y, opt_state=opt_state, key=jr.key(0), num_samples=-1)


def test_hydra_configured_key_on_eval_step_ivon() -> None:
    model, optimizer, x, y = _make_trained_ivon_state()
    opt_state = nnx.as_pure(optimizer.opt_state)

    cfg = OmegaConf.create(
        {
            "_target_": "src.training.steps.make_eval_epoch_fn",
            "_partial_": True,
            "eval_step_fn": {
                "_target_": "src.training.steps.eval_step_ivon",
                "_partial_": True,
                "num_samples": 4,
                "key": {"_target_": "jax.random.key", "seed": 42},
            },
        }
    )
    make_eval_fn = hydra.utils.instantiate(cfg)
    eval_fn = make_eval_fn(preprocess_fn=lambda batch: batch)

    # Calling eval_fn uses the Hydra-bound key on eval_step_ivon and matches
    # calling eval_step_ivon directly with key=jr.key(42).
    model.eval()
    m_hydra = create_metrics()
    g1, s1 = nnx.split((model, m_hydra))
    s1 = eval_fn(g1, s1, x, y, batch_size=8, drop_remainder=False, opt_state=opt_state)
    nnx.update((model, m_hydra), s1)

    m_direct = create_metrics()
    g2, s2 = nnx.split((model, m_direct))
    s2 = eval_step_ivon(g2, s2, x, y, opt_state=opt_state, key=jr.key(42), num_samples=4)
    nnx.update((model, m_direct), s2)

    c1, c2 = m_hydra.compute(), m_direct.compute()
    for name in ("loss", "accuracy", "brier_score", "ece"):
        assert float(c1[name]) == pytest.approx(float(c2[name]), abs=1e-6)
