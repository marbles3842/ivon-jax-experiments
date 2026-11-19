# Make the template yours

## 1. Copy the example configurations

Copy `configs/data/mnist.yaml` to `configs/data/my_data.yaml` and `configs/model/mnist.yaml` to `configs/model/my_model.yaml`. Change their `_target_` paths to your factory and model. Remove MNIST-specific factory arguments that your implementation does not accept.

Create `configs/experiment/my_experiment.yaml`:

```yaml
# @package _global_
defaults:
  - override /data: my_data
  - override /model: my_model

seed: 42
trainer:
  max_epochs: 5
data:
  num_epochs: 5
  worker_count: 0
```

Run it with `JAX_PLATFORMS=cpu .venv/bin/python src/train.py experiment=my_experiment`. Experiment presets compose data, model, and training settings; the trainer itself stays unchanged.

## 2. Supply input/target batches

The data configuration creates a partial factory (`_partial_: true`). The entry points call it with `split="train"`, `"val"`, or `"test"`. Accept an optional `seed` for training; a top-level training seed overrides the configured data seed for that split.

Return an object with:

- `loader()`: a fresh iterator yielding `(inputs, targets)` array pairs.
- `steps_per_epoch`: a positive integer for training, matching the number of batches in one epoch after batching and sharding.
- Enough training batches for `steps_per_epoch * trainer.max_epochs`. The trainer consumes one continuous iterator; it does not restart it each epoch. Resuming skips previously consumed batches, so the iterator must reproduce the full sequence.
- Finite validation and test iterators covering one pass. Each validation call obtains a fresh iterator.

The default MNIST pipeline flattens and normalizes images into float32 inputs `[B, 784]`, paired with integer class targets `[B]`. Keep split selection, normalization, batching, and sharding in your data implementation. Ensure no empty splits and choose batch/drop-remainder settings deliberately. The quickstart overrides `worker_count: 0`: increasing workers can change how many batches survive per-worker remainder dropping. Verify actual loader length against `steps_per_epoch` before enabling multiple workers.

## 3. Replace the model and optimizer

Use an `nnx.Module` whose constructor accepts `rngs: nnx.Rngs` and whose `__call__(inputs)` returns predictions. The example is `src/models/components/simple_dense_net.py`. Classification outputs are unnormalized logits `[B, C]`; MNIST has `C=10`.

The trainer calls `model.train()` during training and `model.eval()` for validation/test. Respect these modes for BatchNorm and dropout; keep any required random state in the model. Model construction receives the top-level seed (or zero when absent).

Configure `model.net` with your model target and dimensions. Configure `model.optimizer` with an Optax optimizer target and its arguments, such as `learning_rate`. Trainable parameters use `nnx.Param`.

## 4. Adapt the loss and metrics

The supplied steps implement classification. To change the objective, edit `loss_fn` in `src/training/steps.py` and the helpers in `src/training/metrics.py`. There is no task configuration group or independent configurable loss hook.

The existing interfaces are:

| Function                                              | Contract                                                                                                |
| ----------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| `loss_fn(model, data, labels)`                        | Returns `(scalar_loss, predictions)`; the loss must be differentiable with respect to model parameters. |
| `create_metrics()`                                    | Returns fresh `nnx.MultiMetric` state for each stage.                                                   |
| `update_metrics(metrics, loss, logits, labels)`       | Updates metric state in place. Keep these keyword names when editing the current steps.                 |
| `train_step(model, optimizer, metrics, data, labels)` | Updates the model, optimizer, and metrics in place.                                                     |
| `eval_step(model, metrics, data, labels)`             | Computes evaluation metrics without updating model parameters.                                          |

The trainer calls the step functions configured under `trainer.train_step_fn` and `trainer.eval_step_fn`, and obtains fresh metrics from `trainer.metrics_fn`. For separate implementations, copy the step and metric modules, point those three `_target_` values in your experiment's trainer configuration at your functions, and retain `_partial_: true`. Ensure both step functions use your matching loss and metric-update helpers. You do not need to edit the trainer loop.

Steps use NNX JIT and automatic differentiation. Keep loss and metric calculations JAX-compatible, without host I/O or Python conversion of traced values. Metric `compute()` values must be scalar: the trainer converts them to Python floats and prefixes names with `train/`, `val/`, or `test/`. The built-in loss metric averages batch losses; with unequal batch sizes this is not a sample-weighted dataset mean.

### Regression adaptation

Use float32 inputs `[B, F]` and float32 targets `[B, D]`, and configure the dense model with `input_size: F` and `output_size: D`. For scalar regression, use targets `[B, 1]`, not `[B]`.

Replace the classification loss implementation with:

```python
def loss_fn(model, data, labels):
    predictions = model(data)
    if predictions.shape != labels.shape:
        raise ValueError("Predictions and targets must have matching shapes")
    return ((predictions - labels) ** 2).mean(), predictions
```

Replace the metric helpers with loss-only state and updates:

```python
def create_metrics():
    return nnx.MultiMetric(loss=nnx.metrics.Average("loss"))


def update_metrics(metrics, loss, logits, labels):
    metrics.update(loss=loss)
```

Keep the existing `from flax import nnx` import. The step functions can retain their `logits` and `labels` variable names: for regression these carry predictions and targets. These snippets are a customization recipe, not a bundled regression preset.

For a sweep, replace `optimized_metric: val/accuracy` with `optimized_metric: val/loss` and set `hydra.sweeper.direction: minimize`. Adapt the search space to your model and data as well.

## 5. Evaluate and resume consistently

For evaluation, select data and model explicitly and repeat any architecture overrides used in training:

```bash
JAX_PLATFORMS=cpu .venv/bin/python src/eval.py data=my_data model=my_model ckpt_path=/absolute/path/to/run/checkpoints
```

Checkpoints contain model state, not a recipe that automatically reconstructs the architecture, loss, or metrics. Inspect the saved `.hydra/config.yaml` when reproducing a run. The evaluation entry point does not include the training experiment config group by default. If you configured separate step/metric modules under the training experiment, repeat those trainer overrides for evaluation as well.

To resume, use the same training experiment and checkpoint root, raise `trainer.max_epochs`, and provide enough `data.num_epochs` for the total requested training duration. The total epoch limit includes completed epochs.
