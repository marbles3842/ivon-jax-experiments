# JAX Hydra Template

A starter for supervised JAX experiments using Flax NNX, Optax, Hydra, Grain, and Orbax. Run the complete MNIST example, then adapt its dataset, model, loss, and metrics for your experiments.

## Quickstart on CPU

Use Python 3.12 or newer. From the repository root, install the locked development environment:

```bash
uv sync --locked --extra dev
```

Train for one epoch with a fixed seed and local CSV logging. The first run downloads MNIST from Hugging Face Datasets. Use a fresh output directory for each new experiment:

```bash
JAX_PLATFORMS=cpu .venv/bin/python src/train.py seed=42 trainer.max_epochs=1 data.num_epochs=1 data.worker_count=0 logger=csv hydra.run.dir=logs/quickstart
```

The quickstart uses a single-process loader so batching matches the trainer's epoch length. This run trains, validates, evaluates on the test split, and saves checkpoints. Inspect:

- `logs/quickstart/csv/metrics.csv`: `train/`, `val/`, and `test/` loss and accuracy.
- `logs/quickstart/csv/hparams.yaml`: logged hyperparameters.
- `logs/quickstart/.hydra/config.yaml`: the composed run configuration.
- `logs/quickstart/checkpoints/`: the Orbax checkpoint **root directory**.

Evaluate the saved model using that root directory, not an individual checkpoint entry:

```bash
JAX_PLATFORMS=cpu .venv/bin/python src/eval.py data.worker_count=0 ckpt_path="$PWD/logs/quickstart/checkpoints" hydra.run.dir=logs/quickstart-eval
```

Evaluation prints `test/loss` and `test/accuracy`. When adapting the example, use the same model, preprocessing, loss, and metrics as during training.

## Make it yours

Follow the [customization guide](docs/customization.md) to replace the dataset and model, select an optimizer, and adapt the existing loss and metric functions. It includes a regression adaptation and the interfaces expected by the trainer.

## Installation and backends

`pyproject.toml` is the dependency source; `uv.lock` records the resolved environment. The optional `environment.yaml` bootstraps Python 3.12 and uv.

For an environment with a compatible JAX backend already installed, install the base project in editable mode:

```bash
uv pip install -e .
```

For CPU development and tests, create the project environment with the `dev` extra:

```bash
uv sync --locked --extra dev
```

This extra includes CPU JAX, pytest, coverage, pre-commit, and W&B. If an existing base installation needs W&B logging, install `uv pip install -e '.[wandb]'`. On Linux with a supported NVIDIA CUDA setup, use `uv sync --locked --extra cuda` instead of `dev`; the CUDA and development extras cannot be selected together. The project also has a separate TPU extra, but this repository does not validate TPU execution.

## Run

Set the JAX backend **before Python starts**. Without `JAX_PLATFORMS`, JAX selects an available backend. An explicitly requested unavailable backend fails during initialization.

```bash
# Default MNIST training on CPU
JAX_PLATFORMS=cpu .venv/bin/python src/train.py

# Single NVIDIA GPU after installing the CUDA extra
JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 .venv/bin/python src/train.py
```

The default config is in [configs/train.yaml](configs/train.yaml). It uses `trainer=default`, CSV logging, and a checkpoint directory in the run output. Override supported settings through Hydra:

```bash
JAX_PLATFORMS=cpu .venv/bin/python src/train.py trainer.max_epochs=2 model.optimizer.learning_rate=0.002
JAX_PLATFORMS=cpu .venv/bin/python src/train.py debug=default
JAX_PLATFORMS=cpu .venv/bin/python src/train.py debug=fdr
```

`debug=default` runs one full epoch with logging disabled. `debug=fdr` runs one batch each for training, validation, and testing without persistent logging or checkpoints.

The named experiments are `example`, `mnist_adam`, and `mnist_sgd` in [configs/experiment](configs/experiment). The AdamW and SGD presets start five seed runs and select W&B by default; set `logger=csv` to use local logging instead. For one run, override `hydra.mode=RUN`:

```bash
JAX_PLATFORMS=cpu .venv/bin/python src/train.py experiment=example
JAX_PLATFORMS=cpu .venv/bin/python src/train.py experiment=mnist_adam logger=csv hydra.mode=RUN
JAX_PLATFORMS=cpu .venv/bin/python src/train.py experiment=mnist_sgd logger=csv hydra.mode=RUN
```

For W&B, configure `WANDB_PROJECT` and optionally `WANDB_ENTITY`, then select `logger=wandb`. Use `logger=wandb logger.wandb.offline=true` for a local offline run. CSV is the default logger; its metrics are at `<run output>/csv/metrics.csv` and hyperparameters at `<run output>/csv/hparams.yaml`. The configured W&B logger writes run files under the run output and reports metrics to W&B when online. Hydra writes single runs under `logs/train/runs/` and sweeps under `logs/train/multiruns/`.

## Sweeps

Hydra can launch a basic learning rate sweep:

```bash
JAX_PLATFORMS=cpu .venv/bin/python src/train.py -m model.optimizer.learning_rate=0.001,0.002
```

The [Optuna sweep](configs/hparams_search/mnist_optuna.yaml) maximizes `val/accuracy` and varies `model.optimizer.learning_rate`, batch size, and layer widths. Its default is 20 trials; override `hydra.sweeper.n_trials` for a shorter run:

```bash
JAX_PLATFORMS=cpu .venv/bin/python src/train.py -m hparams_search=mnist_optuna hydra.sweeper.n_trials=2
```

## Checkpoints and evaluation

Orbax checkpoints live in the run's `checkpoints/` **root directory**. Pass that directory to `ckpt_path`; use a completed run's actual path in these commands:

```bash
JAX_PLATFORMS=cpu .venv/bin/python src/train.py ckpt_path=/absolute/path/to/run/checkpoints trainer.max_epochs=20 data.num_epochs=20
JAX_PLATFORMS=cpu .venv/bin/python src/eval.py ckpt_path=/absolute/path/to/run/checkpoints
```

Training resumes model and optimizer state from the latest checkpoint in that root. Evaluation restores the model and reports `test/loss` and `test/accuracy`. Training emits Python-float `train/`, `val/`, and `test/` loss and accuracy metrics. Checkpoint retention follows [configs/checkpointer/default.yaml](configs/checkpointer/default.yaml).

## Tests

The suite uses small local synthetic data for CLI, sweep, resume, and evaluation checks; it does not download MNIST for ordinary tests. On CPU:

```bash
uv sync --locked --extra dev
JAX_PLATFORMS=cpu .venv/bin/python -m pytest --cov=src --cov-report=term-missing
```

CI runs the full suite and coverage on Ubuntu with Python 3.12, checks installed dependency consistency, and rejects installed Torch/Lightning distributions.

## Migration and attribution

See the [migration notes](docs/migration.md) for retired Lightning settings.

This project originated from [Lightning-Hydra-Template](https://github.com/ashleve/lightning-hydra-template) by ashleve, Copyright (c) 2021 ashleve. The original template was released under the MIT License:

> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
