# ivon-jax-experiments

Benchmark experiments for [**ivon-jax**](https://github.com/marbles3842/ivon-jax) — a JAX/Optax implementation of **IVON** (*Improved Variational Online Newton*, [Shen et al., ICML 2024](https://arxiv.org/abs/2402.17641)).

This repository compares **IVON** (both Monte Carlo posterior averaging and point-estimate evaluation at the posterior mean, **IVON@mean**) against **SGD** and **AdamW** on **CIFAR-10** using **ResNet-20** and **ResNet-18** with Filter Response Normalization (FRN), built with Flax NNX, Optax, Hydra, Grain, and Orbax.

______________________________________________________________________

## Results (CIFAR-10)

All runs train for 200 epochs on the full 50,000-image CIFAR-10 training set (random crop + horizontal flip, batch size 50, 5-epoch linear warmup + cosine decay, weight decay `2e-4`) and are evaluated on the 10,000-image test set. Numbers report **mean ± std across 5 random seeds** (`1..5`), aggregated from Weights & Biases via [`notebooks/resnets.ipynb`](notebooks/resnets.ipynb).

- **IVON**: 64 Monte Carlo posterior samples at test time (`lr=0.2`, `ess=50000`, `beta1=0.9`, `beta2=0.99999`, `hessian_init=0.5`)
- **IVON@mean**: deterministic evaluation at the learned IVON posterior mean (`num_samples=0`)
- **SGD**: coupled L2 weight decay with momentum (`lr=0.1`, `momentum=0.9`)
- **AdamW**: decoupled weight decay (`lr=0.002`, `b1=0.9`, `b2=0.999`)

| Model         | Method    |    Acc. (%) ↑    |       NLL ↓       |       ECE ↓       |      Brier ↓      |
| :------------ | :-------- | :--------------: | :---------------: | :---------------: | :---------------: |
| **ResNet-20** | AdamW     |   90.76 ± 0.18   |   0.498 ± 0.012   |   0.067 ± 0.002   |   0.156 ± 0.003   |
|               | SGD       |   92.50 ± 0.17   |   0.263 ± 0.007   |   0.035 ± 0.002   |   0.117 ± 0.003   |
|               | IVON@mean |   92.74 ± 0.21   |   0.245 ± 0.007   |   0.034 ± 0.002   |   0.112 ± 0.003   |
|               | **IVON**  | **92.98 ± 0.21** | **0.209 ± 0.004** | **0.009 ± 0.002** | **0.104 ± 0.002** |
| **ResNet-18** | AdamW     |   93.89 ± 0.08   |   0.485 ± 0.003   |   0.051 ± 0.001   |   0.109 ± 0.001   |
|               | SGD       |   94.58 ± 0.21   |   0.258 ± 0.007   |   0.039 ± 0.002   |   0.092 ± 0.002   |
|               | IVON@mean |   94.76 ± 0.09   |   0.279 ± 0.007   |   0.040 ± 0.001   |   0.091 ± 0.001   |
|               | **IVON**  | **94.77 ± 0.11** | **0.157 ± 0.002** | **0.008 ± 0.001** | **0.076 ± 0.000** |

### Alignment with the Original Paper

The results closely align with **Table 9** of [Shen et al. (2024)](https://arxiv.org/abs/2402.17641) for both ResNet-20 and ResNet-18:

- **Same ranking and calibration gains:** Across both models and all four metrics, `IVON` outperforms `IVON@mean`, `SGD`, and `AdamW`, reproducing the paper's ~4–5× drop in ECE and substantial NLL/Brier improvements from 64-sample posterior averaging.
- **Same ResNet-18 behavior:** Just as in Table 9, `IVON@mean` on ResNet-18 beats `SGD` in accuracy while having slightly higher NLL/ECE, before posterior averaging (`IVON`) cuts NLL nearly in half and drops ECE to `0.008`.
- All methods (including the `SGD` and `AdamW` baselines) sit ~0.2–0.7% higher in accuracy than the PyTorch paper numbers, most likely due to minor framework/initialization/architecture differences rather than the optimizer.

### Training Metrics (ResNet-20 from Weighst & Biases)

Training curves logged to Weights & Biases across the 5 seeds for ResNet-20.

|                        Training Loss                         |                          Training Accuracy                           |
| :----------------------------------------------------------: | :------------------------------------------------------------------: |
| ![ResNet-20 train/loss](docs/assets/resnet20_train_loss.png) | ![ResNet-20 train/accuracy](docs/assets/resnet20_train_accuracy.png) |

|                        Training ECE                        |                            Training Brier Score                            |
| :--------------------------------------------------------: | :------------------------------------------------------------------------: |
| ![ResNet-20 train/ece](docs/assets/resnet20_train_ece.png) | ![ResNet-20 train/brier_score](docs/assets/resnet20_train_brier_score.png) |

______________________________________________________________________

## Installation

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/). Choose the backend extra matching your hardware (the `dev`, `cuda`, and `tpu` extras are mutually exclusive):

```bash
# CPU (includes pytest, coverage, pre-commit, and wandb)
uv sync --locked --extra dev

# NVIDIA GPU (Linux, CUDA 12)
uv sync --locked --extra cuda --extra wandb

# Google Cloud TPU (Linux)
uv sync --locked --extra tpu --extra wandb
```

If using Weights & Biases, copy `.env.example` to `.env` and set `WANDB_API_KEY`, `WANDB_PROJECT`, and `WANDB_ENTITY`.

______________________________________________________________________

## Running Experiments

Experiment presets live in [`configs/experiment/`](configs/experiment/):

| Model         | AdamW                    | SGD                    | IVON                    | IVON@mean (eval)             |
| :------------ | :----------------------- | :--------------------- | :---------------------- | :--------------------------- |
| **ResNet-20** | `cifar10_resnet20_adamw` | `cifar10_resnet20_sgd` | `cifar10_resnet20_ivon` | `cifar10_resnet20_ivon_mean` |
| **ResNet-18** | `cifar10_resnet18_adamw` | `cifar10_resnet18_sgd` | `cifar10_resnet18_ivon` | `cifar10_resnet18_ivon_mean` |

### Local (GPU / TPU / CPU)

Each preset launches a 5-seed Hydra multirun (`seed=1,2,3,4,5`) logged to W&B:

```bash
# Run all 5 seeds
.venv/bin/python src/train.py experiment=cifar10_resnet20_ivon

# Run a single seed with local CSV logging instead of W&B
.venv/bin/python src/train.py \
  experiment=cifar10_resnet20_ivon \
  hydra.mode=RUN seed=1 logger=csv

# Quick 1-batch smoke test on CPU
JAX_PLATFORMS=cpu .venv/bin/python src/train.py debug=fdr
```

To evaluate a saved IVON checkpoint at its posterior mean (`IVON@mean`), pass the checkpoint root directory:

```bash
.venv/bin/python src/train.py \
  experiment=cifar10_resnet20_ivon_mean \
  hydra.mode=RUN seed=1 \
  ckpt_path=/path/to/checkpoints
```

Standalone evaluation of any saved checkpoint is also available via `src/eval.py`:

```bash
.venv/bin/python src/eval.py ckpt_path=/path/to/checkpoints
```

### Google Cloud TPU

[`scripts/tpu_train.sh`](scripts/tpu_train.sh) provisions a GCE TPU VM, syncs the repository and TPU dependencies, runs the Hydra experiment detached, uploads logs to GCS, and deletes the VM on exit:

```bash
bash scripts/tpu_train.sh --experiment cifar10_resnet20_ivon
```

Pass `--with-checkpoints` to save Orbax checkpoints to `$GCS_CHECKPOINT_BUCKET`, `--spot` for Spot TPUs, or `--help` for all options. For Vertex AI CustomJob submission, see [`scripts/gc_pipeline.py`](scripts/gc_pipeline.py).

______________________________________________________________________

## Tests

```bash
uv sync --locked --extra dev
JAX_PLATFORMS=cpu .venv/bin/python -m pytest --cov=src --cov-report=term-missing
```

______________________________________________________________________

## Documentation & Attribution

- [`notebooks/resnets.ipynb`](notebooks/resnets.ipynb) — W&B aggregation notebook that reproduces the results table above.
- **IVON paper**: Yuesong Shen, Nico Daheim, Bai Cong, Peter Nickl, Gian Maria Marconi, Clement Bazan, Rio Yokota, Iryna Gurevych, Daniel Cremers, Mohammad Emtiyaz Khan, and Thomas Möllenhoff, *"Variational Learning is Effective for Large Deep Networks"*, ICML 2024 ([arXiv:2402.17641](https://arxiv.org/abs/2402.17641)).
- Project structure adapted from [Lightning-Hydra-Template](https://github.com/ashleve/lightning-hydra-template) (MIT License).
