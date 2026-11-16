# Migration from Lightning-Hydra-Template

The old `trainer=cpu`, `trainer=gpu`, MPS, DDP, callback, and extra debug presets are retired. Select CPU or CUDA with `JAX_PLATFORMS` at launch. Legacy Lightning trainer flags and callback overrides are unsupported; unknown trainer arguments fail configuration. Use `model.optimizer.learning_rate` and `val/accuracy` for sweeps. Orbax uses a checkpoint directory, and Lightning `.ckpt` files are not supported or converted here.

The distribution is now named `jax-hydra-template`. The `src` import package, existing training/evaluation commands, experiment names, and checkpoint formats remain unchanged.
