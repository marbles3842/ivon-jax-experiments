FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /uvx /bin/

WORKDIR /workspace

ENV JAX_PLATFORMS=tpu \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/workspace/.venv/bin:${PATH}"

# Dependencies first (cached layer), straight from uv.lock. `wandb` is needed by the
# experiment configs that select logger=wandb.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project --extra tpu --extra wandb

COPY . .
RUN uv sync --frozen --extra tpu --extra wandb

ENTRYPOINT ["python", "src/train.py"]
