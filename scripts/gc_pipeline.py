"""Submit a single Vertex AI CustomJob that runs `src/train.py` on a TPU VM.

Required env vars:
  GCP_PROJECT_ID, GCP_LOCATION, CONTAINER_IMAGE_URI, GCS_CHECKPOINT_BUCKET
Optional env vars:
  TPU_MACHINE_TYPE (default ct5lp-hightpu-1t), TPU_TOPOLOGY (default 1x1),
  VERTEX_SERVICE_ACCOUNT (identity the training container runs as),
  WANDB_API_KEY, WANDB_PROJECT, WANDB_ENTITY
"""

import argparse
import os
import re
from pathlib import Path

from google.cloud import aiplatform

EXPERIMENT_DIR = Path(__file__).resolve().parents[1] / "configs" / "experiment"
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$")


def _require(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"Missing mandatory environment variable: {name}")
    return value


def _validate(experiment: str, run_name: str) -> None:
    for label, value in (("experiment", experiment), ("run_name", run_name)):
        if not _SAFE_NAME.match(value):
            raise ValueError(f"Invalid {label} {value!r}: use letters, digits, '_', '.', '-'")
    if not (EXPERIMENT_DIR / f"{experiment}.yaml").is_file():
        available = sorted(p.stem for p in EXPERIMENT_DIR.glob("*.yaml"))
        raise ValueError(f"Unknown experiment {experiment!r}. Available: {available}")


def launch_tpu_experiment(experiment: str, run_name: str) -> None:
    _validate(experiment, run_name)

    project = _require("GCP_PROJECT_ID")
    location = _require("GCP_LOCATION")
    image_uri = _require("CONTAINER_IMAGE_URI")
    bucket = _require("GCS_CHECKPOINT_BUCKET").removeprefix("gs://").rstrip("/")

    machine_type = os.environ.get("TPU_MACHINE_TYPE", "ct5lp-hightpu-1t")
    tpu_topology = os.environ.get("TPU_TOPOLOGY", "1x1")
    service_account = os.environ.get("VERTEX_SERVICE_ACCOUNT") or None

    run_root = f"gs://{bucket}/{experiment}/{run_name}"
    ckpt_dir = f"{run_root}/seed_${{seed}}"

    env = {
        name: os.environ[name]
        for name in ("WANDB_API_KEY", "WANDB_PROJECT", "WANDB_ENTITY")
        if os.environ.get(name)
    }

    aiplatform.init(project=project, location=location, staging_bucket=f"gs://{bucket}")

    job = aiplatform.CustomJob(
        display_name=f"jax-tpu-{experiment}-{run_name}",
        base_output_dir=f"{run_root}/vertex",
        worker_pool_specs=[
            {
                "replica_count": 1,
                "machine_spec": {
                    "machine_type": machine_type,
                    "tpu_topology": tpu_topology,
                },
                "container_spec": {
                    "image_uri": image_uri,
                    "args": [
                        f"experiment={experiment}",
                        f"paths.ckpt_dir='{ckpt_dir}'",
                    ],
                    "env": [{"name": k, "value": v} for k, v in env.items()],
                },
            }
        ],
    )

    print(f"Submitting {experiment}/{run_name} on {machine_type} ({tpu_topology})")
    print(f"Checkpoints: {run_root}/seed_<seed>/")
    job.submit(
        service_account=service_account,
        # Spot isn't available for TPUs on Vertex custom training; runs on-demand.
        # On a VM restart the container re-runs and resumes from GCS checkpoints.
        restart_job_on_worker_restart=True,
    )
    print("Job submitted to Vertex AI.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True, help="Hydra experiment config name")
    parser.add_argument("--run_name", required=True, help="Unique run id (GCS checkpoint folder)")
    args = parser.parse_args()
    launch_tpu_experiment(experiment=args.experiment, run_name=args.run_name)
