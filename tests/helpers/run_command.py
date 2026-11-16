"""Bounded CPU subprocess execution for Hydra integration tests."""

import os
import subprocess
import sys
from pathlib import Path


def run_command(args: list[str], *, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "cpu"
    env["WANDB_MODE"] = "disabled"
    result = subprocess.run(
        [sys.executable, *args],
        cwd=Path(__file__).resolve().parents[2],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    assert result.returncode == 0, (
        f"Command failed ({result.returncode}): {args}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    return result
