#!/usr/bin/env bash
set -euo pipefail

# Launch a Hydra experiment on a Google Cloud TPU v6e-1 VM (on-demand by default).
# The remote runner installs uv, syncs Python 3.12 + TPU deps, runs training detached,
# uploads /tmp/train.log to GCS (if GCS_CHECKPOINT_BUCKET is set), and self-deletes the VM on exit.

REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || (cd "$(dirname "$0")/.." && pwd))"

# Load .env without overriding already-exported shell vars
if [[ -f "${REPO_ROOT}/.env" ]]; then
  while IFS= read -r line || [[ -n "$line" ]]; do
    [[ -z "$line" || "$line" =~ ^[[:space:]]*# ]] && continue
    key="${line%%=*}"
    key="${key#export }"
    key="${key//[[:space:]]/}"
    val="${line#*=}"
    val="${val%\"}"
    val="${val#\"}"
    val="${val%\'}"
    val="${val#\'}"
    if [[ -n "$key" && -z "${!key+x}" ]]; then
      export "${key}=${val}"
    fi
  done < "${REPO_ROOT}/.env"
fi

EXPERIMENT=""
RUN_NAME=""
VM_NAME=""
ZONE="${GCP_ZONE:-us-east1-d}"
PROJECT="${GCP_PROJECT_ID:-}"
BUCKET="${GCS_CHECKPOINT_BUCKET:-${GCS_BUCKET:-}}"
ACCELERATOR="${TPU_ACCELERATOR_TYPE:-v6e-1}"
RUNTIME="${TPU_RUNTIME_VERSION:-v2-alpha-tpuv6e}"
USE_SPOT=false
DRY_RUN=false
EXTRA_ARGS=()

usage() {
  cat <<EOF
Usage: bash scripts/tpu_train.sh --experiment <name> [options] [-- <hydra overrides...>]

Options:
  --experiment <name>        Hydra experiment config name (required, e.g. cifar10_resnet20_adamw)
  --run-name <id>            Run ID / GCS checkpoint subfolder (default: <experiment>-<UTC timestamp>)
  --vm-name <name>           TPU VM name (default: tpu-<run-name>)
  --zone <zone>              GCP zone (default: \$GCP_ZONE or us-east1-d)
  --project <id>             GCP project ID (default: \$GCP_PROJECT_ID)
  --bucket <name>            GCS bucket for checkpoints & logs (default: \$GCS_CHECKPOINT_BUCKET)
  --accelerator-type <type>  TPU accelerator (default: v6e-1)
  --runtime-version <ver>    TPU runtime version (default: v2-alpha-tpuv6e)
  --spot                     Request a Spot TPU VM instead of on-demand
  --dry-run                  Print commands without creating resources
  -h, --help                 Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --experiment) EXPERIMENT="$2"; shift 2 ;;
    --run-name) RUN_NAME="$2"; shift 2 ;;
    --vm-name) VM_NAME="$2"; shift 2 ;;
    --zone) ZONE="$2"; shift 2 ;;
    --project) PROJECT="$2"; shift 2 ;;
    --bucket) BUCKET="$2"; shift 2 ;;
    --accelerator-type) ACCELERATOR="$2"; shift 2 ;;
    --runtime-version) RUNTIME="$2"; shift 2 ;;
    --spot) USE_SPOT=true; shift ;;
    --dry-run) DRY_RUN=true; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

if [[ -z "$EXPERIMENT" ]]; then
  echo "Error: --experiment is required." >&2
  usage >&2
  exit 1
fi

if [[ ! -f "${REPO_ROOT}/configs/experiment/${EXPERIMENT}.yaml" ]]; then
  echo "Error: configs/experiment/${EXPERIMENT}.yaml not found." >&2
  exit 1
fi

if [[ -z "$PROJECT" ]]; then
  PROJECT="$(gcloud config get-value project 2>/dev/null || true)"
fi
if [[ -z "$PROJECT" || "$PROJECT" == "(unset)" ]]; then
  echo "Error: GCP project not set. Pass --project or set GCP_PROJECT_ID." >&2
  exit 1
fi

RUN_NAME="${RUN_NAME:-${EXPERIMENT}-$(date -u +%Y%m%d-%H%M%S)}"
if [[ -z "$VM_NAME" ]]; then
  VM_NAME="$(echo "tpu-${RUN_NAME}" | tr '[:upper:]_.' '[:lower:]--' | sed 's/[^a-z0-9-]//g; s/--*/-/g; s/^-//; s/-$//' | cut -c1-63)"
  VM_NAME="${VM_NAME%-}"
fi
BUCKET="${BUCKET#gs://}"
BUCKET="${BUCKET%/}"

CREATE_CMD=(
  gcloud compute tpus tpu-vm create "${VM_NAME}"
  --project="${PROJECT}"
  --zone="${ZONE}"
  --accelerator-type="${ACCELERATOR}"
  --version="${RUNTIME}"
  --scopes=https://www.googleapis.com/auth/cloud-platform
)
if [[ "$USE_SPOT" == true ]]; then
  CREATE_CMD+=(--spot)
fi

EXTRA_ARGS_QUOTED=""
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  EXTRA_ARGS_QUOTED="$(printf ' %q' "${EXTRA_ARGS[@]}")"
fi

CKPT_ARG=""
LOG_UPLOAD_CMD="true"
if [[ -n "$BUCKET" ]]; then
  CKPT_ARG="paths.ckpt_dir='gs://${BUCKET}/${EXPERIMENT}/${RUN_NAME}/seed_\${seed}'"
  LOG_UPLOAD_CMD="gcloud storage cp /tmp/train.log 'gs://${BUCKET}/${EXPERIMENT}/${RUN_NAME}/train.log' >/dev/null 2>&1 || true"
fi

REMOTE_SCRIPT="$(cat <<EOF
#!/usr/bin/env bash
set -euo pipefail

cleanup() {
  rc=\$?
  echo "=== Training exited with code \${rc} at \$(date -u) ==="
  ${LOG_UPLOAD_CMD}
  gcloud compute tpus tpu-vm delete "${VM_NAME}" --zone="${ZONE}" --project="${PROJECT}" --quiet >/dev/null 2>&1 || sudo shutdown -h now || true
  exit "\$rc"
}
trap cleanup EXIT

echo "=== Unpacking repo at \$(date -u) ==="
rm -rf ~/ivon-jax-experiments
mkdir -p ~/ivon-jax-experiments
tar -xzf /tmp/repo.tar.gz -C ~/ivon-jax-experiments
cd ~/ivon-jax-experiments

if ! command -v uv >/dev/null 2>&1 && [[ ! -x "\$HOME/.local/bin/uv" ]]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="\$HOME/.local/bin:\$PATH"

echo "=== Syncing Python 3.12 + TPU deps ==="
uv sync --python 3.12 --frozen --extra tpu --extra wandb

echo "=== Starting training: experiment=${EXPERIMENT} run=${RUN_NAME} ==="
JAX_PLATFORMS=tpu .venv/bin/python src/train.py \
  experiment=${EXPERIMENT} \
  ${CKPT_ARG}${EXTRA_ARGS_QUOTED}
EOF
)"

echo "Project:     ${PROJECT}"
echo "Zone:        ${ZONE}"
echo "VM Name:     ${VM_NAME}"
echo "Accelerator: ${ACCELERATOR} (${RUNTIME}, spot=${USE_SPOT})"
echo "Experiment:  ${EXPERIMENT}"
echo "Run Name:    ${RUN_NAME}"
if [[ -n "$BUCKET" ]]; then
  echo "Checkpoints: gs://${BUCKET}/${EXPERIMENT}/${RUN_NAME}/seed_<seed>/"
else
  echo "Checkpoints: local (no GCS_CHECKPOINT_BUCKET set)"
fi

if [[ "$DRY_RUN" == true ]]; then
  echo ""
  echo "--- Create command ---"
  printf '%q ' "${CREATE_CMD[@]}"; echo ""
  echo ""
  echo "--- Remote script ---"
  echo "${REMOTE_SCRIPT}"
  exit 0
fi

TMP_DIR="$(mktemp -d)"
TARBALL="${TMP_DIR}/repo.tar.gz"
REMOTE_SH="${TMP_DIR}/remote_run.sh"
VM_CREATED=false

local_cleanup() {
  rm -rf "${TMP_DIR}"
  if [[ "$VM_CREATED" == true ]]; then
    echo "Launch failed after VM creation; deleting ${VM_NAME}..." >&2
    gcloud compute tpus tpu-vm delete "${VM_NAME}" --project="${PROJECT}" --zone="${ZONE}" --quiet || true
  fi
}
trap local_cleanup EXIT

echo "Packing repository..."
COPYFILE_DISABLE=1 tar -czf "${TARBALL}" \
  -C "${REPO_ROOT}" \
  --exclude=.venv --exclude=.git --exclude=logs --exclude=data .
printf '%s\n' "${REMOTE_SCRIPT}" > "${REMOTE_SH}"
chmod +x "${REMOTE_SH}"

echo "Creating TPU VM ${VM_NAME}..."
"${CREATE_CMD[@]}"
VM_CREATED=true

echo "Waiting for SSH on ${VM_NAME}..."
for attempt in $(seq 1 12); do
  if gcloud compute tpus tpu-vm ssh "${VM_NAME}" \
    --project="${PROJECT}" --zone="${ZONE}" \
    --command="true" >/dev/null 2>&1; then
    break
  fi
  if [[ "$attempt" -eq 12 ]]; then
    echo "Error: SSH did not become ready in time." >&2
    exit 1
  fi
  sleep 10
done

echo "Uploading repo and runner script..."
gcloud compute tpus tpu-vm scp "${TARBALL}" "${REMOTE_SH}" "${VM_NAME}:/tmp/" \
  --project="${PROJECT}" --zone="${ZONE}"

echo "Starting detached training job..."
gcloud compute tpus tpu-vm ssh "${VM_NAME}" \
  --project="${PROJECT}" --zone="${ZONE}" \
  --command="nohup bash /tmp/remote_run.sh </dev/null >/tmp/train.log 2>&1 &"

# Hand off lifecycle to the remote EXIT trap
VM_CREATED=false

echo ""
echo "Launched! Useful commands:"
echo "  Tail logs:  gcloud compute tpus tpu-vm ssh ${VM_NAME} --project=${PROJECT} --zone=${ZONE} --command='tail -f /tmp/train.log'"
echo "  Delete VM:  gcloud compute tpus tpu-vm delete ${VM_NAME} --project=${PROJECT} --zone=${ZONE} --quiet"
