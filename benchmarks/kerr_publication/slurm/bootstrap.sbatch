#!/usr/bin/env bash
# Build the dedicated environment on the same CSD3 architecture used for timing.
# Supply the project account on the sbatch command line; do not add a QoS here.

#SBATCH --job-name=kerr-env
#SBATCH --partition=ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

: "${REPO_DIR:?Set REPO_DIR to the repository path on CSD3.}"
: "${VENV_DIR:?Set VENV_DIR to the benchmark virtual-environment path.}"
: "${PYTHON_MODULE:?Set PYTHON_MODULE to an available Python 3.10-3.12 module.}"
: "${TORCH_SPEC:=torch==2.13.0}"

module purge
module load rhel8/default-amp
module load "${PYTHON_MODULE}"

if [[ -e "${VENV_DIR}" ]]; then
    echo "Refusing to modify an existing environment: ${VENV_DIR}" >&2
    echo "Choose a new VENV_DIR for a clean, reproducible build." >&2
    exit 2
fi
mkdir -p "$(dirname -- "${VENV_DIR}")"

python - <<'PY'
import sys

if not ((3, 10) <= sys.version_info[:2] < (3, 13)):
    raise SystemExit(f"The repository requires Python 3.10-3.12; found {sys.version}")
PY

python -m venv "${VENV_DIR}"
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip setuptools wheel

# The official CSD3 PyTorch workflow installs PyTorch inside an Ampere
# allocation. No separate CUDA module is loaded here.
python -m pip install "${TORCH_SPEC}"
python -m pip install \
    "neuraloperator==2.0.0" \
    "tensorly-torch==0.5.0" \
    "numpy==2.2.6" \
    "scipy==1.15.3" \
    "pyyaml==6.0.3" \
    "qnm==0.4.4" \
    "tqdm==4.68.4"
python -m pip install --no-deps -e "${REPO_DIR}"
python -m pip freeze --all > "${VENV_DIR}/requirements-frozen.txt"

cd "${REPO_DIR}"
python -m unittest benchmarks.kerr_publication.tests.test_protocol -v
python - <<'PY'
import importlib.metadata
import os

import numpy
import scipy
import torch

if not torch.cuda.is_available():
    raise SystemExit(
        "The installed PyTorch build cannot access the allocated GPU. "
        "Inspect the CSD3 PyTorch documentation before benchmarking."
    )
print("Environment ready")
print("torch", torch.__version__, "CUDA runtime", torch.version.cuda)
print("GPU", torch.cuda.get_device_name(0))
print("neuraloperator", importlib.metadata.version("neuraloperator"))
print("numpy", numpy.__version__, "scipy", scipy.__version__)
print("qnm", importlib.metadata.version("qnm"))
print("Frozen environment:", os.path.join(os.environ["VENV_DIR"], "requirements-frozen.txt"))
PY
