#!/usr/bin/env bash
# Shared CSD3 environment setup. This file is sourced inside allocated jobs.

set -euo pipefail

: "${REPO_DIR:?Set REPO_DIR to the repository path on CSD3.}"
: "${VENV_DIR:?Set VENV_DIR to the dedicated benchmark virtual environment.}"
: "${PYTHON_MODULE:?Set PYTHON_MODULE to an available Python 3.10-3.12 module.}"

module purge
module load rhel8/default-amp
module load "${PYTHON_MODULE}"

if [[ ! -f "${VENV_DIR}/bin/activate" ]]; then
    echo "Virtual environment not found: ${VENV_DIR}" >&2
    echo "Submit bootstrap.sbatch first." >&2
    exit 2
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
cd "${REPO_DIR}"

export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID

python - <<'PY'
import sys

if not ((3, 10) <= sys.version_info[:2] < (3, 13)):
    raise SystemExit(f"The repository requires Python 3.10-3.12; found {sys.version}")
print(f"Python: {sys.version.split()[0]} ({sys.executable})", flush=True)
PY
