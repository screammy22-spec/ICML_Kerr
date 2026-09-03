#!/usr/bin/env bash
# Submit the one-time CSD3 environment build.

set -euo pipefail

: "${GPU_ACCOUNT:?Set GPU_ACCOUNT to the GPU project shown by mybalance.}"
: "${PYTHON_MODULE:?Set PYTHON_MODULE to an available Python 3.10-3.12 module.}"
: "${REPO_DIR:?Set REPO_DIR to the repository path on CSD3.}"
: "${VENV_DIR:?Set VENV_DIR to the benchmark virtual-environment path.}"
: "${TORCH_SPEC:=torch==2.13.0}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "${SCRIPT_DIR}/logs"
job_id_raw="$(
    cd "${SCRIPT_DIR}"
    sbatch --parsable \
        --account="${GPU_ACCOUNT}" \
        --export=ALL,REPO_DIR="${REPO_DIR}",VENV_DIR="${VENV_DIR}",PYTHON_MODULE="${PYTHON_MODULE}",TORCH_SPEC="${TORCH_SPEC}" \
        bootstrap.sbatch
)"
job_id="${job_id_raw%%;*}"
echo "Environment job submitted: ${job_id}"
echo "Monitor with: squeue -j ${job_id}"
