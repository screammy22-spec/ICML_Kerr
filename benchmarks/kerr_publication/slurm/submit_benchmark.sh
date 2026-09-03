#!/usr/bin/env bash
# Submit preflight and the dependent publication benchmark.

set -euo pipefail

: "${GPU_ACCOUNT:?Set GPU_ACCOUNT to the GPU project shown by mybalance.}"
: "${PYTHON_MODULE:?Set PYTHON_MODULE to an available Python 3.10-3.12 module.}"
: "${REPO_DIR:?Set REPO_DIR to the repository path on CSD3.}"
: "${VENV_DIR:?Set VENV_DIR to the benchmark virtual-environment path.}"
: "${TEST_DATA:?Set TEST_DATA to dataset_test_n128.npz.}"
: "${CHECKPOINT:?Set CHECKPOINT to model (1).pt.}"
: "${RESULTS_DIR:?Set RESULTS_DIR to a new or resumable output directory.}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "${SCRIPT_DIR}/logs" "${RESULTS_DIR}"

EXPORTS="ALL,REPO_DIR=${REPO_DIR},VENV_DIR=${VENV_DIR},PYTHON_MODULE=${PYTHON_MODULE},TEST_DATA=${TEST_DATA},CHECKPOINT=${CHECKPOINT},RESULTS_DIR=${RESULTS_DIR}"
preflight_id_raw="$(
    cd "${SCRIPT_DIR}"
    sbatch --parsable --account="${GPU_ACCOUNT}" --export="${EXPORTS}" preflight.sbatch
)"
preflight_id="${preflight_id_raw%%;*}"
publication_id_raw="$(
    cd "${SCRIPT_DIR}"
    sbatch --parsable \
        --account="${GPU_ACCOUNT}" \
        --dependency="afterok:${preflight_id}" \
        --export="${EXPORTS}" \
        publication.sbatch
)"
publication_id="${publication_id_raw%%;*}"

echo "Preflight job:   ${preflight_id}"
echo "Publication job: ${publication_id} (starts only if preflight succeeds)"
echo "Monitor with: squeue -j ${preflight_id},${publication_id}"
echo "Cancel with:  scancel ${preflight_id} ${publication_id}"
echo "Results:      ${RESULTS_DIR}"
