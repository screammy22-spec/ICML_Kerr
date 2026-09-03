#!/usr/bin/env bash
# Fast dependency, archive, checkpoint, architecture, and GPU validation.

#SBATCH --job-name=kerr-preflight
#SBATCH --partition=ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

: "${TEST_DATA:?Set TEST_DATA to dataset_test_n128.npz.}"
: "${CHECKPOINT:?Set CHECKPOINT to model (1).pt.}"
: "${RESULTS_DIR:?Set RESULTS_DIR to a new or resumable run directory.}"

SCRIPT_DIR="${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is not set}"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

mkdir -p "${RESULTS_DIR}"
nvidia-smi
srun --cpu-bind=cores python -m benchmarks.kerr_publication \
    --stage validate \
    --test-data "${TEST_DATA}" \
    --checkpoint "${CHECKPOINT}" \
    --config "${REPO_DIR}/kerr/configs/hybrid_kerr_l4_decoupled.yaml" \
    --output "${RESULTS_DIR}" \
    --device cuda
