#!/usr/bin/env bash
# Complete publication benchmark. All live timing occurs in this one allocation.

#SBATCH --job-name=kerr-publication
#SBATCH --partition=ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=06:00:00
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
if compgen -G "${RESULTS_DIR}/raw/timing_i*_r*.json" > /dev/null; then
    echo "RESULTS_DIR already contains raw timings from another run." >&2
    echo "Use a new RESULTS_DIR; publication timings must not span allocations." >&2
    exit 2
fi
cp "${VENV_DIR}/requirements-frozen.txt" "${RESULTS_DIR}/requirements-frozen.txt"
exec > >(tee -a "${RESULTS_DIR}/benchmark_stdout.log") \
     2> >(tee -a "${RESULTS_DIR}/benchmark_stderr.log" >&2)

echo "Benchmark started: $(date --utc --iso-8601=seconds)"
nvidia-smi

COMMON_ARGS=(
    --test-data "${TEST_DATA}"
    --checkpoint "${CHECKPOINT}"
    --config "${REPO_DIR}/kerr/configs/hybrid_kerr_l4_decoupled.yaml"
    --output "${RESULTS_DIR}"
    --device cuda
    --timing-samples 16
    --repetitions 3
    --maximum-repetitions 5
    --noise-threshold 0.05
    --warmup-iterations 5
    --bootstrap-draws 10000
    --seed 20260823
)

# A second validation in the production allocation records its exact hardware.
srun --cpu-bind=cores python -m benchmarks.kerr_publication \
    --stage validate "${COMMON_ARGS[@]}"
srun --cpu-bind=cores python -m benchmarks.kerr_publication \
    --stage accuracy "${COMMON_ARGS[@]}"
srun --cpu-bind=cores python -m benchmarks.kerr_publication \
    --stage timing "${COMMON_ARGS[@]}"

# Separate processes keep archive decompression out of both peak-memory probes.
srun --cpu-bind=cores python -m benchmarks.kerr_publication \
    --stage memory --memory-pipeline hybrid "${COMMON_ARGS[@]}"
srun --cpu-bind=cores python -m benchmarks.kerr_publication \
    --stage memory --memory-pipeline reference "${COMMON_ARGS[@]}"
srun --cpu-bind=cores python -m benchmarks.kerr_publication \
    --stage summarise "${COMMON_ARGS[@]}"

echo "Benchmark completed: $(date --utc --iso-8601=seconds)"
echo "Results: ${RESULTS_DIR}"
