#!/usr/bin/env bash
#SBATCH --job-name=p7_cav_cpu
#SBATCH --partition=genacc_q
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=32
#SBATCH --time=12:00:00
#SBATCH --mem=120G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# ==============================================================================
# FSU RCC CPU SLURM Runner for Paper 7 (MFC 5.0)
# Example:
#   sbatch --export=ALL,CASE_SCRIPT="cases/stage1_validation/v1a_sembian_damianos_2d.py",\
#          CASE_ARGS="--mach 2.4 --gvf 1e-3 --cells-per-d 200 --mode 2fluid",\
#          RUN_NAME="v1a_M24_gvf1e-3" hpc/submit_fsu_cpu.slurm
# ==============================================================================
set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
MFC_DIR="${REPO_ROOT}/external/MFC"
CASE_SCRIPT="${CASE_SCRIPT:-cases/stage1_validation/v1a_sembian_damianos_2d.py}"
CASE_ARGS="${CASE_ARGS:---mach 2.4 --gvf 1e-3 --cells-per-d 200 --mode 2fluid}"
RUN_NAME="${RUN_NAME:-p7_run_${SLURM_JOB_ID:-local}}"
RUN_ROOT="${SCRATCH:-${REPO_ROOT}/runs}/paper7_internal_cavitation/${RUN_NAME}"

mkdir -p "${REPO_ROOT}/logs" "${RUN_ROOT}"

if command -v module >/dev/null 2>&1; then
    module purge || true
    module load gnu openmpi cmake python 2>/dev/null || module load gcc openmpi cmake python 2>/dev/null || true
fi

echo "=== Paper 7 CPU Run: ${RUN_NAME} ==="
echo "Case: ${CASE_SCRIPT} ${CASE_ARGS}"
echo "Workdir: ${RUN_ROOT}"
echo "MPI Ranks: ${SLURM_NTASKS:-1}"

cd "${MFC_DIR}"
./mfc.sh run "${REPO_ROOT}/${CASE_SCRIPT}" \
    -t pre_process simulation post_process \
    -n "${SLURM_NTASKS:-1}" \
    --work-dir "${RUN_ROOT}" \
    -- ${CASE_ARGS}

echo "=== Finished ${RUN_NAME} at $(date) ==="
