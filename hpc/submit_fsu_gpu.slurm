#!/usr/bin/env bash
#SBATCH --job-name=p7_cav_gpu
#SBATCH --partition=gpu_q
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --mem=180G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# ==============================================================================
# FSU RCC GPU SLURM Runner for Paper 7 (MFC 5.0 OpenACC + --case-optimization)
# Example:
#   sbatch --export=ALL,CASE_SCRIPT="cases/coupled_stage1_2/coupled_3d_hero.py",\
#          CASE_ARGS="--mach 2.4 --gvf 1e-5 --mode 3fluid_ptg --res-level medium",\
#          RUN_NAME="hero3d_M24_gvf1e-5" hpc/submit_fsu_gpu.slurm
# ==============================================================================
set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
MFC_DIR="${REPO_ROOT}/external/MFC"
CASE_SCRIPT="${CASE_SCRIPT:-cases/coupled_stage1_2/coupled_2d_axisym.py}"
CASE_ARGS="${CASE_ARGS:---mach 2.4 --gvf 1e-4 --mode 3fluid_ptg --tau-end 2.5 --cells-per-d 200}"
RUN_NAME="${RUN_NAME:-p7_gpu_${SLURM_JOB_ID:-local}}"
RUN_ROOT="${SCRATCH:-${REPO_ROOT}/runs}/paper7_internal_cavitation/${RUN_NAME}"

mkdir -p "${REPO_ROOT}/logs" "${RUN_ROOT}"

if command -v module >/dev/null 2>&1; then
    module purge || true
    module load nvhpc 2>/dev/null || module load cuda openmpi 2>/dev/null || true
fi

echo "=== Paper 7 GPU Run: ${RUN_NAME} ==="
echo "Case: ${CASE_SCRIPT} ${CASE_ARGS}"
echo "Workdir: ${RUN_ROOT}"
echo "GPUs / Ranks: ${SLURM_NTASKS:-1}"

cd "${MFC_DIR}"
./mfc.sh run "${REPO_ROOT}/${CASE_SCRIPT}" \
    -t pre_process simulation post_process \
    -n "${SLURM_NTASKS:-1}" \
    --gpu \
    --case-optimization \
    --work-dir "${RUN_ROOT}" \
    -- ${CASE_ARGS}

echo "=== Finished ${RUN_NAME} at $(date) ==="
