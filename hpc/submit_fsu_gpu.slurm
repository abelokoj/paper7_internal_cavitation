#!/usr/bin/env bash
#SBATCH --job-name=p7_cav_gpu
#SBATCH --account=backfill2
#SBATCH --partition=backfill2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# ==============================================================================
# FSU RCC GPU SLURM Runner for Paper 7 (MFC 5.0 OpenACC + --case-optimization)
# Uses backfill2 (max 4h walltime; check available GPU GRES via:
#   sinfo -p backfill2 -o "%P %D %t %G"
# Override --gres=gpu:N and --ntasks-per-node=N if multi-GPU nodes are free).
# ==============================================================================
set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
MFC_DIR="${REPO_ROOT}/external/MFC"
CASE_SCRIPT="${CASE_SCRIPT:-cases/coupled_stage1_2/coupled_2d_axisym.py}"
CASE_ARGS="${CASE_ARGS:---mach 2.4 --gvf 1e-4 --mode 3fluid_ptg --tau-end 2.5 --cells-per-d 200}"
RUN_NAME="${RUN_NAME:-p7_gpu_${SLURM_JOB_ID:-local}}"
if [[ -z "${SCRATCH:-}" && -d "/gpfs/research/scratch/${USER}" ]]; then
    SCRATCH="/gpfs/research/scratch/${USER}"
fi
RUN_ROOT="${SCRATCH:-${REPO_ROOT}/runs}/paper7_internal_cavitation/${RUN_NAME}"

mkdir -p "${REPO_ROOT}/logs" "${RUN_ROOT}"

if command -v module >/dev/null 2>&1; then
    module purge || true
    module load nvhpc/26.5
    module load openmpi 2>/dev/null || true
    module load cmake 2>/dev/null || true
fi

echo "=== Paper 7 FSU RCC GPU Run: ${RUN_NAME} ==="
echo "Account/Partition: ${SLURM_JOB_ACCOUNT:-backfill2} / ${SLURM_JOB_PARTITION:-backfill2}"
echo "Case: ${CASE_SCRIPT} ${CASE_ARGS}"
echo "Workdir: ${RUN_ROOT}"
echo "GPUs / Ranks: ${SLURM_NTASKS:-1}"

export HDF5_ROOT="${MFC_DIR}/build/install/hdf5"
export HDF5_DIR="${MFC_DIR}/build/install/hdf5/cmake"
export HDF5_NO_SYSTEM_PATHS=ON
if [[ -d "${MFC_DIR}/build/install/fftw/include" ]]; then
    export FFTW_ROOT="${MFC_DIR}/build/install/fftw"
    export FFLAGS="-I${MFC_DIR}/build/install/fftw/include ${FFLAGS:-}"
    export CPATH="${MFC_DIR}/build/install/fftw/include:${CPATH:-}"
fi

# Generate self-contained case.json inside RUN_ROOT so MFC writes all outputs there
MFC_PY="${MFC_DIR}/build/venv/bin/python3"
if [[ ! -x "${MFC_PY}" ]]; then
    MFC_PY="python3"
fi
"${MFC_PY}" "${REPO_ROOT}/${CASE_SCRIPT}" ${CASE_ARGS} > "${RUN_ROOT}/case.json"

NNODES="${SLURM_NNODES:-1}"
NTASKS="${SLURM_NTASKS:-1}"
TPN="$(( NTASKS / NNODES ))"

cd "${MFC_DIR}"
./mfc.sh run "${RUN_ROOT}/case.json" \
    --no-build \
    -t pre_process simulation post_process \
    -N "${NNODES}" \
    -n "${TPN}" \
    --gpu

echo "=== Finished ${RUN_NAME} at $(date) ==="
