#!/usr/bin/env bash
#SBATCH --job-name=p7_cav_cpu
#SBATCH --account=genacc_q
#SBATCH --partition=genacc_q
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --time=12:00:00
#SBATCH --mem=32G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# ==============================================================================
# FSU RCC CPU SLURM Runner for Paper 7 (MFC 5.0)
# Default queue: genacc_q (up to 14 days, 75 concurrent jobs).
# For fast <=4h jobs, override at submission:
#   sbatch -A backfill2 -p backfill2 -t 04:00:00 ...
# ==============================================================================
set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
MFC_DIR="${REPO_ROOT}/external/MFC"
CASE_SCRIPT="${CASE_SCRIPT:-cases/stage1_validation/v1a_sembian_damianos_2d.py}"
CASE_ARGS="${CASE_ARGS:---mach 2.4 --gvf 1e-3 --cells-per-d 200 --mode 2fluid}"
RUN_NAME="${RUN_NAME:-p7_run_${SLURM_JOB_ID:-local}}"
if [[ -z "${SCRATCH:-}" && -d "/gpfs/research/scratch/${USER}" ]]; then
    SCRATCH="/gpfs/research/scratch/${USER}"
fi
RUN_ROOT="${SCRATCH:-${REPO_ROOT}/runs}/paper7_internal_cavitation/${RUN_NAME}"

mkdir -p "${REPO_ROOT}/logs" "${RUN_ROOT}"

if command -v module >/dev/null 2>&1; then
    module purge || true
    module load gnu/13
    module load openmpi 2>/dev/null || true
    module load cmake 2>/dev/null || true
fi
chmod +x "${REPO_ROOT}/hpc/fc_portable.sh"
export FC="${REPO_ROOT}/hpc/fc_portable.sh"

echo "=== Paper 7 FSU RCC CPU Run: ${RUN_NAME} ==="
echo "Account/Partition: ${SLURM_JOB_ACCOUNT:-genacc_q} / ${SLURM_JOB_PARTITION:-genacc_q}"
echo "Case: ${CASE_SCRIPT} ${CASE_ARGS}"
echo "Workdir: ${RUN_ROOT}"
echo "MPI Ranks: ${SLURM_NTASKS:-1}"
echo "PAPER7_TAU_G: ${PAPER7_TAU_G:-0 (instantaneous)}"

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

# Single-node MPI: avoid UCX TCP socket hangs seen on hpc-d35-* nodes by using shared-memory + self only
if [[ "${NNODES}" -eq 1 ]]; then
    export UCX_TLS="${UCX_TLS:-sm,self}"
fi

cd "${MFC_DIR}"
./mfc.sh run "${RUN_ROOT}/case.json" \
    --no-build \
    -t pre_process simulation post_process \
    -N "${NNODES}" \
    -n "${TPN}"

echo "=== Finished ${RUN_NAME} at $(date) ==="
