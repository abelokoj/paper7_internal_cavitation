#!/usr/bin/env bash
# ==============================================================================
# FSU RCC (Research Computing Center) Setup & Build Script for Paper 7 (MFC 5.0)
# Usage:
#   bash hpc/setup_fsu_hpc.sh cpu   # Build CPU MPI version (GCC + OpenMPI)
#   bash hpc/setup_fsu_hpc.sh gpu   # Build NVIDIA GPU OpenACC version (NVHPC)
# ==============================================================================
set -euo pipefail

TARGET="${1:-cpu}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MFC_DIR="${REPO_ROOT}/external/MFC"

echo "[Paper 7 Setup] Repo root: ${REPO_ROOT}"
echo "[Paper 7 Setup] Target backend: ${TARGET}"

# 1. Ensure MFC 5.0 submodule is initialized
if [[ ! -f "${MFC_DIR}/mfc.sh" ]]; then
    echo "[Paper 7 Setup] Initializing external/MFC git submodule..."
    git -C "${REPO_ROOT}" submodule update --init --recursive --depth 1 external/MFC
fi

# 2. Load FSU RCC modules (adjust module versions to match `module avail` on your node)
if command -v module >/dev/null 2>&1; then
    module purge || true
    if [[ "${TARGET}" == "gpu" ]]; then
        echo "[Paper 7 Setup] Loading NVHPC / CUDA / MPI modules for GPU build..."
        module load nvhpc 2>/dev/null || module load cuda openmpi 2>/dev/null || true
    else
        echo "[Paper 7 Setup] Loading GCC / OpenMPI / CMake / Python modules for CPU build..."
        module load gnu openmpi cmake python 2>/dev/null || module load gcc openmpi cmake python 2>/dev/null || true
    fi
fi

# 3. Validate all Paper 7 case decks against MFC's official CaseValidator
echo "[Paper 7 Setup] Validating all Paper 7 case decks..."
python3 "${REPO_ROOT}/cases/validate_all_cases.py"

# 4. Build MFC 5.0 (pre_process, simulation, post_process)
cd "${MFC_DIR}"
NJOBS="${SLURM_CPUS_PER_TASK:-8}"
if [[ "${TARGET}" == "gpu" ]]; then
    echo "[Paper 7 Setup] Building MFC 5.0 with OpenACC GPU support (-j ${NJOBS})..."
    ./mfc.sh build -t pre_process simulation post_process --gpu -j "${NJOBS}"
else
    echo "[Paper 7 Setup] Building MFC 5.0 for CPU MPI (-j ${NJOBS})..."
    ./mfc.sh build -t pre_process simulation post_process -j "${NJOBS}"
fi

echo "[Paper 7 Setup] Done! Submit jobs with: sbatch hpc/submit_fsu_${TARGET}.slurm"
