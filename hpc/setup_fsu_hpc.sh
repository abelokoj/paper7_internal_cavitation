#!/usr/bin/env bash
# ==============================================================================
# FSU RCC (Research Computing Center) Setup & Build Script for Paper 7 (MFC 5.0)
# Tailored to FSU RCC Lmod modules (gnu/13, nvhpc/26.5, cuda/12.9).
#
# Usage:
#   bash hpc/setup_fsu_hpc.sh cpu   # Build CPU MPI version (gnu/13 + openmpi)
#   bash hpc/setup_fsu_hpc.sh gpu   # Build NVIDIA GPU OpenACC version (nvhpc/26.5)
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

# 2. Load FSU RCC hierarchical Lmod modules
#    - webproxy: required on FSU RCC compute nodes for outbound PyPI/CMake downloads
#    - python-uv: uses FSU RCC's pre-installed uv (so MFC skips installing uv itself)
if command -v conda >/dev/null 2>&1; then
    conda deactivate 2>/dev/null || true
fi
if command -v module >/dev/null 2>&1; then
    module purge || true
    module load webproxy 2>/dev/null || true
    module load python-uv 2>/dev/null || true
    if [[ "${TARGET}" == "gpu" ]]; then
        echo "[Paper 7 Setup] Loading nvhpc/26.5 (+ openmpi, webproxy, python-uv) for GPU build..."
        module load nvhpc/26.5
        module load openmpi 2>/dev/null || true
        module load cmake 2>/dev/null || true
    else
        echo "[Paper 7 Setup] Loading gnu/13 (+ openmpi, webproxy, python-uv) for CPU build..."
        module load gnu/13
        module load openmpi 2>/dev/null || true
        module load cmake 2>/dev/null || true
    fi
    module list || true
fi

# 3. Build MFC 5.0 FIRST (bootstraps external/MFC/build/venv with rich/fypp/mako)
#    Force CMake to use MFC's own HDF5 and FFTW installs rather than FSU RCC's
#    system libraries (whose HDF5 references /usr/lib64/include and whose FFTW
#    lacks the Fortran header fftw3.f03).
cd "${MFC_DIR}"
NJOBS="${SLURM_CPUS_PER_TASK:-8}"
if [[ ! -d "${MFC_DIR}/build/install/hdf5" || ! -d "${MFC_DIR}/build/install/fftw" ]]; then
    echo "[Paper 7 Setup] Building MFC bundled HDF5 & FFTW dependencies first..."
    ./mfc.sh build -t hdf5 fftw -j "${NJOBS}"
fi
export HDF5_ROOT="${MFC_DIR}/build/install/hdf5"
export HDF5_DIR="${MFC_DIR}/build/install/hdf5/cmake"
export HDF5_NO_SYSTEM_PATHS=ON
export FFTW_ROOT="${MFC_DIR}/build/install/fftw"
export FFLAGS="-I${MFC_DIR}/build/install/fftw/include ${FFLAGS:-}"
export CPATH="${MFC_DIR}/build/install/fftw/include:${CPATH:-}"

# Clear any stale post_process staging dir (MFC stages under build/staging/<slug>/)
if ! find "${MFC_DIR}/build/install" -maxdepth 4 -type f -name post_process 2>/dev/null | grep -q .; then
    for d in "${MFC_DIR}/build/staging/"*; do
        if [[ -d "${d}/fypp/post_process" ]]; then
            echo "[Paper 7 Setup] Clearing stale post_process staging dir: ${d}"
            rm -rf "${d}"
        fi
    done
fi

if [[ "${TARGET}" == "gpu" ]]; then
    echo "[Paper 7 Setup] Building MFC 5.0 with OpenACC GPU support (-j ${NJOBS})..."
    ./mfc.sh build -t pre_process simulation post_process --gpu -j "${NJOBS}"
else
    echo "[Paper 7 Setup] Building MFC 5.0 for CPU MPI (-j ${NJOBS})..."
    ./mfc.sh build -t pre_process simulation post_process -j "${NJOBS}"
fi

# 4. Validate all Paper 7 case decks using MFC's bootstrapped venv Python
echo "[Paper 7 Setup] Validating all Paper 7 case decks..."
MFC_PY="${MFC_DIR}/build/venv/bin/python3"
if [[ -x "${MFC_PY}" ]]; then
    "${MFC_PY}" "${REPO_ROOT}/cases/validate_all_cases.py"
else
    python3 "${REPO_ROOT}/cases/validate_all_cases.py" || echo "[WARN] Skipping system-python validation (install 'rich' or use MFC venv)."
fi

echo "[Paper 7 Setup] Build complete!"
echo "  Quick smoke test: bash hpc/run_sweep_matrix.sh smoke cpu --dry-run"
echo "  Phase 1 CPU runs: bash hpc/run_sweep_matrix.sh phase1 cpu"
