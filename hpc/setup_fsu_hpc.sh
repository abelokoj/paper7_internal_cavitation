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
        chmod +x "${REPO_ROOT}/hpc/fc_portable.sh"
        export FC="${REPO_ROOT}/hpc/fc_portable.sh"
    fi
    module list || true
fi

# 3. Build MFC 5.0 FIRST (bootstraps external/MFC/build/venv with rich/fypp/mako)
#    Force CMake to use MFC's own serial HDF5 (and rebuild Silo against it)
#    rather than FSU RCC's system HDF5 (which has a broken /usr/lib64/include
#    CMake target and links MPI-parallel H5Pset_fapl_mpio into libsiloh5.a).
cd "${MFC_DIR}"
NJOBS="${SLURM_CPUS_PER_TASK:-8}"
export HDF5_ROOT="${MFC_DIR}/build/install/hdf5"
export HDF5_DIR="${MFC_DIR}/build/install/hdf5/cmake"
export HDF5_NO_SYSTEM_PATHS=ON

# Ensure MFC's bundled serial libhdf5.a is actually built
HDF5_LIB="$(find "${MFC_DIR}/build/install/hdf5" -maxdepth 3 -name 'libhdf5.a' 2>/dev/null | head -n 1 || true)"
if [[ -z "${HDF5_LIB}" ]]; then
    echo "[Paper 7 Setup] Building MFC bundled serial HDF5 dependency..."
    rm -rf "${MFC_DIR}/build/staging/hdf5" "${MFC_DIR}/build/install/hdf5"
    ./mfc.sh build -t hdf5 -j "${NJOBS}"
fi

# Put MFC's serial HDF5 headers AHEAD of FSU's OpenMPI include dir (which also
# bundles parallel H5pubconf.h defining H5_HAVE_PARALLEL and breaks Silo linking)
export CFLAGS="-I${MFC_DIR}/build/install/hdf5/include ${CFLAGS:-}"
export CXXFLAGS="-I${MFC_DIR}/build/install/hdf5/include ${CXXFLAGS:-}"

# Ensure Silo was built against MFC's serial HDF5 (not FSU's parallel HDF5)
# Note: use grep -c (never grep -q) so `set -o pipefail` cannot trigger SIGPIPE.
SILO_LIB="$(find "${MFC_DIR}/build/install/silo" -maxdepth 3 -name 'libsiloh5.a' 2>/dev/null | head -n 1 || true)"
MPIO_REFS=0
if [[ -n "${SILO_LIB}" ]]; then
    MPIO_REFS="$(nm "${SILO_LIB}" 2>/dev/null | grep -c 'H5Pset_fapl_mpio' || true)"
fi
if [[ -z "${SILO_LIB}" || "${MPIO_REFS}" != "0" ]]; then
    echo "[Paper 7 Setup] Rebuilding MFC bundled Silo against serial HDF5 (H5Pset_fapl_mpio refs=${MPIO_REFS})..."
    rm -rf "${MFC_DIR}/build/staging/silo" "${MFC_DIR}/build/install/silo"
    ./mfc.sh build -t silo -j "${NJOBS}"
    SILO_LIB="$(find "${MFC_DIR}/build/install/silo" -maxdepth 3 -name 'libsiloh5.a' 2>/dev/null | head -n 1 || true)"
    MPIO_REFS="$(nm "${SILO_LIB}" 2>/dev/null | grep -c 'H5Pset_fapl_mpio' || true)"
    if [[ -z "${SILO_LIB}" || "${MPIO_REFS}" != "0" ]]; then
        echo "[ERROR] Silo rebuild still references H5Pset_fapl_mpio (${MPIO_REFS} refs) in ${SILO_LIB}."
        exit 1
    fi
    echo "[Paper 7 Setup] Verified serial Silo (${SILO_LIB}: 0 H5Pset_fapl_mpio refs)."
fi

if [[ -d "${MFC_DIR}/build/install/fftw/include" ]]; then
    export FFTW_ROOT="${MFC_DIR}/build/install/fftw"
    export FFLAGS="-I${MFC_DIR}/build/install/fftw/include ${FFLAGS:-}"
    export CPATH="${MFC_DIR}/build/install/fftw/include:${CPATH:-}"
fi

# Clear ONLY stale post_process staging dir (leave pre_process/simulation cached)
POST_BIN="$(find "${MFC_DIR}/build/install" -maxdepth 4 -type f -name post_process 2>/dev/null | head -n 1 || true)"
if [[ -z "${POST_BIN}" ]]; then
    for d in "${MFC_DIR}/build/staging/"*; do
        if [[ -f "${d}/CMakeCache.txt" ]] && grep -q '^MFC_POST_PROCESS:BOOL=ON' "${d}/CMakeCache.txt"; then
            echo "[Paper 7 Setup] Clearing stale post_process staging dir: ${d}"
            rm -rf "${d}"
        fi
    done
fi

# Ensure upstream MFC 5.0 pTg Newton stall guard is applied (prevents 100k-iter hang at phase boundaries)
python3 "${REPO_ROOT}/hpc/apply_finite_rate_patch.py" --fix-ptg-stall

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
