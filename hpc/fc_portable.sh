#!/usr/bin/env bash
# Portable gfortran wrapper for heterogeneous HPC clusters (FSU RCC).
# MFC's CMake adds -march=native in Release mode, which emits AVX-512 on newer
# build nodes (e.g. hpc-r29-*) and crashes with SIGILL on AVX2-only nodes
# (e.g. hpc-m36-* on quicktest/genacc_q). This wrapper swaps -march=native for
# -march=x86-64-v3 (AVX2 + FMA, supported on all Haswell+ Intel & AMD EPYC).
ARCH="${P7_CPU_ARCH:-x86-64-v3}"
args=()
for a in "$@"; do
    if [[ "$a" == "-march=native" ]]; then
        args+=("-march=${ARCH}")
    else
        args+=("$a")
    fi
done
exec gfortran "${args[@]}"
