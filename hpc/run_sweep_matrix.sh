#!/usr/bin/env bash
# ==============================================================================
# Batch SLURM Launcher for Paper 7 Validation & Parametric Campaigns
# Usage:
#   bash hpc/run_sweep_matrix.sh phase1 cpu --dry-run
#   bash hpc/run_sweep_matrix.sh phase2_sweepa gpu
#   bash hpc/run_sweep_matrix.sh phase2_hero3d gpu
# ==============================================================================
set -euo pipefail

PHASE="${1:-phase1}"
BACKEND="${2:-cpu}"
DRY_RUN="${3:-}"

SLURM_SCRIPT="hpc/submit_fsu_${BACKEND}.slurm"

submit_job() {
    local name="$1"
    local script="$2"
    local args="$3"
    local cmd=(sbatch --job-name="${name}" --export="ALL,CASE_SCRIPT=${script},CASE_ARGS=${args},RUN_NAME=${name}" "${SLURM_SCRIPT}")
    if [[ "${DRY_RUN}" == "--dry-run" ]]; then
        echo "[DRY-RUN] ${cmd[*]}"
    else
        echo "[SUBMIT] ${name}"
        "${cmd[@]}"
    fi
}

case "${PHASE}" in
    phase1)
        # V1-A: Sembian (2016) & Damianos (2026) Stage I M=2.4 GVF sweep (2D cylinder)
        for gvf in 1e-6 1e-5 1e-4 1e-3 1e-2; do
            submit_job "v1a_M24_gvf${gvf}" \
                "cases/stage1_validation/v1a_sembian_damianos_2d.py" \
                "--mach 2.4 --gvf ${gvf} --cells-per-d 200 --mode 2fluid"
        done
        # V1-A sub-cavitation threshold M=1.75 (Sembian 2016)
        submit_job "v1a_M175_gvf1e-6" \
            "cases/stage1_validation/v1a_sembian_damianos_2d.py" \
            "--mach 1.75 --gvf 1e-6 --cells-per-d 200 --mode 2fluid"

        # V1-B: Valeras (2026) spherical vs. oblate droplet (D_eq = 4 mm, M = 4.0)
        submit_job "v1b_M40_sphere" \
            "cases/stage1_validation/v1b_valeras_axisym_droplet.py" \
            "--mach 4.0 --d-mm 4.0 --aspect-ratio 1.0 --gvf 1e-6 --cells-per-d 200"
        submit_job "v1b_M40_oblate" \
            "cases/stage1_validation/v1b_valeras_axisym_droplet.py" \
            "--mach 4.0 --d-mm 4.0 --aspect-ratio 0.82 --gvf 1e-6 --cells-per-d 200"

        # V2-A: Meng & Colonius (2015, 2018) clean-droplet Stage II baseline
        for mach in 1.47 2.4; do
            submit_job "v2a_M${mach}_clean" \
                "cases/stage2_validation/v2a_meng_young_aerobreakup.py" \
                "--mach ${mach} --geom axisym --tau-end 1.5 --cells-per-d 150 --thinc"
        done

        # Grid convergence audit (100, 200, 400 cells/D)
        for res in 100 200 400; do
            submit_job "vgrid_M24_D${res}" \
                "cases/coupled_stage1_2/coupled_2d_axisym.py" \
                "--mach 2.4 --gvf 1e-4 --mode 3fluid_ptg --tau-end 1.5 --cells-per-d ${res}"
        done
        ;;

    phase2_sweepa)
        # Sweep A: Continuous Stage I -> II across GVF_0 and Mach (2D axisymmetric 3-fluid pTg)
        for mach in 2.4 3.5; do
            for gvf in 1e-8 1e-6 1e-5 1e-4 1e-3 1e-2; do
                submit_job "p2a_M${mach}_gvf${gvf}" \
                    "cases/coupled_stage1_2/coupled_2d_axisym.py" \
                    "--mach ${mach} --gvf ${gvf} --mode 3fluid_ptg --tau-end 2.5 --cells-per-d 200"
            done
        done
        ;;

    phase2_sweepc)
        # Sweep C: Non-spherical oblate/prolate aspect ratios coupled Stage I -> II
        for ar in 0.75 0.85 1.00 1.20; do
            for gvf in 1e-8 1e-4; do
                submit_job "p2c_ar${ar}_gvf${gvf}" \
                    "cases/coupled_stage1_2/coupled_2d_axisym.py" \
                    "--mach 2.4 --aspect-ratio ${ar} --gvf ${gvf} --mode 3fluid_ptg --tau-end 2.5 --cells-per-d 200"
            done
        done
        ;;

    phase2_hero3d)
        # Hero 3D GPU DNS cases (clean vs. low-GVF cavitation vs. high-GVF attenuated)
        submit_job "hero3d_M24_clean" \
            "cases/coupled_stage1_2/coupled_3d_hero.py" \
            "--mach 2.4 --gvf 1e-8 --mode 2fluid --model-eqns 2 --res-level medium --tau-end 2.0"
        submit_job "hero3d_M24_gvf1e-5" \
            "cases/coupled_stage1_2/coupled_3d_hero.py" \
            "--mach 2.4 --gvf 1e-5 --mode 3fluid_ptg --model-eqns 3 --res-level medium --tau-end 2.0"
        submit_job "hero3d_M24_gvf1e-2" \
            "cases/coupled_stage1_2/coupled_3d_hero.py" \
            "--mach 2.4 --gvf 1e-2 --mode 3fluid_ptg --model-eqns 3 --res-level medium --tau-end 2.0"
        ;;

    *)
        echo "Unknown phase '${PHASE}'. Use: phase1 | phase2_sweepa | phase2_sweepc | phase2_hero3d"
        exit 1
        ;;
esac
