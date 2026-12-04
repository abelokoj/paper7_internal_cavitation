#!/usr/bin/env bash
# ==============================================================================
# Batch SLURM Launcher for Paper 7 Validation & Parametric Campaigns (FSU RCC)
#
# Usage:
#   bash hpc/run_sweep_matrix.sh smoke cpu --dry-run         # 10-min quicktest check
#   bash hpc/run_sweep_matrix.sh phase1_stage1 cpu --dry-run # 8 fast Stage I runs on backfill2 (~4 GB total)
#   bash hpc/run_sweep_matrix.sh phase1_stage2 cpu --dry-run # Stage II V2-A + Grid convergence on genacc_q
#   bash hpc/run_sweep_matrix.sh phase1 cpu --dry-run        # Full Phase 1 V&V (Stage I + Stage II + Grid)
#   bash hpc/run_sweep_matrix.sh phase2_sweepa cpu           # Sweep A on genacc_q
#   bash hpc/run_sweep_matrix.sh phase2_sweepa gpu           # Sweep A on backfill2 GPUs (4h)
#   bash hpc/run_sweep_matrix.sh phase2_sweepc cpu           # Sweep C (oblate/prolate)
#   bash hpc/run_sweep_matrix.sh phase2_hero3d cpu           # 3D Hero DNS (genacc_q, 4 nodes)
# ==============================================================================
set -euo pipefail

PHASE="${1:-smoke}"
BACKEND="${2:-cpu}"
DRY_RUN="${3:-}"

SLURM_SCRIPT="hpc/submit_fsu_${BACKEND}.slurm"
mkdir -p logs

submit_job() {
    local name="$1"
    local script="$2"
    local args="$3"
    shift 3
    local extra_sbatch=("$@")
    local cmd=(sbatch "${extra_sbatch[@]}" --job-name="${name}" --export="ALL,CASE_SCRIPT=${script},CASE_ARGS=${args},RUN_NAME=${name}" "${SLURM_SCRIPT}")
    if [[ "${DRY_RUN}" == "--dry-run" ]]; then
        echo "[DRY-RUN] ${cmd[*]}"
    else
        echo "[SUBMIT] ${name}"
        "${cmd[@]}"
    fi
}

case "${PHASE}" in
    smoke)
        # Fast 2-5 min smoke test on FSU quicktest (8 cores, 10 min)
        submit_job "p7_smoke_v1a" \
            "cases/stage1_validation/v1a_sembian_damianos_2d.py" \
            "--mach 2.4 --gvf 1e-3 --cells-per-d 100 --tend-us 45 --mode 2fluid" \
            -A quicktest -p quicktest -N 1 --ntasks-per-node=8 -t 00:10:00 --mem=16G
        ;;

    phase1_stage1)
        # V1-A: Sembian (2016) & Damianos (2026) Stage I M=2.4 GVF sweep (fast -> backfill2, ~500 MB/run @ 30 saves)
        for gvf in 1e-6 1e-5 1e-4 1e-3 1e-2; do
            submit_job "v1a_M24_gvf${gvf}" \
                "cases/stage1_validation/v1a_sembian_damianos_2d.py" \
                "--mach 2.4 --gvf ${gvf} --cells-per-d 200 --n-saves 30 --mode 2fluid" \
                -A backfill2 -p backfill2 -N 1 --ntasks-per-node=32 -t 01:00:00 --mem=48G
        done
        # V1-A sub-cavitation threshold M=1.75 (Sembian 2016)
        submit_job "v1a_M175_gvf1e-6" \
            "cases/stage1_validation/v1a_sembian_damianos_2d.py" \
            "--mach 1.75 --gvf 1e-6 --cells-per-d 200 --n-saves 30 --mode 2fluid" \
            -A backfill2 -p backfill2 -N 1 --ntasks-per-node=32 -t 01:00:00 --mem=48G

        # V1-B: Valeras (2026) spherical vs. oblate droplet (D_eq = 4 mm, M = 4.0)
        submit_job "v1b_M40_sphere" \
            "cases/stage1_validation/v1b_valeras_axisym_droplet.py" \
            "--mach 4.0 --d-mm 4.0 --aspect-ratio 1.0 --gvf 1e-6 --cells-per-d 200 --n-saves 30" \
            -A backfill2 -p backfill2 -N 1 --ntasks-per-node=32 -t 01:00:00 --mem=48G
        submit_job "v1b_M40_oblate" \
            "cases/stage1_validation/v1b_valeras_axisym_droplet.py" \
            "--mach 4.0 --d-mm 4.0 --aspect-ratio 0.82 --gvf 1e-6 --cells-per-d 200 --n-saves 30" \
            -A backfill2 -p backfill2 -N 1 --ntasks-per-node=32 -t 01:00:00 --mem=48G
        ;;

    phase1_stage1_ptg_retry)
        # Re-run the 3 pTg cases with WENO3-M (matches MFC 2D_phasechange_bubble stability)
        submit_job "v1a_M24_ptg_gvf1e-3" \
            "cases/stage1_validation/v1a_sembian_damianos_2d.py" \
            "--mach 2.4 --gvf 1e-3 --cells-per-d 200 --n-saves 30 --mode 3fluid_ptg --model-eqns 3" \
            -A backfill2 -p backfill2 -N 1 --ntasks-per-node=32 -t 01:00:00 --mem=48G
        submit_job "v1b_M40_sphere_ptg" \
            "cases/stage1_validation/v1b_valeras_axisym_droplet.py" \
            "--mach 4.0 --d-mm 4.0 --aspect-ratio 1.0 --gvf 1e-6 --cells-per-d 200 --n-saves 30 --mode 3fluid_ptg --model-eqns 3" \
            -A backfill2 -p backfill2 -N 1 --ntasks-per-node=32 -t 01:00:00 --mem=48G
        submit_job "v1b_M40_oblate_ptg" \
            "cases/stage1_validation/v1b_valeras_axisym_droplet.py" \
            "--mach 4.0 --d-mm 4.0 --aspect-ratio 0.82 --gvf 1e-6 --cells-per-d 200 --n-saves 30 --mode 3fluid_ptg --model-eqns 3" \
            -A backfill2 -p backfill2 -N 1 --ntasks-per-node=32 -t 01:00:00 --mem=48G
        ;;

    phase1_stage1_ptg)
        # V1-A 3-fluid 6-eq pTg cavitation + gas-nuclei sweep (Damianos 2026 / Pelanti 2014)
        for gvf in 1e-6 1e-4 1e-3 1e-2; do
            submit_job "v1a_M24_ptg_gvf${gvf}" \
                "cases/stage1_validation/v1a_sembian_damianos_2d.py" \
                "--mach 2.4 --gvf ${gvf} --cells-per-d 200 --n-saves 30 --mode 3fluid_ptg --model-eqns 3" \
                -A backfill2 -p backfill2 -N 1 --ntasks-per-node=32 -t 01:00:00 --mem=48G
        done
        # V1-B Valeras (2026) spherical vs oblate (geometry=5) with 3-fluid pTg cavitation
        submit_job "v1b_M40_sphere_ptg" \
            "cases/stage1_validation/v1b_valeras_axisym_droplet.py" \
            "--mach 4.0 --d-mm 4.0 --aspect-ratio 1.0 --gvf 1e-6 --cells-per-d 200 --n-saves 30 --mode 3fluid_ptg --model-eqns 3" \
            -A backfill2 -p backfill2 -N 1 --ntasks-per-node=32 -t 01:00:00 --mem=48G
        submit_job "v1b_M40_oblate_ptg" \
            "cases/stage1_validation/v1b_valeras_axisym_droplet.py" \
            "--mach 4.0 --d-mm 4.0 --aspect-ratio 0.82 --gvf 1e-6 --cells-per-d 200 --n-saves 30 --mode 3fluid_ptg --model-eqns 3" \
            -A backfill2 -p backfill2 -N 1 --ntasks-per-node=32 -t 01:00:00 --mem=48G
        ;;

    phase1_stage1_cav)
        # V1-A Kapila 5-eq compaction + Wood sound speed (true 2-fluid gas-nuclei attenuation)
        for gvf in 1e-6 1e-4 1e-3 1e-2; do
            submit_job "v1a_M24_kap_gvf${gvf}" \
                "cases/stage1_validation/v1a_sembian_damianos_2d.py" \
                "--mach 2.4 --gvf ${gvf} --cells-per-d 200 --n-saves 30 --mode 2fluid --kapila" \
                -A backfill2 -p backfill2 -N 1 --ntasks-per-node=32 -t 01:00:00 --mem=48G
        done
        bash "$0" phase1_stage1_ptg "${BACKEND}" "${DRY_RUN}"
        ;;

    phase1_v2a)
        # V2-A: Meng & Colonius (2015, 2018) clean-droplet Stage II baseline (genacc_q, ~2.5 GB/run)
        for mach in 1.47 2.4; do
            submit_job "v2a_M${mach}_clean" \
                "cases/stage2_validation/v2a_meng_young_aerobreakup.py" \
                "--mach ${mach} --geom axisym --tau-end 1.5 --cells-per-d 150 --n-saves 45 --thinc"
        done
        ;;

    phase1_stage2)
        bash "$0" phase1_v2a "${BACKEND}" "${DRY_RUN}"

        # Grid convergence audit (100, 200, 400 cells/D on genacc_q)
        for res in 100 200 400; do
            submit_job "vgrid_M24_D${res}" \
                "cases/coupled_stage1_2/coupled_2d_axisym.py" \
                "--mach 2.4 --gvf 1e-4 --mode 3fluid_ptg --tau-end 1.5 --cells-per-d ${res} --n-saves 40" \
                -t 24:00:00
        done
        ;;

    phase1)
        bash "$0" phase1_stage1 "${BACKEND}" "${DRY_RUN}"
        bash "$0" phase1_stage2 "${BACKEND}" "${DRY_RUN}"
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
        # Hero 3D DNS cases (on genacc_q CPU: 4 nodes x 32 = 128 cores, 72h; start at coarse/medium)
        extra_3d=()
        if [[ "${BACKEND}" == "cpu" ]]; then
            extra_3d=(-A genacc_q -p genacc_q -N 4 --ntasks-per-node=32 -t 72:00:00 --mem=240G)
        fi
        submit_job "hero3d_M24_clean" \
            "cases/coupled_stage1_2/coupled_3d_hero.py" \
            "--mach 2.4 --gvf 1e-8 --mode 2fluid --model-eqns 2 --res-level medium --tau-end 2.0" \
            "${extra_3d[@]}"
        submit_job "hero3d_M24_gvf1e-5" \
            "cases/coupled_stage1_2/coupled_3d_hero.py" \
            "--mach 2.4 --gvf 1e-5 --mode 3fluid_ptg --model-eqns 3 --res-level medium --tau-end 2.0" \
            "${extra_3d[@]}"
        submit_job "hero3d_M24_gvf1e-2" \
            "cases/coupled_stage1_2/coupled_3d_hero.py" \
            "--mach 2.4 --gvf 1e-2 --mode 3fluid_ptg --model-eqns 3 --res-level medium --tau-end 2.0" \
            "${extra_3d[@]}"
        ;;

    *)
        echo "Unknown phase '${PHASE}'. Use: smoke | phase1_stage1 | phase1_stage1_cav | phase1_stage2 | phase1 | phase2_sweepa | phase2_sweepc | phase2_hero3d"
        exit 1
        ;;
esac
