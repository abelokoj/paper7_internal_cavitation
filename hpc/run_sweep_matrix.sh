#!/usr/bin/env bash
# ==============================================================================
# Batch SLURM Launcher for Paper 7 Validation & Parametric Campaigns (FSU RCC)
#
# Usage:
#   bash hpc/run_sweep_matrix.sh smoke cpu --dry-run               # 10-min quicktest check
#   bash hpc/run_sweep_matrix.sh phase1_stage1 cpu --dry-run       # 8 fast Stage I 2-fluid runs on backfill2 (~4 GB total)
#   bash hpc/run_sweep_matrix.sh phase1_stage1_cav cpu --dry-run   # Stage I Kapila 5-eq + 3-fluid pTg WENO3-M runs
#   bash hpc/run_sweep_matrix.sh phase1_v2a cpu --dry-run          # Stage II V2-A clean-droplet baseline on genacc_q (~3.7 GB total)
#   bash hpc/run_sweep_matrix.sh phase1_stage2 cpu --dry-run       # Stage II V2-A + 3-level grid convergence on genacc_q
#   bash hpc/run_sweep_matrix.sh phase1 cpu --dry-run              # Full Phase 1 V&V (Stage I + Stage II + Grid)
#   bash hpc/run_sweep_matrix.sh phase2_sweepa_pilot cpu --dry-run # 5-run storage-safe Sweep A pilot (cells/D=120, ~3.7-5 GB total)
#   bash hpc/run_sweep_matrix.sh phase2_sweepc_pilot cpu --dry-run # 4-run storage-safe Sweep C pilot (cells/D=120, ~3.0-4 GB total)
#   bash hpc/run_sweep_matrix.sh phase2_controls_and_m35 cpu       # 10-run core IJMF completion (V2-A M=2.4, 2f controls, D80/D200 grid conv, M=3.5 Sweep A)
#   bash hpc/run_sweep_matrix.sh phase2_sweepb cpu                 # 4-run parallel Sweep B finite-rate relaxation (tau_g=1e-7..1e-4 s via PAPER7_TAU_G)
#   bash hpc/run_sweep_matrix.sh phase2_sweepa cpu                 # Full 12-run Sweep A on genacc_q (cells/D=200, n_saves=40, ~28 GB)
#   bash hpc/run_sweep_matrix.sh phase2_sweepa gpu                 # Full Sweep A on backfill2 GPUs (4h)
#   bash hpc/run_sweep_matrix.sh phase2_sweepc cpu                 # Full 8-run Sweep C (oblate/prolate, cells/D=200, n_saves=40, ~19 GB)
#   bash hpc/run_sweep_matrix.sh phase2_hero3d cpu                 # 3D Hero DNS (1-node genacc_q for coarse/medium; Delta GPUs for fine)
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

    phase2_sweepa_pilot)
        # Storage-safe single-node Sweep A pilot: 5 core coupled Stage I -> II 3-fluid pTg WENO3-M runs
        # Grid: 661 x 265 = 175,165 cells @ 36 snapshots -> ~0.74 GB/run (~3.7-5 GB total; fits even in $HOME)
        extra_pilot=()
        if [[ "${BACKEND}" == "cpu" ]]; then
            extra_pilot=(-A genacc_q -p genacc_q -N 1 --ntasks-per-node=16 -t 12:00:00 --mem=32G)
        fi
        for gvf in 1e-8 1e-5 1e-4 1e-3 1e-2; do
            submit_job "p2a_pilot_M24_gvf${gvf}" \
                "cases/coupled_stage1_2/coupled_2d_axisym.py" \
                "--mach 2.4 --d-mm 2.0 --gvf ${gvf} --tau-end 2.5 --cells-per-d 120 --n-saves 35 --mode 3fluid_ptg --model-eqns 3" \
                "${extra_pilot[@]}"
        done
        ;;

    phase2_sweepc_pilot)
        # Storage-safe single-node Sweep C pilot: 4 coupled Stage I -> II aspect-ratio runs at M_s = 2.4, GVF_0 = 1e-4
        # Grid: 661 x 265 = 175,165 cells @ 36 snapshots -> ~0.74 GB/run (~3.0-4 GB total; combined pilots ~7-10 GB)
        extra_pilot=()
        if [[ "${BACKEND}" == "cpu" ]]; then
            extra_pilot=(-A genacc_q -p genacc_q -N 1 --ntasks-per-node=16 -t 12:00:00 --mem=32G)
        fi
        for ar in 0.75 0.85 1.00 1.20; do
            submit_job "p2c_pilot_ar${ar}_gvf1e-4" \
                "cases/coupled_stage1_2/coupled_2d_axisym.py" \
                "--mach 2.4 --d-mm 2.0 --aspect-ratio ${ar} --gvf 1e-4 --tau-end 2.5 --cells-per-d 120 --n-saves 35 --mode 3fluid_ptg --model-eqns 3" \
                "${extra_pilot[@]}"
        done
        ;;

    phase2_controls_and_m35)
        # Completes the core IJMF 2D dataset in /gpfs/research/scratch/$USER (10 single-node genacc_q jobs):
        #  (1) Fixed V2-A M=2.4 clean baseline (without --thinc shear instability)
        #  (2) 3 matched 2-fluid non-cavitating controls at M=2.4, D0=2mm (isolates exact cavitation/phase-change effect)
        #  (3) 2 Grid-convergence runs (D80 & D200 bracketing completed D120 at M=2.4, GVF=1e-4)
        #  (4) 4 Mach 3.5 Sweep A coupled runs (GVF=1e-8, 1e-4, 1e-3, 1e-2) for full (M_s, GVF_0) regime map
        extra_g=(-A genacc_q -p genacc_q -N 1 --ntasks-per-node=16 -t 12:00:00 --mem=32G)
        submit_job "v2a_M2.4_clean_nothinc" \
            "cases/stage2_validation/v2a_meng_young_aerobreakup.py" \
            "--mach 2.4 --geom axisym --sigma 0.0 --tau-end 1.5 --cells-per-d 150 --n-saves 45" \
            "${extra_g[@]}"
        for gvf in 1e-8 1e-4 1e-2; do
            submit_job "p2a_ctrl2f_M24_gvf${gvf}" \
                "cases/coupled_stage1_2/coupled_2d_axisym.py" \
                "--mach 2.4 --d-mm 2.0 --gvf ${gvf} --tau-end 2.5 --cells-per-d 120 --n-saves 35 --mode 2fluid --model-eqns 2 --sigma 0.0 --weno-order 3" \
                "${extra_g[@]}"
        done
        submit_job "vgrid_M24_D80" \
            "cases/coupled_stage1_2/coupled_2d_axisym.py" \
            "--mach 2.4 --d-mm 2.0 --gvf 1e-4 --tau-end 2.0 --cells-per-d 80 --n-saves 30 --mode 3fluid_ptg --model-eqns 3" \
            "${extra_g[@]}"
        submit_job "vgrid_M24_D200" \
            "cases/coupled_stage1_2/coupled_2d_axisym.py" \
            "--mach 2.4 --d-mm 2.0 --gvf 1e-4 --tau-end 2.0 --cells-per-d 200 --n-saves 30 --mode 3fluid_ptg --model-eqns 3" \
            -A genacc_q -p genacc_q -N 1 --ntasks-per-node=16 -t 24:00:00 --mem=48G
        for gvf in 1e-8 1e-4 1e-3 1e-2; do
            submit_job "p2a_pilot_M35_gvf${gvf}" \
                "cases/coupled_stage1_2/coupled_2d_axisym.py" \
                "--mach 3.5 --d-mm 2.0 --gvf ${gvf} --tau-end 2.5 --cells-per-d 120 --n-saves 35 --mode 3fluid_ptg --model-eqns 3" \
                "${extra_g[@]}"
        done
        ;;

    phase2_m35_retry)
        # Re-run the 3 M_s=3.5 jobs that hit UCX TCP hang on hpc-d35-* nodes (~1.2h each with UCX_TLS=sm,self)
        extra_g=(-A genacc_q -p genacc_q -N 1 --ntasks-per-node=16 -t 12:00:00 --mem=32G)
        for gvf in 1e-4 1e-3 1e-2; do
            submit_job "p2a_pilot_M35_gvf${gvf}" \
                "cases/coupled_stage1_2/coupled_2d_axisym.py" \
                "--mach 3.5 --d-mm 2.0 --gvf ${gvf} --tau-end 2.5 --cells-per-d 120 --n-saves 35 --mode 3fluid_ptg --model-eqns 3" \
                "${extra_g[@]}"
        done
        ;;

    phase2_sweepb)
        # Sweep B: 4 parallel finite-rate kinetic relaxation runs at M_s = 2.4, GVF_0 = 1e-4, cells/D = 120, tau = 2.5
        # Requires ONE incremental simulation rebuild after: python3 hpc/apply_finite_rate_patch.py --apply
        # Spans Pi_rel = tau_g / tau_ac ~ 0.077, 0.77, 7.7, 77 (bracketing completed Pi_rel=0 and 2f Pi_rel->inf)
        extra_b=(-A genacc_q -p genacc_q -N 1 --ntasks-per-node=16 -t 12:00:00 --mem=32G)
        for taug in 1e-7 1e-6 1e-5 1e-4; do
            name="p2b_M24_taug${taug}"
            script="cases/coupled_stage1_2/coupled_2d_axisym.py"
            args="--mach 2.4 --d-mm 2.0 --gvf 1e-4 --tau-end 2.5 --cells-per-d 120 --n-saves 35 --mode 3fluid_ptg --model-eqns 3"
            cmd=(sbatch "${extra_b[@]}" --job-name="${name}" --export="ALL,CASE_SCRIPT=${script},CASE_ARGS=${args},RUN_NAME=${name},PAPER7_TAU_G=${taug}" "${SLURM_SCRIPT}")
            if [[ "${DRY_RUN}" == "--dry-run" ]]; then
                echo "[DRY-RUN] ${cmd[*]}"
            else
                echo "[SUBMIT] ${name} (PAPER7_TAU_G=${taug})"
                "${cmd[@]}"
            fi
        done
        ;;

    phase2_sweepa)
        # Full Sweep A (12 runs): Continuous Stage I -> II across GVF_0 and Mach (2D axisymmetric 3-fluid pTg)
        # Grid: 1101 x 441 = 485,541 cells @ 41 snapshots (--n-saves 40) -> ~2.35 GB/run (~28.2 GB total; use $SCRATCH)
        for mach in 2.4 3.5; do
            for gvf in 1e-8 1e-6 1e-5 1e-4 1e-3 1e-2; do
                submit_job "p2a_M${mach}_gvf${gvf}" \
                    "cases/coupled_stage1_2/coupled_2d_axisym.py" \
                    "--mach ${mach} --d-mm 2.0 --gvf ${gvf} --mode 3fluid_ptg --model-eqns 3 --tau-end 2.5 --cells-per-d 200 --n-saves 40"
            done
        done
        ;;

    phase2_sweepc)
        # Full Sweep C (8 runs): Non-spherical oblate/prolate aspect ratios coupled Stage I -> II
        # Grid: 1101 x 441 = 485,541 cells @ 41 snapshots (--n-saves 40) -> ~2.35 GB/run (~18.8 GB total; use $SCRATCH)
        for ar in 0.75 0.85 1.00 1.20; do
            for gvf in 1e-8 1e-4; do
                submit_job "p2c_ar${ar}_gvf${gvf}" \
                    "cases/coupled_stage1_2/coupled_2d_axisym.py" \
                    "--mach 2.4 --d-mm 2.0 --aspect-ratio ${ar} --gvf ${gvf} --mode 3fluid_ptg --model-eqns 3 --tau-end 2.5 --cells-per-d 200 --n-saves 40"
            done
        done
        ;;

    phase2_hero3d)
        # Hero 3D DNS cases: single-node genacc_q CPU (-N 1 --ntasks-per-node=32 --mem=120G, 72h) avoids
        # FSU genacc_q multi-node topology errors for coarse/medium runs (~20.7 GB/run coarse, ~163.9 GB/run
        # medium @ --n-saves 40; requires /gpfs/research/scratch/$USER).
        # For --res-level fine (114M cells, ~551 GB/run), use multi-node allocations or NSF ACCESS Delta GPUs.
        extra_3d=()
        if [[ "${BACKEND}" == "cpu" ]]; then
            extra_3d=(-A genacc_q -p genacc_q -N 1 --ntasks-per-node=32 -t 72:00:00 --mem=120G)
        fi
        submit_job "hero3d_M24_clean" \
            "cases/coupled_stage1_2/coupled_3d_hero.py" \
            "--mach 2.4 --gvf 1e-8 --mode 2fluid --model-eqns 2 --res-level medium --tau-end 2.0 --n-saves 40" \
            "${extra_3d[@]}"
        submit_job "hero3d_M24_gvf1e-5" \
            "cases/coupled_stage1_2/coupled_3d_hero.py" \
            "--mach 2.4 --gvf 1e-5 --mode 3fluid_ptg --model-eqns 3 --res-level medium --tau-end 2.0 --n-saves 40" \
            "${extra_3d[@]}"
        submit_job "hero3d_M24_gvf1e-2" \
            "cases/coupled_stage1_2/coupled_3d_hero.py" \
            "--mach 2.4 --gvf 1e-2 --mode 3fluid_ptg --model-eqns 3 --res-level medium --tau-end 2.0 --n-saves 40" \
            "${extra_3d[@]}"
        ;;

    *)
        echo "Unknown phase '${PHASE}'. Use: smoke | phase1_stage1 | phase1_stage1_ptg | phase1_stage1_ptg_retry | phase1_stage1_cav | phase1_v2a | phase1_stage2 | phase1 | phase2_sweepa_pilot | phase2_sweepc_pilot | phase2_controls_and_m35 | phase2_m35_retry | phase2_sweepb | phase2_sweepa | phase2_sweepc | phase2_hero3d"
        exit 1
        ;;
esac
