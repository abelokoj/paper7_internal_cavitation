# Paper 7: Unified Stage I–II Coupling of Shock-Induced Internal Cavitation and Multimodal Nonlinear Rayleigh–Taylor Droplet Aerobreakup

**Working Primary Title:** *Unified Stage I–II Coupling of Shock-Induced Internal Cavitation and Multimodal Nonlinear Rayleigh–Taylor Droplet Aerobreakup*  
**Primary Target Journal:** *International Journal of Multiphase Flow* (IJMF, Elsevier)  
**Secondary Target Journal:** *Computers & Fluids* (CAF, Elsevier)  
**Primary HPC Solver:** **MFC 5.0+** (pinned Git submodule at `external/MFC`)  
**Manuscript Typesetting:** **Typst** (`manuscript/main.typ` + `manuscript/references.bib`)

---

## Scientific Objective

Recent 2024–2026 studies in *International Journal of Multiphase Flow* resolved two critical halves of high-speed shock–droplet interaction in isolation:
- **Stage I (Acoustic / Cavitation Nucleation):** Damianos et al. (2026, *IJMF* 194, 105478) and Valeras et al. (2026, *IJMF* 199, 105700) resolved shock propagation, internal rarefaction focusing, and finite-rate gas-nuclei growth in spherical and deformed/KH-perturbed water droplets ($M_s = 2.4\text{--}4.4$), while Reese et al. (2024, *IJMF* 175, 104822) demonstrated cavitation-driven liquid micro-jetting from shock refocusing near convex interfaces.
- **Stage II (Multimodal Aerodynamic Breakup):** Young, Cook, & McFarland (2026, *IJMF* 194, 105490) quantified high-Weber ($We \sim 36{,}000$) catastrophic aerobreakup driven by multimodal nonlinear Rayleigh–Taylor (RT) core piercing ($\tau \approx 0.6\text{--}1.1$) and Kelvin–Helmholtz (KH) mass stripping for **clean, non-cavitating** droplets (complementing MFC DNS benchmarks of Meng & Colonius, 2015, 2018).

This repository unifies **Stage I $\to$ Stage II** continuously ($\tau = 0 \to 2.5$) in **MFC 5.0** using 5th-order WENO-Z, low-Mach-corrected HLLC (`low_Mach = 2`), stiffened-gas EOS, and 3-fluid (liquid water, water vapor, inert air) $pTg$ phase-change relaxation (`relax_model = 6`) with an optional OpenACC-compatible finite-rate relaxation extension ($\tau_g$).

---

## Repository Structure

```text
paper7_internal_cavitation/
├── external/MFC/                  # Pinned MFC 5.0+ git submodule (https://github.com/MFlowCode/MFC)
├── docs/
│   ├── RESEARCH_PLAN.md           # Full execution plan, governing model, and simulation matrix
│   └── LITERATURE_MATRIX.md       # Full-text verified parameters extracted from all 17 seed PDFs
├── cases/
│   ├── common_physics.py          # Verified SG-EOS presets, Rankine-Hugoniot, caustic & Thurai geometry
│   ├── validate_all_cases.py      # Validates all 10 case configs via MFC's official CaseValidator
│   ├── stage1_validation/
│   │   ├── v1a_sembian_damianos_2d.py     # V1-A: M=1.75/2.4 2D water column vs. Sembian & Damianos
│   │   └── v1b_valeras_axisym_droplet.py  # V1-B: 2D axi spherical/oblate vs. Valeras & Biasiori-Poulanges
│   ├── stage2_validation/
│   │   └── v2a_meng_young_aerobreakup.py  # V2-A: Clean droplet Stage II vs. Meng & Young
│   └── coupled_stage1_2/
│       ├── coupled_2d_axisym.py           # Phase 2 Sweeps A/B/C (2D axisymmetric 3-fluid pTg + GVF_0)
│       └── coupled_3d_hero.py             # Phase 2 Hero 3D GPU DNS (clean vs. low-GVF vs. high-GVF)
├── hpc/
│   ├── setup_fsu_hpc.sh           # FSU RCC module load, submodule init, validator check, MFC 5.0 build
│   ├── submit_fsu_cpu.slurm       # FSU RCC CPU SLURM template
│   ├── submit_fsu_gpu.slurm       # FSU RCC GPU SLURM template (NVHPC OpenACC + --case-optimization)
│   ├── run_sweep_matrix.sh        # Batch SLURM launcher (phase1, phase2_sweepa, phase2_sweepc, phase2_hero3d)
│   └── apply_finite_rate_patch.py # Optional Sweep B finite-rate pTg relaxation patcher for MFC 5.0
├── analysis/
│   ├── stage1_diagnostics.py      # Probe peak pressures, 5.54 mm diaphragm avg, attenuation, FREx, V*
│   ├── stage2_breakup_metrics.py  # x_c*, C_D, A_eff, Young KHRT penetration, baroclinic budget, fragments
│   └── generate_paper_figures.py  # Generates vector SVG figures directly into manuscript/figures/
└── manuscript/
    ├── main.typ                   # Publication-grade IJMF Typst manuscript (Sections 1-3 complete)
    ├── references.bib             # All 17 verified seed & benchmark references
    └── figures/                   # Vector SVG figures compiled into main.typ
```

---

## Quickstart on FSU HPC (RCC)

### 1. Clone with MFC 5.0 Submodule
```bash
git clone --recurse-submodules https://github.com/abelokoj/paper7_internal_cavitation.git
cd paper7_internal_cavitation
```

### 2. Build MFC 5.0 on FSU RCC (Choose `gpu` or `cpu`)
```bash
bash hpc/setup_fsu_hpc.sh gpu   # Recommended for 3D Hero & fast 2D sweeps (NVHPC OpenACC)
# or:
bash hpc/setup_fsu_hpc.sh cpu   # CPU MPI (GCC + OpenMPI)
```

### 3. Dry-Run and Submit Phase 1 Validation Suite
```bash
bash hpc/run_sweep_matrix.sh phase1 gpu --dry-run
bash hpc/run_sweep_matrix.sh phase1 gpu
```

### 4. Submit Phase 2 Coupled Stage I–II Sweeps & 3D Hero Runs
```bash
bash hpc/run_sweep_matrix.sh phase2_sweepa gpu
bash hpc/run_sweep_matrix.sh phase2_sweepc gpu
bash hpc/run_sweep_matrix.sh phase2_hero3d gpu
```

### 5. Optional Sweep B (Finite-Rate $pTg$ Relaxation Timescale $\tau_g$)
```bash
python3 hpc/apply_finite_rate_patch.py --apply --tau-g 1.0e-6
cd external/MFC && ./mfc.sh build -t simulation --gpu -j 8 && cd ../..
# Revert cleanly after Sweep B:
python3 hpc/apply_finite_rate_patch.py --revert
```

### 6. Post-Process & Compile Typst Manuscript
```bash
python3 analysis/stage1_diagnostics.py /path/to/run_dir --num-fluids 2
python3 analysis/generate_paper_figures.py --baselines-only
typst compile manuscript/main.typ manuscript/main.pdf
```
