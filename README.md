# Unified Stage I–II Coupling of Shock-Induced Internal Cavitation and Multimodal Nonlinear Rayleigh–Taylor Droplet Aerobreakup

**Solver:** [MFC 5.0](https://github.com/MFlowCode/MFC) (pinned Git submodule at `external/MFC`)  
**Dataset:** 33 unique FSU RCC compressible multiphase simulations (35 archived run directories including bit-for-bit cross-node replication)

---

## Scientific Objective

Recent 2024–2026 studies in *International Journal of Multiphase Flow* resolved two critical halves of high-speed shock–droplet interaction in isolation:
- **Stage I (Acoustic / Cavitation Nucleation):** Damianos et al. (2026, *IJMF* 194, 105478) and Valeras et al. (2026, *IJMF* 199, 105700) resolved shock propagation, internal rarefaction focusing, and finite-rate gas-nuclei growth in spherical and deformed/KH-perturbed water droplets ($`M_s = 2.4\text{–}4.4`$), while Reese et al. (2024, *IJMF* 175, 104822) demonstrated cavitation-driven liquid micro-jetting from shock refocusing near convex interfaces.
- **Stage II (Multimodal Aerodynamic Breakup):** Young, Cook, & McFarland (2026, *IJMF* 194, 105490) quantified high-Weber ($`We \sim 36{,}000`$) catastrophic aerobreakup driven by multimodal nonlinear Rayleigh–Taylor (RT) core piercing ($`\tau \approx 0.6\text{–}1.1`$) and Kelvin–Helmholtz (KH) mass stripping for **clean, non-cavitating** droplets (complementing MFC DNS benchmarks of Meng & Colonius, 2015, 2018).

This repository unifies **Stage I → Stage II** continuously ($`\tau = 0 \to 2.5`$) in **MFC 5.0** using high-order WENO reconstruction, HLLC Riemann fluxes, stiffened-gas EOS, and 3-fluid (liquid water, water vapor, inert air) $`pTg`$ phase-change relaxation (`relax_model = 6`) with an optional OpenACC-compatible finite-rate relaxation extension ($`\tau_g`$).

### Key Archived Simulation Campaigns

| Campaign | Directory | Runs | Scope |
|---|---|---:|---|
| **Stage I Validation (V1-A & V1-B)** | `results/stage1/` | 12 | $`M_s = 1.75, 2.4`$ 2D column shock attenuation ($`\mathrm{GVF}_0 \in [10^{-6}, 10^{-2}]`$); $`M_s = 4.0`$ spherical vs. oblate ($`\mathrm{AR} = 0.82`$) droplet wave focusing |
| **Stage II Clean Benchmark (V2-A)** | `results/stage2/` | 1 | Clean axisymmetric water droplet ($`M_s = 1.47`$, $`150`$ cells/$`D_0`$, WENO5-Z + THINC) through $`\tau = 1.5`$ |
| **Matched Non-Cavitating Controls** | `results/phase2_pilot/` | 3 | Two-fluid WENO3-M controls ($`M_s = 2.4`$, $`\mathrm{GVF}_0 \in \{10^{-8}, 10^{-4}, 10^{-2}\}`$) on the identical mesh/stencil |
| **Sweep A (Gas Nuclei & Mach)** | `results/phase2_pilot/` | 9 | Three-fluid $`pTg`$ at $`M_s = 2.4`$ (5 runs) and $`M_s = 3.5`$ (4 runs), $`\mathrm{GVF}_0 \in [10^{-8}, 10^{-2}]`$ through $`\tau = 2.5`$ |
| **Sweep B (Finite-Rate Kinetics)** | `results/phase2_pilot/` | 4 | Runtime finite-rate $`pTg`$ relaxation $`\tau_g \in \{10^{-7}, 10^{-6}, 10^{-5}, 10^{-4}\}`$ s ($`\Pi_{\mathrm{rel}} \approx 0.077\text{–}77`$) |
| **Sweep C (Aspect Ratio)** | `results/phase2_pilot/` | 4 | Equivolumetric oblate/prolate droplets $`\mathrm{AR} \in \{0.75, 0.85, 1.00, 1.20\}`$ at $`M_s = 2.4`$, $`\mathrm{GVF}_0 = 10^{-4}`$ (includes independent-node replication of $`\mathrm{AR}=1.00`$) |
| **Grid Convergence (V-Grid)** | `results/phase2_pilot/` | 2 | Nested $`D_0/\Delta x \in \{80, 120, 200\}`$ stretched meshes at $`M_s = 2.4`$, $`\mathrm{GVF}_0 = 10^{-4}`$ through $`\tau = 2.0`$ |

---

## Repository Structure

```text
.
├── external/MFC/                  # Pinned MFC 5.0 git submodule (https://github.com/MFlowCode/MFC)
├── cases/
│   ├── common_physics.py          # Stiffened-Gas EOS presets, Rankine-Hugoniot, caustic & oblate geometry
│   ├── validate_all_cases.py      # Verifies all 10 case configs against MFC's official CaseValidator
│   ├── stage1_validation/
│   │   ├── v1a_sembian_damianos_2d.py     # V1-A: 2D cylindrical water column shock attenuation
│   │   └── v1b_valeras_axisym_droplet.py  # V1-B: Axisymmetric spherical/oblate wave focusing
│   ├── stage2_validation/
│   │   └── v2a_meng_young_aerobreakup.py  # V2-A: Clean droplet Stage II aerobreakup benchmark
│   └── coupled_stage1_2/
│       ├── coupled_2d_axisym.py           # Phase 2 Sweeps A, B, C, Controls & Grid Convergence
│       └── coupled_3d_hero.py             # 3D quarter-symmetry multi-GPU DNS configuration
├── hpc/
│   ├── apply_finite_rate_patch.py # Newton stall guard + runtime finite-rate pTg relaxation patch (tau_g)
│   ├── setup_fsu_hpc.sh           # Toolchain setup, MFC 5.0 CPU/GPU build, and case validation
│   ├── submit_fsu_cpu.slurm       # SLURM CPU MPI submission script
│   ├── submit_fsu_gpu.slurm       # SLURM GPU OpenACC submission script
│   └── run_sweep_matrix.sh        # Batch launcher for phase1, phase2_sweepa/b/c, and phase2_hero3d
├── results/
│   ├── stage1/                    # 12 verified Stage I run archives (*_summary.json, *_timeseries.csv, *_step15.png)
│   ├── stage2/                    # V2-A clean Stage II benchmark archive
│   └── phase2_pilot/              # 22 archived Phase 2 run archives (*_summary.json, *_timeseries.csv, *_step20.png)
├── analysis/
│   ├── pub_style.py               # Shared publication-grade matplotlib typography & palette module
│   ├── extract_silo_metrics.py    # Extracts CSV/JSON diagnostics & contour snapshots from MFC Silo/HDF5 outputs
│   ├── stage1_diagnostics.py      # Stage I diaphragm-averaged pressure, attenuation, FREx, and V* utilities
│   ├── stage2_breakup_metrics.py  # Stage II drift, core thickness, effective Atwood, KHRT, and baroclinic utilities
│   └── generate_paper_figures.py  # Reproduces all 9 paper figures (600-dpi PNG, PDF, SVG) from results/
└── manuscript/
    └── figures/                   # Pre-generated publication figures (PNG, PDF, SVG) matching the paper
```

---

## 1. Reproducing All Figures Directly from Archived Data (No HPC Required)

All reduced diagnostic files required to reproduce every quantitative figure and table in the paper are archived directly in `results/`:
- `<run>_summary.json` — scalar run summary (peak pressures, attenuation, $`\tau_{\mathrm{pierce}}`$, $`\delta_{\mathrm{core,min}}/D_0`$, $`V^*_{\mathrm{vap,max}}`$, $`x_{\mathrm{cm}}/D_0`$, $`D_{y,\max}/D_0`$, $`M_{\mathrm{liq}}/M_0`$, baroclinic peaks)
- `<run>_timeseries.csv` — snapshot-by-snapshot temporal trajectories across all saved time steps
- `<run>_case.json` — exact serialized MFC 5.0 case dictionary used for that run
- `<run>_step15.png` / `<run>_step20.png` — extracted 2D pressure, liquid-fraction, and vapor-fraction contour panels

To regenerate all 9 publication figures (in 600-dpi `.png`, vector `.pdf`, and vector `.svg`) from `results/`:

```bash
pip install numpy matplotlib pillow
python3 analysis/generate_paper_figures.py
```

Outputs are written to `manuscript/figures/`.

---

## 2. Validating All Case Configurations

Every simulation configuration in `cases/` can be verified offline against MFC 5.0's official `CaseValidator` without running a full HPC job:

```bash
git clone --recurse-submodules https://github.com/abelokoj/paper7_internal_cavitation.git
cd paper7_internal_cavitation
python3 cases/validate_all_cases.py
```

---

## 3. Re-Running the MFC 5.0 Simulations on HPC

Raw 3D/2D Silo/HDF5 field snapshots are omitted from Git due to storage volume, and can be regenerated cleanly from the pinned `external/MFC` submodule:

### Step 1: Apply Solver Patches & Build MFC 5.0
```bash
# Apply the pTg backtracking-stall guard (used in all 3-fluid pTg runs)
python3 hpc/apply_finite_rate_patch.py --fix-ptg-stall

# Optional (required for Sweep B finite-rate relaxation tau_g via runtime env var):
python3 hpc/apply_finite_rate_patch.py --apply-runtime

# Build MFC 5.0 (choose 'cpu' for MPI or 'gpu' for NVHPC OpenACC)
bash hpc/setup_fsu_hpc.sh cpu
```

### Step 2: Launch Validation & Coupled Parametric Sweeps (SLURM)
```bash
# Dry-run any campaign first to inspect exact commands and case flags:
bash hpc/run_sweep_matrix.sh phase1 cpu --dry-run

# Submit production campaigns:
bash hpc/run_sweep_matrix.sh phase1 cpu          # Stage I (V1-A, V1-B) & Stage II (V2-A) validation
bash hpc/run_sweep_matrix.sh phase2_sweepa cpu   # Sweep A (M_s, GVF_0) + matched 2-fluid controls
bash hpc/run_sweep_matrix.sh phase2_sweepb cpu   # Sweep B finite-rate relaxation (tau_g = 1e-7..1e-4 s)
bash hpc/run_sweep_matrix.sh phase2_sweepc cpu   # Sweep C non-spherical aspect ratios (AR = 0.75..1.20)
```

### Step 3: Extract Reduced Diagnostics from Silo/HDF5 Outputs
```bash
python3 analysis/extract_silo_metrics.py /path/to/mfc_run_dir --out-dir results/phase2_pilot --plot-step 20
```

---

## Solver Attribution

- **MFC 5.0:** Bryngelson et al. (*Comput. Phys. Commun.*, 2021) and Wilfong et al. (*Comput. Phys. Commun.*, 2026) — https://github.com/MFlowCode/MFC
