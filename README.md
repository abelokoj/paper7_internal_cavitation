# Paper 7: Unified Stage I–II Coupling of Shock-Induced Internal Cavitation and Multimodal Nonlinear Rayleigh–Taylor Droplet Aerobreakup

**Working Primary Title:** *Unified Stage I–II Coupling of Shock-Induced Internal Cavitation and Multimodal Nonlinear Rayleigh–Taylor Droplet Aerobreakup*  
**Primary Target Journal:** *International Journal of Multiphase Flow* (IJMF, Elsevier)  
**Secondary Target Journal:** *Computers & Fluids* (CAF, Elsevier)  
**Status:** Proposal & Benchmark Setup Stage (Codebase + V&V Initialization)

---

## Scientific Objective

Recent 2024–2026 studies in *International Journal of Multiphase Flow* resolved two critical halves of high-speed shock–droplet interaction in isolation:
- **Stage I (Acoustic / Cavitation Nucleation):** Damianos et al. (2026, *IJMF* 194, 105478) and Varelas et al. (2026, *IJMF* 199, 105700) resolved shock propagation, internal rarefaction focusing, and finite-rate gas-nuclei growth in spherical and Kelvin–Helmholtz-perturbed water droplets ($M = 2.4\text{--}4.4$), while Reese et al. (2024, *IJMF* 175, 104822) demonstrated cavitation-driven liquid micro-jetting from shock refocusing near convex interfaces.
- **Stage II (Multimodal Aerodynamic Breakup):** Young, Cook, & McFarland (2025/2026, *IJMF* 194, 105490) quantified catastrophic aerobreakup ($We \sim 36{,}000$) driven by multimodal nonlinear Rayleigh–Taylor (RT) core piercing ($\tau \approx 0.6\text{--}1.1$) and Kelvin–Helmholtz (KH) mass stripping strictly for **clean, non-cavitating** droplets.

This project unifies **Stage I $\to$ Stage II** continuously ($\tau = 0 \to 5$) via high-resolution compressible multiphase HPC simulations with finite-rate pressure/phase relaxation, quantifying how shock-nucleated internal vapor cavities modify effective Atwood numbers, multimodal RT core-piercing timescales, internal micro-jet ejection, and child-droplet fragment statistics.

---

## Repository Structure

```text
paper7_internal_cavitation/
├── docs/
│   ├── RESEARCH_PLAN.md        # Governing equations, solver choice, V&V milestones, simulation matrix
│   └── LITERATURE_MATRIX.md    # Structured matrix of core 2024–2026 IJMF seed papers & benchmarks
├── cases/
│   ├── stage1_validation/      # Stage I verification vs. Damianos et al. (2026) & Varelas et al. (2026)
│   ├── stage2_validation/      # Stage II clean-droplet RT piercing vs. Young et al. (2025/2026)
│   └── coupled_stage1_2/       # Coupled Stage I -> Stage II parametric sweeps & 3D hero runs
├── hpc/                        # SLURM scripts, module environments, solver build instructions
├── analysis/                   # Post-processing scripts (void fraction, tau_pierce, vorticity budgets, DSD)
└── manuscript/                 # Typst manuscript source (.typ, .bib), figures, and IJMF submission checklist
```

---

## Recommended Primary HPC Solver Stack

1. **MFC (Multicomponent Flow Code, v5.0+)** — `https://github.com/MFlowCode/MFC`
   - Supports 5- and 6-equation compressible diffuse-interface models (Kapila / Allaire / Saurel), stiffened-gas EOS, high-order WENO5/TENO + THINC interface sharpening, finite-rate/equilibrium phase change ($p, pT, pTg$), and subgrid Euler–Euler / Euler–Lagrange bubble-nuclei dynamics with exascale CPU/GPU MPI scaling.
2. **Alternative / Cross-Check Solver:** **ECOGEN** (`https://github.com/code-mphi/ECOGEN`) or **ALPACA** for independent 6-equation finite-rate relaxation cross-verification.

---

## Immediate Workflow Milestones

1. **Milestone 1 (HPC Environment & Solver Build):** Clone and compile MFC (or chosen 5-/6-eq solver) on HPC; verify MPI/GPU scaling on a canonical 2D shock–water-column test.
2. **Milestone 2 (Stage I Validation):** Reproduce Mach 2.4 cylindrical water-column pressure histories and GVF sensitivity against Damianos et al. (2026) and perturbed-droplet wave focusing against Varelas et al. (2026).
3. **Milestone 3 (Stage II Clean-Droplet Validation):** Reproduce clean-droplet ($\text{GVF}_0 \to 0$) multimodal nonlinear RT core-piercing times ($\tau \approx 0.6, 1.1$) and perturbation-width growth against Young, Cook, & McFarland (2025/2026).
4. **Milestone 4 (Coupled Stage I–II Campaign):** Execute the 2D axisymmetric/cylindrical $(\text{GVF}_0, M, \tau_{\text{rel}}, A_{\text{KH}})$ parametric sweep + targeted 3D high-resolution DNS hero cases; derive a modified cavitation-coupled RT piercing-time scaling law.
5. **Milestone 5 (Manuscript & Verification):** Compile IJMF manuscript with 3-level grid-convergence proof, vorticity/Atwood budgets, and full open-data reproduction scripts.
