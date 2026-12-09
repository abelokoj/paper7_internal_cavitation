# Post-Processing & Analysis Scripts

Planned Python analysis modules for Paper 7:
1. `stage1_diagnostics.py` — Internal pressure probe histories, wave speeds, and volume-averaged / peak internal vapor void fraction $`\alpha_v(t)`$.
2. `stage2_piercing_metrics.py` — Liquid center-of-mass acceleration, effective Atwood number $`A_{\mathrm{eff}}(\tau)`$, perturbation-width growth, outer/axis RT piercing times ($`\tau_{\mathrm{pierce}}`$), and stripped mass fraction $`m_{\mathrm{strip}}(\tau)`$.
3. `vorticity_budgets.py` — Compressible vorticity transport and baroclinic torque ($`\nabla\rho \times \nabla p / \rho^2`$) decomposition (exterior KH vs. interior cavitation-wall contributions).
4. `fragment_psd.py` — Connected-component fragment extraction and resolved child-droplet size PDFs ($`d \ge 4\Delta x`$).
