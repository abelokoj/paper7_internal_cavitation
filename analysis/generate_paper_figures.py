#!/usr/bin/env python3
"""
Publication-Grade Vector Figure Generator for Paper 7 (IJMF / Typst).

Generates clean vector SVG figures directly into `manuscript/figures/`:
  1. `fig1_stage1_literature_baselines.svg` — Verified literature benchmarks:
     (a) Sembian (2016) exp vs. Damianos (2026) non-monotonic shock attenuation vs. mu,
     (b) Valeras (2026) spherical vs. KH-distorted internal gas growth V*(M_s),
     (c) Biasiori-Poulanges & El-Rabii (2021) analytical caustic cusp & focus time vs. M_s.
  2. `fig2_stage2_khrt_cavitation_scaling.svg` — Analytical Stage I-II coupling hypothesis:
     Young, Cook & McFarland (2026) nonlinear KHRT penetration model (alpha_b in [0.02, 0.08])
     and sensitivity of core-piercing timescale tau_pierce to Stage I internal void fraction
     and effective inertia shift (to be overlaid with HPC DNS curves once Phase 1-2 finish).

Usage:
  python analysis/generate_paper_figures.py --baselines-only
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "cases"))
sys.path.insert(0, os.path.join(REPO_ROOT, "analysis"))

from common_physics import WATER_DAMIANOS_2026, caustic_cusp_prediction, rankine_hugoniot  # noqa: E402
from stage1_diagnostics import DAMIANOS_2026_TABLE2_GVF1E3, SEMBIAN_2016_EXP, VALERAS_2026_TABLE1  # noqa: E402
from stage2_breakup_metrics import effective_atwood_number, young_2026_khrt_penetration  # noqa: E402


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.6,
        "savefig.bbox": "tight",
    })


def generate_fig1_stage1_baselines(out_dir: str) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.35), constrained_layout=True)

    # Panel (a): Damianos (2026) Table 2 non-monotonic shock attenuation vs. mu + Sembian (2016) exp
    ax = axes[0]
    finite_rows = [r for r in DAMIANOS_2026_TABLE2_GVF1E3 if math.isfinite(r["mu"])]
    inf_row = [r for r in DAMIANOS_2026_TABLE2_GVF1E3 if not math.isfinite(r["mu"])][0]
    mus = [r["mu"] for r in finite_rows]
    atts = [r["att_pct"] for r in finite_rows]
    ax.semilogx(mus, atts, "o-", color="#1b4965", label=r"Damianos (2026), $\mathrm{GVF}_0=10^{-3}$")
    ax.axhline(
        SEMBIAN_2016_EXP["M2.4"]["attenuation_pct"],
        color="#c1121f",
        linestyle="--",
        label=r"Sembian (2016) Exp ($59.7\%$)",
    )
    ax.axhline(
        inf_row["att_pct"],
        color="#6c757d",
        linestyle=":",
        label=r"Equilibrium $\mu\to\infty$ ($49.7\%$)",
    )
    ax.set_xlabel(r"Relaxation rate $\mu$")
    ax.set_ylabel(r"Shock attenuation $(P_5 - P_{18})/P_5$ [%]")
    ax.set_title("(a) Stage I Non-Monotonic Attenuation")
    ax.set_ylim(30, 68)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, loc="lower right")

    # Panel (b): Valeras (2026) Table 1 internal gas-phase growth V*(M_s)
    ax = axes[1]
    ms_vals = [r["M"] for r in VALERAS_2026_TABLE1]
    vu_vals = [r["Vu_star"] * 1e4 for r in VALERAS_2026_TABLE1]
    vd_vals = [r["Vd_star"] * 1e4 for r in VALERAS_2026_TABLE1]
    ax.plot(ms_vals, vu_vals, "s-", color="#1b4965", label="Undistorted raindrop (Valeras 2026)")
    ax.plot(ms_vals, vd_vals, "o--", color="#d62828", label="KH-perturbed surface (Valeras 2026)")
    ax.set_xlabel(r"Incident shock Mach number $M_s$")
    ax.set_ylabel(r"Peak droplet gas fraction $V^* \times 10^{4}$")
    ax.set_title(r"(b) Stage I Gas Growth ($D_{\mathrm{eq}}=8$ mm)")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, loc="upper left")

    # Panel (c): Biasiori-Poulanges & El-Rabii (2021) analytical k=2 caustic cusp x_cusp/a & t_f/(a/c_w)
    ax = axes[2]
    m_grid = np.linspace(1.2, 5.0, 80)
    c_w = WATER_DAMIANOS_2026.sound_speed(101325.0, WATER_DAMIANOS_2026.rho_ref)
    x_cusps, t_fs = [], []
    for m in m_grid:
        sh = rankine_hugoniot(float(m), p1=101325.0, rho1=1.204, gamma=1.4)
        xc, tf = caustic_cusp_prediction(1.0, sh.Us, c_w, k=2)
        x_cusps.append(xc)
        t_fs.append(tf * c_w)
    ax.plot(m_grid, x_cusps, color="#1b4965", label=r"$x_{\mathrm{cusp}}/a = n/(3n-1)$")
    ax.axvline(1.7, color="#d62828", linestyle="--", linewidth=1.2, label=r"Hetero. threshold ($M_s \approx 1.7$)")
    ax.axvline(2.4, color="#2a9d8f", linestyle=":", linewidth=1.2, label=r"Target baseline ($M_s = 2.4$)")
    ax.set_xlabel(r"Incident shock Mach number $M_s$")
    ax.set_ylabel(r"Normalized $k=2$ caustic cusp $x_{\mathrm{cusp}}/a$")
    ax.set_title("(c) Analytical Caustic Focusing Locus")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, loc="upper right")

    out_path = os.path.join(out_dir, "fig1_stage1_literature_baselines.svg")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_fig2_khrt_coupling_model(out_dir: str) -> str:
    """
    Analytical preview of Young, Cook & McFarland (2026) nonlinear KHRT penetration
    under clean vs. cavitation-reduced core inertia (to be overlaid with HPC DNS results).
    """
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), constrained_layout=True)

    # Dimensionless time tau in [0, 1.5] for a prototypical high-We water droplet (Ms=2.4)
    D0 = 2.0e-3
    sh = rankine_hugoniot(2.4, p1=101325.0, rho1=1.204, gamma=1.4)
    rho_l = 1000.0
    t_star = (D0 / sh.u2) * math.sqrt(rho_l / sh.rho2)
    tau = np.linspace(0.0, 1.4, 300)
    t = tau * t_star

    # Representative normalized droplet acceleration profile (C_D(tau) ~ 1 + 1.5*tau^0.8)
    C_D = 1.0 + 1.5 * (tau ** 0.8)
    a_clean = (0.75 * C_D * sh.rho2 * (sh.u2**2)) / (rho_l * D0)
    v_pg = 0.5 * sh.u2 * np.ones_like(tau)  # representative off-axis tangential gas speed
    # Approximate flattening thickness delta(tau)/D0 (TAB-like decay from 1.0 -> 0.25)
    delta_over_d = 0.22 + 0.78 * np.exp(-1.55 * tau)

    # Panel (a): Clean KHRT penetration envelope across alpha_b in [0.02, 0.08]
    ax = axes[0]
    A_clean = effective_atwood_number(rho_l, sh.rho2, internal_void_frac=0.0)
    _, _, h_low = young_2026_khrt_penetration(t, a_clean, v_pg, A_clean, alpha_b=0.02)
    _, _, h_mid = young_2026_khrt_penetration(t, a_clean, v_pg, A_clean, alpha_b=0.05)
    _, _, h_hi = young_2026_khrt_penetration(t, a_clean, v_pg, A_clean, alpha_b=0.08)

    ax.fill_between(tau, h_low / D0, h_hi / D0, color="#1b4965", alpha=0.18, label=r"KHRT band ($\alpha_b \in [0.02, 0.08]$)")
    ax.plot(tau, h_mid / D0, color="#1b4965", label=r"Clean KHRT ($\alpha_b = 0.05$)")
    ax.plot(tau, delta_over_d, "--", color="#c1121f", label=r"Flattened core thickness $\delta(\tau)/d_0$")
    ax.axvspan(0.6, 1.1, color="#f4a261", alpha=0.18, label=r"Young (2026) piercing ($\tau \approx 0.6\text{–}1.1$)")
    ax.set_xlabel(r"Dimensionless breakup time $\tau = t/t^*$")
    ax.set_ylabel(r"Normalized length $h_b / d_0,\; \delta / d_0$")
    ax.set_title("(a) Clean Multimodal KHRT Penetration Baseline")
    ax.set_ylim(0.0, 1.15)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, loc="upper left", fontsize=7.8)

    # Panel (b): Provisional cavitation inertia-reduction shift on core piercing time
    ax = axes[1]
    void_fracs = [0.0, 0.10, 0.25, 0.40]
    colors = ["#1b4965", "#2a9d8f", "#e76f51", "#c1121f"]
    for vf, col in zip(void_fracs, colors):
        a_eff = a_clean / max(0.1, 1.0 - vf)  # reduced core inertia -> higher local acceleration
        A_eff = effective_atwood_number(rho_l, sh.rho2, internal_void_frac=vf)
        _, _, h_c = young_2026_khrt_penetration(t, a_eff, v_pg, A_eff, alpha_b=0.05)
        ax.plot(tau, h_c / D0, color=col, label=rf"$\bar{{\alpha}}_{{v,\mathrm{{I}}}} = {vf:.2f}$ ($A_{{\mathrm{{eff}}}}={A_eff:.3f}$)")
    ax.plot(tau, delta_over_d, "k--", linewidth=1.2, label=r"Core thickness $\delta(\tau)/d_0$")
    ax.set_xlabel(r"Dimensionless breakup time $\tau = t/t^*$")
    ax.set_ylabel(r"Predicted penetration $h_{b,\mathrm{KHRT}} / d_0$")
    ax.set_title("(b) Hypothesis: Internal-Void Core Inertia Shift")
    ax.set_ylim(0.0, 1.15)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, loc="upper left", fontsize=7.8)

    out_path = os.path.join(out_dir, "fig2_stage2_khrt_cavitation_scaling.svg")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate vector figures for Paper 7 Typst manuscript.")
    parser.add_argument("--baselines-only", action="store_true", help="Generate verified literature & analytical baseline figures.")
    parser.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "manuscript", "figures"))
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    configure_style()
    p1 = generate_fig1_stage1_baselines(args.out_dir)
    p2 = generate_fig2_khrt_coupling_model(args.out_dir)
    print(f"Generated: {p1}")
    print(f"Generated: {p2}")


if __name__ == "__main__":
    main()
