#!/usr/bin/env python3
"""
Publication-Grade Vector & High-DPI Figure Generator for Paper 7 (IJMF / Typst).

Generates clean figures directly into `manuscript/figures/`:
  1. `fig1_stage1_literature_baselines.svg` — Verified literature benchmarks:
     (a) Sembian (2016) exp vs. Damianos (2026) non-monotonic shock attenuation vs. mu,
     (b) Valeras (2026) spherical vs. KH-distorted internal gas growth V*(M_s),
     (c) Biasiori-Poulanges & El-Rabii (2021) analytical caustic cusp & focus time vs. M_s.
  2. `fig2_stage2_khrt_cavitation_scaling.svg` — Analytical Stage I-II coupling hypothesis:
     Young, Cook & McFarland (2026) nonlinear KHRT penetration model (alpha_b in [0.02, 0.08])
     and sensitivity of core-piercing timescale tau_pierce to Stage I internal void fraction
     and effective inertia shift (to be overlaid with HPC DNS curves once Phase 1-2 finish).
  3. `fig1_stage1_validation_fsu.svg` & `.png` (300 dpi) — Verified FSU RCC Stage I results:
     (a) V1-A (Ms = 2.4, D = 22 mm) 5.54 mm PCB diaphragm-averaged front/rear peak pressures
         and attenuation % vs. GVF_0 across MFC 5.0 3-fluid pTg, 2-fluid Kapila, and
         2-fluid Allaire against Damianos (2026, mu -> inf) and Sembian (2016) exp,
     (b) V1-B (Ms = 4.0, D_eq = 4 mm) time evolution of droplet-integrated vapor void
         fraction V*_vap(t) for spherical vs. oblate (AR = 0.82) droplets,
     (c) Interior vs. exterior baroclinic vorticity peak and minimum droplet pressure
         clamping across V1-A and V1-B multiphase models.
  4. `fig2_stage1_contours_fsu.png` (300 dpi) — High-DPI composite of FSU RCC step-15
     pressure and vapor volume fraction contours for V1-A (2D column, Ms = 2.4, GVF_0 = 1e-3)
     and V1-B (axisymmetric oblate droplet, Ms = 4.0, AR = 0.82).

Usage:
  python analysis/generate_paper_figures.py
  python analysis/generate_paper_figures.py --baselines-only
  python analysis/generate_paper_figures.py --stage1-only
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext, LogLocator, NullFormatter
import numpy as np
from PIL import Image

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


# ---------------------------------------------------------------------------
# FSU RCC Verified Stage I Simulation Figure Generators (Zero Fabricated Data)
# ---------------------------------------------------------------------------

def _load_stage1_summary(stage1_dir: str, run_name: str) -> Dict[str, object]:
    path = os.path.join(stage1_dir, f"{run_name}_summary.json")
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_stage1_timeseries(stage1_dir: str, run_name: str) -> Dict[str, np.ndarray]:
    path = os.path.join(stage1_dir, f"{run_name}_timeseries.csv")
    cols: Dict[str, List[float]] = {}
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            for k, v in row.items():
                cols.setdefault(k, []).append(float(v))
    return {k: np.asarray(v, dtype=float) for k, v in cols.items()}


def _clean_step15_snapshot(img_path: str) -> np.ndarray:
    """
    Load an MFC step-15 contour PNG and cleanly remove only the baked-in raw
    run-name title strip at the top while preserving 100% of the y-tick labels,
    axes frames, colorbars, and contour pixels.
    """
    arr = np.array(Image.open(img_path).convert("RGBA"))
    # Raw machine titles occupy rows [0..37] strictly above the two contour frames
    # (left frame x in [77, 736], left colorbar starts at 787; right frame x in [1015, 1674],
    # right colorbar starts at 1724); y-tick '1.2' sits in x < 72 and x in [985, 1014].
    arr[:39, 75:782, :3] = 255
    arr[:39, 1026:1718, :3] = 255
    # Crop down to row 33 so a crisp 4 px white margin remains above '1.2'
    return arr[33:, :, :]


def generate_fig1_stage1_validation_fsu(stage1_dir: str, out_dir: str) -> Tuple[str, str]:
    """
    Generate IJMF publication-grade 3-panel Stage I FSU RCC validation figure:
      (a) V1-A (Ms = 2.4, D = 22 mm) 5.54 mm PCB diaphragm-averaged front (5 mm)
          and rear (18 mm) peak pressures AND attenuation % vs. GVF_0 across
          3-fluid pTg, 2-fluid Kapila, and 2-fluid Allaire, overlaid with
          Damianos et al. (IJMF 2026, Table 2, mu -> inf) and Sembian et al. (2016) exp.
      (b) V1-B (Ms = 4.0, D_eq = 4 mm) time evolution of droplet-integrated vapor
          void fraction V*_vap(t) for spherical vs. oblate (AR = 0.82) droplets.
      (c) Interior vs. exterior baroclinic vorticity peak and minimum droplet
          pressure clamping (p_min) across V1-A and V1-B multiphase models.
    """
    # Load verified FSU RCC summaries directly from results/stage1/
    ptg_gvfs = [1e-6, 1e-4, 1e-3, 1e-2]
    ptg_names = ["v1a_M24_ptg_gvf1e-6", "v1a_M24_ptg_gvf1e-4", "v1a_M24_ptg_gvf1e-3", "v1a_M24_ptg_gvf1e-2"]
    ptg_sums = [_load_stage1_summary(stage1_dir, n) for n in ptg_names]

    kap_gvfs = [1e-4, 1e-3, 1e-2]
    kap_names = ["v1a_M24_kap_gvf1e-4", "v1a_M24_kap_gvf1e-3", "v1a_M24_kap_gvf1e-2"]
    kap_sums = [_load_stage1_summary(stage1_dir, n) for n in kap_names]

    all_v1a = _load_stage1_summary(stage1_dir, "v1a_M24_gvf1e-6")
    v1b_all = _load_stage1_summary(stage1_dir, "v1b_M40_sphere")
    v1b_sph = _load_stage1_summary(stage1_dir, "v1b_M40_sphere_ptg")
    v1b_obl = _load_stage1_summary(stage1_dir, "v1b_M40_oblate_ptg")

    ts_sph = _load_stage1_timeseries(stage1_dir, "v1b_M40_sphere_ptg")
    ts_obl = _load_stage1_timeseries(stage1_dir, "v1b_M40_oblate_ptg")
    ts_all = _load_stage1_timeseries(stage1_dir, "v1b_M40_sphere")

    # Published reference values from stage1_diagnostics.py
    dam_inf = [r for r in DAMIANOS_2026_TABLE2_GVF1E3 if not math.isfinite(r["mu"])][0]
    sem_m24 = SEMBIAN_2016_EXP["M2.4"]

    # Colorblind-safe IJMF publication palette
    c_navy = "#1b4965"
    c_teal = "#2a9d8f"
    c_orange = "#e76f51"
    c_crimson = "#c1121f"
    c_gold = "#d97706"
    c_slate = "#495057"

    fig = plt.figure(figsize=(14.6, 5.75))
    outer = gridspec.GridSpec(
        1, 3, figure=fig, width_ratios=[1.18, 1.02, 1.18], wspace=0.29, left=0.055, right=0.985, top=0.87, bottom=0.13
    )

    # ------------------------------------------------------------------
    # Panel (a): V1-A PCB Diaphragm Pressures (top) & Attenuation % (bottom)
    # ------------------------------------------------------------------
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], height_ratios=[1.08, 1.0], hspace=0.11)
    ax_ap = fig.add_subplot(gs_a[0])
    ax_aa = fig.add_subplot(gs_a[1], sharex=ax_ap)

    ptg_pf = [float(s["P_front_diaph_max_bar"]) for s in ptg_sums]
    ptg_pr = [float(s["P_rear_diaph_max_bar"]) for s in ptg_sums]
    ptg_att = [float(s["diaph_attenuation_pct"]) for s in ptg_sums]

    kap_pf = [float(s["P_front_diaph_max_bar"]) for s in kap_sums]
    kap_pr = [float(s["P_rear_diaph_max_bar"]) for s in kap_sums]
    kap_att = [float(s["diaph_attenuation_pct"]) for s in kap_sums]

    all_pf = float(all_v1a["P_front_diaph_max_bar"])
    all_pr = float(all_v1a["P_rear_diaph_max_bar"])
    all_att = float(all_v1a["diaph_attenuation_pct"])

    # Reference lines in top panel (Pressures)
    ax_ap.axhline(dam_inf["P5_bar"], color=c_slate, linestyle=":", linewidth=1.1, zorder=1)
    ax_ap.axhline(dam_inf["P18_bar"], color=c_slate, linestyle=":", linewidth=1.1, zorder=1)
    ax_ap.axhline(sem_m24["P_front_5mm_bar"], color=c_crimson, linestyle="--", linewidth=1.0, alpha=0.8, zorder=1)
    ax_ap.axhline(sem_m24["P_rear_18mm_bar"], color=c_crimson, linestyle="--", linewidth=1.0, alpha=0.8, zorder=1)

    # 3-fluid pTg pressures (filled = front 5 mm, open = rear 18 mm)
    ax_ap.semilogx(ptg_gvfs, ptg_pf, "o-", color=c_navy, markersize=5.0, linewidth=1.6, zorder=4, label=r"3-fl $pTg$: $P_5$ / $P_{18}$")
    ax_ap.semilogx(ptg_gvfs, ptg_pr, "o--", color=c_navy, markerfacecolor="white", markeredgewidth=1.3, markersize=5.0, linewidth=1.2, zorder=4)

    # 2-fluid Kapila pressures
    ax_ap.semilogx(kap_gvfs, kap_pf, "s-", color=c_teal, markersize=4.6, linewidth=1.4, zorder=3, label=r"2-fl Kapila: $P_5$ / $P_{18}$")
    ax_ap.semilogx(kap_gvfs, kap_pr, "s--", color=c_teal, markerfacecolor="white", markeredgewidth=1.2, markersize=4.6, linewidth=1.1, zorder=3)

    # 2-fluid Allaire baseline (1e-6)
    ax_ap.semilogx([1e-6], [all_pf], "^", color=c_orange, markersize=6.0, zorder=4, label=r"2-fl Allaire ($10^{-6}$)")
    ax_ap.semilogx([1e-6], [all_pr], "^", color=c_orange, markerfacecolor="white", markeredgewidth=1.3, markersize=6.0, zorder=4)

    # Highlight sub-1% match at GVF_0 = 1e-3 (index 2 in ptg_sums)
    ax_ap.scatter([1e-3, 1e-3], [ptg_pf[2], ptg_pr[2]], s=110, facecolors="none", edgecolors=c_gold, linewidths=1.8, zorder=5)
    ax_ap.annotate(
        rf"Sub-1% match: {ptg_pf[2]:.2f} / {ptg_pr[2]:.2f} bar",
        xy=(1e-3, ptg_pr[2]),
        xytext=(2.0e-6, 3.6),
        fontsize=7.3,
        color="#7c2d12",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#fffbeb", ec=c_gold, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=c_gold, lw=1.0, connectionstyle="arc3,rad=0.14"),
        zorder=6,
    )
    # Direct subtle labels for reference lines
    ax_ap.text(1.9e-6, 22.8, r"Damianos $\mu\!\to\!\infty$ (20.91 / 10.52)", fontsize=6.5, color=c_slate)
    ax_ap.text(1.9e-6, 17.0, r"Sembian Exp (19.60 / 7.89)", fontsize=6.5, color=c_crimson)

    ax_ap.set_ylabel(r"$P_5,\; P_{18}$ [bar]", fontsize=9.2)
    ax_ap.set_ylim(0.0, 33.5)
    ax_ap.set_yticks([0, 5, 10, 15, 20, 25, 30])
    ax_ap.grid(True, which="major", alpha=0.25, linewidth=0.6)
    ax_ap.tick_params(labelbottom=False)
    ax_ap.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dee2e6", loc="upper right", fontsize=6.8, handlelength=1.7, borderpad=0.30, labelspacing=0.22)

    # Bottom sub-panel (Attenuation %)
    ax_aa.axhline(dam_inf["att_pct"], color=c_slate, linestyle=":", linewidth=1.2, zorder=1, label=rf"Damianos $\mu\!\to\!\infty$ ({dam_inf['att_pct']:.2f}%)")
    ax_aa.axhline(sem_m24["attenuation_pct"], color=c_crimson, linestyle="--", linewidth=1.1, alpha=0.85, zorder=1, label=rf"Sembian Exp ({sem_m24['attenuation_pct']:.1f}%)")

    ax_aa.semilogx(ptg_gvfs, ptg_att, "o-", color=c_navy, markersize=5.0, linewidth=1.6, zorder=4)
    ax_aa.semilogx(kap_gvfs, kap_att, "s--", color=c_teal, markersize=4.6, linewidth=1.4, zorder=3)
    ax_aa.semilogx([1e-6], [all_att], "^", color=c_orange, markersize=6.0, zorder=4)

    # Highlight sub-1% attenuation match at GVF_0 = 1e-3
    att_diff_pp = ptg_att[2] - dam_inf["att_pct"]
    ax_aa.scatter([1e-3], [ptg_att[2]], s=110, facecolors="none", edgecolors=c_gold, linewidths=1.8, zorder=5)
    ax_aa.annotate(
        rf"{ptg_att[2]:.2f}% ({att_diff_pp:+.2f} pp)",
        xy=(1e-3, ptg_att[2]),
        xytext=(3.0e-5, 76.0),
        fontsize=7.3,
        color="#7c2d12",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#fffbeb", ec=c_gold, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=c_gold, lw=1.0, connectionstyle="arc3,rad=-0.16"),
        zorder=6,
    )

    ax_aa.set_xlabel(r"Initial gas volume fraction $\mathrm{GVF}_0$", fontsize=9.5)
    ax_aa.set_ylabel(r"Attenuation $\Delta P / P_5$ [%]", fontsize=9.2)
    ax_aa.set_xlim(4.5e-7, 2.2e-2)
    ax_aa.set_ylim(24.0, 98.0)
    ax_aa.set_yticks([30, 50, 70, 90])
    ax_aa.xaxis.set_major_locator(LogLocator(base=10.0, numticks=5))
    ax_aa.xaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
    ax_aa.xaxis.set_minor_formatter(NullFormatter())
    ax_aa.grid(True, which="major", alpha=0.25, linewidth=0.6)
    ax_aa.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="#dee2e6", loc="upper left", fontsize=6.9, handlelength=1.7, borderpad=0.30, labelspacing=0.22)

    # ------------------------------------------------------------------
    # Panel (b): V1-B Time Evolution of Droplet Vapor Void Fraction V*_vap(t)
    # ------------------------------------------------------------------
    # Leave a slim top headroom inside outer[1] for the secondary tau-axis so all
    # three panel titles (a), (b), (c) sit on the exact same horizontal baseline.
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], height_ratios=[0.075, 0.925], hspace=0.0)
    ax_b = fig.add_subplot(gs_b[1])

    t_obl = ts_obl["t_us"]
    v_obl = ts_obl["V_star_vap"]
    t_sph = ts_sph["t_us"]
    v_sph = ts_sph["V_star_vap"]
    t_all = ts_all["t_us"]
    v_all = ts_all["V_star_vap"]

    t_star_us = float(v1b_obl["t_star_us"])
    v_obl_max = float(v1b_obl["V_star_vap_max"])
    v_sph_max = float(v1b_sph["V_star_vap_max"])
    amp_pct = 100.0 * (v_obl_max - v_sph_max) / v_sph_max

    # Cavitation tension-clamp onset (first step where p_min_drop_bar < 0.05 bar)
    onset_obl_idx = int(np.argmax(ts_obl["p_min_drop_bar"] < 0.05))
    onset_sph_idx = int(np.argmax(ts_sph["p_min_drop_bar"] < 0.05))
    t_onset_obl = float(t_obl[onset_obl_idx])
    t_onset_sph = float(t_sph[onset_sph_idx])

    ax_b.axvspan(t_onset_obl, t_onset_sph, color="#fde68a", alpha=0.35, zorder=1)
    ax_b.axvline(t_onset_obl, color=c_gold, linestyle=":", linewidth=1.0, zorder=2)
    ax_b.text(
        t_onset_obl - 0.14,
        0.118,
        "FREx tension\nclamp onset",
        rotation=90,
        ha="right",
        va="center",
        fontsize=7.3,
        color="#92400e",
    )

    ax_b.fill_between(t_obl, v_sph, v_obl, color=c_crimson, alpha=0.12, zorder=2)
    ax_b.plot(
        t_obl,
        v_obl,
        color=c_crimson,
        linewidth=2.0,
        marker="o",
        markevery=3,
        markersize=4.5,
        zorder=4,
        label=r"Oblate ($\mathrm{AR}=0.82$, 3-fl $pTg$)",
    )
    ax_b.plot(
        t_sph,
        v_sph,
        color=c_navy,
        linestyle="--",
        linewidth=1.8,
        marker="s",
        markevery=3,
        markersize=4.2,
        markerfacecolor="white",
        markeredgewidth=1.2,
        zorder=4,
        label=r"Sphere ($\mathrm{AR}=1.00$, 3-fl $pTg$)",
    )
    ax_b.plot(
        t_all,
        v_all,
        color=c_slate,
        linestyle=":",
        linewidth=1.3,
        zorder=3,
        label=r"Sphere (2-fl Allaire, $V^*_{\mathrm{vap}}=0$)",
    )

    # Amplification double-headed arrow at t_end and unobstructed callout below curves
    t_end = float(t_obl[-1])
    ax_b.annotate(
        "",
        xy=(t_end + 0.15, v_obl_max),
        xytext=(t_end + 0.15, v_sph_max),
        arrowprops=dict(arrowstyle="<->", color=c_crimson, lw=1.35),
        zorder=5,
    )
    ax_b.annotate(
        f"+{amp_pct:.1f}% vapor\n({v_obl_max:.4f} vs. {v_sph_max:.4f})",
        xy=(t_end + 0.15, 0.5 * (v_obl_max + v_sph_max)),
        xytext=(4.70, 0.056),
        fontsize=7.4,
        fontweight="bold",
        color=c_crimson,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.26", fc="#fff5f5", ec=c_crimson, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=c_crimson, lw=1.0, connectionstyle="arc3,rad=0.18"),
        zorder=6,
    )

    ax_b.set_xlabel(r"Physical time $t$ [$\mu$s]", fontsize=9.5)
    ax_b.set_ylabel(r"Droplet vapor void fraction $V^*_{\mathrm{vap}}(t)$", fontsize=9.5)
    ax_b.set_xlim(0.0, 6.55)
    ax_b.set_ylim(-0.008, 0.258)
    ax_b.grid(True, alpha=0.25, linewidth=0.6)
    ax_b.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dee2e6", loc="upper left", fontsize=7.2, borderpad=0.35, labelspacing=0.26)

    # Secondary top x-axis showing dimensionless breakup time tau = t / t*
    ax_bt = ax_b.secondary_xaxis("top", functions=(lambda x: x / t_star_us, lambda x: x * t_star_us))
    ax_bt.set_xlabel(r"Dimensionless time $\tau = t/t^*$", fontsize=8.3, labelpad=4)
    ax_bt.tick_params(labelsize=7.6)

    # ------------------------------------------------------------------
    # Panel (c): Interior vs. Exterior Baroclinic Peak (top) & p_min Clamping (bottom)
    # ------------------------------------------------------------------
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[2], height_ratios=[1.08, 1.0], hspace=0.11)
    ax_cb = fig.add_subplot(gs_c[0])
    ax_cp = fig.add_subplot(gs_c[1], sharex=ax_cb)

    c_cases = [
        ("Allaire\n(2-fl)", all_v1a),
        ("Kapila\n(2-fl)", kap_sums[1]),  # GVF_0 = 1e-3
        ("pTg\n(3-fl)", ptg_sums[2]),     # GVF_0 = 1e-3
        ("Allaire\n(Sph)", v1b_all),
        ("pTg\n(Sph)", v1b_sph),
        ("pTg\n(Obl)", v1b_obl),
    ]
    x_idx = np.arange(len(c_cases), dtype=float)
    labels_c = [c[0] for c in c_cases]
    baro_int = np.array([float(c[1]["baro_int_peak"]) for c in c_cases])
    baro_ext = np.array([float(c[1]["baro_ext_peak"]) for c in c_cases])
    p_mins = np.array([float(c[1]["p_min_drop_bar"]) for c in c_cases])

    w = 0.36
    ax_cb.bar(x_idx - w / 2, baro_int, width=w, color=c_navy, edgecolor="white", linewidth=0.5, label=r"Interior ($\alpha_l \geq 0.5$)", zorder=3)
    ax_cb.bar(x_idx + w / 2, baro_ext, width=w, color=c_orange, edgecolor="white", linewidth=0.5, label=r"Exterior ($0.01 \leq \alpha_l < 0.5$)", zorder=3)
    ax_cb.set_yscale("log")
    ax_cb.set_ylim(50.0, 9.5e7)
    ax_cb.set_yticks([1e2, 1e4, 1e6])
    ax_cb.axvline(2.5, color="#6c757d", linestyle="--", linewidth=1.0, zorder=2)
    ax_cb.text(1.0, 3.5e7, r"V1-A (2D, $\mathrm{m^2/s^2}$)", ha="center", va="center", fontsize=7.3, fontweight="bold", color=c_slate)
    ax_cb.text(4.0, 3.5e7, r"V1-B (Axi, $\mathrm{m^3/s^2}$)", ha="center", va="center", fontsize=7.3, fontweight="bold", color=c_slate)

    # Annotate interior baroclinic boost under 3-fl pTg
    v1a_boost = 100.0 * (baro_int[2] - baro_int[0]) / baro_int[0]
    v1b_boost = 100.0 * (baro_int[5] - baro_int[3]) / baro_int[3]
    ax_cb.annotate(f"+{v1a_boost:.0f}%", xy=(2 - w / 2, baro_int[2]), xytext=(2 - w / 2, baro_int[2] * 2.5), ha="center", fontsize=7.0, fontweight="bold", color=c_navy)
    ax_cb.annotate(f"+{v1b_boost:.0f}%", xy=(5 - w / 2, baro_int[5]), xytext=(5 - w / 2, baro_int[5] * 2.7), ha="center", fontsize=7.0, fontweight="bold", color=c_navy)

    ax_cb.set_ylabel(r"Peak $\int |\nabla\rho\times\nabla p|/\rho^2\,dV$", fontsize=8.8)
    ax_cb.grid(True, axis="y", which="major", alpha=0.25, linewidth=0.6)
    ax_cb.tick_params(labelbottom=False)
    # Place legend cleanly in the wide open upper-right region above V1-B bars
    ax_cb.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dee2e6", loc="upper right", bbox_to_anchor=(0.99, 0.84), fontsize=6.7, handlelength=1.2, borderpad=0.28, labelspacing=0.20)

    # Bottom sub-panel: Minimum droplet pressure clamping (symlog scale)
    ax_cp.axhspan(-1900.0, 0.0, color="#fee2e2", alpha=0.35, zorder=0)
    ax_cp.axhline(0.0, color="#212529", linewidth=1.1, zorder=2)
    ax_cp.axvline(2.5, color="#6c757d", linestyle="--", linewidth=1.0, zorder=2)

    bar_colors = [c_crimson if pm < 0.0 else c_teal for pm in p_mins]
    ax_cp.bar(x_idx, p_mins, width=0.54, color=bar_colors, edgecolor="#212529", linewidth=0.5, zorder=3)
    ax_cp.set_yscale("symlog", linthresh=1.0, linscale=0.55)
    ax_cp.set_ylim(-1900.0, 4.5)
    ax_cp.set_yticks([-500, -50, -5, 0, 1])
    ax_cp.set_yticklabels([r"$-500$", r"$-50$", r"$-5$", r"$0$", r"$+1$"])

    # Value labels on each bar
    for xi, pm in zip(x_idx, p_mins):
        if pm < -1.0:
            ax_cp.text(xi, pm * 1.38, f"{pm:.1f}", ha="center", va="top", fontsize=7.1, fontweight="bold", color=c_crimson)
        elif pm >= 0.01:
            ax_cp.text(xi, pm + 0.42, f"+{pm:.2f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#0f766e")
        else:
            ax_cp.text(xi, 0.42, r"$\approx 0$", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#0f766e")

    ax_cp.text(4.85, -180.0, "3-fl $pTg$:\n$p_{\\min} \\geq p_{\\mathrm{sat}}$", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#0f766e", bbox=dict(boxstyle="round,pad=0.22", fc="#f0fdfa", ec=c_teal, lw=0.8))
    ax_cp.text(1.45, -360.0, "Unphysical tension\n(2-fl Allaire)", ha="center", va="center", fontsize=6.9, color=c_crimson)

    ax_cp.set_ylabel(r"$p_{\min,\mathrm{drop}}$ [bar]", fontsize=9.2)
    ax_cp.set_xticks(x_idx)
    ax_cp.set_xticklabels(labels_c, fontsize=7.6)
    ax_cp.set_xlabel("Multiphase model & geometry", fontsize=9.5)
    ax_cp.grid(True, axis="y", which="major", alpha=0.25, linewidth=0.6)

    # Align all three main panel titles on a single crisp horizontal baseline
    for ax_ref, title_str in [
        (ax_ap, r"$\mathbf{(a)}$ V1-A Validation ($M_s = 2.4$, $D_0 = 22$ mm)"),
        (ax_b, r"$\mathbf{(b)}$ V1-B Vapor Growth ($M_s = 4.0$, $D_{\mathrm{eq}} = 4$ mm)"),
        (ax_cb, r"$\mathbf{(c)}$ Baroclinic Torque & Tension Clamping"),
    ]:
        pos = ax_ref.get_position()
        fig.text(
            0.5 * (pos.x0 + pos.x1),
            0.918,
            title_str,
            ha="center",
            va="bottom",
            fontsize=10.1,
            color="#111827",
        )

    svg_path = os.path.join(out_dir, "fig1_stage1_validation_fsu.svg")
    png_path = os.path.join(out_dir, "fig1_stage1_validation_fsu.png")
    fig.savefig(svg_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    return svg_path, png_path


def generate_fig2_stage1_contours_fsu(stage1_dir: str, out_dir: str) -> str:
    """
    Compose a high-DPI (300 dpi) two-row publication composite of verified FSU RCC
    step-15 pressure and vapor volume fraction contours:
      (a) V1-A: 2D cylindrical water column (Ms = 2.4, D0 = 22 mm, GVF_0 = 1e-3, 3-fl pTg)
      (b) V1-B: Axisymmetric oblate droplet (Ms = 4.0, D_eq = 4 mm, AR = 0.82, 3-fl pTg)
    """
    img_v1a_path = os.path.join(stage1_dir, "v1a_M24_ptg_gvf1e-3_step15.png")
    img_v1b_path = os.path.join(stage1_dir, "v1b_M40_oblate_ptg_step15.png")

    ts_v1a = _load_stage1_timeseries(stage1_dir, "v1a_M24_ptg_gvf1e-3")
    ts_v1b = _load_stage1_timeseries(stage1_dir, "v1b_M40_oblate_ptg")
    i15_a = int(np.where(ts_v1a["step"] == 15.0)[0][0])
    i15_b = int(np.where(ts_v1b["step"] == 15.0)[0][0])
    t15_a, tau15_a = float(ts_v1a["t_us"][i15_a]), float(ts_v1a["tau"][i15_a])
    t15_b, tau15_b = float(ts_v1b["t_us"][i15_b]), float(ts_v1b["tau"][i15_b])

    im_a = _clean_step15_snapshot(img_v1a_path)
    im_b = _clean_step15_snapshot(img_v1b_path)

    # Preserve exact native aspect ratio of the cleaned contour strips (1890 x 687)
    fig = plt.figure(figsize=(11.6, 8.95), facecolor="white")
    gs = gridspec.GridSpec(
        2, 1, figure=fig, hspace=0.22, left=0.025, right=0.985, top=0.925, bottom=0.02
    )

    row_specs = [
        (
            gs[0],
            im_a,
            rf"$\mathbf{{(a)}}$ V1-A: 2D Cylindrical Water Column ($M_s = 2.4$, $D_0 = 22$ mm, $\mathrm{{GVF}}_0 = 10^{{-3}}$, 3-fl $pTg$; $t = {t15_a:.1f}\ \mu\mathrm{{s}}$, $\tau = {tau15_a:.3f}$)",
        ),
        (
            gs[1],
            im_b,
            rf"$\mathbf{{(b)}}$ V1-B: Axisymmetric Oblate Droplet ($M_s = 4.0$, $D_{{\mathrm{{eq}}}} = 4$ mm, $\mathrm{{AR}} = 0.82$, 3-fl $pTg$; $t = {t15_b:.2f}\ \mu\mathrm{{s}}$, $\tau = {tau15_b:.3f}$)",
        ),
    ]

    for spec, im_arr, row_title in row_specs:
        ax = fig.add_subplot(spec)
        ax.imshow(im_arr, interpolation="none")
        ax.set_axis_off()
        # Main row title aligned left above the strip (clean uniform serif weight, bold panel tag)
        ax.text(
            0.005,
            1.085,
            row_title,
            transform=ax.transAxes,
            fontsize=10.3,
            ha="left",
            va="bottom",
            color="#111827",
        )
        # Clean column sub-headers centered directly over the left & right contour frames
        # Left frame center: (77+736)/2 / 1890 = 0.215; Right frame center: (1015+1674)/2 / 1890 = 0.711
        ax.text(
            0.215,
            1.015,
            r"Mixture Pressure $p$ [bar]",
            transform=ax.transAxes,
            fontsize=9.4,
            ha="center",
            va="bottom",
            color="#1f2937",
        )
        ax.text(
            0.711,
            1.015,
            r"Cavitation Vapor Volume Fraction $\alpha_{\mathrm{vap}}$",
            transform=ax.transAxes,
            fontsize=9.4,
            ha="center",
            va="bottom",
            color="#1f2937",
        )

    out_path = os.path.join(out_dir, "fig2_stage1_contours_fsu.png")
    fig.savefig(out_path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication figures for Paper 7 Typst manuscript.")
    parser.add_argument("--baselines-only", action="store_true", help="Generate only literature & analytical baseline figures.")
    parser.add_argument("--stage1-only", action="store_true", help="Generate only verified FSU RCC Stage I simulation figures.")
    parser.add_argument("--stage1-dir", default=os.path.join(REPO_ROOT, "results", "stage1"))
    parser.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "manuscript", "figures"))
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    configure_style()

    if not args.stage1_only:
        p1 = generate_fig1_stage1_baselines(args.out_dir)
        p2 = generate_fig2_khrt_coupling_model(args.out_dir)
        print(f"Generated: {p1}")
        print(f"Generated: {p2}")

    if not args.baselines_only:
        f1_svg, f1_png = generate_fig1_stage1_validation_fsu(args.stage1_dir, args.out_dir)
        f2_png = generate_fig2_stage1_contours_fsu(args.stage1_dir, args.out_dir)
        print(f"Generated: {f1_svg}")
        print(f"Generated: {f1_png}")
        print(f"Generated: {f2_png}")


if __name__ == "__main__":
    main()
