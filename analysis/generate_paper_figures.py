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


def _clean_step20_3panel(png_path: str) -> np.ndarray:
    """Trim internal matplotlib title row from a 2808x684 3-panel step-20 snapshot."""
    im = Image.open(png_path).convert("RGB")
    arr = np.asarray(im)
    # Top ~46 px contain the auto-generated matplotlib subplot titles; crop cleanly above axes top spine
    return arr[42:, :, :]


def generate_fig3_stage2_validation_and_ablation(
    stage2_dir: str, phase2_dir: str, out_dir: str
) -> Tuple[str, str]:
    """
    Generate verified Stage II validation & matched 2-fluid vs. 3-fluid pTg causal ablation:
      (a) V2-A clean-droplet benchmark (M_s = 1.47) vs. Meng & Colonius (2015, 2018)
      (b) Matched WENO3-M 2-fluid control vs. 3-fluid pTg core thinning & two-regime mass loss (M_s = 2.4)
      (c) Causal proof across 6 decades of GVF_0: flat 2-fluid control vs. 3-fluid pTg transition
    """
    c_navy = "#1d3557"
    c_crimson = "#c1121f"
    c_teal = "#2a9d8f"
    c_orange = "#e76f51"
    c_slate = "#495057"

    v2a_ts = _load_stage1_timeseries(stage2_dir, "v2a_M1.47_clean")
    ctrl_ts = _load_stage1_timeseries(phase2_dir, "p2a_ctrl2f_M24_gvf1e-4")
    ptg_ts = _load_stage1_timeseries(phase2_dir, "p2a_pilot_M24_gvf1e-4")

    gvfs_2f = np.array([1e-8, 1e-4, 1e-2])
    sums_2f = [_load_stage1_summary(phase2_dir, f"p2a_ctrl2f_M24_gvf{g}") for g in ("1e-8", "1e-4", "1e-2")]
    gvfs_3f = np.array([1e-8, 1e-5, 1e-4, 1e-3, 1e-2])
    sums_3f = [_load_stage1_summary(phase2_dir, f"p2a_pilot_M24_gvf{g}") for g in ("1e-8", "1e-5", "1e-4", "1e-3", "1e-2")]

    fig = plt.figure(figsize=(14.4, 4.75), facecolor="white")
    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.28, left=0.055, right=0.985, top=0.86, bottom=0.14)

    # ------------------------------------------------------------------
    # Panel (a): V2-A Stage II Clean Benchmark vs. Meng & Colonius (2015/2018)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0])
    tau_v = v2a_ts["tau"]
    ax_a.plot(tau_v, v2a_ts["x_cm_over_D0"], color=c_navy, linewidth=2.1, label=r"$x_{\mathrm{cm}}(\tau)/D_0$ (MFC V2-A)")
    ax_a.plot(tau_v, v2a_ts["Dx_over_D0"], color=c_teal, linewidth=1.9, linestyle="--", label=r"Axial extent $D_x(\tau)/D_0$")
    ax_a.plot(tau_v, v2a_ts["M_liq_frac"], color=c_orange, linewidth=1.9, linestyle="-.", label=r"Retained liquid $M_{\mathrm{liq}}/M_0$")

    # Meng & Colonius (2015, 2018) reference band at tau = 1.0: x_cm/D0 in [0.60, 0.65]
    ax_a.fill_between([0.92, 1.08], 0.60, 0.65, color=c_crimson, alpha=0.25, zorder=3)
    ax_a.errorbar([1.0], [0.625], yerr=[0.025], fmt="D", color=c_crimson, markersize=5.5, capsize=3.5, elinewidth=1.4, label="Meng & Colonius (2015/18)", zorder=5)
    # Mark exact V2-A value at tau = 1.0
    i_t1 = int(np.argmin(np.abs(tau_v - 1.0)))
    x_t1 = float(v2a_ts["x_cm_over_D0"][i_t1])
    ax_a.annotate(
        rf"$x_{{\mathrm{{cm}}}}(\tau{{=}}1)/D_0 = {x_t1:.3f}$" "\n(ref: $0.60$–$0.65$)",
        xy=(1.0, x_t1),
        xytext=(0.14, 1.30),
        fontsize=7.6,
        fontweight="bold",
        color=c_navy,
        bbox=dict(boxstyle="round,pad=0.28", fc="#f8f9fa", ec=c_navy, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=c_navy, lw=1.0, connectionstyle="arc3,rad=0.14"),
    )
    ax_a.annotate(
        r"Min $D_x/D_0 = 0.502$" "\n" r"($\tau = 0.70$)",
        xy=(0.70, 0.502),
        xytext=(0.78, 0.14),
        fontsize=7.3,
        color="#0f766e",
        bbox=dict(boxstyle="round,pad=0.22", fc="#f0fdfa", ec=c_teal, lw=0.75),
        arrowprops=dict(arrowstyle="->", color=c_teal, lw=0.9),
    )

    ax_a.set_xlabel(r"Dimensionless breakup time $\tau = t/t^*$")
    ax_a.set_ylabel(r"Normalized kinematics & mass fraction")
    ax_a.set_xlim(0.0, 1.52)
    ax_a.set_ylim(0.0, 1.85)
    ax_a.grid(True, alpha=0.25, linewidth=0.6)
    ax_a.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dee2e6", loc="upper left", fontsize=7.2)
    ax_a.set_title(r"$\mathbf{(a)}$ V2-A Clean Benchmark ($M_s = 1.47$)", fontsize=10.0, pad=8)

    # ------------------------------------------------------------------
    # Panel (b): Matched 2-Fluid Control vs. 3-Fluid pTg (M_s = 2.4, GVF = 1e-4)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[1])
    ax_b.plot(ctrl_ts["tau"], ctrl_ts["delta_core_over_D0"], color=c_slate, linewidth=1.8, linestyle="--", label=r"2-fl Control: $\delta_{\mathrm{core}}/D_0$")
    ax_b.plot(ptg_ts["tau"], ptg_ts["delta_core_over_D0"], color=c_navy, linewidth=2.2, label=r"3-fl $pTg$: $\delta_{\mathrm{core}}/D_0$")
    ax_b.plot(ctrl_ts["tau"], ctrl_ts["M_liq_frac"], color=c_orange, linewidth=1.8, linestyle="--", label=r"2-fl Control: $M_{\mathrm{liq}}/M_0$")
    ax_b.plot(ptg_ts["tau"], ptg_ts["M_liq_frac"], color=c_crimson, linewidth=2.2, label=r"3-fl $pTg$: $M_{\mathrm{liq}}/M_0$")

    # Highlight two-regime physics zones
    ax_b.axvspan(1.0, 1.80, color="#fff3cd", alpha=0.35, zorder=0)
    ax_b.axvspan(1.80, 2.50, color="#fee2e2", alpha=0.30, zorder=0)
    ax_b.text(1.40, 2.08, "Vapor-cushion\nbuffer", ha="center", va="top", fontsize=7.1, fontweight="bold", color="#92400e")
    ax_b.text(2.15, 2.08, "Wake flash\nvaporization", ha="center", va="top", fontsize=7.1, fontweight="bold", color=c_crimson, bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.78))

    ax_b.annotate(
        r"Core softening: $-13.4\%$" "\n" r"($0.510$ vs. $0.589$ at $\tau=0.71$)",
        xy=(0.71, 0.510),
        xytext=(0.12, 0.14),
        fontsize=7.2,
        fontweight="bold",
        color=c_navy,
        bbox=dict(boxstyle="round,pad=0.24", fc="#eff6ff", ec=c_navy, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=c_navy, lw=0.95),
    )

    ax_b.set_xlabel(r"Dimensionless breakup time $\tau = t/t^*$")
    ax_b.set_ylabel(r"$\delta_{\mathrm{core}}/D_0$  and  $M_{\mathrm{liq}}/M_0$")
    ax_b.set_xlim(0.0, 2.52)
    ax_b.set_ylim(0.0, 2.16)
    ax_b.grid(True, alpha=0.25, linewidth=0.6)
    ax_b.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dee2e6", loc="upper left", fontsize=7.0)
    ax_b.set_title(r"$\mathbf{(b)}$ Matched 2-fl vs. 3-fl $pTg$ ($M_s = 2.4$)", fontsize=10.0, pad=8)

    # ------------------------------------------------------------------
    # Panel (c): Causal Proof Across 6 Decades of GVF_0
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[2])
    x_2f = np.array([float(s["x_cm_final_over_D0"]) for s in sums_2f])
    x_3f = np.array([float(s["x_cm_final_over_D0"]) for s in sums_3f])
    dy_2f = np.array([float(s["Dy_max_over_D0"]) for s in sums_2f])
    dy_3f = np.array([float(s["Dy_max_over_D0"]) for s in sums_3f])

    ax_c.semilogx(gvfs_2f, x_2f, "s--", color=c_slate, markersize=6.0, linewidth=1.7, label=r"2-fl Control: $x_{\mathrm{cm}}(\tau{=}2.5)/D_0$")
    ax_c.semilogx(gvfs_3f, x_3f, "o-", color=c_navy, markersize=6.5, linewidth=2.2, label=r"3-fl $pTg$: $x_{\mathrm{cm}}(\tau{=}2.5)/D_0$")
    ax_c.semilogx(gvfs_2f, dy_2f, "^:", color=c_orange, markersize=5.8, linewidth=1.6, label=r"2-fl Control: $D_{y,\max}/D_0$")
    ax_c.semilogx(gvfs_3f, dy_3f, "D-", color=c_teal, markersize=5.8, linewidth=2.0, label=r"3-fl $pTg$: $D_{y,\max}/D_0$")

    ax_c.annotate(
        r"$+42.6\%$ jump at" "\n" r"$\mathrm{GVF}_0 = 10^{-2}$" "\n" r"(2-fl: $0.0\%$)",
        xy=(1e-2, x_3f[-1]),
        xytext=(2.0e-4, 4.35),
        fontsize=7.3,
        fontweight="bold",
        color=c_navy,
        bbox=dict(boxstyle="round,pad=0.25", fc="#eff6ff", ec=c_navy, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=c_navy, lw=1.0, connectionstyle="arc3,rad=-0.15"),
    )
    ax_c.text(1.5e-7, 5.72, r"Spray envelope $+23$–$36\%$ wider under $pTg$", fontsize=7.1, fontweight="bold", color="#0f766e")

    ax_c.set_xlabel(r"Initial gas volume fraction $\mathrm{GVF}_0$")
    ax_c.set_ylabel(r"Normalized displacement & radial spread")
    ax_c.set_xlim(5e-9, 2.5e-2)
    ax_c.set_ylim(3.4, 6.15)
    ax_c.grid(True, which="major", alpha=0.25, linewidth=0.6)
    ax_c.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dee2e6", loc="lower left", fontsize=6.9)
    ax_c.set_title(r"$\mathbf{(c)}$ Causal $\mathrm{GVF}_0$ Ablation (WENO3-M)", fontsize=10.0, pad=8)

    svg_path = os.path.join(out_dir, "fig3_stage2_validation_and_ablation.svg")
    png_path = os.path.join(out_dir, "fig3_stage2_validation_and_ablation.png")
    fig.savefig(svg_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    return svg_path, png_path


def generate_fig4_coupled_sweepa_mach_gvf(phase2_dir: str, out_dir: str) -> Tuple[str, str]:
    """
    Generate Sweep A coupled (M_s, GVF_0) scaling figure across M_s = 2.4 and M_s = 3.5:
      (a) Peak interior baroclinic vorticity vs. GVF_0 (+31.4% at M=2.4, +36.9% at M=3.5, 3.3x Mach jump)
      (b) Core softening delta_core_min/D0 vs. GVF_0 & cavitation pressure cushioning at M_s = 3.5
      (c) Stage II convective vs. wake-vaporization competition (M_s = 2.4 vs. M_s = 3.5 trajectories)
    """
    c_navy = "#1d3557"
    c_crimson = "#c1121f"
    c_teal = "#2a9d8f"
    c_orange = "#e76f51"
    c_slate = "#495057"

    gvfs_24 = np.array([1e-8, 1e-5, 1e-4, 1e-3, 1e-2])
    s_24 = [_load_stage1_summary(phase2_dir, f"p2a_pilot_M24_gvf{g}") for g in ("1e-8", "1e-5", "1e-4", "1e-3", "1e-2")]
    gvfs_35 = np.array([1e-8, 1e-4, 1e-3, 1e-2])
    s_35 = [_load_stage1_summary(phase2_dir, f"p2a_pilot_M35_gvf{g}") for g in ("1e-8", "1e-4", "1e-3", "1e-2")]
    gvfs_2f = np.array([1e-8, 1e-4, 1e-2])
    s_2f = [_load_stage1_summary(phase2_dir, f"p2a_ctrl2f_M24_gvf{g}") for g in ("1e-8", "1e-4", "1e-2")]

    ts_24_lo = _load_stage1_timeseries(phase2_dir, "p2a_pilot_M24_gvf1e-8")
    ts_24_hi = _load_stage1_timeseries(phase2_dir, "p2a_pilot_M24_gvf1e-2")
    ts_35_lo = _load_stage1_timeseries(phase2_dir, "p2a_pilot_M35_gvf1e-8")
    ts_35_hi = _load_stage1_timeseries(phase2_dir, "p2a_pilot_M35_gvf1e-2")

    fig = plt.figure(figsize=(14.4, 4.75), facecolor="white")
    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.30, left=0.055, right=0.955, top=0.86, bottom=0.14)

    # Panel (a): Peak interior baroclinic vorticity
    ax_a = fig.add_subplot(gs[0])
    b_24 = np.array([float(s["baro_int_peak"]) for s in s_24])
    b_35 = np.array([float(s["baro_int_peak"]) for s in s_35])
    b_2f = np.array([float(s["baro_int_peak"]) for s in s_2f])

    ax_a.semilogx(gvfs_35, b_35, "o-", color=c_crimson, markersize=6.5, linewidth=2.2, label=r"$M_s = 3.5$ (3-fl $pTg$)")
    ax_a.semilogx(gvfs_24, b_24, "s-", color=c_navy, markersize=6.0, linewidth=2.2, label=r"$M_s = 2.4$ (3-fl $pTg$)")
    ax_a.semilogx(gvfs_2f, b_2f, "^--", color=c_slate, markersize=5.5, linewidth=1.6, label=r"$M_s = 2.4$ (2-fl Control, flat)")

    ax_a.annotate(
        r"$+36.9\%$ surge" "\n" r"($23.5 \to 32.1$)",
        xy=(1e-2, b_35[-1]),
        xytext=(4e-5, 31.8),
        fontsize=7.3,
        fontweight="bold",
        color=c_crimson,
        bbox=dict(boxstyle="round,pad=0.22", fc="#fff5f5", ec=c_crimson, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=c_crimson, lw=0.95),
    )
    ax_a.annotate(
        r"$+31.4\%$ ($7.3 \to 9.6$)",
        xy=(1e-2, b_24[-1]),
        xytext=(1.2e-5, 4.2),
        fontsize=7.3,
        fontweight="bold",
        color=c_navy,
        bbox=dict(boxstyle="round,pad=0.22", fc="#eff6ff", ec=c_navy, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=c_navy, lw=0.95),
    )

    ax_a.set_xlabel(r"Initial gas volume fraction $\mathrm{GVF}_0$")
    ax_a.set_ylabel(r"Peak interior baroclinic torque [$\mathrm{m^3/s^2}$]")
    ax_a.set_xlim(5e-9, 2.5e-2)
    ax_a.set_ylim(2.0, 37.5)
    ax_a.grid(True, which="major", alpha=0.25, linewidth=0.6)
    ax_a.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dee2e6", loc="center left", fontsize=7.2)
    ax_a.set_title(r"$\mathbf{(a)}$ Interior Baroclinic Torque Scaling", fontsize=10.0, pad=8)

    # Panel (b): Core softening & cavitation pressure cushioning
    ax_b = fig.add_subplot(gs[1])
    dc_24 = np.array([float(s["delta_core_min_over_D0"]) for s in s_24])
    dc_35 = np.array([float(s["delta_core_min_over_D0"]) for s in s_35])
    dc_2f = np.array([float(s["delta_core_min_over_D0"]) for s in s_2f])

    ax_b.semilogx(gvfs_2f, dc_2f, "^--", color=c_slate, markersize=5.8, linewidth=1.7, label=r"2-fl Control ($M_s=2.4$, stiff)")
    ax_b.semilogx(gvfs_24, dc_24, "s-", color=c_navy, markersize=6.0, linewidth=2.2, label=r"3-fl $pTg$ ($M_s=2.4$)")
    ax_b.semilogx(gvfs_35, dc_35, "o-", color=c_crimson, markersize=6.0, linewidth=2.0, label=r"3-fl $pTg$ ($M_s=3.5$)")

    ax_b.set_xlabel(r"Initial gas volume fraction $\mathrm{GVF}_0$")
    ax_b.set_ylabel(r"Minimum centerline core thickness $\delta_{\mathrm{core,min}}/D_0$")
    ax_b.set_xlim(5e-9, 2.5e-2)
    ax_b.set_ylim(0.435, 0.545)
    ax_b.grid(True, which="major", alpha=0.25, linewidth=0.6)

    # Twin axis showing M=3.5 cavitation pressure cushioning p_min_drop_bar
    ax_bp = ax_b.twinx()
    pmin_35 = np.array([float(s["p_min_drop_bar"]) for s in s_35])
    ax_bp.semilogx(gvfs_35, pmin_35, "D:", color=c_teal, markersize=5.5, linewidth=1.7, label=r"$M_s=3.5$ $p_{\min,\mathrm{drop}}$ [bar]")
    ax_bp.set_ylabel(r"$M_s=3.5$ $p_{\min,\mathrm{drop}}$ [bar]", color="#0f766e")
    ax_bp.tick_params(axis="y", colors="#0f766e")
    ax_bp.set_ylim(-0.02, 0.27)

    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_bp.get_legend_handles_labels()
    ax_b.legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#dee2e6", loc="center left", bbox_to_anchor=(0.01, 0.56), fontsize=6.7)
    ax_b.set_title(r"$\mathbf{(b)}$ Core Softening & Tension Cushioning", fontsize=10.0, pad=8)

    # Panel (c): Convective acceleration vs. wake vaporization (M=2.4 vs. M=3.5)
    ax_c = fig.add_subplot(gs[2])
    ax_c.plot(ts_35_lo["tau"], ts_35_lo["x_cm_over_D0"], color=c_crimson, linewidth=2.1, label=r"$M_s=3.5$, $\mathrm{GVF}_0=10^{-8}$ ($x_{\mathrm{cm}}$)")
    ax_c.plot(ts_35_hi["tau"], ts_35_hi["x_cm_over_D0"], color=c_orange, linewidth=1.9, linestyle="--", label=r"$M_s=3.5$, $\mathrm{GVF}_0=10^{-2}$ ($x_{\mathrm{cm}}$)")
    ax_c.plot(ts_24_lo["tau"], ts_24_lo["x_cm_over_D0"], color=c_navy, linewidth=2.1, label=r"$M_s=2.4$, $\mathrm{GVF}_0=10^{-8}$ ($x_{\mathrm{cm}}$)")
    ax_c.plot(ts_24_hi["tau"], ts_24_hi["x_cm_over_D0"], color=c_teal, linewidth=2.1, linestyle="-.", label=r"$M_s=2.4$, $\mathrm{GVF}_0=10^{-2}$ ($x_{\mathrm{cm}}$)")

    ax_c.set_xlabel(r"Dimensionless breakup time $\tau = t/t^*$")
    ax_c.set_ylabel(r"Center-of-mass drift $x_{\mathrm{cm}}(\tau)/D_0$")
    ax_c.set_xlim(0.0, 2.52)
    ax_c.set_ylim(0.0, 7.6)
    ax_c.grid(True, alpha=0.25, linewidth=0.6)

    ax_c.text(
        0.08,
        6.95,
        r"$M_s=3.5$: $t^* = 35.5\ \mu$s, $M_{\mathrm{liq}} \approx 0.45$–$0.48$"
        "\n"
        r"$M_s=2.4$: $t^* = 66.3\ \mu$s, $M_{\mathrm{liq}} \approx 0.11$–$0.19$",
        fontsize=7.0,
        color="#1f2937",
        va="top",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f8f9fa", ec="#adb5bd", lw=0.75),
    )
    ax_c.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dee2e6", loc="upper left", bbox_to_anchor=(0.0, 0.78), fontsize=6.8)
    ax_c.set_title(r"$\mathbf{(c)}$ Mach-Dependent Stage II Kinematics", fontsize=10.0, pad=8)

    svg_path = os.path.join(out_dir, "fig4_coupled_sweepa_mach_gvf.svg")
    png_path = os.path.join(out_dir, "fig4_coupled_sweepa_mach_gvf.png")
    fig.savefig(svg_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    return svg_path, png_path


def generate_fig5_coupled_sweepc_aspect_ratio(phase2_dir: str, out_dir: str) -> Tuple[str, str]:
    """
    Generate Sweep C non-spherical aspect-ratio coupling figure (M_s = 2.4, GVF_0 = 1e-4):
      (a) Centerline max liquid alpha_l,axis(tau) showing direct core piercing at AR = 0.85 (tau=1.71) & AR = 1.20 (tau=2.29)
      (b) Non-monotonic extremum at AR = 1.00: x_cm(tau=2.5)/D0 and peak internal pressure p_max (57.2 bar at AR=0.85!)
      (c) Anti-correlated retained liquid M_liq vs. wake vapor volume V*_vap across AR
    """
    c_navy = "#1d3557"
    c_crimson = "#c1121f"
    c_teal = "#2a9d8f"
    c_orange = "#e76f51"
    c_purple = "#6a4c93"

    ar_strs = ["0.75", "0.85", "1.00", "1.20"]
    ars = np.array([0.75, 0.85, 1.00, 1.20])
    ar_colors = [c_teal, c_crimson, c_navy, c_purple]
    ar_labels = [r"$\mathrm{AR}=0.75$ (Oblate)", r"$\mathrm{AR}=0.85$ (Oblate)", r"$\mathrm{AR}=1.00$ (Sphere)", r"$\mathrm{AR}=1.20$ (Prolate)"]

    ts_list = [_load_stage1_timeseries(phase2_dir, f"p2c_pilot_ar{a}_gvf1e-4") for a in ar_strs]
    sum_list = [_load_stage1_summary(phase2_dir, f"p2c_pilot_ar{a}_gvf1e-4") for a in ar_strs]

    fig = plt.figure(figsize=(14.4, 4.75), facecolor="white")
    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.32, left=0.055, right=0.955, top=0.86, bottom=0.14)

    # Panel (a): Axisymmetric core piercing via centerline max liquid volume fraction
    ax_a = fig.add_subplot(gs[0])
    for ts, col, lab in zip(ts_list, ar_colors, ar_labels):
        ax_a.plot(ts["tau"], ts["a1_axis_max"], color=col, linewidth=2.1, label=lab)

    ax_a.axhline(0.5, color="#6c757d", linestyle=":", linewidth=1.2, label=r"Piercing threshold ($\alpha_{l,\mathrm{axis}} < 0.5$)")
    ax_a.plot([1.714], [0.473], "o", color=c_crimson, markersize=7.0, zorder=5)
    ax_a.plot([2.286], [0.411], "s", color=c_purple, markersize=6.5, zorder=5)

    ax_a.annotate(
        r"$\mathrm{AR}=0.85$:" "\n" r"$\tau_{\mathrm{pierce}} = 1.71$",
        xy=(1.714, 0.473),
        xytext=(0.75, 0.28),
        fontsize=7.5,
        fontweight="bold",
        color=c_crimson,
        bbox=dict(boxstyle="round,pad=0.22", fc="#fff5f5", ec=c_crimson, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=c_crimson, lw=1.0),
    )
    ax_a.annotate(
        r"$\mathrm{AR}=1.20$:" "\n" r"$\tau_{\mathrm{pierce}} = 2.29$",
        xy=(2.286, 0.411),
        xytext=(1.78, 0.64),
        fontsize=7.4,
        fontweight="bold",
        color=c_purple,
        bbox=dict(boxstyle="round,pad=0.22", fc="#f5f3ff", ec=c_purple, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=c_purple, lw=1.0),
    )

    ax_a.set_xlabel(r"Dimensionless breakup time $\tau = t/t^*$")
    ax_a.set_ylabel(r"Centerline peak liquid fraction $\max_x \alpha_l(x, 0)$")
    ax_a.set_xlim(0.0, 2.52)
    ax_a.set_ylim(-0.04, 1.08)
    ax_a.grid(True, alpha=0.25, linewidth=0.6)
    ax_a.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dee2e6", loc="lower left", fontsize=6.8)
    ax_a.set_title(r"$\mathbf{(a)}$ Aspect-Ratio Core Piercing Dynamics", fontsize=10.0, pad=8)

    # Panel (b): Non-monotonic axial displacement & internal acoustic pressure focusing
    ax_b = fig.add_subplot(gs[1])
    x_cm_ar = np.array([float(s["x_cm_final_over_D0"]) for s in sum_list])
    pmax_ar = np.array([float(s["p_max_drop_bar"]) for s in sum_list])

    l_x = ax_b.plot(ars, x_cm_ar, "o-", color=c_navy, markersize=7.0, linewidth=2.2, label=r"$x_{\mathrm{cm}}(\tau{=}2.5)/D_0$")
    ax_b.set_xlabel(r"Initial aspect ratio $\mathrm{AR} = a_x / b_r$")
    ax_b.set_ylabel(r"Final center-of-mass drift $x_{\mathrm{cm}}/D_0$", color=c_navy)
    ax_b.tick_params(axis="y", colors=c_navy)
    ax_b.set_xlim(0.70, 1.25)
    ax_b.set_ylim(2.8, 7.9)
    ax_b.axvline(1.0, color="#adb5bd", linestyle="--", linewidth=1.0)
    ax_b.grid(True, alpha=0.25, linewidth=0.6)

    ax_bp = ax_b.twinx()
    l_p = ax_bp.plot(ars, pmax_ar, "D--", color=c_crimson, markersize=6.5, linewidth=2.0, label=r"Peak internal $p_{\max,\mathrm{drop}}$ [bar]")
    ax_bp.set_ylabel(r"Peak droplet pressure $p_{\max,\mathrm{drop}}$ [bar]", color=c_crimson)
    ax_bp.tick_params(axis="y", colors=c_crimson)
    ax_bp.set_ylim(10.0, 68.0)

    ax_bp.annotate(
        r"Oblate caustic peak:" "\n" r"$p_{\max} = 57.2$ bar ($+52.5\%$)",
        xy=(0.85, 57.2),
        xytext=(0.94, 59.0),
        fontsize=7.2,
        fontweight="bold",
        color=c_crimson,
        bbox=dict(boxstyle="round,pad=0.22", fc="#fff5f5", ec=c_crimson, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=c_crimson, lw=0.95),
    )

    lines_b = l_x + l_p
    ax_b.legend(lines_b, [l.get_label() for l in lines_b], frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dee2e6", loc="lower right", fontsize=7.0)
    ax_b.set_title(r"$\mathbf{(b)}$ Impulse Minimum & Caustic Focusing", fontsize=10.0, pad=8)

    # Panel (c): Anti-correlated liquid retention vs. wake vaporization
    ax_c = fig.add_subplot(gs[2])
    m_ar = np.array([float(s["M_liq_final_frac"]) for s in sum_list])
    v_ar = np.array([float(s["V_star_vap_max"]) for s in sum_list])

    l_m = ax_c.plot(ars, m_ar, "s-", color=c_teal, markersize=7.0, linewidth=2.2, label=r"Retained liquid $M_{\mathrm{liq}}(\tau{=}2.5)/M_0$")
    ax_c.set_xlabel(r"Initial aspect ratio $\mathrm{AR} = a_x / b_r$")
    ax_c.set_ylabel(r"Retained liquid fraction $M_{\mathrm{liq}}/M_0$", color="#0f766e")
    ax_c.tick_params(axis="y", colors="#0f766e")
    ax_c.set_xlim(0.70, 1.25)
    ax_c.set_ylim(0.0, 0.54)
    ax_c.axvline(1.0, color="#adb5bd", linestyle="--", linewidth=1.0)
    ax_c.grid(True, alpha=0.25, linewidth=0.6)

    ax_cv = ax_c.twinx()
    l_v = ax_cv.plot(ars, v_ar, "^--", color=c_orange, markersize=6.8, linewidth=2.1, label=r"Peak wake vapor $V^*_{\mathrm{vap,max}}$")
    ax_cv.set_ylabel(r"Peak normalized vapor volume $V^*_{\mathrm{vap,max}}$", color="#c2410c")
    ax_cv.tick_params(axis="y", colors="#c2410c")
    ax_cv.set_ylim(4.0, 23.0)

    ax_c.annotate(
        r"Sphere ($\mathrm{AR}=1$):" "\n" r"min $M_{\mathrm{liq}}=0.11$" "\n" r"max $V^*_{\mathrm{vap}}=19.1$",
        xy=(1.00, 0.110),
        xytext=(0.94, 0.015),
        ha="center",
        fontsize=7.1,
        fontweight="bold",
        color="#1f2937",
        bbox=dict(boxstyle="round,pad=0.22", fc="#f8f9fa", ec="#6c757d", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#495057", lw=0.95),
    )

    lines_c = l_m + l_v
    ax_c.legend(lines_c, [l.get_label() for l in lines_c], frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dee2e6", loc="upper right", fontsize=6.9)
    ax_c.set_title(r"$\mathbf{(c)}$ Fragment Retention vs. Vaporization", fontsize=10.0, pad=8)

    svg_path = os.path.join(out_dir, "fig5_coupled_sweepc_aspect_ratio.svg")
    png_path = os.path.join(out_dir, "fig5_coupled_sweepc_aspect_ratio.png")
    fig.savefig(svg_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    return svg_path, png_path


def generate_fig6_coupled_wake_contours_fsu(phase2_dir: str, out_dir: str) -> str:
    """
    Compose a high-DPI 3-row x 3-column publication contour composite at step 20 (tau = 1.43):
      (a) Spherical M_s = 2.4, GVF_0 = 1e-2 (high-GVF threshold transition)
      (b) Oblate    M_s = 2.4, GVF_0 = 1e-4, AR = 0.85 (approaching axisymmetric core piercing at tau=1.71)
      (c) High-Mach M_s = 3.5, GVF_0 = 1e-2 (strong bow shock, p_max = 48 bar, dense vapor wake)
    """
    specs = [
        (
            "p2a_pilot_M24_gvf1e-2",
            r"$\mathbf{(a)}$ Spherical High-$\mathrm{GVF}_0$ ($M_s = 2.4$, $\mathrm{AR} = 1.00$, $\mathrm{GVF}_0 = 10^{-2}$, $\tau = 1.43$)",
        ),
        (
            "p2c_pilot_ar0.85_gvf1e-4",
            r"$\mathbf{(b)}$ Oblate Acoustic-Focusing Piercing ($M_s = 2.4$, $\mathrm{AR} = 0.85$, $\mathrm{GVF}_0 = 10^{-4}$, $\tau = 1.43 \to \tau_{\mathrm{pierce}} = 1.71$)",
        ),
        (
            "p2a_pilot_M35_gvf1e-2",
            r"$\mathbf{(c)}$ High-Mach Coupled Breakup ($M_s = 3.5$, $\mathrm{AR} = 1.00$, $\mathrm{GVF}_0 = 10^{-2}$, $\tau = 1.43$)",
        ),
    ]

    imgs = [_clean_step20_3panel(os.path.join(phase2_dir, f"{name}_step20.png")) for name, _ in specs]

    fig = plt.figure(figsize=(13.2, 10.6), facecolor="white")
    gs = gridspec.GridSpec(3, 1, figure=fig, hspace=0.22, left=0.02, right=0.985, top=0.935, bottom=0.015)

    for idx, ((_, title_str), im_arr) in enumerate(zip(specs, imgs)):
        ax = fig.add_subplot(gs[idx])
        ax.imshow(im_arr, interpolation="none")
        ax.set_axis_off()
        ax.text(0.004, 1.075, title_str, transform=ax.transAxes, fontsize=10.2, ha="left", va="bottom", color="#111827")
        if idx == 0:
            for xc, col_hdr in [
                (0.155, r"Mixture Pressure $p$ [bar]"),
                (0.490, r"Liquid Volume Fraction $\alpha_l$"),
                (0.825, r"Vapor Volume Fraction $\alpha_v$"),
            ]:
                ax.text(xc, 1.008, col_hdr, transform=ax.transAxes, fontsize=9.2, fontweight="bold", ha="center", va="bottom", color="#1f2937")

    out_path = os.path.join(out_dir, "fig6_coupled_wake_contours_fsu.png")
    fig.savefig(out_path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out_path


def generate_fig7_coupled_sweepb_finite_rate(phase2_dir: str, out_dir: str) -> Tuple[str, str]:
    """
    Generate Sweep B finite-rate relaxation kinetics figure (M_s = 2.4, GVF_0 = 1e-4, tau_ac = 1.305 us):
      (a) Non-monotonic acoustic-resonant extremum at Pi_rel ~ 0.77 (p_max global min 26.5 bar, V*_vap global peak 20.14 -> -84% quenching at Pi_rel = 77)
      (b) Time histories of V*_vap(tau) across Pi_rel = 0, 0.077, 0.77, 7.7, 77 showing quenching of diffuse interfacial evaporation
      (c) Smooth bridge of Stage II kinematics (x_cm/D_0, delta_core_min/D_0, baro_int) from instantaneous pTg (Pi_rel=0) toward frozen 2-fluid limit
    """
    c_navy = "#1d3557"
    c_crimson = "#c1121f"
    c_teal = "#2a9d8f"
    c_orange = "#e76f51"
    c_purple = "#6a4c93"
    c_slate = "#495057"

    tau_ac = 2.0e-3 / 1532.0  # 1.305e-6 s for Pelanti water at D0 = 2 mm
    s_inst = _load_stage1_summary(phase2_dir, "p2a_pilot_M24_gvf1e-4")
    s_ctrl = _load_stage1_summary(phase2_dir, "p2a_ctrl2f_M24_gvf1e-4")
    taug_strs = ["1e-7", "1e-6", "1e-5", "1e-4"]
    taug_vals = np.array([1e-7, 1e-6, 1e-5, 1e-4])
    pi_vals = taug_vals / tau_ac  # [0.0766, 0.766, 7.66, 76.6]
    s_b = [_load_stage1_summary(phase2_dir, f"p2b_M24_taug{t}") for t in taug_strs]

    ts_inst = _load_stage1_timeseries(phase2_dir, "p2a_pilot_M24_gvf1e-4")
    ts_b = [_load_stage1_timeseries(phase2_dir, f"p2b_M24_taug{t}") for t in taug_strs]

    fig = plt.figure(figsize=(14.4, 4.75), facecolor="white")
    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.33, left=0.055, right=0.955, top=0.86, bottom=0.14)

    # ------------------------------------------------------------------
    # Panel (a): Non-monotonic acoustic resonance at Pi_rel ~ 0.77
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0])
    # Place instantaneous limit (Pi=0) at left edge x=0.015 on log axis with clear tick label
    x_plot = np.concatenate(([0.015], pi_vals))
    pmax_all = np.array([float(s_inst["p_max_drop_bar"])] + [float(s["p_max_drop_bar"]) for s in s_b])
    vvap_all = np.array([float(s_inst["V_star_vap_max"])] + [float(s["V_star_vap_max"]) for s in s_b])

    ax_a.axvspan(0.35, 1.8, color="#fff3cd", alpha=0.45, zorder=0)
    l_p = ax_a.semilogx(x_plot, pmax_all, "o-", color=c_crimson, markersize=6.5, linewidth=2.2, label=r"Peak internal $p_{\max,\mathrm{drop}}$ [bar]")
    ax_a.set_xlabel(r"Relaxation timescale ratio $\Pi_{\mathrm{rel}} = \tau_g / \tau_{\mathrm{ac}}$")
    ax_a.set_ylabel(r"Peak droplet pressure $p_{\max,\mathrm{drop}}$ [bar]", color=c_crimson)
    ax_a.tick_params(axis="y", colors=c_crimson)
    ax_a.set_xlim(0.01, 140.0)
    ax_a.set_ylim(21.0, 42.5)
    ax_a.set_xticks([0.015, 0.1, 1.0, 10.0, 100.0])
    ax_a.set_xticklabels([r"$0$ (inst)", r"$10^{-1}$", r"$10^{0}$", r"$10^{1}$", r"$10^{2}$"])
    ax_a.grid(True, which="major", alpha=0.25, linewidth=0.6)

    ax_av = ax_a.twinx()
    l_v = ax_av.semilogx(x_plot, vvap_all, "s--", color=c_navy, markersize=6.2, linewidth=2.1, label=r"Peak vapor volume $V^*_{\mathrm{vap,max}}$")
    ax_av.set_ylabel(r"Peak normalized vapor volume $V^*_{\mathrm{vap,max}}$", color=c_navy)
    ax_av.tick_params(axis="y", colors=c_navy)
    ax_av.set_ylim(0.0, 24.5)

    ax_a.annotate(
        r"Acoustic resonance" "\n" r"($\Pi_{\mathrm{rel}} = 0.77$):" "\n" r"$p_{\max} = 26.5$ bar ($-29\%$)",
        xy=(pi_vals[1], pmax_all[2]),
        xytext=(0.014, 23.0),
        fontsize=6.9,
        fontweight="bold",
        color=c_crimson,
        bbox=dict(boxstyle="round,pad=0.22", fc="#fff5f5", ec=c_crimson, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=c_crimson, lw=0.95),
    )
    ax_av.annotate(
        r"$-84\%$ vapor" "\nquenching",
        xy=(pi_vals[3], vvap_all[4]),
        xytext=(3.0, 2.2),
        fontsize=7.0,
        fontweight="bold",
        color=c_navy,
        bbox=dict(boxstyle="round,pad=0.20", fc="#eff6ff", ec=c_navy, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=c_navy, lw=0.95),
    )

    ax_a.set_xticks([0.015, 0.1, 1.0, 10.0, 100.0])
    ax_a.set_xticklabels([r"$0$ (inst)", r"$10^{-1}$", r"$10^{0}$", r"$10^{1}$", r"$10^{2}$"])
    lines_a = l_p + l_v
    ax_a.legend(lines_a, [l.get_label() for l in lines_a], frameon=True, facecolor="white", framealpha=0.93, edgecolor="#dee2e6", loc="upper right", fontsize=6.7)
    ax_a.set_title(r"$\mathbf{(a)}$ Non-Monotonic Acoustic Resonance", fontsize=10.0, pad=8)

    # ------------------------------------------------------------------
    # Panel (b): Temporal Vapor Evolution V*_vap(tau) Across Pi_rel
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[1])
    b_styles = [
        (ts_inst, c_slate, "--", 1.9, r"$\Pi_{\mathrm{rel}} = 0$ (instantaneous)"),
        (ts_b[0], c_teal, "-", 1.8, r"$\Pi_{\mathrm{rel}} = 0.077$ ($\tau_g = 10^{-7}$ s)"),
        (ts_b[1], c_crimson, "-", 2.3, r"$\Pi_{\mathrm{rel}} = 0.77$ ($\tau_g = 10^{-6}$ s, peak)"),
        (ts_b[2], c_orange, "-", 2.0, r"$\Pi_{\mathrm{rel}} = 7.7$ ($\tau_g = 10^{-5}$ s)"),
        (ts_b[3], c_navy, "-", 2.2, r"$\Pi_{\mathrm{rel}} = 77$ ($\tau_g = 10^{-4}$ s, quenched)"),
    ]
    for ts_i, col, ls, lw, lab in b_styles:
        ax_b.plot(ts_i["tau"], ts_i["V_star_vap"], color=col, linestyle=ls, linewidth=lw, label=lab)

    ax_b.set_xlabel(r"Dimensionless breakup time $\tau = t/t^*$")
    ax_b.set_ylabel(r"Normalized vapor volume $V^*_{\mathrm{vap}}(\tau)$")
    ax_b.set_xlim(0.0, 2.52)
    ax_b.set_ylim(-0.4, 22.0)
    ax_b.grid(True, alpha=0.25, linewidth=0.6)
    ax_b.legend(frameon=True, facecolor="white", framealpha=0.93, edgecolor="#dee2e6", loc="upper left", fontsize=6.8)
    ax_b.set_title(r"$\mathbf{(b)}$ Kinetic Quenching of Wake Vaporization", fontsize=10.0, pad=8)

    # ------------------------------------------------------------------
    # Panel (c): Stage II Kinematics & Baroclinic Torque vs. Pi_rel
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[2])
    xcm_all = np.array([float(s_inst["x_cm_final_over_D0"])] + [float(s["x_cm_final_over_D0"]) for s in s_b])
    baro_all = np.array([float(s_inst["baro_int_peak"])] + [float(s["baro_int_peak"]) for s in s_b])

    ax_c.axvspan(0.35, 1.8, color="#fff3cd", alpha=0.45, zorder=0)
    l_x = ax_c.semilogx(x_plot, xcm_all, "o-", color=c_navy, markersize=6.4, linewidth=2.1, label=r"3-fl $pTg$: $x_{\mathrm{cm}}(\tau{=}2.5)/D_0$")
    ax_c.axhline(float(s_ctrl["x_cm_final_over_D0"]), color=c_slate, linestyle=":", linewidth=1.5, label=r"Frozen 2-fl limit ($x_{\mathrm{cm}}=4.95$)")
    ax_c.set_xlabel(r"Relaxation timescale ratio $\Pi_{\mathrm{rel}} = \tau_g / \tau_{\mathrm{ac}}$")
    ax_c.set_ylabel(r"Final center-of-mass drift $x_{\mathrm{cm}}/D_0$", color=c_navy)
    ax_c.tick_params(axis="y", colors=c_navy)
    ax_c.set_xlim(0.01, 140.0)
    ax_c.set_ylim(3.55, 5.25)
    ax_c.set_xticks([0.015, 0.1, 1.0, 10.0, 100.0])
    ax_c.set_xticklabels([r"$0$ (inst)", r"$10^{-1}$", r"$10^{0}$", r"$10^{1}$", r"$10^{2}$"])
    ax_c.grid(True, which="major", alpha=0.25, linewidth=0.6)

    ax_cb = ax_c.twinx()
    l_b = ax_cb.semilogx(x_plot, baro_all, "D--", color=c_purple, markersize=6.0, linewidth=2.0, label=r"Peak $\Omega_{\mathrm{baro,int}}$ [$\mathrm{m^3/s^2}$]")
    ax_cb.set_ylabel(r"Peak interior baroclinic torque [$\mathrm{m^3/s^2}$]", color=c_purple)
    ax_cb.tick_params(axis="y", colors=c_purple)
    ax_cb.set_ylim(6.4, 9.6)

    ax_cb.annotate(
        r"Min $\Omega_{\mathrm{baro,int}} = 7.22$" "\n" r"($-15.3\%$ at $\Pi_{\mathrm{rel}} = 0.77$)",
        xy=(pi_vals[1], baro_all[2]),
        xytext=(3.2, 8.25),
        fontsize=6.9,
        fontweight="bold",
        color=c_purple,
        bbox=dict(boxstyle="round,pad=0.20", fc="#f5f3ff", ec=c_purple, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=c_purple, lw=0.95),
    )

    ax_c.set_xticks([0.015, 0.1, 1.0, 10.0, 100.0])
    ax_c.set_xticklabels([r"$0$ (inst)", r"$10^{-1}$", r"$10^{0}$", r"$10^{1}$", r"$10^{2}$"])
    h1, lb1 = ax_c.get_legend_handles_labels()
    h2, lb2 = ax_cb.get_legend_handles_labels()
    ax_c.legend(h1 + h2, lb1 + lb2, frameon=True, facecolor="white", framealpha=0.93, edgecolor="#dee2e6", loc="upper left", bbox_to_anchor=(0.01, 0.88), fontsize=6.6)
    ax_c.set_title(r"$\mathbf{(c)}$ Stage II Drift & Baroclinic Bridge", fontsize=10.0, pad=8)

    svg_path = os.path.join(out_dir, "fig7_coupled_sweepb_finite_rate.svg")
    png_path = os.path.join(out_dir, "fig7_coupled_sweepb_finite_rate.png")
    fig.savefig(svg_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    return svg_path, png_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication figures for Paper 7 Typst manuscript.")
    parser.add_argument("--baselines-only", action="store_true", help="Generate only literature & analytical baseline figures.")
    parser.add_argument("--stage1-only", action="store_true", help="Generate only verified FSU RCC Stage I simulation figures.")
    parser.add_argument("--stage1-dir", default=os.path.join(REPO_ROOT, "results", "stage1"))
    parser.add_argument("--stage2-dir", default=os.path.join(REPO_ROOT, "results", "stage2"))
    parser.add_argument("--phase2-dir", default=os.path.join(REPO_ROOT, "results", "phase2_pilot"))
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

        if os.path.isdir(args.stage2_dir) and os.path.isdir(args.phase2_dir):
            f3_svg, f3_png = generate_fig3_stage2_validation_and_ablation(args.stage2_dir, args.phase2_dir, args.out_dir)
            f4_svg, f4_png = generate_fig4_coupled_sweepa_mach_gvf(args.phase2_dir, args.out_dir)
            f5_svg, f5_png = generate_fig5_coupled_sweepc_aspect_ratio(args.phase2_dir, args.out_dir)
            f6_png = generate_fig6_coupled_wake_contours_fsu(args.phase2_dir, args.out_dir)
            f7_svg, f7_png = generate_fig7_coupled_sweepb_finite_rate(args.phase2_dir, args.out_dir)
            for p in (f3_svg, f3_png, f4_svg, f4_png, f5_svg, f5_png, f6_png, f7_svg, f7_png):
                print(f"Generated: {p}")


if __name__ == "__main__":
    main()
