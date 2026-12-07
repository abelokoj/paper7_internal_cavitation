#!/usr/bin/env python3
"""
Publication-Grade Vector & 600-DPI Figure Generator for Paper 7 (IJMF / Typst).

Built strictly on `analysis/pub_style.py` (`plot_publication_gmi` house standard):
  - Computer Modern typography (`cmr10` + `mathtext.fontset="cm"`)
  - 600 dpi PNG + vector PDF + vector SVG written via `savefig_all`
  - Inward ticks on all four sides, zero axis padding with explicit limits
  - Dedicated grid helpers (`grid_y`, `log_grid`, `style_heatmap`) & `PALETTE`/`FILL_PALETTE`
  - Physical journal column width (`DOUBLE_COL = 7.0 in`) so 9 pt text prints at true ~8.5-9 pt

Usage:
  python analysis/generate_paper_figures.py
  python analysis/generate_paper_figures.py --baselines-only
  python analysis/generate_paper_figures.py --fsu-only
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from typing import Dict, List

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
from pub_style import (  # noqa: E402
    DOUBLE_COL,
    FILL_PALETTE,
    PALETTE,
    apply_style,
    cm_both,
    cm_x,
    cm_y,
    grid_off,
    grid_y,
    log_grid,
    savefig_all,
    style_heatmap,
    subcaption,
    tight_limits,
)
from stage1_diagnostics import DAMIANOS_2026_TABLE2_GVF1E3, SEMBIAN_2016_EXP, VALERAS_2026_TABLE1  # noqa: E402
from stage2_breakup_metrics import effective_atwood_number, young_2026_khrt_penetration  # noqa: E402


def configure_style() -> None:
    apply_style()


# ---------------------------------------------------------------------------
# Data Helpers (Strict Read-Only From Verified FSU RCC Archives)
# ---------------------------------------------------------------------------

def _load_summary(data_dir: str, run_name: str) -> Dict[str, object]:
    path = os.path.join(data_dir, f"{run_name}_summary.json")
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_timeseries(data_dir: str, run_name: str) -> Dict[str, np.ndarray]:
    path = os.path.join(data_dir, f"{run_name}_timeseries.csv")
    cols: Dict[str, List[float]] = {}
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            for k, v in row.items():
                cols.setdefault(k, []).append(float(v))
    return {k: np.asarray(v, dtype=float) for k, v in cols.items()}


def _clean_step15_snapshot(img_path: str) -> np.ndarray:
    arr = np.array(Image.open(img_path).convert("RGBA"))
    arr[:39, 75:782, :3] = 255
    arr[:39, 1026:1718, :3] = 255
    return arr[33:, :, :]


def _clean_step20_3panel(png_path: str) -> np.ndarray:
    im = Image.open(png_path).convert("RGB")
    arr = np.array(im, copy=True)
    # Remove old subplot title descenders (rows <= 39) while preserving
    # the top "1.0" colorbar tick label starting at row 40.
    arr[:40, :, :] = 255
    return arr[38:, :, :]


def _setup_twin_right(ax_left, ax_right):
    """Prevent left-axis right ticks from colliding with twinx ticks."""
    ax_left.tick_params(axis="y", which="both", right=False)
    ax_right.tick_params(axis="y", which="both", left=False, right=True, direction="in")
    ax_right.tick_params(axis="x", which="both", bottom=False, top=False)
    grid_off(ax_right)


# ---------------------------------------------------------------------------
# Literature & Analytical Baseline Figures (Sections 3 & 4 intro)
# ---------------------------------------------------------------------------

def generate_fig1_stage1_baselines(out_dir: str) -> List[str]:
    fig = plt.figure(figsize=(DOUBLE_COL, 5.15), facecolor="white")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.34)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, :])

    # Panel (a): Damianos (2026) Table 2 non-monotonic attenuation vs. mu
    finite_rows = [r for r in DAMIANOS_2026_TABLE2_GVF1E3 if math.isfinite(r["mu"])]
    inf_row = [r for r in DAMIANOS_2026_TABLE2_GVF1E3 if not math.isfinite(r["mu"])][0]
    mus = np.array([r["mu"] for r in finite_rows])
    atts = np.array([r["att_pct"] for r in finite_rows])

    ax0.semilogx(mus, atts, "o-", color=PALETTE[0], ms=4.2, mfc="white", mew=1.0,
                 label=r"Damianos (2026), $\mathrm{GVF}_0=10^{-3}$")
    ax0.axhline(SEMBIAN_2016_EXP["M2.4"]["attenuation_pct"], color=PALETTE[1], ls="--",
                label=r"Sembian (2016) exp. ($59.7\%$)")
    ax0.axhline(inf_row["att_pct"], color=PALETTE[3], ls=":",
                label=r"Equilibrium $\mu\to\infty$ ($49.7\%$)")
    ax0.set_xlim(mus.min() * 0.7, mus.max() * 1.4)
    ax0.set_ylim(30.0, 68.0)
    log_grid(ax0)
    cm_y(ax0)  # x is log, y is linear
    ax0.set_xlabel(r"Relaxation rate $\mu$")
    ax0.set_ylabel(r"Attenuation $(P_5 - P_{18})/P_5$ [%]")
    ax0.legend(loc="lower right", fontsize=6.6)
    subcaption(ax0, "(a) Stage I non-monotonic attenuation", fontsize=9.5)

    # Panel (b): Valeras (2026) Table 1 internal gas growth V*(M_s)
    ms_vals = np.array([r["M"] for r in VALERAS_2026_TABLE1])
    vu_vals = np.array([r["Vu_star"] * 1e4 for r in VALERAS_2026_TABLE1])
    vd_vals = np.array([r["Vd_star"] * 1e4 for r in VALERAS_2026_TABLE1])

    ax1.plot(ms_vals, vu_vals, "s-", color=PALETTE[0], ms=4.2, mfc="white", mew=1.0,
             label="Undistorted raindrop")
    ax1.plot(ms_vals, vd_vals, "o--", color=PALETTE[1], ms=4.2,
             label="KH-perturbed surface")
    tight_limits(ax1, ms_vals)
    ax1.set_ylim(0.0, max(vd_vals.max(), vu_vals.max()) * 1.15)
    cm_both(ax1)
    ax1.set_xlabel(r"Incident shock Mach number $M_s$")
    ax1.set_ylabel(r"Peak gas fraction $V^* \times 10^{4}$")
    ax1.legend(loc="upper left", fontsize=6.8)
    subcaption(ax1, r"(b) Stage I gas growth ($D_{\mathrm{eq}}=8\;\mathrm{mm}$)", fontsize=9.5)

    # Panel (c): Biasiori-Poulanges & El-Rabii (2021) analytical k=2 caustic cusp
    m_grid = np.linspace(1.2, 5.0, 120)
    c_w = WATER_DAMIANOS_2026.sound_speed(101325.0, WATER_DAMIANOS_2026.rho_ref)
    x_cusps = []
    for m in m_grid:
        sh = rankine_hugoniot(float(m), p1=101325.0, rho1=1.204, gamma=1.4)
        xc, _ = caustic_cusp_prediction(1.0, sh.Us, c_w, k=2)
        x_cusps.append(xc)
    x_cusps_arr = np.asarray(x_cusps)

    ax2.plot(m_grid, x_cusps_arr, color=PALETTE[0], label=r"$x_{\mathrm{cusp}}/a = n/(3n-1)$")
    ax2.axvline(1.7, color=PALETTE[1], ls="--", label=r"Hetero. inception threshold ($M_s \approx 1.7$)")
    ax2.axvline(2.4, color=PALETTE[2], ls=":", label=r"Primary baseline ($M_s = 2.4$)")
    tight_limits(ax2, m_grid, x_cusps_arr, pad_y=0.08)
    cm_both(ax2)
    ax2.set_xlabel(r"Incident shock Mach number $M_s$")
    ax2.set_ylabel(r"Normalized $k=2$ caustic cusp $x_{\mathrm{cusp}}/a$")
    ax2.legend(loc="upper right", fontsize=7.0)
    subcaption(ax2, "(c) Analytical order-2 caustic focusing locus", fontsize=9.5)

    return savefig_all(fig, "fig1_stage1_literature_baselines", outdir=out_dir, close=True)


def generate_fig2_khrt_coupling_model(out_dir: str) -> List[str]:
    fig, (ax0, ax1) = plt.subplots(
        1, 2, figsize=(DOUBLE_COL, 2.95), gridspec_kw={"wspace": 0.30}, facecolor="white"
    )

    D0 = 2.0e-3
    sh = rankine_hugoniot(2.4, p1=101325.0, rho1=1.204, gamma=1.4)
    rho_l = 1000.0
    t_star = (D0 / sh.u2) * math.sqrt(rho_l / sh.rho2)
    tau = np.linspace(0.0, 1.4, 300)
    t = tau * t_star

    C_D = 1.0 + 1.5 * (tau ** 0.8)
    a_clean = (0.75 * C_D * sh.rho2 * (sh.u2 ** 2)) / (rho_l * D0)
    v_pg = 0.5 * sh.u2 * np.ones_like(tau)
    delta_over_d = 0.22 + 0.78 * np.exp(-1.55 * tau)

    # Panel (a): Clean KHRT envelope
    A_clean = effective_atwood_number(rho_l, sh.rho2, internal_void_frac=0.0)
    _, _, h_low = young_2026_khrt_penetration(t, a_clean, v_pg, A_clean, alpha_b=0.02)
    _, _, h_mid = young_2026_khrt_penetration(t, a_clean, v_pg, A_clean, alpha_b=0.05)
    _, _, h_hi = young_2026_khrt_penetration(t, a_clean, v_pg, A_clean, alpha_b=0.08)

    ax0.axvspan(0.6, 1.1, color=FILL_PALETTE[2], alpha=0.35, lw=0,
                label=r"Young (2026) piercing ($\tau \approx 0.6$ to $1.1$)")
    ax0.fill_between(tau, h_low / D0, h_hi / D0, color=FILL_PALETTE[0], alpha=0.45, lw=0,
                     label=r"KHRT band ($\alpha_b \in [0.02, 0.08]$)")
    ax0.plot(tau, h_mid / D0, color=PALETTE[0], label=r"Clean KHRT ($\alpha_b = 0.05$)")
    ax0.plot(tau, delta_over_d, "--", color=PALETTE[1], label=r"Flattened core $\delta(\tau)/d_0$")
    tight_limits(ax0, tau)
    ax0.set_ylim(0.0, 1.15)
    cm_both(ax0)
    ax0.set_xlabel(r"Dimensionless breakup time $\tau = t/t^*$")
    ax0.set_ylabel(r"Normalized length $h_b/d_0,\; \delta/d_0$")
    ax0.legend(loc="upper left", fontsize=6.4)
    subcaption(ax0, "(a) Clean multimodal KHRT baseline", fontsize=9.5)

    # Panel (b): Cavitation inertia-reduction hypothesis
    void_fracs = [0.0, 0.10, 0.25, 0.40]
    cols = [PALETTE[0], PALETTE[1], PALETTE[2], PALETTE[4]]
    lss = ["-", "-.", ":", "-"]
    for vf, col, ls in zip(void_fracs, cols, lss):
        a_eff = a_clean / max(0.1, 1.0 - vf)
        A_eff = effective_atwood_number(rho_l, sh.rho2, internal_void_frac=vf)
        _, _, h_c = young_2026_khrt_penetration(t, a_eff, v_pg, A_eff, alpha_b=0.05)
        ax1.plot(tau, h_c / D0, color=col, ls=ls,
                 label=rf"$\bar{{\alpha}}_{{v,\mathrm{{I}}}} = {vf:.2f}$ ($A_{{\mathrm{{eff}}}}={A_eff:.3f}$)")
    ax1.plot(tau, delta_over_d, "k--", label=r"Core thickness $\delta(\tau)/d_0$")
    tight_limits(ax1, tau)
    ax1.set_ylim(0.0, 1.15)
    cm_both(ax1)
    ax1.set_xlabel(r"Dimensionless breakup time $\tau = t/t^*$")
    ax1.set_ylabel(r"Predicted penetration $h_{b,\mathrm{KHRT}}/d_0$")
    ax1.legend(loc="upper left", fontsize=6.4)
    subcaption(ax1, "(b) Internal-void inertia-reduction hypothesis", fontsize=9.5)

    return savefig_all(fig, "fig2_stage2_khrt_cavitation_scaling", outdir=out_dir, close=True)


# ---------------------------------------------------------------------------
# Verified FSU RCC Figures (Figs 1-7)
# ---------------------------------------------------------------------------

def generate_fig1_stage1_validation_fsu(stage1_dir: str, out_dir: str) -> List[str]:
    """
    2-row DOUBLE_COL Stage I validation figure (12 FSU RCC runs):
      Top-left  (a): V1-A stacked P5/P18 pressures + attenuation % vs. GVF_0
      Top-right (b): V1-B vapor volume fraction V*_vap(t) (Oblate AR=0.82 vs. Sphere)
      Bottom    (c): Side-by-side interior/exterior baroclinic peaks + p_min clamping
    """
    ptg_gvfs = np.array([1e-6, 1e-4, 1e-3, 1e-2])
    ptg_sums = [_load_summary(stage1_dir, f"v1a_M24_ptg_gvf{g}") for g in ("1e-6", "1e-4", "1e-3", "1e-2")]
    kap_gvfs = np.array([1e-4, 1e-3, 1e-2])
    kap_sums = [_load_summary(stage1_dir, f"v1a_M24_kap_gvf{g}") for g in ("1e-4", "1e-3", "1e-2")]

    all_v1a = _load_summary(stage1_dir, "v1a_M24_gvf1e-6")
    v1b_all = _load_summary(stage1_dir, "v1b_M40_sphere")
    v1b_sph = _load_summary(stage1_dir, "v1b_M40_sphere_ptg")
    v1b_obl = _load_summary(stage1_dir, "v1b_M40_oblate_ptg")

    ts_sph = _load_timeseries(stage1_dir, "v1b_M40_sphere_ptg")
    ts_obl = _load_timeseries(stage1_dir, "v1b_M40_oblate_ptg")
    ts_all = _load_timeseries(stage1_dir, "v1b_M40_sphere")

    dam_inf = [r for r in DAMIANOS_2026_TABLE2_GVF1E3 if not math.isfinite(r["mu"])][0]
    sem_m24 = SEMBIAN_2016_EXP["M2.4"]

    fig = plt.figure(figsize=(DOUBLE_COL, 6.45), facecolor="white")
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.22, 1.0], hspace=0.34)
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.08, 1.0], wspace=0.30)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.32)

    # ---- Panel (a): V1-A stacked P5/P18 & Attenuation % ----
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=top_gs[0], height_ratios=[1.05, 1.0], hspace=0.10)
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

    ax_ap.axhline(dam_inf["P5_bar"], color=PALETTE[3], ls=":", lw=0.9, zorder=1)
    ax_ap.axhline(dam_inf["P18_bar"], color=PALETTE[3], ls=":", lw=0.9, zorder=1)
    ax_ap.axhline(sem_m24["P_front_5mm_bar"], color=PALETTE[1], ls="--", lw=0.85, zorder=1)
    ax_ap.axhline(sem_m24["P_rear_18mm_bar"], color=PALETTE[1], ls="--", lw=0.85, zorder=1)

    ax_ap.semilogx(ptg_gvfs, ptg_pf, "o-", color=PALETTE[0], ms=3.8, label=r"3-fl $pTg$: $P_5$ / $P_{18}$", zorder=4)
    ax_ap.semilogx(ptg_gvfs, ptg_pr, "o--", color=PALETTE[0], ms=3.8, mfc="white", mew=1.0, zorder=4)
    ax_ap.semilogx(kap_gvfs, kap_pf, "s-", color=PALETTE[2], ms=3.6, label=r"2-fl Kapila", zorder=3)
    ax_ap.semilogx(kap_gvfs, kap_pr, "s--", color=PALETTE[2], ms=3.6, mfc="white", mew=1.0, zorder=3)
    ax_ap.semilogx([1e-6], [all_pf], "^", color=PALETTE[5], ms=4.5, label=r"2-fl Allaire", zorder=4)
    ax_ap.semilogx([1e-6], [all_pr], "^", color=PALETTE[5], ms=4.5, mfc="white", mew=1.0, zorder=4)
    ax_ap.scatter([1e-3, 1e-3], [ptg_pf[2], ptg_pr[2]], s=65, facecolors="none", edgecolors=PALETTE[6], lw=1.3, zorder=5)
    ax_ap.annotate(
        rf"$20.87 / 10.56$ bar",
        xy=(1e-3, ptg_pr[2]),
        xytext=(2.2e-6, 2.2),
        fontsize=6.5,
        color=PALETTE[6],
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PALETTE[6], lw=0.6),
        arrowprops=dict(arrowstyle="->", color=PALETTE[6], lw=0.8),
        zorder=6,
    )
    ax_ap.set_ylim(0.0, 32.0)
    ax_ap.set_yticks([0, 10, 20, 30])
    log_grid(ax_ap)
    cm_y(ax_ap)
    ax_ap.tick_params(labelbottom=False)
    ax_ap.set_ylabel(r"$P_5, P_{18}$ [bar]", fontsize=8.5)
    ax_ap.legend(loc="upper right", fontsize=5.9, handlelength=1.4, borderpad=0.25, labelspacing=0.18)
    subcaption(ax_ap, r"(a) V1-A validation ($M_s=2.4$, $D_0=22\;\mathrm{mm}$)", fontsize=9.2)

    ax_aa.axhline(dam_inf["att_pct"], color=PALETTE[3], ls=":", lw=1.0,
                  label=rf"Damianos $\mu\to\infty$ ($49.7\%$)")
    ax_aa.axhline(sem_m24["attenuation_pct"], color=PALETTE[1], ls="--", lw=0.95,
                  label=rf"Sembian exp. ($59.7\%$)")
    ax_aa.semilogx(ptg_gvfs, ptg_att, "o-", color=PALETTE[0], ms=3.8, zorder=4)
    ax_aa.semilogx(kap_gvfs, kap_att, "s--", color=PALETTE[2], ms=3.6, zorder=3)
    ax_aa.semilogx([1e-6], [all_att], "^", color=PALETTE[5], ms=4.5, zorder=4)
    ax_aa.scatter([1e-3], [ptg_att[2]], s=65, facecolors="none", edgecolors=PALETTE[6], lw=1.3, zorder=5)
    att_diff_pp = ptg_att[2] - dam_inf["att_pct"]
    ax_aa.annotate(
        rf"${ptg_att[2]:.2f}\%$ (${att_diff_pp:+.2f}$ pp)",
        xy=(1e-3, ptg_att[2]),
        xytext=(9.0e-5, 72.0),
        fontsize=6.5,
        color=PALETTE[6],
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PALETTE[6], lw=0.6),
        arrowprops=dict(arrowstyle="->", color=PALETTE[6], lw=0.8),
        zorder=6,
    )
    ax_aa.set_xlim(4.5e-7, 2.2e-2)
    ax_aa.set_ylim(24.0, 98.0)
    ax_aa.set_yticks([30, 50, 70, 90])
    ax_aa.xaxis.set_major_locator(LogLocator(base=10.0, numticks=5))
    ax_aa.xaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
    ax_aa.xaxis.set_minor_formatter(NullFormatter())
    log_grid(ax_aa)
    cm_y(ax_aa)
    ax_aa.set_xlabel(r"Initial gas volume fraction $\mathrm{GVF}_0$", fontsize=8.5)
    ax_aa.set_ylabel(r"Attenuation [%]", fontsize=8.5)
    ax_aa.legend(loc="upper left", fontsize=5.9, handlelength=1.4, borderpad=0.25, labelspacing=0.18)

    # ---- Panel (b): V1-B Vapor Growth ----
    ax_b = fig.add_subplot(top_gs[1])
    t_obl, v_obl = ts_obl["t_us"], ts_obl["V_star_vap"]
    t_sph, v_sph = ts_sph["t_us"], ts_sph["V_star_vap"]
    t_all, v_all = ts_all["t_us"], ts_all["V_star_vap"]
    v_obl_max = float(v1b_obl["V_star_vap_max"])
    v_sph_max = float(v1b_sph["V_star_vap_max"])
    amp_pct = 100.0 * (v_obl_max - v_sph_max) / v_sph_max

    onset_obl = float(t_obl[int(np.argmax(ts_obl["p_min_drop_bar"] < 0.05))])
    onset_sph = float(t_sph[int(np.argmax(ts_sph["p_min_drop_bar"] < 0.05))])

    ax_b.axvspan(onset_obl, onset_sph, color=FILL_PALETTE[2], alpha=0.40, lw=0, zorder=1)
    ax_b.axvline(onset_obl, color=PALETTE[6], ls=":", lw=0.9, zorder=2)
    ax_b.fill_between(t_obl, v_sph, v_obl, color=FILL_PALETTE[0], alpha=0.32, lw=0, zorder=2)

    ax_b.plot(t_obl, v_obl, "o-", color=PALETTE[1], markevery=3, ms=3.8, label=r"Oblate ($\mathrm{AR}=0.82$, 3-fl $pTg$)")
    ax_b.plot(t_sph, v_sph, "s--", color=PALETTE[0], markevery=3, ms=3.6, mfc="white", mew=1.0, label=r"Sphere ($\mathrm{AR}=1.00$, 3-fl $pTg$)")
    ax_b.plot(t_all, v_all, ":", color=PALETTE[3], label=r"Sphere (2-fl Allaire, $V^*_{\mathrm{vap}}=0$)")

    t_end = float(t_obl[-1])
    ax_b.annotate("", xy=(t_end + 0.14, v_obl_max), xytext=(t_end + 0.14, v_sph_max),
                  arrowprops=dict(arrowstyle="<->", color=PALETTE[1], lw=1.0))
    ax_b.annotate(
        rf"$+{amp_pct:.1f}\%$ vapor" "\n" rf"(${v_obl_max:.4f}$ vs. ${v_sph_max:.4f}$)",
        xy=(t_end + 0.14, 0.5 * (v_obl_max + v_sph_max)),
        xytext=(4.35, 0.036),
        ha="center",
        fontsize=6.6,
        color=PALETTE[1],
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=PALETTE[1], lw=0.65),
        arrowprops=dict(arrowstyle="->", color=PALETTE[1], lw=0.85, connectionstyle="arc3,rad=0.16"),
    )
    ax_b.text(onset_obl - 0.12, 0.115, "FREx onset", rotation=90, ha="right", va="center", fontsize=6.6, color=PALETTE[6])
    ax_b.set_xlim(0.0, 6.55)
    ax_b.set_ylim(-0.006, 0.255)
    cm_both(ax_b)
    ax_b.set_xlabel(r"Physical time $t$ [$\mu\mathrm{s}$]", fontsize=8.5)
    ax_b.set_ylabel(r"Vapor void fraction $V^*_{\mathrm{vap}}(t)$", fontsize=8.5)
    ax_b.legend(loc="upper left", fontsize=6.2, borderpad=0.25)
    subcaption(ax_b, r"(b) V1-B vapor growth ($M_s=4.0$, $D_{\mathrm{eq}}=4\;\mathrm{mm}$)", fontsize=9.2)

    # ---- Panel (c-left): Baroclinic Torque Peaks ----
    ax_cb = fig.add_subplot(bot_gs[0])
    c_cases = [
        ("Allaire\n(2-fl)", all_v1a),
        ("Kapila\n(2-fl)", kap_sums[1]),
        (r"$pTg$" "\n(3-fl)", ptg_sums[2]),
        ("Allaire\n(Sph)", v1b_all),
        (r"$pTg$" "\n(Sph)", v1b_sph),
        (r"$pTg$" "\n(Obl)", v1b_obl),
    ]
    x_idx = np.arange(len(c_cases), dtype=float)
    labels_c = [c[0] for c in c_cases]
    baro_int = np.array([float(c[1]["baro_int_peak"]) for c in c_cases])
    baro_ext = np.array([float(c[1]["baro_ext_peak"]) for c in c_cases])
    p_mins = np.array([float(c[1]["p_min_drop_bar"]) for c in c_cases])

    w = 0.36
    ax_cb.bar(x_idx - w / 2, baro_int, width=w, color=PALETTE[0], edgecolor="white", lw=0.4, label=r"Interior ($\alpha_l \geq 0.5$)")
    ax_cb.bar(x_idx + w / 2, baro_ext, width=w, color=PALETTE[1], edgecolor="white", lw=0.4, label=r"Exterior ($0.01 \leq \alpha_l < 0.5$)")
    ax_cb.set_yscale("log")
    ax_cb.set_xlim(-0.55, len(c_cases) - 0.45)
    ax_cb.set_ylim(50.0, 9.0e7)
    ax_cb.set_yticks([1e2, 1e4, 1e6])
    ax_cb.axvline(2.5, color=PALETTE[10], ls="--", lw=0.8)
    ax_cb.text(1.0, 3.0e7, r"V1-A ($\mathrm{m^2/s^2}$)", ha="center", va="center", fontsize=6.6, color=PALETTE[10])
    ax_cb.text(4.0, 3.0e7, r"V1-B ($\mathrm{m^3/s^2}$)", ha="center", va="center", fontsize=6.6, color=PALETTE[10])

    v1a_boost = 100.0 * (baro_int[2] - baro_int[0]) / baro_int[0]
    v1b_boost = 100.0 * (baro_int[5] - baro_int[3]) / baro_int[3]
    ax_cb.text(2 - w / 2, baro_int[2] * 1.9, rf"$+{v1a_boost:.0f}\%$", ha="center", fontsize=6.4, color=PALETTE[0])
    ax_cb.text(5 - w / 2, baro_int[5] * 2.0, rf"$+{v1b_boost:.0f}\%$", ha="center", fontsize=6.4, color=PALETTE[0])

    ax_cb.set_xticks(x_idx)
    ax_cb.set_xticklabels(labels_c, fontsize=7.0)
    ax_cb.tick_params(axis="x", which="minor", bottom=False, top=False)
    grid_y(ax_cb)  # x is categorical, y is log -> NO cm_x or cm_y
    ax_cb.set_ylabel(r"Peak $\int |\nabla\rho\times\nabla p|/\rho^2\,dV$", fontsize=8.3)
    ax_cb.legend(loc="upper right", bbox_to_anchor=(0.99, 0.84), fontsize=6.0, handlelength=1.2)
    subcaption(ax_cb, "(c) Interior vs. exterior baroclinic torque", fontsize=9.2)

    # ---- Panel (d): Minimum Pressure Clamping ----
    ax_cp = fig.add_subplot(bot_gs[1])
    ax_cp.axhspan(-1900.0, 0.0, color=FILL_PALETTE[2], alpha=0.22, lw=0, zorder=0)
    ax_cp.axhline(0.0, color=PALETTE[3], lw=0.9, zorder=2)
    ax_cp.axvline(2.5, color=PALETTE[10], ls="--", lw=0.8, zorder=2)

    bar_colors = [PALETTE[1] if pm < 0.0 else PALETTE[2] for pm in p_mins]
    ax_cp.bar(x_idx, p_mins, width=0.52, color=bar_colors, edgecolor=PALETTE[3], lw=0.45, zorder=3)
    ax_cp.set_yscale("symlog", linthresh=1.0, linscale=0.55)
    ax_cp.set_xlim(-0.55, len(c_cases) - 0.45)
    ax_cp.set_ylim(-1900.0, 4.8)
    ax_cp.set_yticks([-500, -50, -5, 0, 1])
    ax_cp.set_yticklabels([r"$-500$", r"$-50$", r"$-5$", r"$0$", r"$+1$"])

    for xi, pm in zip(x_idx, p_mins):
        if pm < -1.0:
            ax_cp.text(xi, pm * 1.42, rf"${pm:.1f}$", ha="center", va="top", fontsize=6.4, color=PALETTE[1])
        elif pm >= 0.01:
            ax_cp.text(xi, pm + 0.45, rf"$+{pm:.2f}$", ha="center", va="bottom", fontsize=6.3, color=PALETTE[2])
        else:
            ax_cp.text(xi, 0.45, r"$\approx 0$", ha="center", va="bottom", fontsize=6.4, color=PALETTE[2])

    ax_cp.text(4.85, -180.0, r"3-fl $pTg$:" "\n" r"$p_{\min} \geq p_{\mathrm{sat}}$", ha="center", va="center",
               fontsize=6.4, color=PALETTE[2], bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PALETTE[2], lw=0.65))
    ax_cp.set_xticks(x_idx)
    ax_cp.set_xticklabels(labels_c, fontsize=7.0)
    ax_cp.tick_params(axis="x", which="minor", bottom=False, top=False)
    grid_y(ax_cp)  # x is categorical, y is symlog custom
    ax_cp.set_ylabel(r"$p_{\min,\mathrm{drop}}$ [bar]", fontsize=8.5)
    subcaption(ax_cp, "(d) Rarefaction tension clamping", fontsize=9.2)

    return savefig_all(fig, "fig1_stage1_validation_fsu", outdir=out_dir, close=True)


def generate_fig2_stage1_contours_fsu(stage1_dir: str, out_dir: str) -> List[str]:
    img_v1a_path = os.path.join(stage1_dir, "v1a_M24_ptg_gvf1e-3_step15.png")
    img_v1b_path = os.path.join(stage1_dir, "v1b_M40_oblate_ptg_step15.png")
    ts_v1a = _load_timeseries(stage1_dir, "v1a_M24_ptg_gvf1e-3")
    ts_v1b = _load_timeseries(stage1_dir, "v1b_M40_oblate_ptg")
    i15_a = int(np.where(ts_v1a["step"] == 15.0)[0][0])
    i15_b = int(np.where(ts_v1b["step"] == 15.0)[0][0])
    t15_a, tau15_a = float(ts_v1a["t_us"][i15_a]), float(ts_v1a["tau"][i15_a])
    t15_b, tau15_b = float(ts_v1b["t_us"][i15_b]), float(ts_v1b["tau"][i15_b])

    im_a = _clean_step15_snapshot(img_v1a_path)
    im_b = _clean_step15_snapshot(img_v1b_path)

    fig = plt.figure(figsize=(DOUBLE_COL, 5.45), facecolor="white")
    gs = gridspec.GridSpec(2, 1, figure=fig, hspace=0.25)

    specs = [
        (gs[0], im_a, rf"(a) V1-A: 2D column ($M_s=2.4$, $\mathrm{{GVF}}_0=10^{{-3}}$, $t={t15_a:.1f}\;\mu\mathrm{{s}}$, $\tau={tau15_a:.3f}$)"),
        (gs[1], im_b, rf"(b) V1-B: oblate droplet ($M_s=4.0$, $\mathrm{{AR}}=0.82$, $t={t15_b:.2f}\;\mu\mathrm{{s}}$, $\tau={tau15_b:.3f}$)"),
    ]
    for spec, im_arr, title_str in specs:
        ax = fig.add_subplot(spec)
        ax.imshow(im_arr, interpolation="none")
        style_heatmap(ax)
        ax.set_axis_off()
        ax.text(0.005, 1.095, title_str, transform=ax.transAxes, fontsize=8.8, ha="left", va="bottom", color=PALETTE[3])
        ax.text(0.215, 1.015, r"Mixture pressure $p$ [bar]", transform=ax.transAxes, fontsize=8.0, ha="center", va="bottom", color=PALETTE[10])
        ax.text(0.711, 1.015, r"Cavitation vapor fraction $\alpha_{\mathrm{vap}}$", transform=ax.transAxes, fontsize=8.0, ha="center", va="bottom", color=PALETTE[10])

    return savefig_all(fig, "fig2_stage1_contours_fsu", outdir=out_dir, close=True)


def generate_fig3_stage2_validation_and_ablation(stage2_dir: str, phase2_dir: str, out_dir: str) -> List[str]:
    v2a_ts = _load_timeseries(stage2_dir, "v2a_M1.47_clean")
    ctrl_ts = _load_timeseries(phase2_dir, "p2a_ctrl2f_M24_gvf1e-4")
    ptg_ts = _load_timeseries(phase2_dir, "p2a_pilot_M24_gvf1e-4")

    gvfs_2f = np.array([1e-8, 1e-4, 1e-2])
    sums_2f = [_load_summary(phase2_dir, f"p2a_ctrl2f_M24_gvf{g}") for g in ("1e-8", "1e-4", "1e-2")]
    gvfs_3f = np.array([1e-8, 1e-5, 1e-4, 1e-3, 1e-2])
    sums_3f = [_load_summary(phase2_dir, f"p2a_pilot_M24_gvf{g}") for g in ("1e-8", "1e-5", "1e-4", "1e-3", "1e-2")]

    fig = plt.figure(figsize=(DOUBLE_COL, 5.45), facecolor="white")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.32)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    # Panel (a): V2-A clean benchmark (PALETTE sequence: 0, 1, 2 + black benchmark 3)
    tau_v = v2a_ts["tau"]
    ax_a.plot(tau_v, v2a_ts["x_cm_over_D0"], color=PALETTE[0], label=r"$x_{\mathrm{cm}}(\tau)/D_0$ (V2-A)")
    ax_a.plot(tau_v, v2a_ts["Dx_over_D0"], color=PALETTE[1], ls="--", label=r"Axial extent $D_x/D_0$")
    ax_a.plot(tau_v, v2a_ts["M_liq_frac"], color=PALETTE[2], ls="-.", label=r"Retained $M_{\mathrm{liq}}/M_0$")
    ax_a.fill_between([0.92, 1.08], 0.60, 0.65, color=FILL_PALETTE[2], alpha=0.65, lw=0, zorder=3)
    ax_a.errorbar([1.0], [0.625], yerr=[0.025], fmt="D", color=PALETTE[3], ms=4.2, capsize=2.8, lw=1.1,
                  label="Meng & Colonius (2015/18)", zorder=5)
    i_t1 = int(np.argmin(np.abs(tau_v - 1.0)))
    x_t1 = float(v2a_ts["x_cm_over_D0"][i_t1])
    ax_a.annotate(
        rf"$x_{{\mathrm{{cm}}}}(\tau{{=}}1)/D_0 = {x_t1:.3f}$" "\n" r"(ref.: $0.60$ to $0.65$)",
        xy=(1.0, x_t1),
        xytext=(0.06, 0.34),
        fontsize=6.4,
        color=PALETTE[0],
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PALETTE[0], lw=0.65),
        arrowprops=dict(arrowstyle="->", color=PALETTE[0], lw=0.85, connectionstyle="arc3,rad=-0.12"),
    )
    ax_a.annotate(
        r"Min $D_x/D_0 = 0.502$",
        xy=(0.70, 0.502),
        xytext=(0.78, 0.10),
        fontsize=6.4,
        color=PALETTE[1],
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PALETTE[1], lw=0.6),
        arrowprops=dict(arrowstyle="->", color=PALETTE[1], lw=0.8),
    )
    ax_a.set_xlim(0.0, 1.50)
    ax_a.set_ylim(0.0, 1.85)
    cm_both(ax_a)
    ax_a.set_xlabel(r"Dimensionless time $\tau = t/t^*$")
    ax_a.set_ylabel("Normalized kinematics and mass")
    ax_a.legend(loc="upper left", fontsize=6.1)
    subcaption(ax_a, r"(a) V2-A clean benchmark ($M_s=1.47$)", fontsize=9.3)

    # Panel (b): Matched 2-fl vs. 3-fl pTg
    ax_b.axvspan(1.0, 1.80, color=FILL_PALETTE[2], alpha=0.28, lw=0, zorder=0)
    ax_b.axvspan(1.80, 2.50, color=FILL_PALETTE[4], alpha=0.35, lw=0, zorder=0)
    ax_b.plot(ctrl_ts["tau"], ctrl_ts["delta_core_over_D0"], color=PALETTE[3], ls="--", label=r"2-fl: $\delta_{\mathrm{core}}/D_0$")
    ax_b.plot(ptg_ts["tau"], ptg_ts["delta_core_over_D0"], color=PALETTE[0], label=r"3-fl $pTg$: $\delta_{\mathrm{core}}/D_0$")
    ax_b.plot(ctrl_ts["tau"], ctrl_ts["M_liq_frac"], color=PALETTE[2], ls="--", label=r"2-fl: $M_{\mathrm{liq}}/M_0$")
    ax_b.plot(ptg_ts["tau"], ptg_ts["M_liq_frac"], color=PALETTE[1], label=r"3-fl $pTg$: $M_{\mathrm{liq}}/M_0$")
    ax_b.text(1.40, 2.04, "Vapor cushion", ha="center", va="top", fontsize=6.4, color=PALETTE[6])
    ax_b.text(2.15, 2.04, "Wake flash", ha="center", va="top", fontsize=6.4, color=PALETTE[5],
              bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.80))
    ax_b.annotate(
        r"Core softening: $-13.4\%$" "\n" r"($0.510$ vs. $0.589$)",
        xy=(0.71, 0.510),
        xytext=(0.12, 0.14),
        fontsize=6.4,
        color=PALETTE[0],
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PALETTE[0], lw=0.65),
        arrowprops=dict(arrowstyle="->", color=PALETTE[0], lw=0.85),
    )
    ax_b.set_xlim(0.0, 2.50)
    ax_b.set_ylim(0.0, 2.15)
    cm_both(ax_b)
    ax_b.set_xlabel(r"Dimensionless time $\tau = t/t^*$")
    ax_b.set_ylabel(r"$\delta_{\mathrm{core}}/D_0$ and $M_{\mathrm{liq}}/M_0$")
    ax_b.legend(loc="upper left", fontsize=6.1)
    subcaption(ax_b, r"(b) Matched 2-fl vs. 3-fl $pTg$ ($M_s=2.4$)", fontsize=9.3)

    # Panel (c): Causal ablation across 6 decades of GVF_0
    x_2f = np.array([float(s["x_cm_final_over_D0"]) for s in sums_2f])
    x_3f = np.array([float(s["x_cm_final_over_D0"]) for s in sums_3f])
    dy_2f = np.array([float(s["Dy_max_over_D0"]) for s in sums_2f])
    dy_3f = np.array([float(s["Dy_max_over_D0"]) for s in sums_3f])

    ax_c.semilogx(gvfs_2f, x_2f, "s--", color=PALETTE[3], ms=4.6, mfc="white", mew=1.0, label=r"2-fl control: $x_{\mathrm{cm}}(\tau{=}2.5)/D_0$")
    ax_c.semilogx(gvfs_3f, x_3f, "o-", color=PALETTE[0], ms=4.8, label=r"3-fl $pTg$: $x_{\mathrm{cm}}(\tau{=}2.5)/D_0$")
    ax_c.semilogx(gvfs_2f, dy_2f, "^:", color=PALETTE[1], ms=4.6, mfc="white", mew=1.0, label=r"2-fl control: $D_{y,\max}/D_0$")
    ax_c.semilogx(gvfs_3f, dy_3f, "D-", color=PALETTE[2], ms=4.5, label=r"3-fl $pTg$: $D_{y,\max}/D_0$")
    ax_c.annotate(
        r"$+42.6\%$ drift jump at $\mathrm{GVF}_0 = 10^{-2}$ (2-fl control: $0.0\%$)",
        xy=(1e-2, x_3f[-1]),
        xytext=(2.5e-6, 4.48),
        fontsize=6.8,
        color=PALETTE[0],
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=PALETTE[0], lw=0.65),
        arrowprops=dict(arrowstyle="->", color=PALETTE[0], lw=0.9, connectionstyle="arc3,rad=-0.10"),
    )
    ax_c.text(1.6e-8, 5.76, r"Spray envelope $+23\%$ to $+36\%$ wider under 3-fl $pTg$", fontsize=6.9, color=PALETTE[2])
    ax_c.set_xlim(5e-9, 2.2e-2)
    ax_c.set_ylim(3.22, 6.10)
    log_grid(ax_c)
    cm_y(ax_c)
    ax_c.set_xlabel(r"Initial gas volume fraction $\mathrm{GVF}_0$")
    ax_c.set_ylabel("Displacement and radial spread")
    ax_c.legend(loc="lower left", ncol=2, fontsize=6.5)
    subcaption(ax_c, r"(c) Causal $\mathrm{GVF}_0$ ablation across six decades (matched WENO3-M stencil)", fontsize=9.3)

    return savefig_all(fig, "fig3_stage2_validation_and_ablation", outdir=out_dir, close=True)


def generate_fig4_coupled_sweepa_mach_gvf(phase2_dir: str, out_dir: str) -> List[str]:
    gvfs_24 = np.array([1e-8, 1e-5, 1e-4, 1e-3, 1e-2])
    s_24 = [_load_summary(phase2_dir, f"p2a_pilot_M24_gvf{g}") for g in ("1e-8", "1e-5", "1e-4", "1e-3", "1e-2")]
    gvfs_35 = np.array([1e-8, 1e-4, 1e-3, 1e-2])
    s_35 = [_load_summary(phase2_dir, f"p2a_pilot_M35_gvf{g}") for g in ("1e-8", "1e-4", "1e-3", "1e-2")]
    gvfs_2f = np.array([1e-8, 1e-4, 1e-2])
    s_2f = [_load_summary(phase2_dir, f"p2a_ctrl2f_M24_gvf{g}") for g in ("1e-8", "1e-4", "1e-2")]

    ts_24_lo = _load_timeseries(phase2_dir, "p2a_pilot_M24_gvf1e-8")
    ts_24_hi = _load_timeseries(phase2_dir, "p2a_pilot_M24_gvf1e-2")
    ts_35_lo = _load_timeseries(phase2_dir, "p2a_pilot_M35_gvf1e-8")
    ts_35_hi = _load_timeseries(phase2_dir, "p2a_pilot_M35_gvf1e-2")

    fig = plt.figure(figsize=(DOUBLE_COL, 5.55), facecolor="white")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.34)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    # Panel (a): Interior baroclinic torque
    b_24 = np.array([float(s["baro_int_peak"]) for s in s_24])
    b_35 = np.array([float(s["baro_int_peak"]) for s in s_35])
    b_2f = np.array([float(s["baro_int_peak"]) for s in s_2f])

    ax_a.semilogx(gvfs_35, b_35, "o-", color=PALETTE[1], ms=4.5, label=r"$M_s=3.5$ (3-fl $pTg$)")
    ax_a.semilogx(gvfs_24, b_24, "s-", color=PALETTE[0], ms=4.3, label=r"$M_s=2.4$ (3-fl $pTg$)")
    ax_a.semilogx(gvfs_2f, b_2f, "^--", color=PALETTE[3], ms=4.3, mfc="white", mew=1.0, label=r"$M_s=2.4$ (2-fl control)")
    ax_a.annotate(
        r"$+36.9\%$ ($23.5 \to 32.1$)",
        xy=(1e-2, b_35[-1]),
        xytext=(3.5e-6, 33.2),
        fontsize=6.5,
        color=PALETTE[1],
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PALETTE[1], lw=0.65),
        arrowprops=dict(arrowstyle="->", color=PALETTE[1], lw=0.85),
    )
    ax_a.annotate(
        r"$+31.4\%$ ($7.3 \to 9.6$)",
        xy=(1e-2, b_24[-1]),
        xytext=(2.5e-6, 3.6),
        fontsize=6.5,
        color=PALETTE[0],
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PALETTE[0], lw=0.65),
        arrowprops=dict(arrowstyle="->", color=PALETTE[0], lw=0.85),
    )
    ax_a.set_xlim(5e-9, 2.5e-2)
    ax_a.set_ylim(1.5, 38.0)
    log_grid(ax_a)
    cm_y(ax_a)
    ax_a.set_xlabel(r"Initial gas volume fraction $\mathrm{GVF}_0$")
    ax_a.set_ylabel(r"Peak interior $\Omega_{\mathrm{baro,int}}$ [$\mathrm{m^3/s^2}$]")
    ax_a.legend(loc="center left", bbox_to_anchor=(0.01, 0.44), fontsize=6.2)
    subcaption(ax_a, "(a) Interior baroclinic torque scaling", fontsize=9.3)

    # Panel (b): Core softening & M=3.5 pressure cushioning
    dc_24 = np.array([float(s["delta_core_min_over_D0"]) for s in s_24])
    dc_35 = np.array([float(s["delta_core_min_over_D0"]) for s in s_35])
    dc_2f = np.array([float(s["delta_core_min_over_D0"]) for s in s_2f])
    pmin_35 = np.array([float(s["p_min_drop_bar"]) for s in s_35])

    ax_b.semilogx(gvfs_2f, dc_2f, "^--", color=PALETTE[3], ms=4.2, mfc="white", mew=1.0, label=r"2-fl control ($M_s=2.4$)")
    ax_b.semilogx(gvfs_24, dc_24, "s-", color=PALETTE[0], ms=4.2, label=r"3-fl $pTg$ ($M_s=2.4$)")
    ax_b.semilogx(gvfs_35, dc_35, "o-", color=PALETTE[1], ms=4.2, label=r"3-fl $pTg$ ($M_s=3.5$)")
    ax_b.set_xlim(5e-9, 2.5e-2)
    ax_b.set_ylim(0.440, 0.542)
    log_grid(ax_b)
    cm_y(ax_b)
    ax_b.set_xlabel(r"Initial gas volume fraction $\mathrm{GVF}_0$")
    ax_b.set_ylabel(r"Min core thickness $\delta_{\mathrm{core,min}}/D_0$")

    ax_bp = ax_b.twinx()
    _setup_twin_right(ax_b, ax_bp)
    ax_bp.semilogx(gvfs_35, pmin_35, "D:", color=PALETTE[2], ms=4.0, label=r"$M_s=3.5\; p_{\min,\mathrm{drop}}$ [bar]")
    ax_bp.set_ylim(-0.02, 0.27)
    cm_y(ax_bp)
    ax_bp.set_ylabel(r"$M_s=3.5\; p_{\min,\mathrm{drop}}$ [bar]", color=PALETTE[2])
    ax_bp.tick_params(axis="y", colors=PALETTE[2])

    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_bp.get_legend_handles_labels()
    ax_b.legend(h1 + h2, l1 + l2, loc="center left", bbox_to_anchor=(0.01, 0.57), fontsize=5.9)
    subcaption(ax_b, "(b) Core softening & tension cushioning", fontsize=9.3)

    # Panel (c): Stage II kinematics M=2.4 vs M=3.5
    ax_c.plot(ts_35_lo["tau"], ts_35_lo["x_cm_over_D0"], color=PALETTE[1], label=r"$M_s=3.5$, $\mathrm{GVF}_0=10^{-8}$ ($t^*=35.5\;\mu\mathrm{s}$, $M_{\mathrm{liq}}=0.48$)")
    ax_c.plot(ts_35_hi["tau"], ts_35_hi["x_cm_over_D0"], color=PALETTE[5], ls="--", label=r"$M_s=3.5$, $\mathrm{GVF}_0=10^{-2}$ ($M_{\mathrm{liq}}=0.45$)")
    ax_c.plot(ts_24_lo["tau"], ts_24_lo["x_cm_over_D0"], color=PALETTE[0], label=r"$M_s=2.4$, $\mathrm{GVF}_0=10^{-8}$ ($t^*=66.3\;\mu\mathrm{s}$, $M_{\mathrm{liq}}=0.11$)")
    ax_c.plot(ts_24_hi["tau"], ts_24_hi["x_cm_over_D0"], color=PALETTE[2], ls="-.", label=r"$M_s=2.4$, $\mathrm{GVF}_0=10^{-2}$ ($M_{\mathrm{liq}}=0.19$)")
    ax_c.set_xlim(0.0, 2.50)
    ax_c.set_ylim(0.0, 7.50)
    cm_both(ax_c)
    ax_c.set_xlabel(r"Dimensionless breakup time $\tau = t/t^*$")
    ax_c.set_ylabel(r"Center-of-mass drift $x_{\mathrm{cm}}(\tau)/D_0$")
    ax_c.legend(loc="upper left", fontsize=6.6)
    subcaption(ax_c, "(c) Mach-dependent Stage II drift trajectories", fontsize=9.3)

    return savefig_all(fig, "fig4_coupled_sweepa_mach_gvf", outdir=out_dir, close=True)


def generate_fig5_coupled_sweepc_aspect_ratio(phase2_dir: str, out_dir: str) -> List[str]:
    ar_strs = ["0.75", "0.85", "1.00", "1.20"]
    ars = np.array([0.75, 0.85, 1.00, 1.20])
    ar_cols = [PALETTE[2], PALETTE[1], PALETTE[0], PALETTE[5]]
    ar_lss = ["-.", "-", "--", ":"]
    ar_labs = [r"$\mathrm{AR}=0.75$ (oblate)", r"$\mathrm{AR}=0.85$ (oblate)", r"$\mathrm{AR}=1.00$ (sphere)", r"$\mathrm{AR}=1.20$ (prolate)"]

    ts_list = [_load_timeseries(phase2_dir, f"p2c_pilot_ar{a}_gvf1e-4") for a in ar_strs]
    sum_list = [_load_summary(phase2_dir, f"p2c_pilot_ar{a}_gvf1e-4") for a in ar_strs]

    fig = plt.figure(figsize=(DOUBLE_COL, 5.55), facecolor="white")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.38)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    # Panel (a): Axisymmetric core piercing
    for ts, col, ls, lab in zip(ts_list, ar_cols, ar_lss, ar_labs):
        ax_a.plot(ts["tau"], ts["a1_axis_max"], color=col, ls=ls, label=lab)
    ax_a.axhline(0.5, color=PALETTE[3], ls=":", lw=0.9, label=r"Piercing ($\alpha_{l,\mathrm{axis}} < 0.5$)")
    ax_a.plot([1.714], [0.473], "o", color=PALETTE[1], ms=5.0, zorder=5)
    ax_a.plot([2.286], [0.411], "s", color=PALETTE[5], ms=4.8, zorder=5)
    ax_a.annotate(
        r"$\mathrm{AR}=0.85$:" "\n" r"$\tau_{\mathrm{pierce}}=1.71$",
        xy=(1.714, 0.473),
        xytext=(0.72, 0.44),
        fontsize=6.4,
        color=PALETTE[1],
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PALETTE[1], lw=0.65),
        arrowprops=dict(arrowstyle="->", color=PALETTE[1], lw=0.85),
    )
    ax_a.annotate(
        r"$\mathrm{AR}=1.20$:" "\n" r"$\tau_{\mathrm{pierce}}=2.29$",
        xy=(2.286, 0.411),
        xytext=(1.70, 0.68),
        fontsize=6.4,
        color=PALETTE[5],
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PALETTE[5], lw=0.65),
        arrowprops=dict(arrowstyle="->", color=PALETTE[5], lw=0.85),
    )
    ax_a.set_xlim(0.0, 2.50)
    ax_a.set_ylim(-0.02, 1.06)
    cm_both(ax_a)
    ax_a.set_xlabel(r"Dimensionless time $\tau = t/t^*$")
    ax_a.set_ylabel(r"Centerline $\max_x \alpha_l(x,0)$")
    ax_a.legend(loc="lower left", fontsize=5.8)
    subcaption(ax_a, "(a) Aspect-ratio core piercing", fontsize=9.3)

    # Panel (b): Impulse minimum & caustic focusing peak
    x_cm_ar = np.array([float(s["x_cm_final_over_D0"]) for s in sum_list])
    pmax_ar = np.array([float(s["p_max_drop_bar"]) for s in sum_list])

    l_x = ax_b.plot(ars, x_cm_ar, "o-", color=PALETTE[0], ms=4.8, label=r"$x_{\mathrm{cm}}(\tau{=}2.5)/D_0$")
    ax_b.axvline(1.0, color=PALETTE[10], ls="--", lw=0.8)
    ax_b.set_xlim(0.72, 1.23)
    ax_b.set_ylim(2.9, 7.8)
    cm_both(ax_b)
    ax_b.set_xlabel(r"Initial aspect ratio $\mathrm{AR}=a_x/b_r$")
    ax_b.set_ylabel(r"Final drift $x_{\mathrm{cm}}/D_0$", color=PALETTE[0])
    ax_b.tick_params(axis="y", colors=PALETTE[0])

    ax_bp = ax_b.twinx()
    _setup_twin_right(ax_b, ax_bp)
    l_p = ax_bp.plot(ars, pmax_ar, "D--", color=PALETTE[1], ms=4.5, mfc="white", mew=1.0, label=r"Peak $p_{\max,\mathrm{drop}}$ [bar]")
    ax_bp.set_ylim(10.0, 68.0)
    cm_y(ax_bp)
    ax_bp.set_ylabel(r"Peak $p_{\max,\mathrm{drop}}$ [bar]", color=PALETTE[1])
    ax_bp.tick_params(axis="y", colors=PALETTE[1])
    ax_bp.annotate(
        r"$57.2$ bar ($+52.5\%$)",
        xy=(0.85, 57.2),
        xytext=(0.94, 59.5),
        fontsize=6.4,
        color=PALETTE[1],
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PALETTE[1], lw=0.65),
        arrowprops=dict(arrowstyle="->", color=PALETTE[1], lw=0.85),
    )
    lines_b = l_x + l_p
    ax_b.legend(lines_b, [l.get_label() for l in lines_b], loc="lower right", fontsize=6.0)
    subcaption(ax_b, "(b) Impulse minimum & caustic peak", fontsize=9.3)

    # Panel (c): Anti-correlated liquid retention vs. wake vaporization
    m_ar = np.array([float(s["M_liq_final_frac"]) for s in sum_list])
    v_ar = np.array([float(s["V_star_vap_max"]) for s in sum_list])

    l_m = ax_c.plot(ars, m_ar, "s-", color=PALETTE[0], ms=5.0, label=r"Retained liquid $M_{\mathrm{liq}}(\tau{=}2.5)/M_0$")
    ax_c.axvline(1.0, color=PALETTE[10], ls="--", lw=0.8)
    ax_c.set_xlim(0.72, 1.23)
    ax_c.set_ylim(0.0, 0.52)
    cm_both(ax_c)
    ax_c.set_xlabel(r"Initial aspect ratio $\mathrm{AR}=a_x/b_r$")
    ax_c.set_ylabel(r"Retained liquid $M_{\mathrm{liq}}/M_0$", color=PALETTE[0])
    ax_c.tick_params(axis="y", colors=PALETTE[0])

    ax_cv = ax_c.twinx()
    _setup_twin_right(ax_c, ax_cv)
    l_v = ax_cv.plot(ars, v_ar, "^--", color=PALETTE[1], ms=5.0, mfc="white", mew=1.0, label=r"Peak wake vapor $V^*_{\mathrm{vap,max}}$")
    ax_cv.set_ylim(4.0, 22.5)
    cm_y(ax_cv)
    ax_cv.set_ylabel(r"Peak vapor volume $V^*_{\mathrm{vap,max}}$", color=PALETTE[1])
    ax_cv.tick_params(axis="y", colors=PALETTE[1])

    ax_c.annotate(
        r"Sphere ($\mathrm{AR}=1$): min $M_{\mathrm{liq}}=0.11$, max $V^*_{\mathrm{vap}}=19.1$",
        xy=(1.00, 0.110),
        xytext=(0.98, 0.025),
        ha="center",
        fontsize=6.6,
        color=PALETTE[3],
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PALETTE[10], lw=0.65),
        arrowprops=dict(arrowstyle="->", color=PALETTE[10], lw=0.85),
    )
    lines_c = l_m + l_v
    ax_c.legend(lines_c, [l.get_label() for l in lines_c], loc="upper right", fontsize=6.5)
    subcaption(ax_c, "(c) Fragment mass retention vs. wake flash-vaporization", fontsize=9.3)

    return savefig_all(fig, "fig5_coupled_sweepc_aspect_ratio", outdir=out_dir, close=True)


def generate_fig6_coupled_wake_contours_fsu(phase2_dir: str, out_dir: str) -> List[str]:
    specs = [
        ("p2a_pilot_M24_gvf1e-2", r"(a) Spherical high-$\mathrm{GVF}_0$ ($M_s=2.4$, $\mathrm{AR}=1.00$, $\mathrm{GVF}_0=10^{-2}$, $\tau=1.43$)"),
        ("p2c_pilot_ar0.85_gvf1e-4", r"(b) Oblate acoustic-focusing piercing ($M_s=2.4$, $\mathrm{AR}=0.85$, $\mathrm{GVF}_0=10^{-4}$, $\tau_{\mathrm{pierce}}=1.71$)"),
        ("p2a_pilot_M35_gvf1e-2", r"(c) High-Mach coupled breakup ($M_s=3.5$, $\mathrm{AR}=1.00$, $\mathrm{GVF}_0=10^{-2}$, $\tau=1.43$)"),
    ]
    imgs = [_clean_step20_3panel(os.path.join(phase2_dir, f"{name}_step20.png")) for name, _ in specs]

    fig = plt.figure(figsize=(DOUBLE_COL, 5.75), facecolor="white")
    gs = gridspec.GridSpec(3, 1, figure=fig, hspace=0.25)

    for idx, ((_, title_str), im_arr) in enumerate(zip(specs, imgs)):
        ax = fig.add_subplot(gs[idx])
        ax.imshow(im_arr, interpolation="none")
        style_heatmap(ax)
        ax.set_axis_off()
        ax.text(0.004, 1.095 if idx == 0 else 1.045, title_str, transform=ax.transAxes,
                fontsize=8.3, ha="left", va="bottom", color=PALETTE[3])
        if idx == 0:
            for xc, hdr in [
                (0.155, r"Mixture pressure $p$ [bar]"),
                (0.490, r"Liquid fraction $\alpha_l$"),
                (0.825, r"Vapor fraction $\alpha_v$"),
            ]:
                ax.text(xc, 1.012, hdr, transform=ax.transAxes, fontsize=7.6, ha="center", va="bottom", color=PALETTE[10])

    return savefig_all(fig, "fig6_coupled_wake_contours_fsu", outdir=out_dir, close=True)


def generate_fig7_coupled_sweepb_finite_rate(phase2_dir: str, out_dir: str) -> List[str]:
    tau_ac = 2.0e-3 / 1532.0
    s_inst = _load_summary(phase2_dir, "p2a_pilot_M24_gvf1e-4")
    s_ctrl = _load_summary(phase2_dir, "p2a_ctrl2f_M24_gvf1e-4")
    taug_strs = ["1e-7", "1e-6", "1e-5", "1e-4"]
    taug_vals = np.array([1e-7, 1e-6, 1e-5, 1e-4])
    pi_vals = taug_vals / tau_ac
    s_b = [_load_summary(phase2_dir, f"p2b_M24_taug{t}") for t in taug_strs]

    ts_inst = _load_timeseries(phase2_dir, "p2a_pilot_M24_gvf1e-4")
    ts_b = [_load_timeseries(phase2_dir, f"p2b_M24_taug{t}") for t in taug_strs]

    fig = plt.figure(figsize=(DOUBLE_COL, 5.55), facecolor="white")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.40)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    x_plot = np.concatenate(([0.015], pi_vals))
    pmax_all = np.array([float(s_inst["p_max_drop_bar"])] + [float(s["p_max_drop_bar"]) for s in s_b])
    vvap_all = np.array([float(s_inst["V_star_vap_max"])] + [float(s["V_star_vap_max"]) for s in s_b])

    # Panel (a): Non-monotonic acoustic resonance (PALETTE sequence: 0, 1)
    ax_a.axvspan(0.35, 1.8, color=FILL_PALETTE[2], alpha=0.38, lw=0, zorder=0)
    l_p = ax_a.semilogx(x_plot, pmax_all, "o-", color=PALETTE[0], ms=4.5, label=r"$p_{\max,\mathrm{drop}}$ [bar]")
    ax_a.set_xlim(0.01, 140.0)
    ax_a.set_ylim(21.5, 42.5)
    log_grid(ax_a)
    cm_y(ax_a)
    ax_a.set_xlabel(r"$\Pi_{\mathrm{rel}} = \tau_g / \tau_{\mathrm{ac}}$")
    ax_a.set_ylabel(r"Peak $p_{\max,\mathrm{drop}}$ [bar]", color=PALETTE[0])
    ax_a.tick_params(axis="y", colors=PALETTE[0])

    ax_av = ax_a.twinx()
    _setup_twin_right(ax_a, ax_av)
    l_v = ax_av.semilogx(x_plot, vvap_all, "s--", color=PALETTE[1], ms=4.3, mfc="white", mew=1.0, label=r"$V^*_{\mathrm{vap,max}}$")
    ax_av.set_ylim(0.0, 24.5)
    cm_y(ax_av)
    ax_av.set_ylabel(r"Peak $V^*_{\mathrm{vap,max}}$", color=PALETTE[1])
    ax_av.tick_params(axis="y", colors=PALETTE[1])

    ax_a.set_xticks([0.015, 0.1, 1.0, 10.0, 100.0])
    ax_a.set_xticklabels([r"$0$", r"$10^{-1}$", r"$10^{0}$", r"$10^{1}$", r"$10^{2}$"])
    ax_a.annotate(
        r"Resonance ($\Pi_{\mathrm{rel}}=0.77$):" "\n" r"$26.5$ bar ($-29\%$)",
        xy=(pi_vals[1], pmax_all[2]),
        xytext=(0.014, 22.8),
        fontsize=6.0,
        color=PALETTE[0],
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=PALETTE[0], lw=0.65),
        arrowprops=dict(arrowstyle="->", color=PALETTE[0], lw=0.8),
    )
    ax_av.annotate(
        r"$-84\%$ quenching",
        xy=(pi_vals[3], vvap_all[4]),
        xytext=(1.8, 2.2),
        fontsize=6.1,
        color=PALETTE[1],
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=PALETTE[1], lw=0.65),
        arrowprops=dict(arrowstyle="->", color=PALETTE[1], lw=0.8),
    )
    lines_a = l_p + l_v
    ax_a.legend(lines_a, [l.get_label() for l in lines_a], loc="upper right", fontsize=5.9)
    subcaption(ax_a, "(a) Non-monotonic acoustic resonance", fontsize=9.3)

    # Panel (b): Temporal V*_vap(tau) trajectories (PALETTE sequence: 3 ref + 0, 1, 2, 5)
    b_styles = [
        (ts_inst, PALETTE[3], "--", r"$\Pi_{\mathrm{rel}}=0$ (inst.)"),
        (ts_b[0], PALETTE[2], "-.", r"$\Pi_{\mathrm{rel}}=0.077$"),
        (ts_b[1], PALETTE[1], "-", r"$\Pi_{\mathrm{rel}}=0.77$ (peak)"),
        (ts_b[2], PALETTE[5], ":", r"$\Pi_{\mathrm{rel}}=7.7$"),
        (ts_b[3], PALETTE[0], "-", r"$\Pi_{\mathrm{rel}}=77$ (quenched)"),
    ]
    for ts_i, col, ls, lab in b_styles:
        ax_b.plot(ts_i["tau"], ts_i["V_star_vap"], color=col, ls=ls, label=lab)
    ax_b.set_xlim(0.0, 2.50)
    ax_b.set_ylim(-0.3, 21.8)
    cm_both(ax_b)
    ax_b.set_xlabel(r"Dimensionless time $\tau = t/t^*$")
    ax_b.set_ylabel(r"Normalized vapor $V^*_{\mathrm{vap}}(\tau)$")
    ax_b.legend(loc="upper left", fontsize=6.1)
    subcaption(ax_b, "(b) Kinetic quenching of wake vapor", fontsize=9.3)

    # Panel (c): Stage II drift & baroclinic bridge (PALETTE sequence: 0, 1 + black ref 3)
    xcm_all = np.array([float(s_inst["x_cm_final_over_D0"])] + [float(s["x_cm_final_over_D0"]) for s in s_b])
    baro_all = np.array([float(s_inst["baro_int_peak"])] + [float(s["baro_int_peak"]) for s in s_b])

    ax_c.axvspan(0.35, 1.8, color=FILL_PALETTE[2], alpha=0.38, lw=0, zorder=0)
    l_x = ax_c.semilogx(x_plot, xcm_all, "o-", color=PALETTE[0], ms=4.8, label=r"3-fl $pTg$: $x_{\mathrm{cm}}(\tau{=}2.5)/D_0$")
    ax_c.axhline(float(s_ctrl["x_cm_final_over_D0"]), color=PALETTE[3], ls=":", label=r"Frozen 2-fl limit ($x_{\mathrm{cm}}=4.95$)")
    ax_c.set_xlim(0.01, 140.0)
    ax_c.set_ylim(3.60, 5.20)
    log_grid(ax_c)
    cm_y(ax_c)
    ax_c.set_xlabel(r"Relaxation timescale ratio $\Pi_{\mathrm{rel}} = \tau_g / \tau_{\mathrm{ac}}$")
    ax_c.set_ylabel(r"Final drift $x_{\mathrm{cm}}/D_0$", color=PALETTE[0])
    ax_c.tick_params(axis="y", colors=PALETTE[0])

    ax_cb = ax_c.twinx()
    _setup_twin_right(ax_c, ax_cb)
    l_b = ax_cb.semilogx(x_plot, baro_all, "D--", color=PALETTE[1], ms=4.5, mfc="white", mew=1.0, label=r"Peak $\Omega_{\mathrm{baro,int}}$ [$\mathrm{m^3/s^2}$]")
    ax_cb.set_ylim(6.5, 9.5)
    cm_y(ax_cb)
    ax_cb.set_ylabel(r"Peak $\Omega_{\mathrm{baro,int}}$ [$\mathrm{m^3/s^2}$]", color=PALETTE[1])
    ax_cb.tick_params(axis="y", colors=PALETTE[1])

    ax_c.set_xticks([0.015, 0.1, 1.0, 10.0, 100.0])
    ax_c.set_xticklabels([r"$0$ (inst.)", r"$10^{-1}$", r"$10^{0}$", r"$10^{1}$", r"$10^{2}$"])
    ax_cb.annotate(
        r"Min $\Omega_{\mathrm{baro,int}}=7.22$ ($-15.3\%$ at $\Pi_{\mathrm{rel}}=0.77$)",
        xy=(pi_vals[1], baro_all[2]),
        xytext=(2.6, 7.95),
        fontsize=6.4,
        color=PALETTE[1],
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PALETTE[1], lw=0.65),
        arrowprops=dict(arrowstyle="->", color=PALETTE[1], lw=0.85),
    )
    h1, lb1 = ax_c.get_legend_handles_labels()
    h2, lb2 = ax_cb.get_legend_handles_labels()
    ax_c.legend(h1 + h2, lb1 + lb2, loc="upper right", bbox_to_anchor=(0.99, 0.90), fontsize=6.3)
    subcaption(ax_c, "(c) Stage II drift & baroclinic bridge toward frozen limit", fontsize=9.3)

    return savefig_all(fig, "fig7_coupled_sweepb_finite_rate", outdir=out_dir, close=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all Paper 7 publication figures via pub_style.")
    parser.add_argument("--baselines-only", action="store_true", help="Generate only literature & analytical baseline figures.")
    parser.add_argument("--fsu-only", action="store_true", help="Generate only verified FSU RCC simulation figures.")
    parser.add_argument("--stage1-dir", default=os.path.join(REPO_ROOT, "results", "stage1"))
    parser.add_argument("--stage2-dir", default=os.path.join(REPO_ROOT, "results", "stage2"))
    parser.add_argument("--phase2-dir", default=os.path.join(REPO_ROOT, "results", "phase2_pilot"))
    parser.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "manuscript", "figures"))
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    apply_style()

    written: List[str] = []
    if not args.fsu_only:
        written += generate_fig1_stage1_baselines(args.out_dir)
        written += generate_fig2_khrt_coupling_model(args.out_dir)

    if not args.baselines_only:
        written += generate_fig1_stage1_validation_fsu(args.stage1_dir, args.out_dir)
        written += generate_fig2_stage1_contours_fsu(args.stage1_dir, args.out_dir)
        if os.path.isdir(args.stage2_dir) and os.path.isdir(args.phase2_dir):
            written += generate_fig3_stage2_validation_and_ablation(args.stage2_dir, args.phase2_dir, args.out_dir)
            written += generate_fig4_coupled_sweepa_mach_gvf(args.phase2_dir, args.out_dir)
            written += generate_fig5_coupled_sweepc_aspect_ratio(args.phase2_dir, args.out_dir)
            written += generate_fig6_coupled_wake_contours_fsu(args.phase2_dir, args.out_dir)
            written += generate_fig7_coupled_sweepb_finite_rate(args.phase2_dir, args.out_dir)

    for p in written:
        print(f"Generated: {p}")


if __name__ == "__main__":
    main()
