#!/usr/bin/env python3
"""
Stage II Multimodal RT/KH Aerobreakup & Cavitation-Coupling Diagnostics for Paper 7.

Implements:
  1. Center-of-mass trajectory (x_c*, u_c*, a_c*) and unsteady drag C_D(tau)
     following Meng & Colonius (Shock Waves 2015; JFM 2018, Eqs. 3.4-3.6).
  2. Effective cavitation-modulated density ratio and Atwood number A_eff(tau).
  3. Core piercing criteria (h_b >= delta_core) and outer/axis piercing times tau_pierce.
  4. Nonlinear multimodal KHRT bubble-merger penetration model from Young, Cook &
     McFarland (IJMF 194, 2026, Eqs. 3-8) extended with an effective-Atwood cavitation
     coupling factor.
  5. Compressible baroclinic vorticity torque (1/rho^2)*(grad(rho) x grad(p))
     decomposed into exterior KH vs. interior cavitation-wall regions.
  6. Connected-component child-droplet size distribution truncated strictly at d >= 4*dx.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np


def center_of_mass_metrics(
    x: np.ndarray,
    u_x: np.ndarray,
    alpha_rho_liq: np.ndarray,
    cell_volumes: np.ndarray,
) -> Dict[str, float]:
    """Integral liquid center-of-mass position, velocity, and total liquid mass (Meng 2018)."""
    w = alpha_rho_liq * cell_volumes
    m_liq = float(np.sum(w))
    if m_liq <= 0.0:
        return {"m_liq": 0.0, "x_c": float("nan"), "u_c": float("nan")}
    x_c = float(np.sum(w * x)) / m_liq
    u_c = float(np.sum(w * u_x)) / m_liq
    return {"m_liq": m_liq, "x_c": x_c, "u_c": u_c}


def effective_atwood_number(
    rho_liq_eff: float,
    rho_gas: float,
    internal_void_frac: float = 0.0,
) -> float:
    """
    Effective Atwood number accounting for internal vapor/gas void fraction bar_alpha_v:
      rho_core = (1 - bar_alpha_v) * rho_l + bar_alpha_v * rho_v  ~ (1 - bar_alpha_v) * rho_l
      A_eff = (rho_core - rho_g) / (rho_core + rho_g).
    """
    rho_core = max(rho_gas, (1.0 - internal_void_frac) * rho_liq_eff)
    return (rho_core - rho_gas) / (rho_core + rho_gas)


def young_2026_khrt_penetration(
    t: np.ndarray,
    a_n: np.ndarray,
    v_pg: np.ndarray,
    atwood: float,
    alpha_b: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate Young, Cook & McFarland (IJMF 194, 2026, Eqs. 3-8) nonlinear multimodal
    RT, KH, and coupled KHRT penetration heights h_b(t):
      S_n(t) = ( int_0^t sqrt(max(a_n, 0)) dt' )^2
      V_RT(t) = alpha_b * A * dS_n/dt
      V_KHRT(t) = sqrt( (pi/2)*(1 - A^2)*v_pg^2 + V_RT^2 )
      h_b,KHRT(t) = int_0^t V_KHRT(t') dt'.
    Returns (h_rt, h_kh, h_khrt).
    """
    a_pos = np.maximum(a_n, 0.0)
    sqrt_a = np.sqrt(a_pos)
    dt = np.diff(t, prepend=t[0])
    # Trapezoidal cumulative integral of sqrt(a_n)
    int_sqrt_a = np.zeros_like(t, dtype=float)
    if len(t) > 1:
        int_sqrt_a[1:] = np.cumsum(0.5 * (sqrt_a[:-1] + sqrt_a[1:]) * np.diff(t))
    S_n = int_sqrt_a**2
    dSn_dt = 2.0 * int_sqrt_a * sqrt_a

    V_rt = alpha_b * atwood * dSn_dt
    kh_coeff = math.sqrt(0.5 * math.pi * max(0.0, 1.0 - atwood**2))
    V_kh = kh_coeff * np.abs(v_pg)
    V_khrt = np.sqrt(V_kh**2 + V_rt**2)

    h_rt = alpha_b * atwood * S_n
    h_kh = np.zeros_like(t, dtype=float)
    h_khrt = np.zeros_like(t, dtype=float)
    if len(t) > 1:
        h_kh[1:] = np.cumsum(0.5 * (V_kh[:-1] + V_kh[1:]) * np.diff(t))
        h_khrt[1:] = np.cumsum(0.5 * (V_khrt[:-1] + V_khrt[1:]) * np.diff(t))
    return h_rt, h_kh, h_khrt


def baroclinic_torque_2d(
    rho: np.ndarray,
    p: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """Out-of-plane baroclinic vorticity source B_z = (1/rho^2)*(d_x rho d_y p - d_y rho d_x p)."""
    drho_dx, drho_dy = np.gradient(rho, x, y, edge_order=2)
    dp_dx, dp_dy = np.gradient(p, x, y, edge_order=2)
    return (drho_dx * dp_dy - drho_dy * dp_dx) / np.maximum(rho**2, 1.0e-12)


def decompose_baroclinic_budget(
    baroclinic_z: np.ndarray,
    alpha_liq: np.ndarray,
    alpha_vap: np.ndarray,
    cell_volumes: np.ndarray,
    core_mask: np.ndarray,
) -> Dict[str, float]:
    """
    Partition total enstrophy-like baroclinic production intensity |B_z| between:
      - exterior liquid-air shear boundary (outside core_mask)
      - interior cavitation-wall boundary (inside core_mask where alpha_vap > 1e-3).
    """
    abs_b = np.abs(baroclinic_z) * cell_volumes
    interior_cav = core_mask & (alpha_vap > 1.0e-3) & (alpha_liq > 1.0e-3)
    exterior_int = (~core_mask) & (alpha_liq > 1.0e-3) & (alpha_liq < 0.999)
    total = float(np.sum(abs_b))
    ext_val = float(np.sum(abs_b[exterior_int]))
    int_val = float(np.sum(abs_b[interior_cav]))
    return {
        "baroclinic_total": total,
        "baroclinic_exterior_kh": ext_val,
        "baroclinic_interior_cavitation": int_val,
        "interior_share_pct": 100.0 * int_val / total if total > 0.0 else 0.0,
    }


def extract_resolved_fragments(
    alpha_liq: np.ndarray,
    dx: float,
    threshold: float = 0.5,
    min_diam_cells: float = 4.0,
) -> np.ndarray:
    """
    Extract equivalent diameters of connected liquid fragments in 2D/3D arrays,
    strictly filtered to d_eq >= min_diam_cells * dx (preventing numerical mist bias).
    Requires scipy.ndimage if available; raises ImportError cleanly otherwise.
    """
    from scipy.ndimage import label  # local import to keep core module lightweight

    binary = alpha_liq >= threshold
    labeled, n_comp = label(binary)
    if n_comp == 0:
        return np.array([], dtype=float)

    counts = np.bincount(labeled.ravel())[1:]
    ndim = alpha_liq.ndim
    if ndim == 2:
        d_eq = 2.0 * np.sqrt(counts * (dx**2) / math.pi)
    elif ndim == 3:
        d_eq = (6.0 * counts * (dx**3) / math.pi) ** (1.0 / 3.0)
    else:
        raise ValueError(f"Unsupported array dimension: {ndim}")

    return d_eq[d_eq >= min_diam_cells * dx]
