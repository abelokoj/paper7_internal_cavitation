#!/usr/bin/env python3
"""
Stage I Cavitation & Wave-Focusing Diagnostics for Paper 7.

Loads MFC probe time series (`probe1_prim.dat`, `probe2_prim.dat`, ...) and 2D/3D
field snapshots to evaluate:
  - Peak pressures at x = 5 mm (front) and x = 18 mm (rear) and attenuation %
    against Sembian et al. (Phys. Fluids 2016) & Damianos et al. (IJMF 2026).
  - Effective internal shock speed between sensors (13 mm separation).
  - Focusing of Reflected Expansion wave (FREx) peak tension & timing.
  - Droplet-integrated gas/vapor void fraction V*(t*) against Valeras et al. (IJMF 2026).
  - Analytical ray-tracing caustic cusp x_cusp and focus time t_f
    against Biasiori-Poulanges & El-Rabii (Phys. Fluids 2021).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Verified Published Stage I Benchmark Reference Tables (from extracted PDFs)
# ---------------------------------------------------------------------------

SEMBIAN_2016_EXP = {
    "M2.4": {
        "P_inc_bar": 6.49,
        "P_refl_bar": 13.10,
        "P_front_5mm_bar": 19.60,
        "P_rear_18mm_bar": 7.89,
        "attenuation_pct": 59.74,
        "wave_speed_m_s": 1681.0,
        "frex_dist_from_rear_mm": 4.2,
        "frex_pmin_cfd_bar": -23.29,
    },
    "M1.75": {
        "P_inc_bar": 3.39,
        "P_refl_bar": 6.15,
        "P_front_5mm_bar": 6.27,
        "P_rear_18mm_bar": 2.31,
        "attenuation_pct": 63.16,
        "frex_dist_from_rear_mm": 4.2,
        "frex_pmin_cfd_bar": -4.24,
    },
}

# Damianos et al. (IJMF 194, 2026, Table 2) — Ms = 2.4, GVF_0 = 1e-3 relaxation sweep
DAMIANOS_2026_TABLE2_GVF1E3 = [
    {"mu": 0.01, "P5_bar": 20.32, "P18_bar": 12.81, "att_pct": 36.95},
    {"mu": 0.05, "P5_bar": 18.53, "P18_bar": 8.99,  "att_pct": 51.48},
    {"mu": 0.25, "P5_bar": 17.57, "P18_bar": 6.94,  "att_pct": 60.50},
    {"mu": 0.50, "P5_bar": 19.60, "P18_bar": 8.305, "att_pct": 57.62},
    {"mu": 1.00, "P5_bar": 20.32, "P18_bar": 9.59,  "att_pct": 52.80},
    {"mu": float("inf"), "P5_bar": 20.91, "P18_bar": 10.52, "att_pct": 49.67},
]

# Valeras et al. (IJMF 199, 2026, Table 1) — D_eq = 8 mm, GVF_0 = 1e-6, Mach sweep
VALERAS_2026_TABLE1 = [
    {"M": 2.4, "Vu_star": 1.657e-5, "Vd_star": 1.552e-5, "tu_star": 1.0992, "td_star": 1.0927},
    {"M": 2.8, "Vu_star": 7.078e-5, "Vd_star": 7.209e-5, "tu_star": 1.0860, "td_star": 1.0958},
    {"M": 3.2, "Vu_star": 1.759e-4, "Vd_star": 1.861e-4, "tu_star": 1.1370, "td_star": 1.1674},
    {"M": 3.6, "Vu_star": 3.801e-4, "Vd_star": 4.014e-4, "tu_star": 1.2232, "td_star": 1.2310},
    {"M": 4.0, "Vu_star": 6.936e-4, "Vd_star": 7.295e-4, "tu_star": 1.2833, "td_star": 1.2943},
    {"M": 4.4, "Vu_star": 1.105e-3, "Vd_star": 1.164e-3, "tu_star": 1.3234, "td_star": 1.3346},
]


def load_mfc_probe(filepath: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load an MFC ASCII probe file (`t`, state columns...)."""
    data = np.loadtxt(filepath)
    if data.ndim == 1:
        data = data[None, :]
    return data[:, 0], data[:, 1:]


def extract_pressure_column(state_cols: np.ndarray, num_fluids: int = 2, ndim: int = 2) -> np.ndarray:
    """
    In MFC 5.0 primitive probe outputs (`D/probe*_prim.dat`, see
    `src/simulation/m_data_output.fpp` lines 1901, 1916, 1927), the columns
    after `nondim_time` are always:
      - 1D: [rho, u, p]
      - 2D: [rho, u, v, p]
      - 3D: [rho, u, v, w, p, gamma, pi_inf, qv, c, accel]
    regardless of `num_fluids`. Thus mixture pressure always sits at index
    `1 + ndim` in 0-based `state_cols`.
    """
    del num_fluids  # kept for backwards-compatible signature
    p_idx = 1 + ndim
    if p_idx >= state_cols.shape[1]:
        raise IndexError(f"Expected pressure column at index {p_idx}, got shape {state_cols.shape}")
    return state_cols[:, p_idx]


def diaphragm_average_2d(
    x: np.ndarray,
    y: np.ndarray,
    p_field: np.ndarray,
    xc: float,
    yc: float = 0.0,
    diameter: float = 5.54e-3,
) -> float:
    """Surface-average pressure over a circular PCB 113B24 diaphragm (d = 5.54 mm)."""
    r = 0.5 * diameter
    X, Y = np.meshgrid(x, y, indexing="ij")
    mask = (X - xc) ** 2 + (Y - yc) ** 2 <= r**2
    if not np.any(mask):
        return float("nan")
    return float(np.mean(p_field[mask]))


def droplet_void_fraction(
    alpha_gas: np.ndarray,
    alpha_liq: np.ndarray,
    cell_volumes: np.ndarray,
    droplet_mask: Optional[np.ndarray] = None,
    liq_threshold: float = 0.05,
) -> float:
    """Compute droplet-integrated gas/vapor volume fraction V* = int(alpha_g dV) / V_drop."""
    if droplet_mask is None:
        droplet_mask = alpha_liq >= liq_threshold
    v_drop = float(np.sum(cell_volumes[droplet_mask]))
    if v_drop <= 0.0:
        return 0.0
    v_gas = float(np.sum(alpha_gas[droplet_mask] * cell_volumes[droplet_mask]))
    return v_gas / v_drop


def analyze_stage1_probes(
    run_dir: str,
    num_fluids: int = 2,
    ndim: int = 2,
    sensor_sep_m: float = 13.0e-3,
    front_window_us: float = 15.0,
    rear_window_us: float = 22.0,
) -> Dict[str, float]:
    """
    Summarize Stage I shock-passage metrics from MFC probe*_prim.dat files:
      - First transmitted shock peaks (P_front_1st_bar in [0, front_window_us],
        P_rear_1st_bar in [0, rear_window_us]) for Sembian (2016) & Damianos (2026)
        first-peak attenuation and acoustic transit wave speed;
      - Global maximum pressures over the full Stage I record (capturing the ~35 us
        secondary re-compression / cavitation-collapse peak);
      - Minimum tension at Probe 3 (FREx focus).
    """
    probe_files = sorted(glob.glob(os.path.join(run_dir, "**", "probe*_prim.dat"), recursive=True))
    if len(probe_files) < 2:
        raise FileNotFoundError(f"Expected >= 2 MFC probe*_prim.dat files in {run_dir}, found {len(probe_files)}")

    t1, cols1 = load_mfc_probe(probe_files[0])
    t2, cols2 = load_mfc_probe(probe_files[1])
    p1 = extract_pressure_column(cols1, num_fluids=num_fluids, ndim=ndim)
    p2 = extract_pressure_column(cols2, num_fluids=num_fluids, ndim=ndim)

    # First-transit shock peaks (before secondary collapse/re-compression waves)
    mask1 = (t1 * 1.0e6) <= front_window_us
    mask2 = (t2 * 1.0e6) <= rear_window_us
    i1_first = int(np.argmax(p1[mask1])) if np.any(mask1) else int(np.argmax(p1))
    i2_first = int(np.argmax(p2[mask2])) if np.any(mask2) else int(np.argmax(p2))

    # Global peaks over full duration (captures ~35 us 3rd peak)
    i1_max = int(np.argmax(p1))
    i2_max = int(np.argmax(p2))

    p1_bar = float(p1[i1_first]) / 1.0e5
    p2_bar = float(p2[i2_first]) / 1.0e5
    dt_transit = float(t2[i2_first] - t1[i1_first])
    wave_speed = sensor_sep_m / dt_transit if dt_transit > 0.0 else float("nan")
    att_pct = 100.0 * (p1_bar - p2_bar) / p1_bar if p1_bar > 0.0 else float("nan")

    summary: Dict[str, float] = {
        "P_front_1st_bar": p1_bar,
        "t_front_1st_us": float(t1[i1_first]) * 1.0e6,
        "P_rear_1st_bar": p2_bar,
        "t_rear_1st_us": float(t2[i2_first]) * 1.0e6,
        "attenuation_1st_pct": att_pct,
        "wave_speed_m_s": wave_speed,
        "P_front_global_max_bar": float(p1[i1_max]) / 1.0e5,
        "t_front_global_max_us": float(t1[i1_max]) * 1.0e6,
        "P_rear_global_max_bar": float(p2[i2_max]) / 1.0e5,
        "t_rear_global_max_us": float(t2[i2_max]) * 1.0e6,
        "sembian_M24_P_front_err_pct": 100.0 * (p1_bar - SEMBIAN_2016_EXP["M2.4"]["P_front_5mm_bar"]) / SEMBIAN_2016_EXP["M2.4"]["P_front_5mm_bar"],
        "sembian_M24_P_rear_err_pct": 100.0 * (p2_bar - SEMBIAN_2016_EXP["M2.4"]["P_rear_18mm_bar"]) / SEMBIAN_2016_EXP["M2.4"]["P_rear_18mm_bar"],
    }

    if len(probe_files) >= 3:
        t3, cols3 = load_mfc_probe(probe_files[2])
        p3 = extract_pressure_column(cols3, num_fluids=num_fluids, ndim=ndim)
        i3_min = int(np.argmin(p3))
        summary["P_frex_min_bar"] = float(p3[i3_min]) / 1.0e5
        summary["t_frex_min_us"] = float(t3[i3_min]) * 1.0e6

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage I shock-droplet diagnostics for Paper 7.")
    parser.add_argument("run_dir", help="Directory containing MFC probe outputs (D/probe*_prim.dat)")
    parser.add_argument("--num-fluids", type=int, default=2)
    parser.add_argument("--ndim", type=int, default=2)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    result = analyze_stage1_probes(args.run_dir, num_fluids=args.num_fluids, ndim=args.ndim)
    print(json.dumps(result, indent=2))
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)


if __name__ == "__main__":
    main()
