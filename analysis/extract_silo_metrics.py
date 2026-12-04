#!/usr/bin/env python3
"""
Silo/HDF5 Field Extractor & Archive Summarizer for Paper 7 (MFC 5.0).

Reads MFC 5.0 `silo_hdf5/p*/<step>.silo` files directly via `h5py` (no external
VisIt/PySilo dependency needed), stitches all MPI rank subdomains onto the full
2D planar or 2D axisymmetric grid, and computes:
  - Stage I V1-A: 5.54 mm PCB 113B24 diaphragm-averaged front/rear pressures,
    peak tension, and droplet-integrated gas/vapor void fraction V*(t).
  - Stage I V1-B: Axisymmetric (2*pi*r dr dx) droplet-integrated cavitation void
    V*(t) for spherical and oblate droplets (Valeras et al. IJMF 2026).
  - Stage II V2-A & Coupled Stage I-II: Droplet center-of-mass trajectory
    x_cm(tau)/D0, drift velocity u_cm(tau)/u_g, cross-stream flattening Dy/D0,
    streamwise stretch Dx/D0, liquid mass retention, void fraction V*(tau), and
    interior vs. exterior baroclinic vorticity integrals.

Outputs compact, git-friendly JSON + CSV summaries (plus optional PNG field
snapshots) into `--out-dir` so raw multi-GB Silo/restart dumps can be archived
or cleaned safely.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re
import shutil
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np


def _resolve_silo_dataset(h5file: h5py.File, grp_or_ds) -> np.ndarray:
    """Resolve an HDF5 Silo variable group or dataset into a NumPy array."""
    if isinstance(grp_or_ds, h5py.Dataset):
        arr = grp_or_ds[()]
        if arr.dtype.kind in ("S", "O", "U") and arr.size == 1:
            ref = arr.flat[0]
            if isinstance(ref, bytes):
                ref = ref.decode("utf-8", errors="ignore")
            if isinstance(ref, str) and ref in h5file:
                return np.asarray(h5file[ref][()], dtype=np.float64)
        return np.asarray(arr, dtype=np.float64)

    # Silo HDF5 stores quadvar/quadmesh metadata as a Group whose `data` member
    # is either a Dataset or a string link (e.g. '/.silo/#000005')
    if isinstance(grp_or_ds, h5py.Group):
        for key in ("data", "value0", "dims"):
            if key in grp_or_ds:
                obj = grp_or_ds[key]
                if isinstance(obj, h5py.Dataset):
                    raw = obj[()]
                    if raw.dtype.kind in ("S", "O", "U"):
                        ref = raw.flat[0]
                        if isinstance(ref, bytes):
                            ref = ref.decode("utf-8", errors="ignore")
                        ref = ref.strip("\x00")
                        if ref in h5file:
                            return np.asarray(h5file[ref][()], dtype=np.float64)
                    else:
                        return np.asarray(raw, dtype=np.float64)
    raise KeyError(f"Could not resolve Silo dataset for {grp_or_ds}")


def _read_silo_coords_2d(h5file: h5py.File) -> Tuple[np.ndarray, np.ndarray]:
    """Read 1D cell-boundary coordinate arrays (x_cb, y_cb) from one MFC rank .silo file."""
    if "rectilinear_grid" in h5file and isinstance(h5file["rectilinear_grid"], h5py.Group):
        g = h5file["rectilinear_grid"]
        coords = []
        for k in ("coord0", "coord1", "x", "y"):
            if k in g:
                coords.append(_resolve_silo_dataset(h5file, g[k]).ravel())
        if len(coords) >= 2:
            return coords[0], coords[1]

    # Fallback: MFC always writes .silo/#000001 (x_cb) and .silo/#000002 (y_cb)
    if ".silo" in h5file:
        s = h5file[".silo"]
        one_d = [k for k in sorted(s.keys()) if isinstance(s[k], h5py.Dataset) and s[k].ndim == 1]
        if len(one_d) >= 2:
            return np.asarray(s[one_d[0]][()], dtype=np.float64), np.asarray(s[one_d[1]][()], dtype=np.float64)

    raise KeyError("Could not locate 2D rectilinear_grid coordinates in Silo file")


def _read_silo_rank_2d(filepath: str, var_names: List[str]) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Read coordinates and requested 2D cell-centered variables from one rank Silo file."""
    with h5py.File(filepath, "r") as f:
        x_cb, y_cb = _read_silo_coords_2d(f)
        nx, ny = len(x_cb) - 1, len(y_cb) - 1
        fields: Dict[str, np.ndarray] = {}
        for name in var_names:
            if name not in f:
                continue
            arr = _resolve_silo_dataset(f, f[name])
            # Silo Fortran order vs HDF5 C order: match (nx, ny)
            if arr.shape == (ny, nx):
                arr = arr.T
            elif arr.shape != (nx, ny) and arr.size == nx * ny:
                arr = arr.reshape((ny, nx)).T
            fields[name] = arr
    return x_cb, y_cb, fields


def stitch_silo_step_2d(
    silo_dir: str,
    step: int,
    var_names: List[str],
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Stitch all MPI rank files `silo_dir/p*/<step>.silo` onto one global 2D grid."""
    rank_files = sorted(
        glob.glob(os.path.join(silo_dir, "p*", f"{step}.silo")),
        key=lambda p: int(re.search(r"p(\d+)", os.path.basename(os.path.dirname(p))).group(1)),
    )
    if not rank_files:
        raise FileNotFoundError(f"No Silo files found for step {step} in {silo_dir}")

    tiles = []
    xs_all, ys_all = [], []
    for rf in rank_files:
        x_cb, y_cb, flds = _read_silo_rank_2d(rf, var_names)
        tiles.append((x_cb, y_cb, flds))
        xs_all.append(x_cb)
        ys_all.append(y_cb)

    # Deduplicate shared rank boundary coordinates with floating-point tolerance
    def _unique_sorted(arrays: List[np.ndarray], tol: float = 1.0e-11) -> np.ndarray:
        vals = np.sort(np.concatenate(arrays))
        keep = [vals[0]]
        for v in vals[1:]:
            if abs(v - keep[-1]) > tol * max(1.0, abs(v)):
                keep.append(v)
        return np.asarray(keep, dtype=np.float64)

    x_glb = _unique_sorted(xs_all)
    y_glb = _unique_sorted(ys_all)
    nx_g, ny_g = len(x_glb) - 1, len(y_glb) - 1

    stitched: Dict[str, np.ndarray] = {
        k: np.zeros((nx_g, ny_g), dtype=np.float64)
        for k in var_names
        if any(k in t[2] for t in tiles)
    }

    for x_cb, y_cb, flds in tiles:
        i0 = int(np.argmin(np.abs(x_glb - x_cb[0])))
        j0 = int(np.argmin(np.abs(y_glb - y_cb[0])))
        nx, ny = len(x_cb) - 1, len(y_cb) - 1
        for k, arr in flds.items():
            stitched[k][i0 : i0 + nx, j0 : j0 + ny] = arr

    return x_glb, y_glb, stitched


def list_silo_steps(silo_dir: str) -> List[int]:
    p0_dir = os.path.join(silo_dir, "p0")
    if not os.path.isdir(p0_dir):
        p_dirs = sorted(glob.glob(os.path.join(silo_dir, "p*")))
        if not p_dirs:
            return []
        p0_dir = p_dirs[0]
    steps = []
    for path in glob.glob(os.path.join(p0_dir, "*.silo")):
        stem = os.path.splitext(os.path.basename(path))[0]
        if stem.isdigit():
            steps.append(int(stem))
    return sorted(steps)


def analyze_run(
    run_dir: str,
    out_dir: Optional[str] = None,
    plot_step: Optional[int] = None,
) -> Dict[str, object]:
    """Extract complete Stage I + Stage II field metrics across all saved Silo snapshots."""
    case_path = os.path.join(run_dir, "case.json")
    case = {}
    if os.path.isfile(case_path):
        with open(case_path, "r", encoding="utf-8") as fh:
            case = json.load(fh)

    num_fluids = int(case.get("num_fluids", 2))
    cyl_coord = str(case.get("cyl_coord", "F")).upper() == "T"
    t_save = float(case.get("t_save", 0.0))
    t_stop = float(case.get("t_stop", 0.0))

    # Infer characteristic droplet/column diameter D0
    if "patch_icpp(3)%radius" in case:
        D0 = 2.0 * float(case["patch_icpp(3)%radius"])
    elif "patch_icpp(3)%radii(1)" in case and "patch_icpp(3)%radii(2)" in case:
        ax = float(case["patch_icpp(3)%radii(1)"])
        br = float(case["patch_icpp(3)%radii(2)"])
        D0 = 2.0 * ((ax * br * br) ** (1.0 / 3.0))
    else:
        D0 = 22.0e-3

    u_g = float(case.get("patch_icpp(2)%vel(1)", 1.0))
    rho_l0 = float(case.get("patch_icpp(3)%alpha_rho(1)", 1000.0)) / max(float(case.get("patch_icpp(3)%alpha(1)", 1.0)), 1.0e-12)
    rho_g2 = float(case.get(f"patch_icpp(2)%alpha_rho({num_fluids})", 3.0)) / max(float(case.get(f"patch_icpp(2)%alpha({num_fluids})", 1.0)), 1.0e-12)
    t_star = (D0 / max(abs(u_g), 1.0e-12)) * math.sqrt(max(rho_l0 / max(rho_g2, 1.0e-12), 1.0))

    silo_dir = os.path.join(run_dir, "silo_hdf5")
    steps = list_silo_steps(silo_dir)
    if not steps:
        raise FileNotFoundError(f"No Silo snapshots found under {silo_dir}")

    req_vars = ["pres", "vel1", "vel2", "alpha1", "alpha_rho1"]
    if num_fluids >= 2:
        req_vars += ["alpha2", "alpha_rho2"]
    if num_fluids >= 3:
        req_vars += ["alpha3", "alpha_rho3"]

    rows: List[Dict[str, float]] = []
    v_drop_0 = None
    m_liq_0 = None

    # Diaphragm mask parameters for 22 mm Sembian/Damianos benchmark
    is_sembian = (not cyl_coord) and abs(D0 - 22.0e-3) < 2.0e-3
    diaph_r = 0.5 * 5.54e-3
    x_front = -0.5 * D0 + 5.0e-3
    x_rear = -0.5 * D0 + 18.0e-3

    for step in steps:
        x_cb, y_cb, flds = stitch_silo_step_2d(silo_dir, step, req_vars)
        x_cc = 0.5 * (x_cb[:-1] + x_cb[1:])
        y_cc = 0.5 * (y_cb[:-1] + y_cb[1:])
        dx = np.diff(x_cb)
        dy = np.diff(y_cb)
        X, Y = np.meshgrid(x_cc, y_cc, indexing="ij")
        DX, DY = np.meshgrid(dx, dy, indexing="ij")

        # Cell volume: 2*pi*r*dr*dx for axisymmetric, 2*dx*dy (mirrored half-domain) for planar 2D
        if cyl_coord:
            dV = 2.0 * math.pi * np.maximum(Y, 0.0) * DX * DY
        else:
            dV = 2.0 * DX * DY

        p = flds["pres"]
        u = flds["vel1"]
        a1 = flds["alpha1"]
        ar1 = flds["alpha_rho1"]
        rho = ar1.copy()
        for k in range(2, num_fluids + 1):
            if f"alpha_rho{k}" in flds:
                rho = rho + flds[f"alpha_rho{k}"]

        a_vap = flds["alpha2"] if (num_fluids >= 3 and "alpha2" in flds) else np.zeros_like(a1)
        a_air = flds[f"alpha{num_fluids}"] if f"alpha{num_fluids}" in flds else (1.0 - a1)

        # Droplet interior mask: liquid-bearing cells (alpha_1 >= 0.05) + enclosed cavities
        drop_mask = a1 >= 0.05
        # Liquid mass and center-of-mass kinematics
        m_liq = float(np.sum(ar1 * dV))
        if m_liq_0 is None:
            m_liq_0 = max(m_liq, 1.0e-30)
            v_drop_0 = max(float(np.sum(dV[drop_mask])), 1.0e-30)

        x_cm = float(np.sum(X * ar1 * dV) / max(m_liq, 1.0e-30))
        u_cm = float(np.sum(u * ar1 * dV) / max(m_liq, 1.0e-30))

        # Geometric extents (alpha_1 >= 0.05)
        if np.any(drop_mask):
            Dx = float(np.max(X[drop_mask]) - np.min(X[drop_mask]))
            Dy = float(2.0 * np.max(Y[drop_mask]))
            v_drop = float(np.sum(dV[drop_mask]))
            v_vap_drop = float(np.sum(a_vap[drop_mask] * dV[drop_mask]))
            v_gas_drop = float(np.sum((1.0 - a1[drop_mask]) * dV[drop_mask]))
            p_min_drop_bar = float(np.min(p[drop_mask])) / 1.0e5
            p_max_drop_bar = float(np.max(p[drop_mask])) / 1.0e5
        else:
            Dx, Dy, v_drop, v_vap_drop, v_gas_drop = 0.0, 0.0, 0.0, 0.0, 0.0
            p_min_drop_bar, p_max_drop_bar = float("nan"), float("nan")

        # Total vapor volume across the entire domain normalized by V_drop_0 (captures cavities where alpha_1 < 0.05)
        v_vap_total = float(np.sum(a_vap * dV))
        V_star_vap = v_vap_total / v_drop_0
        V_star_void = v_gas_drop / max(v_drop, 1.0e-30)

        # Baroclinic vorticity production |grad(rho) x grad(p)| / rho^2
        drho_dx, drho_dy = np.gradient(rho, x_cc, y_cc, edge_order=1)
        dp_dx, dp_dy = np.gradient(p, x_cc, y_cc, edge_order=1)
        baro = np.abs(drho_dx * dp_dy - drho_dy * dp_dx) / np.maximum(rho * rho, 1.0e-12)
        baro_int = float(np.sum(baro[a1 >= 0.5] * dV[a1 >= 0.5])) if np.any(a1 >= 0.5) else 0.0
        baro_ext = float(np.sum(baro[(a1 >= 0.01) & (a1 < 0.5)] * dV[(a1 >= 0.01) & (a1 < 0.5)]))

        t_phys = step * t_save if t_save > 0.0 else (step * t_stop / max(steps[-1], 1))
        row: Dict[str, float] = {
            "step": float(step),
            "t_us": t_phys * 1.0e6,
            "tau": t_phys / max(t_star, 1.0e-30),
            "x_cm_over_D0": x_cm / D0,
            "u_cm_over_ug": u_cm / max(abs(u_g), 1.0e-12),
            "Dx_over_D0": Dx / D0,
            "Dy_over_D0": Dy / D0,
            "M_liq_frac": m_liq / m_liq_0,
            "V_star_vap": V_star_vap,
            "V_star_void_in_drop": V_star_void,
            "p_min_drop_bar": p_min_drop_bar,
            "p_max_drop_bar": p_max_drop_bar,
            "baro_int": baro_int,
            "baro_ext": baro_ext,
        }

        if is_sembian:
            m_front = (X - x_front) ** 2 + Y**2 <= diaph_r**2
            m_rear = (X - x_rear) ** 2 + Y**2 <= diaph_r**2
            row["P_front_diaph_bar"] = float(np.mean(p[m_front])) / 1.0e5 if np.any(m_front) else float("nan")
            row["P_rear_diaph_bar"] = float(np.mean(p[m_rear])) / 1.0e5 if np.any(m_rear) else float("nan")

        rows.append(row)

    # Summary record
    run_name = os.path.basename(os.path.abspath(run_dir))
    summary: Dict[str, object] = {
        "run_name": run_name,
        "num_fluids": num_fluids,
        "cyl_coord": cyl_coord,
        "D0_mm": D0 * 1.0e3,
        "t_star_us": t_star * 1.0e6,
        "n_snapshots": len(rows),
        "t_end_us": rows[-1]["t_us"],
        "tau_end": rows[-1]["tau"],
        "V_star_vap_max": max(r["V_star_vap"] for r in rows),
        "t_V_star_vap_max_us": max(rows, key=lambda r: r["V_star_vap"])["t_us"],
        "V_star_void_max": max(r["V_star_void_in_drop"] for r in rows),
        "p_min_drop_bar": min(r["p_min_drop_bar"] for r in rows),
        "p_max_drop_bar": max(r["p_max_drop_bar"] for r in rows),
        "x_cm_final_over_D0": rows[-1]["x_cm_over_D0"],
        "Dy_max_over_D0": max(r["Dy_over_D0"] for r in rows),
        "M_liq_final_frac": rows[-1]["M_liq_frac"],
        "baro_int_peak": max(r["baro_int"] for r in rows),
        "baro_ext_peak": max(r["baro_ext"] for r in rows),
    }

    if is_sembian:
        pf_max = max(r["P_front_diaph_bar"] for r in rows)
        pr_max = max(r["P_rear_diaph_bar"] for r in rows)
        summary["P_front_diaph_max_bar"] = pf_max
        summary["P_rear_diaph_max_bar"] = pr_max
        summary["diaph_attenuation_pct"] = 100.0 * (pf_max - pr_max) / pf_max if pf_max > 0.0 else float("nan")

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f"{run_name}_summary.json"), "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        with open(os.path.join(out_dir, f"{run_name}_timeseries.csv"), "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        # Archive tiny probe files & case.json alongside summary
        for pf in sorted(glob.glob(os.path.join(run_dir, "D", "probe*_prim.dat"))):
            shutil.copy2(pf, os.path.join(out_dir, f"{run_name}_{os.path.basename(pf)}"))
        if os.path.isfile(case_path):
            shutil.copy2(case_path, os.path.join(out_dir, f"{run_name}_case.json"))

        if plot_step is not None:
            _save_snapshot_plot(silo_dir, plot_step, D0, num_fluids, run_name, out_dir)

    return summary


def _save_snapshot_plot(
    silo_dir: str,
    step: int,
    D0: float,
    num_fluids: int,
    run_name: str,
    out_dir: str,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    req = ["pres", "alpha1"] + (["alpha2"] if num_fluids >= 3 else [])
    x_cb, y_cb, flds = stitch_silo_step_2d(silo_dir, step, req)
    x_cc = 0.5 * (x_cb[:-1] + x_cb[1:]) / D0
    y_cc = 0.5 * (y_cb[:-1] + y_cb[1:]) / D0

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=180, constrained_layout=True)
    im0 = axes[0].pcolormesh(x_cc, y_cc, flds["pres"].T / 1.0e5, shading="auto", cmap="RdBu_r")
    axes[0].set_title(f"{run_name} (step {step}): Pressure [bar]")
    axes[0].set_xlim(-1.0, 1.5)
    axes[0].set_ylim(0.0, 1.2)
    axes[0].set_xlabel(r"$x / D_0$")
    axes[0].set_ylabel(r"$y / D_0$")
    fig.colorbar(im0, ax=axes[0], label="p [bar]")

    second_key = "alpha2" if (num_fluids >= 3 and "alpha2" in flds) else "alpha1"
    label = r"$\alpha_{\mathrm{vap}}$" if second_key == "alpha2" else r"$\alpha_{\mathrm{liq}}$"
    im1 = axes[1].pcolormesh(x_cc, y_cc, flds[second_key].T, shading="auto", cmap="viridis")
    axes[1].set_title(f"{run_name} (step {step}): {second_key}")
    axes[1].set_xlim(-1.0, 1.5)
    axes[1].set_ylim(0.0, 1.2)
    axes[1].set_xlabel(r"$x / D_0$")
    axes[1].set_ylabel(r"$y / D_0$")
    fig.colorbar(im1, ax=axes[1], label=label)

    fig.savefig(os.path.join(out_dir, f"{run_name}_step{step}.png"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Paper 7 Stage I/II metrics from MFC Silo/HDF5 snapshots.")
    parser.add_argument("run_dir", help="MFC run directory containing silo_hdf5/ and case.json")
    parser.add_argument("--out-dir", type=str, default=None, help="Directory to write compact JSON/CSV/probe archives")
    parser.add_argument("--plot-step", type=int, default=None, help="Optional snapshot index to render PNG")
    args = parser.parse_args()

    summary = analyze_run(args.run_dir, out_dir=args.out_dir, plot_step=args.plot_step)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
