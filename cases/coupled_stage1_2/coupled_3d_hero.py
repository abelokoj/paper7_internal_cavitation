#!/usr/bin/env python3
"""
Phase 2 Hero 3D DNS Case — Coupled Stage I -> Stage II Shock-Droplet Breakup:
Full 3D Cartesian quarter-symmetry or full-sphere simulation on FSU HPC GPU nodes.

Hero comparison matrix at Ms = 2.4 (D0 = 2.0 mm, high Weber number):
  1. Clean baseline:       --gvf 1e-8 --mode 2fluid   (no cavitation, clean RT/KH)
  2. Low-GVF cavitation:   --gvf 1e-5 --mode 3fluid_ptg (strong Stage I cavitation + pTg)
  3. High-GVF attenuated:  --gvf 1e-2 --mode 3fluid_ptg (shock-attenuated regime)

Usage with MFC 5.0 on FSU GPU nodes:
  ./mfc.sh run ../../cases/coupled_stage1_2/coupled_3d_hero.py -n 4 \\
      --case-optimization -- --mach 2.4 --gvf 1e-5 --mode 3fluid_ptg --res-level medium
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from common_physics import (  # noqa: E402
    AIR_DAMIANOS_2026,
    AIR_PTG,
    WATER_DAMIANOS_2026,
    WATER_LIQ_PTG,
    WATER_VAP_PTG,
    mfc_stretched_bounds,
    ranger_nicholls_timescale,
    rankine_hugoniot,
)


def build_case(args: argparse.Namespace) -> dict:
    D0 = args.d_mm * 1.0e-3
    p0 = 101325.0
    T0 = 298.15

    if args.mode == "3fluid_ptg":
        f_liq, f_vap, f_air = WATER_LIQ_PTG, WATER_VAP_PTG, AIR_PTG
        rho_l = f_liq.density_from_pT(p0, T0)
        rho_v = f_vap.density_from_pT(p0, T0)
        rho_a = f_air.density_from_pT(p0, T0)
    else:
        f_liq, f_vap, f_air = WATER_DAMIANOS_2026, None, AIR_DAMIANOS_2026
        rho_l, rho_v, rho_a = f_liq.rho_ref, 0.0, f_air.rho_ref

    sh = rankine_hugoniot(args.mach, p1=p0, rho1=rho_a, gamma=f_air.gamma)
    t_star = ranger_nicholls_timescale(D0, sh.u2, rho_l, sh.rho2)
    t_end = args.tau_end * t_star

    # Quarter-symmetry 3D domain (y >= 0, z >= 0) saves 4x compute while resolving 3D RT modes
    xb, xe = -3.0 * D0, 10.0 * D0
    yb, ye = 0.0, 4.0 * D0
    zb, ze = 0.0, 4.0 * D0

    res_presets = {
        "coarse": (256, 128, 128),   # ~4.2M cells  (fast 1-GPU smoke/grid-level 1)
        "medium": (512, 256, 256),   # ~33.6M cells (4-GPU production hero run)
        "fine": (768, 384, 384),     # ~113M cells  (8-16 GPU converged hero run)
    }
    Nx, Ny, Nz = res_presets[args.res_level]

    eps_bg = 1.0e-12 if args.mode == "3fluid_ptg" else 1.0e-8
    gvf = max(args.gvf, eps_bg)
    x_shock = -0.65 * D0
    StF = 2.0

    if args.mode == "3fluid_ptg":
        num_fluids = 3
        model_eqns = args.model_eqns
        relax_cfg = {
            "relax": "T",
            "relax_model": 6,
            "palpha_eps": 1.0e-8,
            "ptgalpha_eps": 1.0e-2,
        }
        a_vap = max(args.vap_seed, 1.0e-6)
        a_liq = 1.0 - gvf - a_vap
        rho_l_sh = f_liq.density_from_pT(sh.p2, T0 * sh.T2_over_T1)
        rho_v_sh = f_vap.density_from_pT(sh.p2, T0 * sh.T2_over_T1)
        p1_a = {
            "patch_icpp(1)%alpha(1)": eps_bg,
            "patch_icpp(1)%alpha(2)": eps_bg,
            "patch_icpp(1)%alpha(3)": 1.0 - 2.0 * eps_bg,
            "patch_icpp(1)%alpha_rho(1)": eps_bg * rho_l,
            "patch_icpp(1)%alpha_rho(2)": eps_bg * rho_v,
            "patch_icpp(1)%alpha_rho(3)": (1.0 - 2.0 * eps_bg) * rho_a,
        }
        p2_a = {
            "patch_icpp(2)%alpha(1)": eps_bg,
            "patch_icpp(2)%alpha(2)": eps_bg,
            "patch_icpp(2)%alpha(3)": 1.0 - 2.0 * eps_bg,
            "patch_icpp(2)%alpha_rho(1)": eps_bg * rho_l_sh,
            "patch_icpp(2)%alpha_rho(2)": eps_bg * rho_v_sh,
            "patch_icpp(2)%alpha_rho(3)": (1.0 - 2.0 * eps_bg) * sh.rho2,
        }
        p3_a = {
            "patch_icpp(3)%alpha(1)": a_liq,
            "patch_icpp(3)%alpha(2)": a_vap,
            "patch_icpp(3)%alpha(3)": gvf,
            "patch_icpp(3)%alpha_rho(1)": a_liq * rho_l,
            "patch_icpp(3)%alpha_rho(2)": a_vap * rho_v,
            "patch_icpp(3)%alpha_rho(3)": gvf * rho_a,
        }
        fluids_cfg = {}
        fluids_cfg.update(f_liq.mfc_fluid_dict(1, include_thermo=True))
        fluids_cfg.update(f_vap.mfc_fluid_dict(2, include_thermo=True))
        fluids_cfg.update(f_air.mfc_fluid_dict(3, include_thermo=True))
    else:
        num_fluids = 2
        model_eqns = args.model_eqns
        relax_cfg = {}
        p1_a = {
            "patch_icpp(1)%alpha(1)": eps_bg,
            "patch_icpp(1)%alpha(2)": 1.0 - eps_bg,
            "patch_icpp(1)%alpha_rho(1)": eps_bg * rho_l,
            "patch_icpp(1)%alpha_rho(2)": (1.0 - eps_bg) * rho_a,
        }
        p2_a = {
            "patch_icpp(2)%alpha(1)": eps_bg,
            "patch_icpp(2)%alpha(2)": 1.0 - eps_bg,
            "patch_icpp(2)%alpha_rho(1)": eps_bg * rho_l,
            "patch_icpp(2)%alpha_rho(2)": (1.0 - eps_bg) * sh.rho2,
        }
        p3_a = {
            "patch_icpp(3)%alpha(1)": 1.0 - gvf,
            "patch_icpp(3)%alpha(2)": gvf,
            "patch_icpp(3)%alpha_rho(1)": (1.0 - gvf) * rho_l,
            "patch_icpp(3)%alpha_rho(2)": gvf * rho_a,
        }
        fluids_cfg = {}
        fluids_cfg.update(f_liq.mfc_fluid_dict(1, include_thermo=False))
        fluids_cfg.update(f_air.mfc_fluid_dict(2, include_thermo=False))

    ax_s, xa_s, xb_s, lx_s = 3.5, -0.75 * D0, 3.0 * D0, 2
    ay_s, ya_s, yb_s, ly_s = 3.5, -1.5 * D0, 1.5 * D0, 2
    az_s, za_s, zb_s, lz_s = 3.5, -1.5 * D0, 1.5 * D0, 2
    xs_min, xs_max = mfc_stretched_bounds(xb, xe, ax_s, xa_s, xb_s, lx_s)
    ys_min, ys_max = mfc_stretched_bounds(yb, ye, ay_s, ya_s, yb_s, ly_s)
    zs_min, zs_max = mfc_stretched_bounds(zb, ze, az_s, za_s, zb_s, lz_s)
    lx_cover = 2.0 * (xs_max - xs_min)
    ly_cover = 2.0 * (ys_max - ys_min)
    lz_cover = 2.0 * (zs_max - zs_min)
    lx_shock = 2.0 * (x_shock - xs_min)

    return {
        "run_time_info": "T",
        "x_domain%beg": xb,
        "x_domain%end": xe,
        "y_domain%beg": yb,
        "y_domain%end": ye,
        "z_domain%beg": zb,
        "z_domain%end": ze,
        "stretch_x": "T",
        "a_x": ax_s,
        "x_a": xa_s,
        "x_b": xb_s,
        "loops_x": lx_s,
        "stretch_y": "T",
        "a_y": ay_s,
        "y_a": ya_s,
        "y_b": yb_s,
        "loops_y": ly_s,
        "stretch_z": "T",
        "a_z": az_s,
        "z_a": za_s,
        "z_b": zb_s,
        "loops_z": lz_s,
        "m": Nx,
        "n": Ny,
        "p": Nz,
        "cyl_coord": "F",
        "cfl_adap_dt": "T",
        "cfl_target": args.cfl,
        "n_start": 0,
        "t_stop": t_end,
        "t_save": t_end / args.n_saves,
        "num_patches": 3,
        "model_eqns": model_eqns,
        "alt_soundspeed": "F",
        "num_fluids": num_fluids,
        "mpp_lim": "T",
        "mixture_err": "T",
        "time_stepper": 3,
        "weno_order": 3 if args.mode == "3fluid_ptg" else 5,
        "weno_eps": 1.0e-16,
        **({"mapped_weno": "T"} if args.mode == "3fluid_ptg" else {"wenoz": "T"}),
        "riemann_solver": 2,
        "wave_speeds": 1,
        "avg_state": 2,
        "low_Mach": 0,
        "bc_x%beg": -6,
        "bc_x%end": -6,
        "bc_y%beg": -2,
        "bc_y%end": -6,
        "bc_z%beg": -2,
        "bc_z%end": -6,
        **relax_cfg,
        "format": 1,
        "precision": 2,
        "prim_vars_wrt": "T",
        "parallel_io": "T",
        # Patch 1: Ambient air (3D cuboid geometry = 9, covers full stretched domain)
        "patch_icpp(1)%geometry": 9,
        "patch_icpp(1)%x_centroid": 0.5 * (xs_min + xs_max),
        "patch_icpp(1)%y_centroid": 0.5 * (ys_min + ys_max),
        "patch_icpp(1)%z_centroid": 0.5 * (zs_min + zs_max),
        "patch_icpp(1)%length_x": lx_cover,
        "patch_icpp(1)%length_y": ly_cover,
        "patch_icpp(1)%length_z": lz_cover,
        "patch_icpp(1)%vel(1)": 0.0,
        "patch_icpp(1)%vel(2)": 0.0,
        "patch_icpp(1)%vel(3)": 0.0,
        "patch_icpp(1)%pres": p0,
        **p1_a,
        # Patch 2: Post-shock air (exact right face at x_shock)
        "patch_icpp(2)%geometry": 9,
        "patch_icpp(2)%alter_patch(1)": "T",
        "patch_icpp(2)%x_centroid": x_shock - 0.5 * lx_shock,
        "patch_icpp(2)%y_centroid": 0.5 * (ys_min + ys_max),
        "patch_icpp(2)%z_centroid": 0.5 * (zs_min + zs_max),
        "patch_icpp(2)%length_x": lx_shock,
        "patch_icpp(2)%length_y": ly_cover,
        "patch_icpp(2)%length_z": lz_cover,
        "patch_icpp(2)%vel(1)": sh.u2,
        "patch_icpp(2)%vel(2)": 0.0,
        "patch_icpp(2)%vel(3)": 0.0,
        "patch_icpp(2)%pres": sh.p2,
        **p2_a,
        # Patch 3: Spherical droplet (3D sphere geometry = 8)
        "patch_icpp(3)%geometry": 8,
        "patch_icpp(3)%alter_patch(1)": "T",
        "patch_icpp(3)%x_centroid": 0.0,
        "patch_icpp(3)%y_centroid": 0.0,
        "patch_icpp(3)%z_centroid": 0.0,
        "patch_icpp(3)%radius": 0.5 * D0,
        "patch_icpp(3)%vel(1)": 0.0,
        "patch_icpp(3)%vel(2)": 0.0,
        "patch_icpp(3)%vel(3)": 0.0,
        "patch_icpp(3)%pres": p0,
        **p3_a,
        **fluids_cfg,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="coupled_3d_hero",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mfc", type=json.loads, default="{}", metavar="DICT")
    parser.add_argument("--mach", type=float, default=2.4)
    parser.add_argument("--d-mm", type=float, default=2.0)
    parser.add_argument("--gvf", type=float, default=1.0e-5)
    parser.add_argument("--vap-seed", type=float, default=1.0e-6)
    parser.add_argument("--mode", choices=["2fluid", "3fluid_ptg"], default="3fluid_ptg")
    parser.add_argument("--model-eqns", type=int, choices=[2, 3], default=3)
    parser.add_argument("--res-level", choices=["coarse", "medium", "fine"], default="medium")
    parser.add_argument("--tau-end", type=float, default=2.0)
    parser.add_argument("--n-saves", type=int, default=80)
    parser.add_argument("--cfl", type=float, default=0.2)
    args = parser.parse_args()
    print(json.dumps(build_case(args)))


if __name__ == "__main__":
    main()
