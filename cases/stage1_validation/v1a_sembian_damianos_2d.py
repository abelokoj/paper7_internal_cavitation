#!/usr/bin/env python3
"""
Phase 1 Validation Case V1-A:
2D Planar Shock Interacting with a Cylindrical Water Column (D = 22 mm).

Reproduces:
  - Sembian et al. (Phys. Fluids 28, 056102, 2016): Ms = 1.75 & 2.4 experiments
    (P_front = 19.60 bar at x = 5 mm, P_rear = 7.89 bar at x = 18 mm, 59.7% atten.,
     FREx focus at 4.2 mm from downstream boundary = x_center + 6.8 mm).
  - Damianos et al. (IJMF 194, 105478, 2026): Ms = 2.4 gas-nuclei sweep
    GVF_0 in {1e-6, 1e-5, 1e-4, 1e-3, 1e-2}.

Usage with MFC 5.0:
  ./mfc.sh run ../../cases/stage1_validation/v1a_sembian_damianos_2d.py \\
      -- --mach 2.4 --gvf 1e-3 --cells-per-d 200 --mode 2fluid
"""

from __future__ import annotations

import argparse
import json
import math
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
    rankine_hugoniot,
)


def build_case(args: argparse.Namespace) -> dict:
    D = 22.0e-3  # 22 mm cylindrical water column (Sembian 2016; Damianos 2026)
    p0 = 1.01e5  # 1.01 bar ambient pressure
    T0 = 300.0   # 300 K ambient temperature

    if args.mode == "3fluid_ptg":
        f_liq = WATER_LIQ_PTG
        f_vap = WATER_VAP_PTG
        f_air = AIR_PTG
        rho_l = f_liq.density_from_pT(p0, T0)
        rho_v = f_vap.density_from_pT(p0, T0)
        rho_a = f_air.density_from_pT(p0, T0)
    else:
        f_liq = WATER_DAMIANOS_2026
        f_vap = None
        f_air = AIR_DAMIANOS_2026
        rho_l = f_liq.rho_ref
        rho_v = 0.0
        rho_a = f_air.rho_ref

    sh = rankine_hugoniot(args.mach, p1=p0, rho1=rho_a, gamma=f_air.gamma)

    # Half-domain symmetric about y = 0 (cylinder centered at x = 0, y = 0)
    # Leading edge at x = -D/2 (-11 mm), trailing edge at x = +D/2 (+11 mm).
    # Probes matching Sembian (2016) & Damianos (2026):
    #   Probe 1 (front sensor): x = -D/2 + 5 mm = -6.0 mm
    #   Probe 2 (rear sensor):  x = -D/2 + 18 mm = +7.0 mm
    #   Probe 3 (FREx center):  x = +D/2 - 4.2 mm = +6.8 mm
    xb, xe = -2.5 * D, 3.5 * D
    yb, ye = 0.0, 2.0 * D

    # Uniform core over [-0.75 D, +0.75 D] x [0, 0.75 D], stretched outside
    cells_d = args.cells_per_d
    Nx = int(round(3.0 * cells_d))
    Ny = int(round(1.25 * cells_d))

    # Stage I duration: default 45 microseconds (covers FREx at ~20 us & 3rd peak at 35 us)
    t_end = args.tend_us * 1.0e-6
    n_saves = args.n_saves

    eps_bg = 1.0e-12 if args.mode == "3fluid_ptg" else 1.0e-8
    gvf = max(args.gvf, eps_bg)

    if args.mode == "3fluid_ptg":
        num_fluids = 3
        model_eqns = args.model_eqns
        relax_cfg = {
            "relax": "T",
            "relax_model": 6,
            "palpha_eps": 1.0e-8,
            "ptgalpha_eps": 1.0e-2,
        }
        a_vap_seed = max(args.vap_seed, 1.0e-8)
        a_liq_drop = 1.0 - gvf - a_vap_seed
        patch1_alpha = {
            "patch_icpp(1)%alpha(1)": eps_bg,
            "patch_icpp(1)%alpha(2)": eps_bg,
            "patch_icpp(1)%alpha(3)": 1.0 - 2.0 * eps_bg,
            "patch_icpp(1)%alpha_rho(1)": eps_bg * rho_l,
            "patch_icpp(1)%alpha_rho(2)": eps_bg * rho_v,
            "patch_icpp(1)%alpha_rho(3)": (1.0 - 2.0 * eps_bg) * rho_a,
        }
        rho_l_sh = f_liq.density_from_pT(sh.p2, T0 * sh.T2_over_T1)
        rho_v_sh = f_vap.density_from_pT(sh.p2, T0 * sh.T2_over_T1)
        patch2_alpha = {
            "patch_icpp(2)%alpha(1)": eps_bg,
            "patch_icpp(2)%alpha(2)": eps_bg,
            "patch_icpp(2)%alpha(3)": 1.0 - 2.0 * eps_bg,
            "patch_icpp(2)%alpha_rho(1)": eps_bg * rho_l_sh,
            "patch_icpp(2)%alpha_rho(2)": eps_bg * rho_v_sh,
            "patch_icpp(2)%alpha_rho(3)": (1.0 - 2.0 * eps_bg) * sh.rho2,
        }
        patch3_alpha = {
            "patch_icpp(3)%alpha(1)": a_liq_drop,
            "patch_icpp(3)%alpha(2)": a_vap_seed,
            "patch_icpp(3)%alpha(3)": gvf,
            "patch_icpp(3)%alpha_rho(1)": a_liq_drop * rho_l,
            "patch_icpp(3)%alpha_rho(2)": a_vap_seed * rho_v,
            "patch_icpp(3)%alpha_rho(3)": gvf * rho_a,
        }
        fluids_cfg = {}
        fluids_cfg.update(f_liq.mfc_fluid_dict(1, include_thermo=True))
        fluids_cfg.update(f_vap.mfc_fluid_dict(2, include_thermo=True))
        fluids_cfg.update(f_air.mfc_fluid_dict(3, include_thermo=True))
        extra_comp = {}
    else:
        num_fluids = 2
        model_eqns = args.model_eqns
        relax_cfg = {}
        patch1_alpha = {
            "patch_icpp(1)%alpha(1)": eps_bg,
            "patch_icpp(1)%alpha(2)": 1.0 - eps_bg,
            "patch_icpp(1)%alpha_rho(1)": eps_bg * rho_l,
            "patch_icpp(1)%alpha_rho(2)": (1.0 - eps_bg) * rho_a,
        }
        patch2_alpha = {
            "patch_icpp(2)%alpha(1)": eps_bg,
            "patch_icpp(2)%alpha(2)": 1.0 - eps_bg,
            "patch_icpp(2)%alpha_rho(1)": eps_bg * rho_l,
            "patch_icpp(2)%alpha_rho(2)": (1.0 - eps_bg) * sh.rho2,
        }
        patch3_alpha = {
            "patch_icpp(3)%alpha(1)": 1.0 - gvf,
            "patch_icpp(3)%alpha(2)": gvf,
            "patch_icpp(3)%alpha_rho(1)": (1.0 - gvf) * rho_l,
            "patch_icpp(3)%alpha_rho(2)": gvf * rho_a,
        }
        fluids_cfg = {}
        fluids_cfg.update(f_liq.mfc_fluid_dict(1, include_thermo=False))
        fluids_cfg.update(f_air.mfc_fluid_dict(2, include_thermo=False))
        # THINC interface sharpening only allowed in 2-fluid 5-eq model
        extra_comp = {"int_comp": 1} if (args.thinc and model_eqns == 2) else {}

    # Shock initially placed at x = -0.6 * D (0.1 D upstream of leading edge)
    x_shock = -0.6 * D

    # Compute exact post-stretching domain bounds so background & shock patches cover 100% of cells
    ax_s, xa_s, xb_s, lx_s = 4.0, -0.75 * D, 0.75 * D, 2
    ay_s, ya_s, yb_s, ly_s = 4.0, -0.75 * D, 0.75 * D, 2
    xs_min, xs_max = mfc_stretched_bounds(xb, xe, ax_s, xa_s, xb_s, lx_s)
    ys_min, ys_max = mfc_stretched_bounds(yb, ye, ay_s, ya_s, yb_s, ly_s)
    lx_cover = 2.0 * (xs_max - xs_min)
    ly_cover = 2.0 * (ys_max - ys_min)
    lx_shock = 2.0 * (x_shock - xs_min)

    case = {
        "run_time_info": "T",
        # Computational domain
        "x_domain%beg": xb,
        "x_domain%end": xe,
        "y_domain%beg": yb,
        "y_domain%end": ye,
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
        "m": Nx,
        "n": Ny,
        "p": 0,
        "cyl_coord": "F",
        # Adaptive CFL time stepping
        "cfl_adap_dt": "T",
        "cfl_target": args.cfl,
        "n_start": 0,
        "t_stop": t_end,
        "t_save": t_end / n_saves,
        # Algorithm
        "num_patches": 3,
        "model_eqns": model_eqns,
        "alt_soundspeed": "T" if (args.kapila and num_fluids == 2 and model_eqns == 2) else "F",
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
        **relax_cfg,
        **extra_comp,
        # High-frequency pressure probes (5 mm front, 18 mm rear, FREx @ 4.2 mm from rear)
        "probe_wrt": "T",
        "fd_order": 2,
        "num_probes": 3,
        "probe(1)%x": -0.5 * D + 5.0e-3,
        "probe(1)%y": 0.0,
        "probe(2)%x": -0.5 * D + 18.0e-3,
        "probe(2)%y": 0.0,
        "probe(3)%x": 0.5 * D - 4.2e-3,
        "probe(3)%y": 0.0,
        # Output format
        "format": 1,
        "precision": 2,
        "prim_vars_wrt": "T",
        "parallel_io": "T",
        # Patch 1: Quiescent ambient air (covers full stretched domain)
        "patch_icpp(1)%geometry": 3,
        "patch_icpp(1)%x_centroid": 0.5 * (xs_min + xs_max),
        "patch_icpp(1)%y_centroid": 0.5 * (ys_min + ys_max),
        "patch_icpp(1)%length_x": lx_cover,
        "patch_icpp(1)%length_y": ly_cover,
        "patch_icpp(1)%vel(1)": 0.0,
        "patch_icpp(1)%vel(2)": 0.0,
        "patch_icpp(1)%pres": p0,
        **patch1_alpha,
        # Patch 2: Post-shock air state (exact right face at x_shock, covers stretched x_min..x_shock)
        "patch_icpp(2)%geometry": 3,
        "patch_icpp(2)%alter_patch(1)": "T",
        "patch_icpp(2)%x_centroid": x_shock - 0.5 * lx_shock,
        "patch_icpp(2)%y_centroid": 0.5 * (ys_min + ys_max),
        "patch_icpp(2)%length_x": lx_shock,
        "patch_icpp(2)%length_y": ly_cover,
        "patch_icpp(2)%vel(1)": sh.u2,
        "patch_icpp(2)%vel(2)": 0.0,
        "patch_icpp(2)%pres": sh.p2,
        **patch2_alpha,
        # Patch 3: Cylindrical water column seeded with GVF_0
        "patch_icpp(3)%geometry": 2,
        "patch_icpp(3)%alter_patch(1)": "T",
        "patch_icpp(3)%x_centroid": 0.0,
        "patch_icpp(3)%y_centroid": 0.0,
        "patch_icpp(3)%radius": 0.5 * D,
        "patch_icpp(3)%vel(1)": 0.0,
        "patch_icpp(3)%vel(2)": 0.0,
        "patch_icpp(3)%pres": p0,
        **patch3_alpha,
        **fluids_cfg,
    }
    return case


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="v1a_sembian_damianos_2d",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mfc", type=json.loads, default="{}", metavar="DICT")
    parser.add_argument("--mach", type=float, default=2.4, help="Incident shock Mach number (1.75 or 2.4)")
    parser.add_argument("--gvf", type=float, default=1.0e-3, help="Initial internal gas volume fraction GVF_0")
    parser.add_argument("--vap-seed", type=float, default=1.0e-6, help="Initial vapor seed (3fluid_ptg mode)")
    parser.add_argument("--mode", choices=["2fluid", "3fluid_ptg"], default="2fluid")
    parser.add_argument("--model-eqns", type=int, choices=[2, 3], default=2, help="2=5eq, 3=6eq")
    parser.add_argument("--cells-per-d", type=int, default=200, help="Target cells per column diameter D")
    parser.add_argument("--tend-us", type=float, default=45.0, help="Physical end time [microseconds]")
    parser.add_argument("--n-saves", type=int, default=90, help="Number of saved field snapshots")
    parser.add_argument("--cfl", type=float, default=0.2, help="Target CFL number")
    parser.add_argument("--thinc", action="store_true", help="Enable THINC (2fluid 5eq only)")
    parser.add_argument("--kapila", action="store_true", help="Enable Kapila K*div(u) & Wood sound speed (2fluid 5eq only)")
    args = parser.parse_args()
    print(json.dumps(build_case(args)))


if __name__ == "__main__":
    main()
