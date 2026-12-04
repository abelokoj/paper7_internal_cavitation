#!/usr/bin/env python3
"""
Phase 1 Validation Case V1-B:
2D Axisymmetric Shock-Droplet Wave Focusing & Gas-Phase Growth (Spherical & Oblate).

Reproduces:
  - Biasiori-Poulanges & El-Rabii (Phys. Fluids 33, 097104, 2021):
    spherical droplet caustic focusing (x_cusp = n/(3n-1)*a, t_f, Ms > 1.7 threshold).
  - Valeras et al. (IJMF 199, 105700, 2026):
    deformed oblate vs. spherical droplet at D_eq = 4 mm (Ms = 4.0) & 8 mm (Ms = 2.4-4.4),
    initial GVF_0 = 1e-6.

Usage with MFC 5.0:
  ./mfc.sh run ../../cases/stage1_validation/v1b_valeras_axisym_droplet.py \\
      -- --mach 4.0 --d-mm 4.0 --aspect-ratio 0.82 --gvf 1e-6 --cells-per-d 200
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
    acoustic_transit_time,
    caustic_cusp_prediction,
    mfc_stretched_bounds,
    rankine_hugoniot,
)


def build_case(args: argparse.Namespace) -> dict:
    D_eq = args.d_mm * 1.0e-3
    p0 = 1.0e5
    T0 = 300.0

    # Volume-preserving oblate/prolate ellipse:
    # V_sphere = (4/3)*pi*(D_eq/2)^3 = (4/3)*pi * a_x * b_r^2
    # aspect_ratio = a_x / b_r (< 1 oblate / raindrop flattened along shock axis)
    ar = args.aspect_ratio
    b_r = 0.5 * D_eq * (ar ** (-1.0 / 3.0))
    a_x = ar * b_r

    if args.mode == "3fluid_ptg":
        f_liq, f_vap, f_air = WATER_LIQ_PTG, WATER_VAP_PTG, AIR_PTG
        rho_l = f_liq.density_from_pT(p0, T0)
        rho_v = f_vap.density_from_pT(p0, T0)
        rho_a = f_air.density_from_pT(p0, T0)
    else:
        f_liq, f_vap, f_air = WATER_DAMIANOS_2026, None, AIR_DAMIANOS_2026
        rho_l, rho_v, rho_a = f_liq.rho_ref, 0.0, f_air.rho_ref

    c_w = f_liq.sound_speed(p0, rho_l)
    sh = rankine_hugoniot(args.mach, p1=p0, rho1=rho_a, gamma=f_air.gamma)
    tau_ac = acoustic_transit_time(D_eq, c_w)
    t_end = args.tstar_end * tau_ac

    # Exact analytical k=2 caustic cusp location for spherical probe placement
    x_cusp, _ = caustic_cusp_prediction(0.5 * D_eq, sh.Us, c_w, k=2)

    # Axisymmetric domain matching Valeras (2026): 3D x 1.5D (with extra buffer)
    xb, xe = -1.5 * D_eq, 2.5 * D_eq
    yb, ye = 0.0, 1.5 * D_eq

    cells_d = args.cells_per_d
    Nx = int(round(2.5 * cells_d))
    Ny = int(round(1.0 * cells_d))

    eps_bg = 1.0e-12 if args.mode == "3fluid_ptg" else 1.0e-8
    gvf = max(args.gvf, eps_bg)

    if args.mode == "3fluid_ptg":
        num_fluids = 3
        relax_cfg = {
            "relax": "T",
            "relax_model": 6,
            "palpha_eps": 1.0e-8,
            "ptgalpha_eps": 1.0e-2,
        }
        a_vap_seed = max(args.vap_seed, 1.0e-8)
        a_liq_drop = 1.0 - gvf - a_vap_seed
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
    else:
        num_fluids = 2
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

    # Geometry 2 = circle (ar == 1), Geometry 5 = ellipse (ar != 1) in MFC 2D axisymmetric
    if abs(ar - 1.0) < 1.0e-6:
        drop_geom = {
            "patch_icpp(3)%geometry": 2,
            "patch_icpp(3)%radius": 0.5 * D_eq,
        }
    else:
        drop_geom = {
            "patch_icpp(3)%geometry": 5,
            "patch_icpp(3)%radii(1)": a_x,
            "patch_icpp(3)%radii(2)": b_r,
        }

    x_shock = -a_x - 0.1 * D_eq

    ax_s, xa_s, xb_s, lx_s = 4.0, -0.75 * D_eq, 0.75 * D_eq, 2
    ay_s, ya_s, yb_s, ly_s = 4.0, -0.75 * D_eq, 0.75 * D_eq, 2
    xs_min, xs_max = mfc_stretched_bounds(xb, xe, ax_s, xa_s, xb_s, lx_s)
    ys_min, ys_max = mfc_stretched_bounds(yb, ye, ay_s, ya_s, yb_s, ly_s)
    lx_cover = 2.0 * (xs_max - xs_min)
    ly_cover = 2.0 * (ys_max - ys_min)
    lx_shock = 2.0 * (x_shock - xs_min)

    return {
        "run_time_info": "T",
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
        "cyl_coord": "T",
        "cfl_adap_dt": "T",
        "cfl_target": args.cfl,
        "n_start": 0,
        "t_stop": t_end,
        "t_save": t_end / args.n_saves,
        "num_patches": 3,
        "model_eqns": args.model_eqns,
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
        **relax_cfg,
        # Centerline probes: droplet center and theoretical caustic cusp
        "probe_wrt": "T",
        "fd_order": 2,
        "num_probes": 2,
        "probe(1)%x": 0.0,
        "probe(1)%y": 0.0,
        "probe(2)%x": x_cusp,
        "probe(2)%y": 0.0,
        "format": 1,
        "precision": 2,
        "prim_vars_wrt": "T",
        "parallel_io": "T",
        # Patch 1: Ambient air (covers full stretched domain)
        "patch_icpp(1)%geometry": 3,
        "patch_icpp(1)%x_centroid": 0.5 * (xs_min + xs_max),
        "patch_icpp(1)%y_centroid": 0.5 * (ys_min + ys_max),
        "patch_icpp(1)%length_x": lx_cover,
        "patch_icpp(1)%length_y": ly_cover,
        "patch_icpp(1)%vel(1)": 0.0,
        "patch_icpp(1)%vel(2)": 0.0,
        "patch_icpp(1)%pres": p0,
        **p1_a,
        # Patch 2: Post-shock air (exact right face at x_shock)
        "patch_icpp(2)%geometry": 3,
        "patch_icpp(2)%alter_patch(1)": "T",
        "patch_icpp(2)%x_centroid": x_shock - 0.5 * lx_shock,
        "patch_icpp(2)%y_centroid": 0.5 * (ys_min + ys_max),
        "patch_icpp(2)%length_x": lx_shock,
        "patch_icpp(2)%length_y": ly_cover,
        "patch_icpp(2)%vel(1)": sh.u2,
        "patch_icpp(2)%vel(2)": 0.0,
        "patch_icpp(2)%pres": sh.p2,
        **p2_a,
        # Patch 3: Spherical or oblate droplet
        **drop_geom,
        "patch_icpp(3)%alter_patch(1)": "T",
        "patch_icpp(3)%x_centroid": 0.0,
        "patch_icpp(3)%y_centroid": 0.0,
        "patch_icpp(3)%vel(1)": 0.0,
        "patch_icpp(3)%vel(2)": 0.0,
        "patch_icpp(3)%pres": p0,
        **p3_a,
        **fluids_cfg,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="v1b_valeras_axisym_droplet",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mfc", type=json.loads, default="{}", metavar="DICT")
    parser.add_argument("--mach", type=float, default=4.0, help="Incident shock Mach number (2.4-4.4)")
    parser.add_argument("--d-mm", type=float, default=4.0, help="Equivolumetric droplet diameter [mm]")
    parser.add_argument("--aspect-ratio", type=float, default=1.0, help="a_x / b_r (1.0=sphere, <1=oblate)")
    parser.add_argument("--gvf", type=float, default=1.0e-6, help="Initial internal gas volume fraction")
    parser.add_argument("--vap-seed", type=float, default=1.0e-6, help="Initial vapor seed (3fluid_ptg)")
    parser.add_argument("--mode", choices=["2fluid", "3fluid_ptg"], default="2fluid")
    parser.add_argument("--model-eqns", type=int, choices=[2, 3], default=2)
    parser.add_argument("--cells-per-d", type=int, default=200)
    parser.add_argument("--tstar-end", type=float, default=2.0, help="End time in acoustic transits D_eq / c_w")
    parser.add_argument("--n-saves", type=int, default=80)
    parser.add_argument("--cfl", type=float, default=0.2)
    args = parser.parse_args()
    print(json.dumps(build_case(args)))


if __name__ == "__main__":
    main()
