#!/usr/bin/env python3
"""
Phase 2 Production Case — Coupled Stage I -> Stage II (2D Axisymmetric):
Unified Shock-Induced Internal Cavitation and Multimodal Nonlinear RT/KH Aerobreakup.

Continuously evolves from Stage I acoustic wave refocusing and cavitation nucleation
(t ~ O(us)) through Stage II aerodynamic deformation, core piercing, and KH stripping
(tau = t / t* in [0, 3.5]).

Supports:
  - 3fluid_ptg (default): 3-component diffuse-interface model (1=liquid water,
    2=water vapor, 3=air) with pTg phase-change cavitation (Pelanti & Shyue 2014 EOS)
    AND entrapped non-condensable air nuclei GVF_0.
  - 2fluid: 2-component water + entrapped air nuclei GVF_0 with optional Schmidmayer
    surface tension (--sigma) and THINC interface sharpening (--thinc).

Usage with MFC 5.0:
  ./mfc.sh run ../../cases/coupled_stage1_2/coupled_2d_axisym.py \\
      -- --mach 2.4 --gvf 1e-4 --mode 3fluid_ptg --tau-end 2.5 --cells-per-d 200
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
    caustic_cusp_prediction,
    mfc_stretched_bounds,
    ranger_nicholls_timescale,
    rankine_hugoniot,
)


def build_case(args: argparse.Namespace) -> dict:
    D0 = args.d_mm * 1.0e-3
    p0 = 101325.0
    T0 = 298.15
    ar = args.aspect_ratio
    b_r = 0.5 * D0 * (ar ** (-1.0 / 3.0))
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
    t_star = ranger_nicholls_timescale(D0, sh.u2, rho_l, sh.rho2)
    t_end = args.tau_end * t_star

    x_cusp, _ = caustic_cusp_prediction(0.5 * D0, sh.Us, c_w, k=2)

    # Long wake domain for Stage II deformation & stripping ([-3.5D, 14.5D] x [0, 5.5D])
    xb, xe = -3.5 * D0, 14.5 * D0
    yb, ye = 0.0, 5.5 * D0

    cells_d = args.cells_per_d
    Nx = int(round(5.5 * cells_d))
    Ny = int(round(2.2 * cells_d))

    eps_bg = 1.0e-12 if args.mode == "3fluid_ptg" else 1.0e-8
    gvf = max(args.gvf, eps_bg)
    x_shock = -a_x - 0.15 * D0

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
        st_cfg = {}
        comp_cfg = {}
        p_drop = p0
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
        st_cfg = {"surface_tension": "T", "sigma": args.sigma} if args.sigma > 0.0 else {}
        p_drop = p0 + (4.0 * args.sigma / D0 if args.sigma > 0.0 else 0.0)
        comp_cfg = {"int_comp": 1} if (args.thinc and model_eqns == 2) else {}

    if abs(ar - 1.0) < 1.0e-6:
        drop_geom = {"patch_icpp(3)%geometry": 2, "patch_icpp(3)%radius": 0.5 * D0}
    else:
        drop_geom = {
            "patch_icpp(3)%geometry": 5,
            "patch_icpp(3)%radii(1)": a_x,
            "patch_icpp(3)%radii(2)": b_r,
        }

    ax_s, xa_s, xb_s, lx_s = 3.5, -0.8 * D0, 4.0 * D0, 2
    ay_s, ya_s, yb_s, ly_s = 3.5, -2.0 * D0, 2.0 * D0, 2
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
        "model_eqns": model_eqns,
        "alt_soundspeed": "F",
        "num_fluids": num_fluids,
        "mpp_lim": "T",
        "mixture_err": "T",
        "time_stepper": 3,
        "weno_order": args.weno_order if args.weno_order is not None else (3 if args.mode == "3fluid_ptg" else 5),
        "weno_eps": 1.0e-16,
        **({"mapped_weno": "T"} if (args.weno_order == 3 or (args.weno_order is None and args.mode == "3fluid_ptg")) else {"wenoz": "T"}),
        "riemann_solver": 2,
        "wave_speeds": 1,
        "avg_state": 2,
        "low_Mach": 0,
        "bc_x%beg": -6,
        "bc_x%end": -6,
        "bc_y%beg": -2,
        "bc_y%end": -6,
        **relax_cfg,
        **st_cfg,
        **comp_cfg,
        # Continuous Stage I -> II probes (windward, center, caustic cusp, leeward)
        "probe_wrt": "T",
        "fd_order": 2,
        "num_probes": 4,
        "probe(1)%x": -0.35 * D0,
        "probe(1)%y": 0.0,
        "probe(2)%x": 0.0,
        "probe(2)%y": 0.0,
        "probe(3)%x": x_cusp,
        "probe(3)%y": 0.0,
        "probe(4)%x": 0.40 * D0,
        "probe(4)%y": 0.0,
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
        # Patch 3: Droplet seeded with GVF_0 (+ vapor seed in 3fluid_ptg mode)
        **drop_geom,
        "patch_icpp(3)%alter_patch(1)": "T",
        "patch_icpp(3)%x_centroid": 0.0,
        "patch_icpp(3)%y_centroid": 0.0,
        "patch_icpp(3)%vel(1)": 0.0,
        "patch_icpp(3)%vel(2)": 0.0,
        "patch_icpp(3)%pres": p_drop,
        **p3_a,
        **fluids_cfg,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="coupled_2d_axisym",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mfc", type=json.loads, default="{}", metavar="DICT")
    parser.add_argument("--mach", type=float, default=2.4, help="Shock Mach number (1.5-4.4)")
    parser.add_argument("--d-mm", type=float, default=2.0, help="Droplet diameter [mm]")
    parser.add_argument("--aspect-ratio", type=float, default=1.0, help="a_x/b_r (1.0 sphere, <1 oblate)")
    parser.add_argument("--gvf", type=float, default=1.0e-4, help="Initial internal gas volume fraction GVF_0")
    parser.add_argument("--vap-seed", type=float, default=1.0e-6, help="Initial vapor seed (3fluid_ptg)")
    parser.add_argument("--mode", choices=["2fluid", "3fluid_ptg"], default="3fluid_ptg")
    parser.add_argument("--model-eqns", type=int, choices=[2, 3], default=3, help="2=5eq, 3=6eq")
    parser.add_argument("--sigma", type=float, default=0.0728, help="Surface tension [N/m] (2fluid only)")
    parser.add_argument("--thinc", action="store_true", help="Enable THINC (2fluid 5eq only)")
    parser.add_argument("--tau-end", type=float, default=2.5, help="End time in Ranger-Nicholls units tau")
    parser.add_argument("--cells-per-d", type=int, default=200)
    parser.add_argument("--n-saves", type=int, default=250)
    parser.add_argument("--cfl", type=float, default=0.2)
    parser.add_argument("--weno-order", type=int, choices=[3, 5], default=None, help="Override WENO order (default: 3 for 3fluid_ptg, 5 for 2fluid)")
    args = parser.parse_args()
    print(json.dumps(build_case(args)))


if __name__ == "__main__":
    main()
