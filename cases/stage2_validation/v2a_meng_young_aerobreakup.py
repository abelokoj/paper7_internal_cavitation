#!/usr/bin/env python3
"""
Phase 1 Validation Case V2-A:
Clean Non-Cavitating Droplet Stage II Aerobreakup Benchmark (GVF_0 = 0).

Reproduces:
  - Meng & Colonius (Shock Waves 25, 2015; JFM 835, 2018):
    Ms = 1.47, 2.0, 2.4; water SG-EOS (gamma=6.12, pi_inf=3.43e8 Pa);
    x_c*(tau), u_c*(tau), a_c*(tau), C_D(tau), deformation w/d0 & d/d0.
  - High-Weber clean-droplet baseline for Young, Cook & McFarland (IJMF 194, 2026)
    multimodal nonlinear RT piercing comparison (tau = 0 -> 2.5).

Usage with MFC 5.0:
  ./mfc.sh run ../../cases/stage2_validation/v2a_meng_young_aerobreakup.py \\
      -- --mach 1.47 --geom axisym --tau-end 1.5 --cells-per-d 150
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from common_physics import (  # noqa: E402
    AIR_MENG_2018,
    WATER_MENG_2018,
    mfc_stretched_bounds,
    ranger_nicholls_timescale,
    rankine_hugoniot,
)


def build_case(args: argparse.Namespace) -> dict:
    D0 = args.d_mm * 1.0e-3
    p0 = 101325.0
    f_liq = WATER_MENG_2018
    f_air = AIR_MENG_2018
    rho_l = f_liq.rho_ref
    rho_a = f_air.rho_ref

    sh = rankine_hugoniot(args.mach, p1=p0, rho1=rho_a, gamma=f_air.gamma)
    t_star = ranger_nicholls_timescale(D0, sh.u2, rho_l, sh.rho2)
    t_end = args.tau_end * t_star

    # Domain matching Meng & Colonius (2015/2018): [-4D, 16D] x [0, 6D]
    xb, xe = -4.0 * D0, 16.0 * D0
    yb, ye = 0.0, 6.0 * D0

    cells_d = args.cells_per_d
    Nx = int(round(6.0 * cells_d))
    Ny = int(round(2.5 * cells_d))

    eps = 1.0e-6
    x_shock = -0.75 * D0

    # Surface tension (optional Schmidmayer 2017 model, supported in 2-fluid MFC 5.0)
    st_cfg = {}
    p_drop = p0
    if args.sigma > 0.0:
        st_cfg = {"surface_tension": "T", "sigma": args.sigma}
        # Laplace-Young equilibrium pressure jump: 2*sigma/R (2D cyl) or 4*sigma/D0 (axisym sphere)
        p_drop = p0 + (4.0 if args.geom == "axisym" else 2.0) * args.sigma / D0

    comp_cfg = {"int_comp": 1} if args.thinc else {}

    fluids_cfg = {}
    fluids_cfg.update(f_liq.mfc_fluid_dict(1, include_thermo=False))
    fluids_cfg.update(f_air.mfc_fluid_dict(2, include_thermo=False))

    ax_s, xa_s, xb_s, lx_s = 3.5, -1.0 * D0, 4.5 * D0, 2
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
        "cyl_coord": "T" if args.geom == "axisym" else "F",
        "cfl_adap_dt": "T",
        "cfl_target": args.cfl,
        "n_start": 0,
        "t_stop": t_end,
        "t_save": t_end / args.n_saves,
        "num_patches": 3,
        "model_eqns": 2,
        "alt_soundspeed": "F",
        "num_fluids": 2,
        "mpp_lim": "T",
        "mixture_err": "T",
        "time_stepper": 3,
        "weno_order": 5,
        "weno_eps": 1.0e-16,
        "wenoz": "T",
        "riemann_solver": 2,
        "wave_speeds": 1,
        "avg_state": 2,
        "low_Mach": 0,
        "bc_x%beg": -6,
        "bc_x%end": -6,
        "bc_y%beg": -2,
        "bc_y%end": -6,
        **st_cfg,
        **comp_cfg,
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
        "patch_icpp(1)%alpha(1)": eps,
        "patch_icpp(1)%alpha(2)": 1.0 - eps,
        "patch_icpp(1)%alpha_rho(1)": eps * rho_l,
        "patch_icpp(1)%alpha_rho(2)": (1.0 - eps) * rho_a,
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
        "patch_icpp(2)%alpha(1)": eps,
        "patch_icpp(2)%alpha(2)": 1.0 - eps,
        "patch_icpp(2)%alpha_rho(1)": eps * rho_l,
        "patch_icpp(2)%alpha_rho(2)": (1.0 - eps) * sh.rho2,
        # Patch 3: Clean water droplet / column
        "patch_icpp(3)%geometry": 2,
        "patch_icpp(3)%alter_patch(1)": "T",
        "patch_icpp(3)%x_centroid": 0.0,
        "patch_icpp(3)%y_centroid": 0.0,
        "patch_icpp(3)%radius": 0.5 * D0,
        "patch_icpp(3)%vel(1)": 0.0,
        "patch_icpp(3)%vel(2)": 0.0,
        "patch_icpp(3)%pres": p_drop,
        "patch_icpp(3)%alpha(1)": 1.0 - eps,
        "patch_icpp(3)%alpha(2)": eps,
        "patch_icpp(3)%alpha_rho(1)": (1.0 - eps) * rho_l,
        "patch_icpp(3)%alpha_rho(2)": eps * rho_a,
        **fluids_cfg,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="v2a_meng_young_aerobreakup",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mfc", type=json.loads, default="{}", metavar="DICT")
    parser.add_argument("--mach", type=float, default=1.47, help="Incident shock Mach number (1.47, 2.0, 2.4)")
    parser.add_argument("--d-mm", type=float, default=4.8, help="Droplet/column diameter [mm]")
    parser.add_argument("--geom", choices=["2d_cyl", "axisym"], default="axisym")
    parser.add_argument("--sigma", type=float, default=0.0728, help="Surface tension [N/m] (0 to disable)")
    parser.add_argument("--tau-end", type=float, default=1.5, help="End time in Ranger-Nicholls units tau")
    parser.add_argument("--cells-per-d", type=int, default=150)
    parser.add_argument("--n-saves", type=int, default=150)
    parser.add_argument("--cfl", type=float, default=0.2)
    parser.add_argument("--thinc", action="store_true", help="Enable THINC interface sharpening")
    args = parser.parse_args()
    print(json.dumps(build_case(args)))


if __name__ == "__main__":
    main()
