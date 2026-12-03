#!/usr/bin/env python3
"""
Optional Finite-Rate pTg Phase-Change Relaxation Patcher for MFC 5.0 (Sweep B).

Background:
  MFC 5.0's native `s_infinite_relaxation_k` in `external/MFC/src/common/m_phase_change.fpp`
  applies instantaneous (infinite-rate) pTg thermodynamic equilibrium (tau_g -> 0).
  For Paper 7 Sweep B (sweeping dimensionless relaxation ratio Pi_rel = tau_g / tau_ac),
  this helper injects an OpenACC-compatible finite-rate exponential mass-transfer blend:

      m_k^{n+1} = m_k^0 + (1 - exp(-dt / tau_g)) * (m_k^{eq} - m_k^0),   k in {1, 2}

  followed by `s_infinite_pt_relaxation_k` to preserve exact mass (m1 + m2 = rM) and
  exact mixture internal energy (rhoe).

Usage:
  python3 hpc/apply_finite_rate_patch.py --check
  python3 hpc/apply_finite_rate_patch.py --apply --tau-g 1.0e-6
  python3 hpc/apply_finite_rate_patch.py --revert
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TARGET_FILE = os.path.join(REPO_ROOT, "external", "MFC", "src", "common", "m_phase_change.fpp")

ANCHOR = (
    "                        call s_infinite_ptg_relaxation_k(j, k, l, pS, rhoe, q_cons_vf, TS, ptg_conv)\n"
    "\n"
    "                        ! Unconverged pTg; solve pT equilibrium again for the final masses\n"
    "                        if (.not. ptg_conv) call s_infinite_pt_relaxation_k(j, k, l, 2, pS, p_infpT, q_cons_vf, rhoe, TS)\n"
)

MARKER = "! [PAPER7_FINITE_RATE_PTG]"


def build_replacement(tau_g: float) -> str:
    return (
        "                        call s_infinite_ptg_relaxation_k(j, k, l, pS, rhoe, q_cons_vf, TS, ptg_conv)\n"
        f"                        {MARKER}\n"
        f"                        if (ptg_conv .and. ({tau_g:.6e}_wp > 0.0_wp)) then\n"
        f"                            q_cons_vf(lp + eqn_idx%cont%beg - 1)%sf(j, k, l) = m1 + &\n"
        f"                                & (1.0_wp - exp(-dt / {tau_g:.6e}_wp)) * &\n"
        f"                                & (q_cons_vf(lp + eqn_idx%cont%beg - 1)%sf(j, k, l) - m1)\n"
        f"                            q_cons_vf(vp + eqn_idx%cont%beg - 1)%sf(j, k, l) = rM - &\n"
        f"                                & q_cons_vf(lp + eqn_idx%cont%beg - 1)%sf(j, k, l)\n"
        "                            call s_infinite_pt_relaxation_k(j, k, l, 2, pS, p_infpT, q_cons_vf, rhoe, TS)\n"
        "                        end if\n"
        "\n"
        "                        ! Unconverged pTg; solve pT equilibrium again for the final masses\n"
        "                        if (.not. ptg_conv) call s_infinite_pt_relaxation_k(j, k, l, 2, pS, p_infpT, q_cons_vf, rhoe, TS)\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Manage Paper 7 finite-rate pTg patch in MFC 5.0.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="Verify anchor exists cleanly in m_phase_change.fpp")
    group.add_argument("--apply", action="store_true", help="Apply finite-rate relaxation patch with --tau-g")
    group.add_argument("--revert", action="store_true", help="Revert m_phase_change.fpp via git checkout")
    parser.add_argument("--tau-g", type=float, default=1.0e-6, help="Finite phase-relaxation timescale tau_g [s]")
    args = parser.parse_args()

    if not os.path.exists(TARGET_FILE):
        print(f"[ERROR] Target file not found: {TARGET_FILE}", file=sys.stderr)
        return 1

    if args.revert:
        subprocess.run(
            ["git", "-C", os.path.join(REPO_ROOT, "external", "MFC"), "checkout", "--", "src/common/m_phase_change.fpp"],
            check=True,
        )
        print("[OK] Reverted external/MFC/src/common/m_phase_change.fpp to clean upstream state.")
        return 0

    with open(TARGET_FILE, "r", encoding="utf-8") as fh:
        content = fh.read()

    if MARKER in content:
        print("[INFO] Finite-rate pTg patch is ALREADY applied. Use --revert before re-applying with a new --tau-g.")
        return 0

    if ANCHOR not in content:
        print("[ERROR] Expected anchor not found in m_phase_change.fpp (MFC upstream may have changed).", file=sys.stderr)
        return 1

    if args.check:
        print("[OK] Anchor verified in external/MFC/src/common/m_phase_change.fpp (ready for Sweep B).")
        return 0

    patched = content.replace(ANCHOR, build_replacement(args.tau_g), 1)
    with open(TARGET_FILE, "w", encoding="utf-8") as fh:
        fh.write(patched)
    print(f"[OK] Applied finite-rate pTg patch (tau_g = {args.tau_g:.3e} s) to {TARGET_FILE}.")
    print("     Rebuild MFC simulation target on HPC before running Sweep B.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
