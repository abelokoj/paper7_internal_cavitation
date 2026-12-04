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


STALL_ANCHOR = (
    "            ! accept the trial state (TS, mCP, mQ, mCVGP, mCVGP2, mCPD already set to it by the last call)\n"
    "            ml = ml_try; pS = pS_try; R2D = R2D_try; resnorm = resnorm_try\n"
    "        end do\n"
)

STALL_MARKER = "! [PAPER7_PTG_STALL_GUARD]"

STALL_REPLACEMENT = (
    f"            {STALL_MARKER}\n"
    "            ! If backtracking line search exhausted all halvings without reducing residual\n"
    "            ! (e.g. clamped at single-phase boundary ml=0 or ml=mT), exit instead of\n"
    "            ! spinning max_iter=100000 times.\n"
    "            if (resnorm_try >= resnorm) exit\n"
    "            ! accept the trial state (TS, mCP, mQ, mCVGP, mCVGP2, mCPD already set to it by the last call)\n"
    "            ml = ml_try; pS = pS_try; R2D = R2D_try; resnorm = resnorm_try\n"
    "        end do\n"
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Manage Paper 7 pTg patches in MFC 5.0.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="Verify anchors exist cleanly in m_phase_change.fpp")
    group.add_argument("--fix-ptg-stall", action="store_true", help="Add Newton line-search stall exit guard (fixes 100k-iter hang at phase boundaries)")
    group.add_argument("--apply", action="store_true", help="Apply stall guard + finite-rate relaxation patch with --tau-g")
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

    if args.check:
        ok_a = (ANCHOR in content) or (MARKER in content)
        ok_s = (STALL_ANCHOR in content) or (STALL_MARKER in content)
        if not (ok_a and ok_s):
            print("[ERROR] Expected anchor(s) not found in m_phase_change.fpp.", file=sys.stderr)
            return 1
        print("[OK] Both finite-rate and pTg stall-guard anchors verified in m_phase_change.fpp.")
        return 0

    patched = content
    if STALL_MARKER not in patched:
        if STALL_ANCHOR not in patched:
            print("[ERROR] Expected pTg stall anchor not found in m_phase_change.fpp.", file=sys.stderr)
            return 1
        patched = patched.replace(STALL_ANCHOR, STALL_REPLACEMENT, 1)
        print("[OK] Added pTg Newton line-search stall exit guard.")

    if args.apply:
        if MARKER in patched:
            print("[INFO] Finite-rate pTg patch already present; use --revert to change --tau-g.")
        else:
            if ANCHOR not in patched:
                print("[ERROR] Expected finite-rate anchor not found in m_phase_change.fpp.", file=sys.stderr)
                return 1
            patched = patched.replace(ANCHOR, build_replacement(args.tau_g), 1)
            print(f"[OK] Applied finite-rate pTg patch (tau_g = {args.tau_g:.3e} s).")

    with open(TARGET_FILE, "w", encoding="utf-8") as fh:
        fh.write(patched)
    print(f"     Updated {TARGET_FILE}. Rebuild MFC simulation target before running.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
