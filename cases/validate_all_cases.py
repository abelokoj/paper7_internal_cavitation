#!/usr/bin/env python3
"""
Validate all Paper 7 MFC 5.0 case decks directly against MFC's official CaseValidator
(external/MFC/toolchain/mfc/case_validator.py) across multiple parameter combinations.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MFC_TOOLCHAIN = os.path.join(REPO_ROOT, "external", "MFC", "toolchain")
sys.path.insert(0, MFC_TOOLCHAIN)

from mfc.case_validator import CaseValidator  # noqa: E402


TEST_MATRIX = [
    ("stage1_validation/v1a_sembian_damianos_2d.py", ["--mach", "2.4", "--gvf", "1e-3", "--mode", "2fluid", "--model-eqns", "2", "--thinc"]),
    ("stage1_validation/v1a_sembian_damianos_2d.py", ["--mach", "2.4", "--gvf", "1e-4", "--mode", "3fluid_ptg", "--model-eqns", "3"]),
    ("stage1_validation/v1b_valeras_axisym_droplet.py", ["--mach", "4.0", "--d-mm", "4.0", "--aspect-ratio", "1.0", "--mode", "2fluid"]),
    ("stage1_validation/v1b_valeras_axisym_droplet.py", ["--mach", "2.4", "--d-mm", "8.0", "--aspect-ratio", "0.82", "--mode", "3fluid_ptg", "--model-eqns", "3"]),
    ("stage2_validation/v2a_meng_young_aerobreakup.py", ["--mach", "1.47", "--geom", "axisym", "--sigma", "0.0728", "--thinc"]),
    ("stage2_validation/v2a_meng_young_aerobreakup.py", ["--mach", "2.4", "--geom", "2d_cyl", "--sigma", "0.0"]),
    ("coupled_stage1_2/coupled_2d_axisym.py", ["--mach", "2.4", "--gvf", "1e-4", "--mode", "3fluid_ptg", "--model-eqns", "3"]),
    ("coupled_stage1_2/coupled_2d_axisym.py", ["--mach", "2.4", "--gvf", "1e-5", "--mode", "2fluid", "--model-eqns", "2", "--sigma", "0.0728", "--thinc"]),
    ("coupled_stage1_2/coupled_3d_hero.py", ["--mach", "2.4", "--gvf", "1e-5", "--mode", "3fluid_ptg", "--res-level", "coarse"]),
    ("coupled_stage1_2/coupled_3d_hero.py", ["--mach", "2.4", "--gvf", "1e-8", "--mode", "2fluid", "--model-eqns", "2", "--res-level", "coarse"]),
]


def main() -> int:
    failures = 0
    for rel_script, cli_args in TEST_MATRIX:
        script_path = os.path.join(REPO_ROOT, "cases", rel_script)
        cmd = [sys.executable, script_path, *cli_args]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        label = f"{rel_script} {' '.join(cli_args)}"
        if proc.returncode != 0:
            print(f"[FAIL-EXEC] {label}\n{proc.stderr}")
            failures += 1
            continue
        params = json.loads(proc.stdout)
        try:
            validator = CaseValidator(params)
            validator.validate_common()
            validator.validate_pre_process()
            validator.validate_simulation()
            validator.validate_post_process()
            print(f"[PASS] {label} ({len(params)} keys)")
        except Exception as exc:
            print(f"[FAIL-VALIDATOR] {label}\n  {exc}")
            failures += 1
    print(f"\nSummary: {len(TEST_MATRIX) - failures}/{len(TEST_MATRIX)} cases passed MFC CaseValidator.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
