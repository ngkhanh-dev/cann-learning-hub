#!/usr/bin/env python3
"""moe_router_fused correctness regression test (M4)

Iterates over data/case_*/ cases, invokes the C++ aclnn test program (src/custom_op/test/run.sh)
for each case, parses its [idx]/[wt] statistics and PASS/FAIL result, and prints a summary.

Usage:
    python3 tools/test_moe_router.py                 # All cases
    python3 tools/test_moe_router.py --case case_128_512_16_2
    python3 tools/test_moe_router.py --device 0 --repeats 3   # Repeat each case 3 times (determinism check)

Prerequisites:
    - $ASCEND_HOME_PATH/set_env.sh has been sourced
    - src/custom_op/build.sh has been executed to generate the operator package
Exit code: 0 if all PASS, otherwise 1.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RUN_SH = ROOT / "src" / "custom_op" / "test" / "run.sh"

IDX_RE = re.compile(r"\[idx \] match=(\d+)/(\d+) tie_diff=(\d+) real_diff=(\d+)")
WT_RE = re.compile(r"\[wt  \] max_abs=([\d.eE+-]+) max_rel=([\d.eE+-]+) fail=(\d+)/(\d+)")
TILING_RE = re.compile(r"blockDim=(\d+) rowsPerCore=(\d+)")


def run_case(case_dir: Path, device: int) -> dict:
    """Run a single test case and parse the test program output."""
    proc = subprocess.run(
        ["bash", str(RUN_SH), str(case_dir), "--device", str(device)],
        capture_output=True, text=True, timeout=600,
    )
    out = proc.stdout + proc.stderr
    # Rely on the test program's exit code (main.cpp: returns 0 for PASS, 1 for FAIL);
    # avoid endswith("PASS") since stderr tiling logs may appear at the end of the output
    info = {"name": case_dir.name, "pass": proc.returncode == 0, "raw": out}
    m = TILING_RE.search(out)
    if m:
        info["blockDim"], info["rowsPerCore"] = int(m.group(1)), int(m.group(2))
    m = IDX_RE.search(out)
    if m:
        info["idx_match"], info["idx_total"] = int(m.group(1)), int(m.group(2))
        info["idx_tie"], info["idx_realdiff"] = int(m.group(3)), int(m.group(4))
    m = WT_RE.search(out)
    if m:
        info["wt_max_abs"], info["wt_max_rel"] = float(m.group(1)), float(m.group(2))
        info["wt_fail"], info["wt_total"] = int(m.group(3)), int(m.group(4))
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description="moe_router_fused accuracy regression")
    ap.add_argument("--case", help="Run only the specified case name (e.g. case_128_512_16_2)")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=1, help="Number of repetitions per case (determinism check)")
    args = ap.parse_args()

    if not DATA_DIR.is_dir():
        print(f"[FATAL] Data directory {DATA_DIR} not found; please run tools/gen_test_data.py first", file=sys.stderr)
        return 2
    cases = sorted(DATA_DIR.glob("case_*"))
    if args.case:
        cases = [c for c in cases if c.name == args.case]
    if not cases:
        print("[FATAL] No matching test cases found", file=sys.stderr)
        return 2

    print(f"{'case':<24} {'tiling':<18} {'idx':<16} {'wt_max_abs':<12} result")
    n_fail = 0
    for case_dir in cases:
        for r in range(args.repeats):
            info = run_case(case_dir, args.device)
            tiling = f"bd={info.get('blockDim', '?')} rpc={info.get('rowsPerCore', '?')}"
            idx = f"{info.get('idx_match', '?')}/{info.get('idx_total', '?')}"
            wt = f"{info.get('wt_max_abs', float('nan')):.2e}"
            tag = "PASS" if info["pass"] else "FAIL"
            rep = f" (r{r + 1})" if args.repeats > 1 else ""
            print(f"{case_dir.name:<24} {tiling:<18} {idx:<16} {wt:<12} {tag}{rep}")
            if not info["pass"]:
                n_fail += 1
                print("  ---- raw output ----")
                print("  " + info["raw"].replace("\n", "\n  "))

    total = len(cases) * args.repeats
    print(f"\n[summary] {total - n_fail}/{total} PASS")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
