"""Deterministic DAG pipeline runner for Problem 1 -> Problem 2 -> Problem 3.

Usage examples:
    python scripts/run_pipeline.py --all --verify
    python scripts/run_pipeline.py --from p2 --verify
    python scripts/run_pipeline.py --only p3
    python scripts/run_pipeline.py --only p2 --p2-synthetic
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

STAGES: tuple[tuple[str, str, list[str], list[Path]], ...] = (
    (
        "p1",
        "Problem 1 (Calibration, Direct-Wave Suppression, Ranging)",
        [sys.executable, "problem1/run_problem1.py"],
        [],
    ),
    (
        "p2",
        "Problem 2 (Blind Gain Optimization & 2D Wall Imaging)",
        [sys.executable, "problem2/run_problem2.py"],
        [REPO_ROOT / "problem1" / "outputs" / "calibration_bundle.npz"],
    ),
    (
        "p3",
        "Problem 3 (GPU 3D Wall & Metal Target Imaging)",
        [sys.executable, "problem3/run_problem3.py"],
        [
            REPO_ROOT / "problem1" / "outputs" / "calibration_bundle.npz",
            REPO_ROOT / "problem2" / "outputs" / "gain_params.json",
        ],
    ),
)

STAGE_INDEX = {key: idx for idx, (key, _, _, _) in enumerate(STAGES)}


def _run_cmd(cmd: list[str], label: str) -> float:
    print(f"\n{'=' * 72}\n[RUN] {label}\n      cmd: {' '.join(cmd)}\n{'=' * 72}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Stage failed (exit={proc.returncode}): {label}")
    print(f"[OK]  {label} finished in {dt:.2f}s", flush=True)
    return dt


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Execute SIMO radar modeling pipeline in strict dependency order (p1 -> p2 -> p3)."
    )
    sel = parser.add_mutually_exclusive_group()
    sel.add_argument("--all", action="store_true", help="Run all stages p1 -> p2 -> p3 (default).")
    sel.add_argument(
        "--from",
        dest="from_stage",
        choices=list(STAGE_INDEX.keys()),
        help="Start from the specified stage and run through p3.",
    )
    sel.add_argument(
        "--only",
        choices=list(STAGE_INDEX.keys()),
        help="Run only the specified single stage (verifies upstream artifacts exist first).",
    )
    parser.add_argument(
        "--p2-synthetic",
        action="store_true",
        help="Pass --synthetic-only to Problem 2 (only valid with --only p2).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run `scripts/verify_project.py --mode fast` after pipeline execution.",
    )
    args = parser.parse_args()

    if args.p2_synthetic and args.only != "p2":
        parser.error("--p2-synthetic can only be used together with --only p2")

    if args.only:
        selected = [STAGES[STAGE_INDEX[args.only]]]
    elif args.from_stage:
        selected = list(STAGES[STAGE_INDEX[args.from_stage] :])
    else:
        selected = list(STAGES)

    t_total = time.perf_counter()
    for key, label, base_cmd, prereqs in selected:
        cmd = list(base_cmd)
        if key == "p2" and args.p2_synthetic:
            cmd.append("--synthetic-only")
        else:
            missing = [p for p in prereqs if not p.is_file()]
            if missing:
                miss_str = ", ".join(str(p.relative_to(REPO_ROOT)) for p in missing)
                print(
                    f"[ERROR] Upstream prerequisite missing before `{key}`: {miss_str}\n"
                    f"        Run upstream stages first (e.g., `python scripts/run_pipeline.py --all`).",
                    file=sys.stderr,
                )
                return 2
        try:
            _run_cmd(cmd, label)
        except RuntimeError as exc:
            print(f"[FAIL] {exc}", file=sys.stderr)
            return 1

    if args.verify and not args.p2_synthetic:
        try:
            _run_cmd(
                [sys.executable, "scripts/verify_project.py", "--mode", "fast"],
                "Post-Pipeline Harness Verification (--mode fast)",
            )
        except RuntimeError as exc:
            print(f"[FAIL] {exc}", file=sys.stderr)
            return 1

    print(f"\n[DONE] All requested stages completed in {time.perf_counter() - t_total:.2f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
