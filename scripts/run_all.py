"""Reproduce every result and the README figures, in order.

Needs the data (``python scripts/get_data.py``, with tracking). Each step runs
one of the scripts in ``scripts/`` and is skipped when its main output already
exists, so an interrupted run resumes where it stopped; ``--force`` reruns.
The optimiser steps dominate the run time (hours on a laptop; use ``--jobs``).

    python scripts/run_all.py --jobs 8
    python scripts/run_all.py --only rules-default help figures
    python scripts/run_all.py --list
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GHOST = ROOT / "outputs" / "ghost"
JOBS = "{jobs}"

# name, script and arguments, main output (skip if it exists)
STEPS: list[tuple[str, list[str], Path]] = [
    ("ghost-default", ["run_optimiser.py", "--attribute", "--jobs", JOBS, "--tag", "default"],
     GHOST / "default" / "moments.parquet"),
    ("ghost-stop0", ["run_optimiser.py", "--set", "drive_stop=0", "--jobs", JOBS,
                     "--tag", "stop0"], GHOST / "stop0" / "moments.parquet"),
    ("ghost-wide", ["run_optimiser.py", "--set", "drive_stop=0.3", "drive_sigma=14",
                    "--jobs", JOBS, "--tag", "wide"], GHOST / "wide" / "moments.parquet"),
    ("ghost-picks", ["run_optimiser.py", "--kinds", "pick", "--attribute", "--jobs", JOBS,
                     "--tag", "picks"], GHOST / "picks" / "moments.parquet"),
    ("validate", ["validate_gap.py", "--jobs", JOBS, "--tag", "validation"],
     GHOST / "validation" / "summary.csv"),
    ("rules-default", ["check_rules.py", "--tag", "default", "--clips", "8"],
     GHOST / "default" / "rules_summary.csv"),
    ("rules-stop0", ["check_rules.py", "--tag", "stop0"], GHOST / "stop0" / "rules_summary.csv"),
    ("rules-wide", ["check_rules.py", "--tag", "wide"], GHOST / "wide" / "rules_summary.csv"),
    ("rules-picks", ["check_rules.py", "--tag", "picks", "--clips", "6"],
     GHOST / "picks" / "rules_summary.csv"),
    ("help", ["help_rule.py", "--tags", "default", "wide", "stop0"],
     GHOST / "default" / "help_curve.csv"),
    ("baseline-default", ["run_baseline.py", "--tag", "default"],
     GHOST / "default" / "typical_summary.csv"),
    ("baseline-picks", ["run_baseline.py", "--tag", "picks"],
     GHOST / "picks" / "typical_summary.csv"),
    ("breakdowns", ["breakdowns.py"], GHOST / "players.csv"),
    ("figures", ["make_figures.py"], ROOT / "docs" / "figures" / "ghost_drive.png"),
    ("viewer", ["export_viewer.py"], ROOT / "outputs" / "viewer" / "index.html"),
]  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--jobs", type=int, default=1, help="worker processes for the optimiser")
    p.add_argument("--only", nargs="+", metavar="STEP", help="run just these steps")
    p.add_argument("--force", action="store_true", help="rerun steps whose output exists")
    p.add_argument("--list", action="store_true", help="list the steps and exit")
    args = p.parse_args()

    names = [s[0] for s in STEPS]
    unknown = set(args.only or []) - set(names)
    if unknown:
        raise SystemExit(f"unknown steps: {sorted(unknown)}; choose from {names}")
    for name, cmd, out in STEPS:
        if args.list:
            state = "done" if out.exists() else "todo"
            print(f"{name:18} {state:5} {out.relative_to(ROOT)}")
            continue
        if args.only and name not in args.only:
            continue
        if out.exists() and not args.force and name != "figures":
            print(f"[skip] {name}: {out.relative_to(ROOT)} exists")
            continue
        cmd = [sys.executable, str(ROOT / "scripts" / cmd[0])] + [
            c.replace(JOBS, str(args.jobs)) for c in cmd[1:]
        ]
        print(f"[run ] {name}: {' '.join(cmd[1:])}", flush=True)
        t = time.time()
        subprocess.run(cmd, cwd=ROOT, check=True)
        print(f"[done] {name} in {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
