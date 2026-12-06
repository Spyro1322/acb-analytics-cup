"""Does the positioning gap predict what the offense got? (cross-fitted)

The drive-lane parameters were chosen on chance points, so to keep this check
honest each game's drives are optimised with parameters chosen on the other
nine games only (same grid and one-SE rule as ``acb.calibrate``). Outcomes per
drive: points of its chance, and expected points of the chance's shots
(``acb.validate.chance_xpts``). Confidence intervals: game-clustered bootstrap.

Writes ``outputs/ghost/validation/{drives.parquet,summary.csv}``.

    python scripts/validate_gap.py --jobs 8
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from acb.calibrate import chance_points, one_se_choice, points_grid
from acb.io import list_games, load_tracking
from acb.optimise import BestOptionObjective, DualAnnealing, game_drive_scenes, optimise
from acb.validate import chance_xpts, cluster_bootstrap, ols
from acb.value import fit_value_models

OUT = Path(__file__).resolve().parents[1] / "outputs" / "ghost" / "validation"
GRID = {
    "drive_stop": [0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9],
    "drive_sigma": [2.5, 3.5, 4.8, 6.5, 8.5, 11, 14],
}


def _solve(args) -> dict:
    scene, objective, maxiter = args
    r = optimise(scene, objective, algorithm=DualAnnealing(maxiter=maxiter))
    return {
        "drive_id": scene.meta["drive_id"],
        "value_actual": r.value_actual,
        "value_ghost": r.value_ghost,
        "gap": r.gap,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--maxiter", type=int, default=300)
    p.add_argument("--boot", type=int, default=2000)
    args = p.parse_args()

    surface, contest = fit_value_models()
    base = BestOptionObjective(surface, contest)
    games = list_games()
    scenes = [s for g in games for s in game_drive_scenes(g, load_tracking(g))]
    pts = pd.concat([chance_points(g) for g in games])
    xpts = pd.concat([chance_xpts(g, surface, contest) for g in games])
    y = np.array([pts[s.meta["chance_id"]] for s in scenes], float)
    gid = np.array([s.meta["game_id"] for s in scenes])

    # 1. cross-fitted parameters
    t0 = time.time()
    params = {}
    for g in games:
        tr = gid != g
        table = points_grid([s for s, k in zip(scenes, tr) if k], base, y[tr], GRID)
        pick = one_se_choice(table, ["drive_sigma", "drive_stop"])
        params[g] = {
            "drive_stop": float(pick["drive_stop"]),
            "drive_sigma": float(pick["drive_sigma"]),
        }
        print(f"game {g}: {params[g]}")
    print(f"parameters chosen in {time.time() - t0:.0f} s")

    # 2. optimise each game's drives with its held-out parameters
    t0 = time.time()
    tasks = [(s, replace(base, **params[s.meta["game_id"]]), args.maxiter) for s in scenes]
    if args.jobs > 1:
        with ProcessPoolExecutor(args.jobs) as ex:
            res = list(ex.map(_solve, tasks, chunksize=4))
    else:
        res = [_solve(t) for t in tasks]
    print(f"{len(res)} drives optimised in {time.time() - t0:.0f} s")

    df = pd.DataFrame(res).assign(
        game_id=gid,
        chance_id=[s.meta["chance_id"] for s in scenes],
        end_type=[s.meta["end_type"] for s in scenes],
        points=y,
        xpts=[xpts[s.meta["chance_id"]] for s in scenes],
        drive_stop=[params[g]["drive_stop"] for g in gid],
        drive_sigma=[params[g]["drive_sigma"] for g in gid],
    )
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "drives.parquet", index=False)

    # 3. tests, each with a game-clustered bootstrap CI
    def corr(a, b):
        return lambda d: np.corrcoef(d[a], d[b])[0, 1]

    def top_minus_bottom(outcome):
        def f(d):
            q = pd.qcut(d["gap"], 5, labels=False)
            return d.loc[q == 4, outcome].mean() - d.loc[q == 0, outcome].mean()

        return f

    stats = {}
    for outcome in ("points", "xpts"):
        stats[f"corr(gap, {outcome})"] = corr("gap", outcome)
        stats[f"corr(value_actual, {outcome})"] = corr("value_actual", outcome)
        stats[f"top-bottom gap quintile, {outcome}"] = top_minus_bottom(outcome)
        stats[f"{outcome} ~ value_actual + gap: gap coef"] = lambda d, o=outcome: ols(
            d, o, ["value_actual", "gap"]
        )[2]
        stats[f"{outcome} ~ value_ghost + gap: gap coef"] = lambda d, o=outcome: ols(
            d, o, ["value_ghost", "gap"]
        )[2]
    rows = []
    for name, fn in stats.items():
        boot = cluster_bootstrap(df, fn, n=args.boot)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({"stat": name, "estimate": fn(df), "ci_low": lo, "ci_high": hi})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 160)
    print(summary.round(4).to_string(index=False))
    q = pd.qcut(df["gap"], 5)
    print(df.groupby(q, observed=True)[["gap", "points", "xpts"]].mean().round(3))


if __name__ == "__main__":
    main()
