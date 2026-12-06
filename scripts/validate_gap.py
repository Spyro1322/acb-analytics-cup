"""Does the positioning gap predict what the offense got? (per chance)

By default every moment is optimised with the objective's fixed parameters
(drive-lane stop 0.45, sigma 4.8 ft; see ``docs/decisions.md``). Those were
chosen once on drive chance points over all ten games, so this is a check, not
a held-out test. ``--cross-fit`` instead re-chooses them for each game on the
other nine (same grid and one-SE rule as ``acb.calibrate``); that reproduces
the recorded drives + picks result, where the choice turned out unstable.

Moments in the same chance share one outcome, so the test unit is the
**chance**: the mean gap over its moments against its points and the expected
points of its shots (``acb.validate.chance_xpts``). Confidence intervals:
game-clustered bootstrap.

Writes ``outputs/ghost/<tag>/{moments.parquet,chances.parquet,summary.csv}``.

    python scripts/validate_gap.py --jobs 8
    python scripts/validate_gap.py --cross-fit --jobs 8 --tag validation_dp
    python scripts/validate_gap.py --kinds drive --jobs 8   # drives only
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from acb.calibrate import chance_points, grid_values, one_se_choice, points_table
from acb.io import list_games, load_tracking
from acb.optimise import BestOptionObjective, DualAnnealing, game_scenes, optimise
from acb.validate import chance_xpts, cluster_bootstrap, ols
from acb.value import fit_value_models

OUT = Path(__file__).resolve().parents[1] / "outputs" / "ghost"
GRID = {
    "drive_stop": [0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9],
    "drive_sigma": [2.5, 3.5, 4.8, 6.5, 8.5, 11, 14],
}


def _solve(args) -> dict:
    scene, objective, maxiter = args
    r = optimise(scene, objective, algorithm=DualAnnealing(maxiter=maxiter))
    return {
        "event_id": scene.meta["event_id"],
        "value_actual": r.value_actual,
        "value_ghost": r.value_ghost,
        "gap": r.gap,
    }


def _tests(df: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    """Gap vs outcome statistics with game-clustered bootstrap CIs."""

    def corr(a, b):
        return lambda d: np.corrcoef(d[a], d[b])[0, 1]

    def top_minus_bottom(outcome):
        def f(d):
            q = pd.qcut(d["gap"], 5, labels=False, duplicates="drop")
            return d.loc[q == q.max(), outcome].mean() - d.loc[q == 0, outcome].mean()

        return f

    stats = {}
    for o in ("xpts", "points"):
        stats[f"corr(gap, {o})"] = corr("gap", o)
        stats[f"corr(value_actual, {o})"] = corr("value_actual", o)
        stats[f"top-bottom gap quintile, {o}"] = top_minus_bottom(o)
        stats[f"{o} ~ value_ghost + gap: gap coef"] = lambda d, o=o: ols(
            d, o, ["value_ghost", "gap"]
        )[2]
    rows = []
    for name, fn in stats.items():
        boot = cluster_bootstrap(df, fn, n=n_boot)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({"stat": name, "estimate": fn(df), "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--kinds", nargs="+", default=["drive", "pick"], choices=["drive", "pick"])
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--maxiter", type=int, default=300)
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--tag", default="validation")
    p.add_argument(
        "--cross-fit", action="store_true", help="re-choose drive-lane parameters per held-out game"
    )
    args = p.parse_args()

    surface, contest = fit_value_models()
    base = BestOptionObjective(surface, contest)
    games = list_games()
    scenes = [s for g in games for s in game_scenes(g, load_tracking(g), tuple(args.kinds))]
    pts = pd.concat([chance_points(g) for g in games])
    xpts = pd.concat([chance_xpts(g, surface, contest) for g in games])
    y = np.array([pts[s.meta["chance_id"]] for s in scenes], float)
    gid = np.array([s.meta["game_id"] for s in scenes])
    kinds = pd.Series([s.meta["kind"] for s in scenes])
    print(f"moments: {len(scenes)} ({kinds.value_counts().to_dict()})")

    # 1. parameters: fixed, or cross-fitted (values at the real positions once, refit per fold)
    params = {g: {k: getattr(base, k) for k in GRID} for g in games}
    if args.cross_fit:
        t0 = time.time()
        values = grid_values(scenes, base, GRID)
        for g in games:
            tr = gid != g
            table = points_table({c: v[tr] for c, v in values.items()}, list(GRID), y[tr], gid[tr])
            pick = one_se_choice(table, ["drive_sigma", "drive_stop"])
            params[g] = {k: float(pick[k]) for k in GRID}
            print(f"game {g}: {params[g]}")
        print(f"parameters chosen in {time.time() - t0:.0f} s")
    else:
        print(f"fixed parameters: {params[games[0]]}")

    # 2. optimise each game's moments with its held-out parameters
    t0 = time.time()
    tasks = [(s, replace(base, **params[s.meta["game_id"]]), args.maxiter) for s in scenes]
    if args.jobs > 1:
        with ProcessPoolExecutor(args.jobs) as ex:
            res = list(ex.map(_solve, tasks, chunksize=4))
    else:
        res = [_solve(t) for t in tasks]
    print(f"{len(res)} moments optimised in {time.time() - t0:.0f} s")

    moments = pd.DataFrame(res).assign(
        kind=kinds.to_numpy(),
        game_id=gid,
        chance_id=[s.meta["chance_id"] for s in scenes],
        points=y,
        xpts=[xpts[s.meta["chance_id"]] for s in scenes],
        drive_stop=[params[g]["drive_stop"] for g in gid],
        drive_sigma=[params[g]["drive_sigma"] for g in gid],
    )
    chances = moments.groupby("chance_id").agg(
        game_id=("game_id", "first"),
        gap=("gap", "mean"),
        value_actual=("value_actual", "mean"),
        value_ghost=("value_ghost", "mean"),
        points=("points", "first"),
        xpts=("xpts", "first"),
        n_moments=("gap", "size"),
    )
    out = OUT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    moments.to_parquet(out / "moments.parquet", index=False)
    chances.to_parquet(out / "chances.parquet")

    # 3. tests per chance
    summary = _tests(chances, args.boot)
    summary.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 160)
    print(f"\nchances: {len(chances)}, moments per chance {chances['n_moments'].mean():.2f}")
    for o in ("xpts", "points"):
        r = chances["gap"].std() / chances[o].std()
        print(f"{o}: corr expected if 1:1 = {r:.3f}; chances for 80% power ~ {(2.8 / r) ** 2:.0f}")
    print(summary.round(4).to_string(index=False))
    q = pd.qcut(chances["gap"], 5)
    print(chances.groupby(q, observed=True)[["gap", "points", "xpts"]].mean().round(3))


if __name__ == "__main__":
    main()
