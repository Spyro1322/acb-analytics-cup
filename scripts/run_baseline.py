"""Typical-defender baseline for a ghost batch: habit vs scheme.

For each game, a :class:`acb.baseline.TypicalDefender` is fitted on the other
nine games' matchup pairs (leave one game out) and predicts where a typical ACB
defender would stand at each moment of ``outputs/ghost/<tag>/`` (free defenders
only; the on-ball defender stays where he was, as for the ghost). The typical
positions are scored with the same objective, which splits the gap:

    gap = value_actual - value_ghost = habit + scheme
    habit  = value_actual - value_typical   (this defence vs the league norm)
    scheme = value_typical - value_ghost    (the league norm vs the model optimum)

The typical positions are not held to the ghost's movement limit, so ``scheme``
can be negative. Coaching rules are scored for the typical positions too.

Writes to ``outputs/ghost/<tag>/``: ``typical_moments.parquet``,
``typical_defenders.parquet``, ``typical_rules.parquet``, ``typical_summary.csv``,
``typical_teams.csv`` (``typical_static_*`` with ``--static``, no ball velocity); the training pairs are cached in ``outputs/ghost/pairs.parquet``.

    python scripts/run_baseline.py --tag default
"""

from __future__ import annotations

import argparse
import time
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pandas as pd

from acb.baseline import TypicalDefender, ball_velocity, pair_frames
from acb.help import assignments_at
from acb.io import list_games, load_events, load_game_data, load_tracking
from acb.optimise import BestOptionObjective, game_scenes
from acb.rules import RULES, check_moment, matchup_index
from acb.validate import cluster_bootstrap
from acb.value import fit_value_models

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "ghost"


def _pairs(refresh: bool) -> pd.DataFrame:
    path = OUT / "pairs.parquet"
    if path.exists() and not refresh:
        pairs = pd.read_parquet(path)
        if {"bvx", "bvy"} <= set(pairs.columns):
            return pairs
    pairs = pd.concat([pair_frames(g) for g in list_games()], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_parquet(path, index=False)
    return pairs


def _objective(tag: str, surface, contest) -> BestOptionObjective:
    """The batch's objective: defaults, plus the overrides its tag was run with."""
    known = {
        "default": {},
        "picks": {},
        "stop0": {"drive_stop": 0.0},
        "wide": {"drive_stop": 0.3, "drive_sigma": 14.0},
    }
    if tag not in known:
        raise SystemExit(f"unknown objective settings for tag {tag!r}; add them to _objective")
    names = {f.name for f in fields(BestOptionObjective)}
    assert set(known[tag]) <= names
    return replace(BestOptionObjective(surface, contest), **known[tag])


def _ci(df: pd.DataFrame, col: str, n: int, group: str) -> tuple[float, float]:
    boot = cluster_bootstrap(df, lambda d: d[col].mean(), group=group, n=n)
    return tuple(np.percentile(boot, [2.5, 97.5]))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--tag", default="default")
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--refresh", action="store_true", help="rebuild the training pairs")
    p.add_argument(
        "--static", action="store_true", help="no ball velocity (outputs typical_static_*)"
    )
    args = p.parse_args()

    src = OUT / args.tag
    prefix = "typical_static" if args.static else "typical"
    moments = pd.read_parquet(src / "moments.parquet")
    defenders = pd.read_parquet(src / "defenders.parquet")
    ghost_xy = {
        (e, int(d)): (x, y)
        for e, d, x, y in defenders[["event_id", "def_id", "x_ghost", "y_ghost"]].itertuples(
            index=False
        )
    }
    surface, contest = fit_value_models()
    objective = _objective(args.tag, surface, contest)
    t0 = time.time()
    pairs = _pairs(args.refresh)
    print(f"{len(pairs)} training pairs ({time.time() - t0:.0f} s)")

    kinds = tuple(moments["kind"].unique())
    wanted = set(moments["event_id"])
    rows, drows, rrows, names = [], [], [], {}
    for g in sorted(moments["game_id"].unique()):
        g = int(g)
        gd = load_game_data(g)
        names.update({gd[s]["teamId"]: gd[s]["teamName"] for s in ("homeTeam", "awayTeam")})
        t0 = time.time()
        model = TypicalDefender(velocity=not args.static).fit(pairs[pairs["game_id"] != g])
        tracking = load_tracking(g)
        ball = tracking[tracking["team"] == "ball"].set_index("frame")[["x", "y"]]
        bvel = ball_velocity(tracking)
        matchups = load_events(g, "matchups")
        n = 0
        for s in game_scenes(g, tracking, kinds):
            e = s.meta["event_id"]
            if e not in wanted or s.meta["frame"] not in ball.index:
                continue
            assign = assignments_at(
                matchups[matchups["chanceId"] == s.meta["chance_id"]], s.meta["frame"]
            )
            man = matchup_index(s, assign)
            b = ball.loc[s.meta["frame"]].to_numpy(float).ravel()[:2] * s.meta["sign"]
            bv = np.nan_to_num(bvel.loc[s.meta["frame"]].to_numpy(float)) * s.meta["sign"]
            typical = s.defenders.copy()
            free = ~s.fixed
            typical[free] = model.predict(s.attackers[man[free]], b, bv)
            ghost = np.array([ghost_xy[(e, d)] for d in s.defender_ids], float)
            f = objective.bind(s)
            va, vt, vg = f(s.defenders), f(typical), f(ghost)
            sep = np.hypot(*(typical[:, None] - typical[None]).T)[np.triu_indices(5, 1)].min()
            rows.append(
                {
                    "event_id": e,
                    "kind": s.meta["kind"],
                    "game_id": g,
                    "chance_id": s.meta["chance_id"],
                    "def_team_id": s.meta["def_team_id"],
                    "value_actual": va,
                    "value_typical": vt,
                    "value_ghost": vg,
                    "habit": va - vt,
                    "scheme": vt - vg,
                    "gap": va - vg,
                    "typical_min_sep": sep,
                }
            )
            for i, d in enumerate(s.defender_ids):
                if free[i]:
                    drows.append(
                        {
                            "event_id": e,
                            "game_id": g,
                            "def_id": d,
                            "man_id": s.attacker_ids[man[i]],
                            "x": s.defenders[i, 0],
                            "y": s.defenders[i, 1],
                            "x_typical": typical[i, 0],
                            "y_typical": typical[i, 1],
                            "x_ghost": ghost[i, 0],
                            "y_ghost": ghost[i, 1],
                        }
                    )
            rrows.append(
                check_moment(s, typical, assign)
                .rename(columns={"ghost": "typical"})
                .assign(game_id=g)
            )
            n += 1
        print(f"game {g}: {n} moments ({time.time() - t0:.0f} s)")

    mom = pd.DataFrame(rows)
    mom["def_team"] = mom["def_team_id"].map(names)
    dfn = pd.DataFrame(drows)
    rul = pd.concat(rrows, ignore_index=True)
    mom.to_parquet(src / f"{prefix}_moments.parquet", index=False)
    dfn.to_parquet(src / f"{prefix}_defenders.parquet", index=False)
    rul.to_parquet(src / f"{prefix}_rules.parquet", index=False)

    # checks: the stored ghost values must match this objective
    chk = mom.merge(moments[["event_id", "value_actual", "value_ghost"]], on="event_id")
    dv = max(
        (chk["value_actual_x"] - chk["value_actual_y"]).abs().max(),
        (chk["value_ghost_x"] - chk["value_ghost_y"]).abs().max(),
    )
    err_t = np.hypot(dfn["x_typical"] - dfn["x"], dfn["y_typical"] - dfn["y"])
    err_g = np.hypot(dfn["x_ghost"] - dfn["x"], dfn["y_ghost"] - dfn["y"])

    summary = []
    for col in ("gap", "habit", "scheme"):
        lo, hi = _ci(mom, col, args.boot, "game_id")
        summary.append(
            {"stat": f"mean {col}", "estimate": mom[col].mean(), "ci_low": lo, "ci_high": hi}
        )
    summary += [
        {"stat": "share of moments with habit > 0", "estimate": (mom["habit"] > 0).mean()},
        {"stat": "share of moments with scheme < 0", "estimate": (mom["scheme"] < 0).mean()},
        {"stat": "median ft real -> typical (free defenders)", "estimate": err_t.median()},
        {"stat": "median ft real -> ghost (free defenders)", "estimate": err_g.median()},
        {
            "stat": "typical min separation < 3 ft (share)",
            "estimate": (mom["typical_min_sep"] < 3).mean(),
        },
        {"stat": "max |stored - recomputed| value", "estimate": dv},
    ]
    summary = pd.DataFrame(summary)
    summary.to_csv(src / f"{prefix}_summary.csv", index=False)

    teams = []
    for team, d in mom.groupby("def_team"):
        lo, hi = _ci(d, "habit", args.boot, "chance_id")
        teams.append(
            {
                "team": team,
                "games": d["game_id"].nunique(),
                "moments": len(d),
                "habit": d["habit"].mean(),
                "habit_ci_low": lo,
                "habit_ci_high": hi,
                "scheme": d["scheme"].mean(),
                "gap": d["gap"].mean(),
            }
        )
    teams = pd.DataFrame(teams).sort_values("habit")
    teams.to_csv(src / f"{prefix}_teams.csv", index=False)

    rates = rul.groupby("rule")[["actual", "typical"]].mean()
    ghost_rules = (
        pd.read_parquet(src / "rules.parquet") if (src / "rules.parquet").exists() else None
    )
    if ghost_rules is not None:
        rates["ghost"] = ghost_rules.groupby("rule")["ghost"].mean()
    pd.set_option("display.width", 200)
    print(f"\n{len(mom)} moments")
    print(summary.round(3).to_string(index=False))
    print("\nrule pass rates")
    print(rates.reindex(RULES).round(3))
    print("\nteams (habit CI: chance bootstrap; most teams have 1-2 games)")
    print(teams.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
