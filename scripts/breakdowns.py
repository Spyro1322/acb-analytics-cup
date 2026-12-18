"""Breakdowns of the ghost batches: pick coverages, players, tracking quality.

Reads saved outputs only (no re-optimising). Writes:

* ``outputs/ghost/picks/coverage.csv``: gap, habit and scheme per coverage
  label (SkillCorner ``bhrDefType``: over / under / switch ..., ``scrDefType``:
  soft / show / switch ...), game-clustered CIs.
* ``outputs/ghost/picks/coverage_roles.csv``: per coverage x off-ball role
  (second pick defender, low man, other help), the mean leave-one-out share,
  distance moved and how often that role is the biggest mover.
* ``outputs/ghost/players.csv``: per player (drives + picks, off-ball), mean
  share and role-adjusted share (minus the mean for the same role and moment
  kind) with chance-bootstrap CIs, and whether the adjusted share differs from 0.
* ``outputs/ghost/<tag>/quality.csv``: headline numbers on all moments and on
  moments with every player's ``predError`` within 3 ft and 2 ft.
* ``outputs/ghost/seeds.csv`` (if ``outputs/ghost/seed*/`` exist): the drive
  batch re-run with other optimiser seeds vs the default (seed 0).

    python scripts/breakdowns.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from acb.breakdown import (
    coverage_table,
    defender_roles,
    player_shares,
    quality_check,
    role_excess,
    role_table,
    seed_comparison,
)
from acb.io import load_events, load_rosters

ROOT = Path(__file__).resolve().parents[1]
GHOST = ROOT / "outputs" / "ghost"
LABELS = ["id", "bhrDefType", "scrDefType", "screenerDefId", "ballhandlerDefId", "locationType"]


def _batch(tag: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    src = GHOST / tag
    m = pd.read_parquet(src / "moments.parquet")
    typ = src / "typical_moments.parquet"
    if typ.exists():
        m = m.merge(pd.read_parquet(typ)[["event_id", "habit", "scheme"]], on="event_id")
    return m, pd.read_parquet(src / "defenders.parquet")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--min-moments", type=int, default=30, help="per player")
    args = p.parse_args()
    pd.set_option("display.width", 200)

    # pick coverages
    moments, defenders = _batch("picks")
    games = moments["game_id"].unique()
    labels = pd.concat([load_events(int(g), "picks")[LABELS] for g in games])
    labels = labels.rename(columns={"id": "event_id"}).set_index("event_id")
    moments = moments.join(labels, on="event_id")
    defenders = defenders.join(labels[["bhrDefType", "scrDefType"]], on="event_id")
    defenders["role"] = defender_roles(defenders, labels)
    cov = pd.concat(
        [coverage_table(moments, by, n_boot=args.boot) for by in ("bhrDefType", "scrDefType")]
    )
    cov.to_csv(GHOST / "picks" / "coverage.csv", index=False)
    roles = pd.concat(
        [role_table(defenders, by).rename(columns={by: "coverage"}).assign(by=by)
         for by in ("bhrDefType", "scrDefType")]
    )  # fmt: skip
    roles.to_csv(GHOST / "picks" / "coverage_roles.csv", index=False)
    print("pick coverages\n" + cov.round(3).to_string(index=False))
    print("\nroles by coverage\n" + roles.round(3).to_string(index=False))

    # players, drives + picks; shares compared within role (bigs guard screeners)
    drives_m, drives_d = _batch("default")
    drives_d["role"] = defender_roles(drives_d)
    both = pd.concat(
        [drives_d.assign(kind="drive"),
         defenders.drop(columns=["bhrDefType", "scrDefType"]).assign(kind="pick")],
        ignore_index=True,
    )  # fmt: skip
    both = both.merge(
        pd.concat([drives_m, moments])[["event_id", "chance_id"]], on="event_id", how="left"
    )
    both["excess"] = role_excess(both, both["kind"])
    rosters = pd.concat([load_rosters(int(g)) for g in both["game_id"].unique()])
    names = (
        rosters.drop(columns="team")
        .rename(columns={"raw_player_id": "def_id", "team_name": "team"})[
            ["def_id", "name", "team"]
        ]
        .drop_duplicates("def_id")
    )
    players = player_shares(both, names, min_n=args.min_moments, n_boot=args.boot)
    players.to_csv(GHOST / "players.csv", index=False)
    print(
        f"\nplayers with >= {args.min_moments} off-ball moments: {len(players)}; league mean "
        f"share {players.attrs['league_share']:.4f}; role-adjusted CI excludes 0 for "
        f"{players['differs'].sum()}"
    )
    show = ["name", "team", "main_role", "moments", "share", "excess", "excess_low", "excess_high"]
    print(players[show].head(8).round(4).to_string(index=False))
    print(players[show].tail(5).round(4).to_string(index=False))
    print(players.groupby("main_role")["share"].describe().round(4).to_string())

    # tracking quality
    for tag, m in (("default", drives_m), ("picks", moments)):
        rules = pd.read_parquet(GHOST / tag / "rules.parquet")
        q = quality_check(m, rules, n_boot=args.boot)
        q.to_csv(GHOST / tag / "quality.csv", index=False)
        print(f"\nquality filter, {tag}\n" + q.round(3).T.to_string(header=False))

    # optimiser seeds (drives)
    seeds = sorted(d.name for d in GHOST.glob("seed*") if (d / "moments.parquet").exists())
    if seeds:
        runs = {}
        for tag in ["default", *seeds]:
            r = GHOST / tag / "rules.parquet"
            runs[tag] = (
                pd.read_parquet(GHOST / tag / "moments.parquet"),
                pd.read_parquet(GHOST / tag / "defenders.parquet"),
                pd.read_parquet(r) if r.exists() else None,
            )
        sc = seed_comparison(runs, "default", n_boot=args.boot)
        sc.to_csv(GHOST / "seeds.csv", index=False)
        print("\noptimiser seeds (drives)\n" + sc.round(3).T.to_string(header=False))


if __name__ == "__main__":
    main()
