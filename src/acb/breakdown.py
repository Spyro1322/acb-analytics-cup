"""Breakdowns of a ghost batch: pick coverages, defender roles, players, data quality.

All functions work on the batch outputs (``moments.parquet`` and
``defenders.parquet`` from ``scripts/run_optimiser.py``, plus the rule and
baseline tables), so nothing is re-optimised. Positions are in the attack frame.

Roles of the four off-ball defenders at a moment:

* ``second``: picks only, the pick's second defender, i.e. the screener's
  defender (``screenerDefId``), or after a switch, when that player is now on
  the ball, the ball handler's original defender (``ballhandlerDefId``).
* ``low_man``: of the remaining off-ball defenders, the one nearest the hoop.
* ``help``: the others.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from acb.validate import cluster_bootstrap
from acb.value import HOOP_X, HOOP_Y

ROLES = ("second", "low_man", "help")


def mean_ci(
    df: pd.DataFrame, col: str, group: str = "game_id", n: int = 1000
) -> tuple[float, float, float]:
    """Mean of ``col`` with a 95% CI from resampling whole ``group`` clusters."""
    if df.empty:
        return np.nan, np.nan, np.nan
    boot = cluster_bootstrap(df, lambda x: x[col].mean(), group=group, n=n)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(df[col].mean()), float(lo), float(hi)


def defender_roles(defenders: pd.DataFrame, labels: pd.DataFrame | None = None) -> pd.Series:
    """Role of each defender row (``on_ball`` or one of :data:`ROLES`).

    ``labels`` (picks) is indexed by ``event_id`` with ``screenerDefId`` and
    ``ballhandlerDefId``; without it no defender is ``second``.
    """
    d = defenders
    role = pd.Series("help", index=d.index, dtype=object)
    role[d["on_ball"]] = "on_ball"
    if labels is not None:
        lab = labels.reindex(d["event_id"])
        scr = lab["screenerDefId"].to_numpy(float)
        bh = lab["ballhandlerDefId"].to_numpy(float)
        did = d["def_id"].to_numpy(float)
        on_ball_ids = d[d["on_ball"]].set_index("event_id")["def_id"]
        screener_on_ball = (
            d["event_id"].map(on_ball_ids).to_numpy(float) == scr
        )  # switched: screener's defender is now on the ball
        second = np.where(screener_on_ball, bh, scr)
        role[(did == second) & ~d["on_ball"].to_numpy()] = "second"
    dist = np.hypot(d["x"] - HOOP_X, d["y"] - HOOP_Y)
    open_ = role == "help"
    low = dist[open_].groupby(d.loc[open_, "event_id"]).idxmin()
    role[low.to_numpy()] = "low_man"
    return role


def coverage_table(
    moments: pd.DataFrame, by: str, min_n: int = 10, n_boot: int = 1000
) -> pd.DataFrame:
    """Gap (and habit / scheme, if present) per value of ``by``, game-clustered CIs."""
    rows = []
    for key, g in moments.groupby(by):
        if len(g) < min_n:
            continue
        row = {"by": by, "coverage": key, "moments": len(g), "games": g["game_id"].nunique()}
        for col in ("gap", "habit", "scheme"):
            if col in g:
                row[col], row[f"{col}_low"], row[f"{col}_high"] = mean_ci(g, col, n=n_boot)
        row["value_actual"] = g["value_actual"].mean()
        row["value_ghost"] = g["value_ghost"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def role_table(defenders: pd.DataFrame, by: str) -> pd.DataFrame:
    """Per ``by`` x role: mean share and distance moved, and how often the role
    is the moment's biggest mover by share."""
    free = defenders[(defenders["role"] != "on_ball") & defenders["share"].notna()]
    top = free.loc[free.groupby("event_id")["share"].idxmax()]
    top_rate = top.groupby(by)["role"].value_counts(normalize=True).rename("top_mover")
    out = (
        free.groupby([by, "role"])
        .agg(n=("share", "size"), share=("share", "mean"), moved_ft=("moved_ft", "mean"))
        .join(top_rate)
        .fillna({"top_mover": 0.0})
        .reset_index()
    )
    return out


def role_excess(defenders: pd.DataFrame, kind: pd.Series) -> pd.Series:
    """Share minus the mean share of defenders in the same role and moment kind.

    Bigs guard screeners, and the screener's defender carries the largest
    share on picks, so raw shares rank roles rather than players.
    """
    key = [kind.to_numpy(), defenders["role"].to_numpy()]
    return defenders["share"] - defenders.groupby(key)["share"].transform("mean")


def player_shares(
    defenders: pd.DataFrame,
    names: pd.DataFrame,
    min_n: int = 30,
    n_boot: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    """Per player: mean leave-one-out share as an off-ball defender, with CIs.

    The CIs resample the player's chances (moments in one chance share a
    possession). With an ``excess`` column (:func:`role_excess`) it is
    summarised too, and ``differs`` flags players whose excess CI excludes 0;
    otherwise ``differs`` compares the raw share with the league mean.
    ``names`` maps ``def_id`` to ``name`` and ``team``.
    """
    free = defenders[~defenders["on_ball"] & defenders["share"].notna()].copy()
    free["chance"] = free["game_id"].astype(str) + "-" + free["chance_id"].astype(str)
    cols = [c for c in ("share", "excess") if c in free]
    league = free["share"].mean()
    rng = np.random.default_rng(seed)
    rows = []
    for pid, g in free.groupby("def_id"):
        if len(g) < min_n:
            continue
        per = g.groupby("chance").agg(size=("share", "size"), **{c: (c, "sum") for c in cols})
        idx = rng.integers(0, len(per), size=(n_boot, len(per)))
        size = per["size"].to_numpy(float)[idx].sum(1)
        row = {"def_id": pid, "moments": len(g), "chances": len(per)}
        for c in cols:
            boot = per[c].to_numpy(float)[idx].sum(1) / size
            row[c] = g[c].mean()
            row[f"{c}_low"], row[f"{c}_high"] = np.percentile(boot, [2.5, 97.5])
        row["moved_ft"] = g["moved_ft"].mean()
        if "role" in g:
            row["main_role"] = g["role"].mode().iloc[0]
        ref, c = (0.0, "excess") if "excess" in cols else (league, "share")
        row["differs"] = bool(row[f"{c}_low"] > ref or row[f"{c}_high"] < ref)
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    sort = "excess" if "excess" in cols else "share"
    out = out.merge(names, on="def_id", how="left").sort_values(sort, ascending=False)
    out.attrs["league_share"] = league
    return out.reset_index(drop=True)


def quality_check(
    moments: pd.DataFrame,
    rules: pd.DataFrame | None = None,
    thresholds: tuple[float | None, ...] = (None, 3.0, 2.0),
    n_boot: int = 1000,
) -> pd.DataFrame:
    """Headline numbers on all moments and on moments whose worst tracked
    player has ``max_pred_error`` within each threshold (ft)."""
    rows = []
    for thr in thresholds:
        m = moments if thr is None else moments[moments["max_pred_error"] <= thr]
        row = {"max_pred_error": "all" if thr is None else f"<= {thr:g} ft", "moments": len(m)}
        for col in ("gap", "habit", "scheme"):
            if col in m:
                row[col], row[f"{col}_low"], row[f"{col}_high"] = mean_ci(m, col, n=n_boot)
        if rules is not None:
            r = rules[rules["event_id"].isin(m["event_id"])]
            for rule, g in r.groupby("rule"):
                row[f"{rule}_actual"] = g["actual"].mean()
                row[f"{rule}_ghost"] = g["ghost"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def seed_comparison(
    runs: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]],
    base: str,
    n_boot: int = 1000,
) -> pd.DataFrame:
    """Compare ghost batches that differ only in the optimiser's random seed.

    ``runs[tag] = (moments, defenders, rules or None)``. Per tag: mean gap with
    a game-clustered CI, correlation of the per-moment gap with ``base``, how
    far its ghosts are from the ``base`` ghosts (off-ball defenders), and the
    ghost pass rate of each coaching rule.
    """
    bm, bd, _ = runs[base]
    bgap = bm.set_index("event_id")["gap"]
    bxy = bd[~bd["on_ball"]].set_index(["event_id", "def_id"])[["x_ghost", "y_ghost"]]
    rows = []
    for tag, (m, d, rules) in runs.items():
        row = {"tag": tag, "moments": len(m)}
        row["gap"], row["gap_low"], row["gap_high"] = mean_ci(m, "gap", n=n_boot)
        g = m.set_index("event_id")["gap"].reindex(bgap.index)
        row["gap_corr_with_base"] = float(np.corrcoef(g.dropna(), bgap[g.notna()])[0, 1])
        xy = d[~d["on_ball"]].set_index(["event_id", "def_id"])[["x_ghost", "y_ghost"]]
        both = bxy.join(xy, rsuffix="_run", how="inner")
        dist = np.hypot(
            both["x_ghost"] - both["x_ghost_run"], both["y_ghost"] - both["y_ghost_run"]
        )
        row["ghost_shift_median_ft"] = float(dist.median())
        row["ghost_within_3ft"] = float((dist <= 3.0).mean())
        if rules is not None:
            for rule, r in rules.groupby("rule"):
                row[f"{rule}_ghost"] = r["ghost"].mean()
        rows.append(row)
    return pd.DataFrame(rows)
