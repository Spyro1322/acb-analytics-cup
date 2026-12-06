"""Calibration of the optimiser's objective parameters from the 10 tracking games.

* :func:`closing_samples` / :func:`fit_closing`: how close the nearest defender
  gets to a shot's release spot, given their distance ``t`` seconds earlier
  (``close_floor_*``, ``close_tau_*`` in :class:`acb.optimise.BestOptionObjective`).
* :func:`drive_lane_samples` / :func:`fit_lane_stop`: whether help near the
  driver->rim lane at the drive moment lowers the chance of a rim attempt
  (``drive_stop``, ``drive_sigma``), first fit on rim attempts.
* :func:`chance_points` / :func:`points_grid` / :func:`one_se_choice`: the
  default ``drive_stop`` / ``drive_sigma``, chosen by how well the objective at
  the real positions predicts the chance's points (leave one game out), taking
  the most local setting within one SE of the best.

The first two fits minimise a simple loss with Nelder-Mead; :func:`logo` refits leaving
one game out, to check stability and out-of-sample fit.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from acb.optimise import HOOP, Scene

#: Lags (frames) before release at which the defender distance is measured.
CLOSING_LAGS = (12, 25)


def closing_samples(game_id: int, tracking: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per (shot, lag): nearest-defender distance to the release spot.

    Columns: ``game_id``, ``three``, ``t`` (seconds before release), ``d``
    (distance then, from tracking), ``d0`` (event ``closestDefDist`` at release).
    Heaves and shots without a shooter or defender distance are skipped.
    """
    from acb.config import FPS
    from acb.io import load_events, load_tracking

    if tracking is None:
        tracking = load_tracking(game_id)
    tr = tracking[tracking["team"] != "ball"]
    by_frame = {f: g for f, g in tr.groupby("frame")}
    shots = load_events(game_id, "shots")
    shots = shots[
        shots["shooterId"].notna() & shots["closestDefDist"].notna() & shots["shotType"].ne("heave")
    ]
    rows = []
    for _, s in shots.iterrows():
        f = int(s["startFrame"])
        now = by_frame.get(f)
        if now is None:
            continue
        me = now[now["raw_player_id"] == int(s["shooterId"])]
        if len(me) != 1:
            continue
        team, spot = me["team_id"].iloc[0], me[["x", "y"]].to_numpy()[0]
        for lag in CLOSING_LAGS:
            before = by_frame.get(f - lag)
            if before is None:
                continue
            dfn = before[before["team_id"] != team][["x", "y"]].to_numpy()
            if len(dfn) != 5:
                continue
            rows.append(
                {
                    "game_id": game_id,
                    "three": bool(s["three"]),
                    "t": lag / FPS,
                    "d": float(np.min(np.hypot(*(dfn - spot).T))),
                    "d0": float(s["closestDefDist"]),
                }
            )
    return pd.DataFrame(rows)


def closing_predict(params: np.ndarray, d: np.ndarray, t: np.ndarray) -> np.ndarray:
    """``floor + (d - floor) exp(-t / tau)`` where ``d > floor``, else ``d``."""
    floor, tau = params
    return np.where(d > floor, floor + (d - floor) * np.exp(-t / tau), d)


def _closing_loss(params, df: pd.DataFrame) -> float:
    if params[0] <= 0 or params[1] <= 0:
        return 1e9
    pred = closing_predict(params, df["d"].to_numpy(), df["t"].to_numpy())
    return float(np.abs(pred - df["d0"].to_numpy()).mean())


def fit_closing(df: pd.DataFrame) -> tuple[np.ndarray, float]:
    """(floor, tau) by least absolute deviation (median fit), and the mean abs error."""
    r = minimize(_closing_loss, [2.0, 0.5], args=(df,), method="Nelder-Mead")
    return r.x, float(r.fun)


def drive_lane_samples(scenes: list[Scene]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Help defenders' distances to the driver->rim lane, rim attempt flag, game id.

    Returns ``D`` (n, 4) sorted distances (ft) of the non-fixed defenders to the
    segment from the driver to the rim point 3 ft in front of the hoop, ``y``
    (drive ended ``shotNearBasket``) and ``game`` per scene.
    """
    dists, y, game = [], [], []
    for s in scenes:
        drv = s.attackers[s.ball]
        rim = HOOP + (drv - HOOP) / np.linalg.norm(drv - HOOP) * 3.0
        ab = rim - drv
        q = s.defenders[~s.fixed]
        t = np.clip(((q - drv) @ ab) / max(ab @ ab, 1e-9), 0, 1)
        dists.append(np.sort(np.linalg.norm(q - (drv + t[:, None] * ab), axis=1)))
        y.append(s.meta["end_type"] == "shotNearBasket")
        game.append(s.meta["game_id"])
    return np.array(dists), np.array(y), np.array(game)


def lane_nll(params, D: np.ndarray, y: np.ndarray, form: str = "prod") -> float:
    """Bernoulli negative log-likelihood of ``base * P(lane not stopped)``.

    ``form="prod"``: helpers act independently; ``"max"``: only the best one counts.
    """
    base, stop, sigma = params
    if not (0 < base < 1 and 0 <= stop < 1 and 0.3 < sigma < 15):
        return 1e9
    k = stop * np.exp(-0.5 * (D / sigma) ** 2)
    through = np.prod(1 - k, axis=1) if form == "prod" else 1 - k.max(axis=1)
    p = np.clip(base * through, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (~y) * np.log(1 - p)).sum())


def fit_lane_stop(D: np.ndarray, y: np.ndarray, form: str = "prod") -> tuple[np.ndarray, float]:
    """(base, stop, sigma) by maximum likelihood, and the minimised NLL."""
    r = minimize(lane_nll, [0.45, 0.2, 3.0], args=(D, y, form), method="Nelder-Mead")
    return r.x, float(r.fun)


def logo(
    groups: np.ndarray,
    fit: Callable[[np.ndarray], tuple],
    score: Callable[[tuple, np.ndarray], float],
) -> tuple[list, float]:
    """Leave-one-group-out: fit on the rest, score the held-out group; sum of scores."""
    params, total = [], 0.0
    for g in np.unique(groups):
        p = fit(groups != g)
        params.append(p)
        total += score(p, groups == g)
    return params, total


def chance_points(game_id: int) -> pd.Series:
    """Points scored in each chance (made field goals + made free throws), by chance id.

    Matches ``chances.ptsScored`` on all 2,055 chances of the 10 games.
    """
    from acb.io import load_events

    shots = load_events(game_id, "shots")
    fts = load_events(game_id, "free_throws")
    chances = load_events(game_id, "chances")
    fg = (
        (shots["outcome"].astype(bool) * np.where(shots["three"], 3, 2))
        .groupby(shots["chanceId"])
        .sum()
    )
    ft = fts["outcome"].astype(bool).astype(int).groupby(fts["chanceId"]).sum()
    return fg.add(ft, fill_value=0).reindex(chances["id"]).fillna(0).rename("points")


def logo_linear_errors(v: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Held-out squared errors of ``y ~ a + b v``, refitted leaving one group out."""
    err = np.empty(len(y))
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        b, a = np.polyfit(v[tr], y[tr], 1)
        err[te] = (y[te] - (a + b * v[te])) ** 2
    return err


def grid_values(
    scenes: list[Scene], objective, grid: dict[str, list[float]]
) -> dict[tuple, np.ndarray]:
    """Objective at the real positions of every scene, for each grid combination.

    ``grid`` maps parameter names to values; keys of the result are value
    tuples in the order of ``grid``.
    """
    from dataclasses import replace
    from itertools import product

    keys = list(grid)
    out = {}
    for combo in product(*grid.values()):
        obj = replace(objective, **dict(zip(keys, combo)))
        out[combo] = np.array([obj.bind(s)(s.defenders) for s in scenes])
    return out


def points_table(
    values: dict[tuple, np.ndarray],
    keys: list[str],
    points: np.ndarray,
    games: np.ndarray,
) -> pd.DataFrame:
    """Held-out fit of ``points ~ a + b value`` for each grid combination.

    Returns one row per combination with the leave-one-game-out ``mse``,
    ``diff`` (vs the best combination) and ``se`` of that difference, clustered
    by game.
    """
    errors = {c: logo_linear_errors(v, points, games) for c, v in values.items()}
    best = min(errors, key=lambda k: errors[k].mean())
    ug = np.unique(games)
    rows = []
    for combo, e in errors.items():
        d = e - errors[best]
        per_game = np.array([d[games == g].sum() for g in ug])
        rows.append(
            {
                **dict(zip(keys, combo)),
                "mse": e.mean(),
                "diff": d.mean(),
                "se": per_game.std(ddof=1) * np.sqrt(len(ug)) / len(points),
            }
        )
    return pd.DataFrame(rows)


def points_grid(
    scenes: list[Scene],
    objective,
    points: np.ndarray,
    grid: dict[str, list[float]],
) -> pd.DataFrame:
    """Score objective parameters by how well value(actual) predicts chance points.

    :func:`grid_values` then :func:`points_table`, with games from the scenes.
    """
    games = np.array([s.meta["game_id"] for s in scenes])
    return points_table(grid_values(scenes, objective, grid), list(grid), points, games)


def one_se_choice(table: pd.DataFrame, order: list[str]) -> pd.Series:
    """Most conservative row within one SE of the best (one-standard-error rule).

    The tolerance is the median SE of the differences; rows are ranked by the
    columns in ``order`` (ascending) and the first within tolerance is returned.
    """
    tol = table.loc[table["se"] > 0, "se"].median()
    ok = table[table["diff"] <= tol]
    return ok.sort_values(order).iloc[0]
