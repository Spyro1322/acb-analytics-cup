"""Validation helpers: chance outcomes and game-clustered bootstrap."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from acb.value import ContestModel, ValueSurface


def chance_xpts(game_id: int, surface: ValueSurface, contest: ContestModel) -> pd.Series:
    """Expected points of the shots each chance produced, by chance id.

    Each located, non-heave shot is valued with the value surface at its zone and
    ``P(contested)`` from its event ``closestDefDist``; a chance's value is the
    sum over its shots (0 if it had none). Less noisy than points scored, and it
    measures the shot quality the defense allowed.
    """
    from acb.io import load_events

    shots = load_events(game_id, "shots")
    chances = load_events(game_id, "chances")
    s = shots[shots["location"].notna() & shots["closestDefDist"].notna()]
    s = s[s["shotType"].ne("heave")]
    loc = np.array(s["location"].tolist(), float).reshape(-1, 2)
    three = s["three"].astype(bool).to_numpy()
    p_c = contest.predict_array(s["closestDefDist"].to_numpy(float), three)
    xp = surface.expected_points(loc[:, 0], loc[:, 1], p_c) if len(s) else np.array([])
    out = pd.Series(xp, index=s["chanceId"].to_numpy()).groupby(level=0).sum()
    return out.reindex(chances["id"]).fillna(0.0).rename("xpts")


def cluster_bootstrap(
    df: pd.DataFrame,
    stat: Callable[[pd.DataFrame], float | np.ndarray],
    group: str = "game_id",
    n: int = 2000,
    seed: int = 0,
) -> np.ndarray:
    """Statistic recomputed on ``n`` resamples of whole groups (with replacement)."""
    rng = np.random.default_rng(seed)
    parts = {g: d for g, d in df.groupby(group)}
    keys = np.array(list(parts))
    out = []
    for _ in range(n):
        sample = pd.concat([parts[k] for k in rng.choice(keys, len(keys))], ignore_index=True)
        out.append(stat(sample))
    return np.array(out)


def ols(df: pd.DataFrame, y: str, xs: list[str]) -> np.ndarray:
    """OLS coefficients ``[intercept, *xs]``."""
    X = np.column_stack([np.ones(len(df)), *[df[x].to_numpy(float) for x in xs]])
    return np.linalg.lstsq(X, df[y].to_numpy(float), rcond=None)[0]
