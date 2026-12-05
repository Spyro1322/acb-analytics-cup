"""Tracking post-processing: Savitzky-Golay smoothing and the quality gate."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from acb.config import FPS, MAX_PRED_ERROR_FT


def _smooth_track(
    x: np.ndarray, y: np.ndarray, window: int, polyorder: int
) -> tuple[np.ndarray, ...]:
    """Smooth one gap-free track; return (x, y, vx, vy) with velocities in ft/s."""
    n = len(x)
    if n >= window:
        sx = savgol_filter(x, window, polyorder)
        sy = savgol_filter(y, window, polyorder)
        vx = savgol_filter(x, window, polyorder, deriv=1, delta=1 / FPS)
        vy = savgol_filter(y, window, polyorder, deriv=1, delta=1 / FPS)
        return sx, sy, vx, vy
    # Too short to filter: keep raw positions, finite-difference velocities.
    if n >= 2:
        return x.copy(), y.copy(), np.gradient(x) * FPS, np.gradient(y) * FPS
    return x.copy(), y.copy(), np.full(n, np.nan), np.full(n, np.nan)


def smooth(
    df: pd.DataFrame,
    window: int = 11,
    polyorder: int = 2,
    include_ball: bool = False,
) -> pd.DataFrame:
    """Add smoothed positions and velocities to tidy tracking.

    Adds ``x_s``, ``y_s`` (ft), ``vx``, ``vy`` and ``speed_s`` (ft/s). Each
    player's track is filtered separately and split wherever frames are not
    consecutive (substitutions, dead time, file gaps), so the filter never
    bridges a gap. ``window`` is in frames (11 = 0.44 s at 25 fps). The ball is
    left unsmoothed by default because the filter blunts passes and bounces;
    its velocity is then a plain finite difference.
    """
    if window % 2 == 0 or window <= polyorder:
        raise ValueError("window must be odd and greater than polyorder")

    out = df.sort_values(["team", "player_id", "frame"], kind="stable").copy()
    out["x_s"] = np.nan
    out["y_s"] = np.nan
    out["vx"] = np.nan
    out["vy"] = np.nan

    # The ball has player_id <NA>; group it on its own key.
    key = out["player_id"].astype("float64").fillna(-1.0).to_numpy()
    frames = out["frame"].to_numpy()
    x = out["x"].to_numpy()
    y = out["y"].to_numpy()
    is_ball = (out["team"] == "ball").to_numpy()
    res = np.full((len(out), 4), np.nan)

    # Track boundaries: entity changes or frame gap.
    new_track = np.ones(len(out), dtype=bool)
    new_track[1:] = (key[1:] != key[:-1]) | (np.diff(frames) != 1)
    starts = np.flatnonzero(new_track)
    ends = np.append(starts[1:], len(out))
    for s, e in zip(starts, ends):
        w = window if (include_ball or not is_ball[s]) else 10**9  # huge -> no filtering
        res[s:e] = np.column_stack(_smooth_track(x[s:e], y[s:e], w, polyorder))

    out[["x_s", "y_s", "vx", "vy"]] = res
    out["speed_s"] = np.hypot(out["vx"], out["vy"])
    return out.sort_values(["frame", "team", "player_id"], kind="stable").reset_index(drop=True)


def flag_quality(df: pd.DataFrame, max_pred_error: float = MAX_PRED_ERROR_FT) -> pd.DataFrame:
    """Add a row-level ``reliable`` flag: ``pred_error <= max_pred_error`` (feet).

    ``predError`` is SkillCorner's 90%-coverage error bound. About 1% of values are
    slightly negative (model noise, almost all above -0.02 ft); they pass the gate.
    """
    out = df.copy()
    out["reliable"] = out["pred_error"].le(max_pred_error)
    return out


def frame_quality(df: pd.DataFrame, max_pred_error: float = MAX_PRED_ERROR_FT) -> pd.DataFrame:
    """Per-frame summary of the 10 players (ball excluded).

    Columns: ``n_players``, ``n_unreliable`` (pred_error above the gate),
    ``max_pred_error``, ``n_detected``. Index is ``frame``.
    """
    players = df[df["team"] != "ball"]
    bad = players["pred_error"].gt(max_pred_error)
    g = players.assign(_bad=bad).groupby("frame")
    return pd.DataFrame(
        {
            "n_players": g.size(),
            "n_unreliable": g["_bad"].sum().astype(int),
            "max_pred_error": g["pred_error"].max(),
            "n_detected": g["detected"].sum().astype(int),
        }
    )
