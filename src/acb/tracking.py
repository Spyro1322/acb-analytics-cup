"""Tracking post-processing: smoothing, quality gate, possession context, attack frame."""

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


#: Coordinate columns rotated by :func:`to_attack_frame` (those present are used).
_XY_COLUMNS = (("x", "y"), ("x_s", "y_s"), ("vx", "vy"))


def assign_possessions(df: pd.DataFrame, possessions: pd.DataFrame) -> pd.DataFrame:
    """Tag every tracking row with its possession.

    Adds ``possession_id``, ``off_team_id``, ``offense`` (row is an offensive
    player; ``<NA>`` for the ball and outside possessions) and ``att_sign``.
    ``att_sign`` is +1 when the offense attacks the hoop at negative x in
    tracking coordinates (``possessions.leftHoop``) and -1 otherwise; multiply
    x and y by it to get event coordinates (see :func:`to_attack_frame`).
    Frames outside every possession get ``<NA>``. If two possessions share a
    boundary frame, the later one wins.

    This frame-based lookup is for continuous spans. For anything anchored on an
    event, take the sign from the event's own ``possessionId`` instead
    (:func:`possession_signs`): across the 10 games, 12 of 2,068 shot/drive
    frames sit on a boundary where the lookup picks the neighbouring possession,
    and 24 fall between possessions.
    """
    pos = (
        possessions[["id", "startFrame", "endFrame", "offTeamId", "leftHoop"]]
        .sort_values("startFrame")
        .rename(columns={"id": "possession_id", "offTeamId": "off_team_id"})
    )
    frames = pd.DataFrame({"frame": np.sort(df["frame"].unique())})
    m = pd.merge_asof(frames, pos, left_on="frame", right_on="startFrame", direction="backward")
    inside = m["frame"].le(m["endFrame"])  # False also where no possession started yet
    sign = m["leftHoop"].astype("boolean").map({True: 1, False: -1})
    m = pd.DataFrame(
        {
            "frame": m["frame"],
            "possession_id": m["possession_id"].where(inside),
            "off_team_id": m["off_team_id"].where(inside).astype("Int64"),
            "att_sign": sign.where(inside).astype("Int64"),
        }
    )

    out = df.merge(m, on="frame", how="left")
    offense = (out["team_id"] == out["off_team_id"]).astype("boolean")
    offense[out["team"].eq("ball") | out["off_team_id"].isna()] = pd.NA
    out["offense"] = offense
    return out


def possession_signs(possessions: pd.DataFrame) -> pd.Series:
    """Attack sign per possession id: +1 if the offense attacks negative x in tracking."""
    return pd.Series(
        np.where(possessions["leftHoop"].astype(bool), 1, -1),
        index=possessions["id"],
        name="att_sign",
    )


def to_attack_frame(df: pd.DataFrame, sign: int | None = None) -> pd.DataFrame:
    """Rotate coordinates so the offense attacks negative x, as in event locations.

    Uses ``sign`` (+1 or -1) for every row when given, e.g.
    ``possession_signs(possessions)[event.possessionId]`` for an event-anchored
    clip; otherwise the per-row ``att_sign`` from :func:`assign_possessions`.
    Rotates (180 degrees) ``x, y`` and, when present, ``x_s, y_s`` and
    ``vx, vy``. Rows without a sign get NaN coordinates.
    """
    if sign is not None and sign not in (1, -1):
        raise ValueError("sign must be +1 or -1")
    out = df.copy()
    if sign is None:
        factor = out["att_sign"].astype("float64").to_numpy()
    else:
        factor = float(sign)
    for cx, cy in _XY_COLUMNS:
        if cx in out:
            out[cx] = out[cx].to_numpy() * factor
            out[cy] = out[cy].to_numpy() * factor
    return out
