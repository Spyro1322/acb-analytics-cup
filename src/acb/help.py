"""Rule-based help-defence detector on drives, built on SkillCorner ``matchups``.

For every drive, each off-ball defender's assignment at the drive's start comes
from ``matchups``. During the drive, a defender is **helping** when, for at least
``min_frames`` consecutive frames, they are

1. closer to the driver than to their own assigned attacker, and
2. in a position to stop the drive: within ``near_driver_ft`` of the driver, or
   within ``lane_ft`` of the segment from the driver to the rim,

and (optionally) has moved at least ``min_leave_ft`` further from their own man
than at the drive's start.

Positions are in the attack frame (offense attacks the hoop at negative x), with
the sign taken from the drive's own ``possessionId``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from acb.value import HOOP_X, HOOP_Y


@dataclass(frozen=True)
class HelpRule:
    """Thresholds for the detector (feet, frames)."""

    near_driver_ft: float = 6.0
    lane_ft: float = 6.0
    min_frames: int = 5  # 0.2 s at 25 fps
    pad_after: int = 0  # extra frames after the drive's end to scan
    min_leave_ft: float = 0.0  # must also drift this far from own man during the drive


DEFAULT_RULE = HelpRule()


def _segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from points ``p`` (n, 2) to segments ``a``->``b`` (n, 2 each)."""
    ab = b - a
    denom = np.maximum((ab**2).sum(axis=1), 1e-9)
    t = np.clip(((p - a) * ab).sum(axis=1) / denom, 0.0, 1.0)
    proj = a + t[:, None] * ab
    return np.hypot(*(p - proj).T)


def _longest_run(mask: np.ndarray) -> tuple[int, int]:
    """(length, start index) of the longest run of True in ``mask``."""
    best_len, best_start, cur_len = 0, -1, 0
    for i, m in enumerate(mask):
        cur_len = cur_len + 1 if m else 0
        if cur_len > best_len:
            best_len, best_start = cur_len, i - cur_len + 1
    return best_len, best_start


def assignments_at(matchups: pd.DataFrame, frame: int) -> dict[int, int]:
    """Defender -> attacker assignments active at ``frame`` (latest interval wins)."""
    m = matchups[(matchups["startFrame"] <= frame) & (matchups["endFrame"] >= frame)]
    m = m.sort_values("startFrame")
    return dict(zip(m["defPlayerId"].astype(int), m["offPlayerId"].astype(int)))


def drive_help(
    drive: pd.Series,
    tracking: pd.DataFrame,
    matchups: pd.DataFrame,
    sign: int,
    rule: HelpRule = DEFAULT_RULE,
) -> pd.DataFrame:
    """Per off-ball defender help metrics for one drive.

    ``tracking`` is the game's tidy tracking (raw coordinates); ``sign`` is the
    drive's attack sign (:func:`acb.tracking.possession_signs`). Returns one row
    per off-ball defender with: ``def_id``, ``assigned_id``, ``helped`` (bool),
    ``help_frames`` (longest qualifying run), ``help_start`` (frame or <NA>),
    ``min_dist_driver``, ``max_leave_ft`` (largest distance from own man minus
    the distance at the drive's start), ``mean_help_score`` (mean of
    distance-to-own-man minus distance-to-driver; positive = sagging to the ball).
    Empty if the drive lacks tracking or matchups.
    """
    start, end = int(drive["startFrame"]), int(drive["endFrame"]) + rule.pad_after
    assign = assignments_at(matchups, start)
    driver = int(drive["ballhandlerId"])
    on_ball = [d for d, o in assign.items() if o == driver]
    if not assign or len(assign) < 5:
        return pd.DataFrame()

    clip = tracking[tracking["frame"].between(start, end) & (tracking["team"] != "ball")]
    pos = {
        int(pid): g.set_index("frame")[["x", "y"]].reindex(range(start, end + 1)).to_numpy() * sign
        for pid, g in clip.groupby("raw_player_id")
    }
    if driver not in pos:
        return pd.DataFrame()
    drv = pos[driver]
    hoop = np.broadcast_to([HOOP_X, HOOP_Y], drv.shape)

    rows = []
    for d, own in assign.items():
        if d in on_ball or d not in pos or own not in pos:
            continue
        dp, op = pos[d], pos[own]
        d_drv = np.hypot(*(dp - drv).T)
        d_own = np.hypot(*(dp - op).T)
        d_lane = _segment_distance(dp, drv, hoop)
        ok = (d_drv < d_own) & ((d_drv <= rule.near_driver_ft) | (d_lane <= rule.lane_ft))
        ok &= ~np.isnan(d_drv) & ~np.isnan(d_own)
        run, run_start = _longest_run(ok)
        leave = np.nanmax(d_own) - d_own[0]
        helped = run >= rule.min_frames and leave >= rule.min_leave_ft
        rows.append(
            {
                "drive_id": drive["id"],
                "def_id": d,
                "assigned_id": own,
                "helped": helped,
                "help_frames": run,
                "help_start": start + run_start if helped else pd.NA,
                "min_dist_driver": np.nanmin(d_drv),
                "max_leave_ft": leave,
                "mean_help_score": np.nanmean(d_own - d_drv),
            }
        )
    return pd.DataFrame(rows)


def game_help(
    game_id: int, rule: HelpRule = DEFAULT_RULE, tracking: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Help metrics for every drive in a game (one row per drive x off-ball defender)."""
    from acb.io import load_events, load_tracking
    from acb.tracking import possession_signs

    if tracking is None:
        tracking = load_tracking(game_id)
    drives = load_events(game_id, "drives")
    matchups = load_events(game_id, "matchups")
    signs = possession_signs(load_events(game_id, "possessions"))
    out = []
    for _, d in drives.iterrows():
        if pd.isna(d["ballhandlerId"]) or d["possessionId"] not in signs.index:
            continue
        m = matchups[matchups["chanceId"] == d["chanceId"]]
        res = drive_help(d, tracking, m, int(signs[d["possessionId"]]), rule)
        if len(res):
            out.append(res.assign(game_id=game_id))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
