"""Coaching-rule checks for defender positions (real or ghost) at one moment.

The optimiser never sees these rules, so they are an outside check on the
ghosts: do they look like help defence a coach would teach? Each rule is scored
on the real positions and on the ghost positions of the same moment. Whether a
rule *applies* depends only on the attackers and the ball, so the two scores
are paired.

Positions are in the attack frame (offense attacks the hoop at negative x).
The ball side is the side of the floor (sign of ``y``) the ball handler is on;
with the handler within ``SIDE_FT`` of the middle, side rules do not apply.

Rules, per off-ball defender unless noted:

* ``goal_side``: closer to the hoop than their own man.
* ``weak_side_help``: own man on the weak side, so two passes away; the
  defender is within ``HELP_FT`` of the paint ("a foot in the paint").
* ``strong_corner_stay``: own man in the strong-side corner three; the defender
  stays within ``STAY_FT`` of him ("don't help off the strong-side corner").
* ``rim_protected`` (per moment): some off-ball defender is between the handler
  and the hoop, within ``RIM_FT`` of the hoop or within ``LANE_FT`` of the
  handler-to-hoop segment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from acb.optimise import Scene
from acb.value import BASELINE_X, HOOP_X, HOOP_Y, PAINT_HALF_WIDTH, PAINT_X_END, zone_of

SIDE_FT = 3.0
HELP_FT = 3.0
STAY_FT = 10.0  # real defenders sit a median 8.7 ft off a strong-corner man
RIM_FT = 6.0
LANE_FT = 4.0
RULES = ("goal_side", "weak_side_help", "strong_corner_stay", "rim_protected")
HOOP = np.array([HOOP_X, HOOP_Y])


def matchup_index(scene: Scene, assign: dict[int, int] | None = None) -> np.ndarray:
    """Attacker index guarded by each defender.

    Uses ``assign`` (defender id -> attacker id, e.g.
    :func:`acb.help.assignments_at`) where it points to an attacker on the
    court; the on-ball defender always guards the handler. The rest are
    matched by minimum total distance at the real positions.
    """
    n = len(scene.defender_ids)
    out = np.full(n, -1)
    out[scene.fixed] = scene.ball
    for i, d in enumerate(scene.defender_ids):
        a = (assign or {}).get(d)
        if out[i] < 0 and a in scene.attacker_ids:
            j = scene.attacker_ids.index(a)
            if j not in out:
                out[i] = j
    free_d = np.flatnonzero(out < 0)
    free_a = np.setdiff1d(np.arange(len(scene.attacker_ids)), out[out >= 0])
    if len(free_d):
        cost = np.hypot(*(scene.defenders[free_d, None] - scene.attackers[None, free_a]).T).T
        r, c = linear_sum_assignment(cost)
        out[free_d[r]] = free_a[c]
    return out


def paint_distance(xy: np.ndarray) -> np.ndarray:
    """Distance (ft) from each point to the paint rectangle (0 inside)."""
    dx = np.maximum.reduce([BASELINE_X - xy[:, 0], xy[:, 0] - PAINT_X_END, np.zeros(len(xy))])
    dy = np.maximum(np.abs(xy[:, 1]) - PAINT_HALF_WIDTH, 0.0)
    return np.hypot(dx, dy)


def _lane_distance(p: np.ndarray, a: np.ndarray) -> np.ndarray:
    ab = HOOP - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-9), 0.0, 1.0)
    return np.hypot(*(p - (a + t[:, None] * ab)).T)


def rule_flags(scene: Scene, defenders: np.ndarray, man: np.ndarray) -> pd.DataFrame:
    """Rules for one set of defender positions.

    One row per (defender, rule) where the rule applies, with ``passed``;
    ``rim_protected`` has ``def_idx`` -1. ``man`` is from :func:`matchup_index`.
    """
    att, h = scene.attackers, scene.attackers[scene.ball]
    off_ball = ~scene.fixed
    ball_side = np.sign(h[1]) if abs(h[1]) > SIDE_FT else 0.0
    men = att[man]
    d_hoop = np.hypot(*(defenders - HOOP).T)
    zone = zone_of(men[:, 0], men[:, 1])
    rows = []
    for i in np.flatnonzero(off_ball):
        rows.append((i, "goal_side", d_hoop[i] < np.hypot(*(men[i] - HOOP))))
        if ball_side and men[i, 1] * ball_side < -SIDE_FT:
            rows.append((i, "weak_side_help", paint_distance(defenders[[i]])[0] <= HELP_FT))
        if ball_side and zone[i] == "corner_3" and men[i, 1] * ball_side > 0:
            rows.append((i, "strong_corner_stay", np.hypot(*(defenders[i] - men[i])) <= STAY_FT))
    ahead = off_ball & (d_hoop < np.hypot(*(h - HOOP)))
    near = (d_hoop <= RIM_FT) | (_lane_distance(defenders, h) <= LANE_FT)
    rows.append((-1, "rim_protected", bool((ahead & near).any())))
    return pd.DataFrame(rows, columns=["def_idx", "rule", "passed"])


def check_moment(
    scene: Scene, ghost: np.ndarray, assign: dict[int, int] | None = None
) -> pd.DataFrame:
    """Paired rule checks for real and ghost positions of one moment.

    Returns one row per applicable (defender, rule): ``event_id``, ``def_id``
    (<NA> for per-moment rules), ``rule``, ``actual``, ``ghost``, plus context:
    ``handler_dist`` (handler to hoop, ft), and per defender ``man_zone``,
    ``man_dist`` (own man to hoop), ``man_handler_dist`` (own man to handler)
    and ``paint_actual`` / ``paint_ghost`` (defender to the paint, ft; NaN on
    per-moment rows).
    """
    man = matchup_index(scene, assign)
    a = rule_flags(scene, scene.defenders, man)
    g = rule_flags(scene, ghost, man)
    out = a.rename(columns={"passed": "actual"}).assign(ghost=g["passed"].to_numpy())
    h = scene.attackers[scene.ball]
    men = scene.attackers[man]
    idx = out["def_idx"].to_numpy()
    per = idx >= 0

    def ctx(values: np.ndarray, fill) -> np.ndarray:
        col = np.full(len(out), fill, dtype=object if isinstance(fill, str) else float)
        col[per] = values[idx[per]]
        return col

    out["handler_dist"] = float(np.hypot(*(h - HOOP)))
    out["man_zone"] = ctx(zone_of(men[:, 0], men[:, 1]), "")
    out["man_dist"] = ctx(np.hypot(*(men - HOOP).T), np.nan)
    out["man_handler_dist"] = ctx(np.hypot(*(men - h).T), np.nan)
    out["paint_actual"] = ctx(paint_distance(scene.defenders), np.nan)
    out["paint_ghost"] = ctx(paint_distance(ghost), np.nan)
    ids = np.array(scene.defender_ids + (pd.NA,), dtype=object)
    out.insert(0, "def_id", ids[idx])
    out.insert(0, "event_id", scene.meta.get("event_id"))
    return out.drop(columns="def_idx")


# --- when to help: weak-side help as a function of the handler's distance ------------

THREE_MAN_ZONES = ("corner_3", "above_break_3")


def weak_side(rules: pd.DataFrame) -> pd.DataFrame:
    """``weak_side_help`` rows with ``shooter`` (own man stands behind the arc)."""
    w = rules[rules["rule"] == "weak_side_help"].copy()
    w["shooter"] = w["man_zone"].isin(THREE_MAN_ZONES)
    return w


def logistic_fit(x: np.ndarray, y: np.ndarray, iters: int = 30) -> np.ndarray:
    """Unpenalised logistic regression ``[b0, b1]`` of ``y`` on ``x`` (IRLS)."""
    X = np.column_stack([np.ones(len(x)), np.asarray(x, float)])
    y = np.asarray(y, float)
    b = np.zeros(2)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(X @ b)))
        w = p * (1 - p) + 1e-9
        step = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (y - p))
        b = b + step
        if np.abs(step).max() < 1e-8:
            break
    return b


def help_fit(w: pd.DataFrame, side: str, grid: np.ndarray) -> np.ndarray:
    """``[d50, P(help) at each grid distance]`` for ``side`` ("actual"/"ghost").

    ``d50`` is the handler distance (ft) at which the fitted probability that
    the weak-side defender is in help position crosses one half.
    """
    b0, b1 = logistic_fit(w["handler_dist"], w[side])
    d50 = -b0 / b1 if b1 != 0 else np.nan
    return np.concatenate([[d50], 1.0 / (1.0 + np.exp(-(b0 + b1 * grid)))])
