"""Typical-defender baseline: where an ACB defender usually stands.

For every SkillCorner ``matchups`` pair (defender, own man) in the half court,
sampled every ``stride`` frames, the defender's offset from their man is
modelled from the man's and the ball's positions (attack frame, offense
attacks the hoop at negative x). Two gradient-boosted regressors predict the
offset ``(dx, dy)``; the court is left-right symmetric, so training rows are
mirrored in ``y``.

Used with the optimiser's objective, the typical positions split the
positioning gap: ``actual - ghost = (actual - typical) + (typical - ghost)``,
i.e. *habit* (how far this defence was from the league norm) plus *scheme*
(how far the league norm is from the model's optimum).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from acb.config import MAX_PRED_ERROR_FT
from acb.value import HOOP_X, HOOP_Y

FEATURES = ("mx", "my", "bx", "by", "man_hoop", "man_ball", "ball_hoop")
VELOCITY_FEATURES = ("bvx", "bvy", "b_approach")
FLIP = np.array([1.0, -1.0])


def features(man: np.ndarray, ball: np.ndarray, ball_v: np.ndarray | None = None) -> pd.DataFrame:
    """Model features from the man's and the ball's positions, both ``(n, 2)``.

    With ``ball_v`` (ft/s, ``(n, 2)``) adds the ball's velocity and its speed
    towards the hoop (``b_approach``), which tells a drive from a reset.
    """
    man, ball = np.asarray(man, float).reshape(-1, 2), np.asarray(ball, float).reshape(-1, 2)
    hoop = np.array([HOOP_X, HOOP_Y])
    ball_hoop = np.hypot(*(ball - hoop).T)
    X = pd.DataFrame(
        {
            "mx": man[:, 0],
            "my": man[:, 1],
            "bx": ball[:, 0],
            "by": ball[:, 1],
            "man_hoop": np.hypot(*(man - hoop).T),
            "man_ball": np.hypot(*(man - ball).T),
            "ball_hoop": ball_hoop,
        }
    )
    if ball_v is not None:
        v = np.asarray(ball_v, float).reshape(-1, 2)
        X["bvx"], X["bvy"] = v[:, 0], v[:, 1]
        X["b_approach"] = ((hoop - ball) * v).sum(axis=1) / np.maximum(ball_hoop, 1e-6)
    return X


def ball_velocity(tracking: pd.DataFrame, half_window: int = 2) -> pd.DataFrame:
    """Ball velocity (ft/s, tracking coordinates) per frame: centred difference.

    ``(pos[f + k] - pos[f - k]) / (2k / FPS)`` with ``k = half_window``; NaN
    where either neighbouring frame has no ball.
    """
    from acb.config import FPS

    b = tracking.loc[tracking["team"] == "ball", ["frame", "x", "y"]].drop_duplicates("frame")
    b = b.set_index("frame").sort_index()
    b = b.reindex(range(int(b.index.min()), int(b.index.max()) + 1))
    k = half_window
    v = (b.shift(-k) - b.shift(k)) / (2 * k / FPS)
    return v.rename(columns={"x": "bvx", "y": "bvy"})


def pair_frames(
    game_id: int,
    tracking: pd.DataFrame | None = None,
    stride: int = 5,
    max_pred_error: float = MAX_PRED_ERROR_FT,
) -> pd.DataFrame:
    """Training rows for one game: defender, man and ball positions per sampled frame.

    Frames are those on the ``stride`` grid inside a matchup interval (the
    latest interval wins where a defender has two). Rows are kept when the man
    and the ball are in the offense's half (attack-frame ``x < 0``) and both
    players' ``pred_error`` is at most ``max_pred_error``. Columns: ``game_id``,
    ``frame``, ``chance_id``, ``def_id``, ``man_id``, ``dx_def``/``dy_def``
    (defender), ``mx``/``my`` (man), ``bx``/``by`` (ball), ``bvx``/``bvy``
    (ball velocity, ft/s; see :func:`ball_velocity`).
    """
    from acb.io import load_events, load_tracking
    from acb.tracking import possession_signs

    if tracking is None:
        tracking = load_tracking(game_id)
    m = load_events(game_id, "matchups")
    signs = possession_signs(load_events(game_id, "possessions"))
    m = m[m["possessionId"].isin(signs.index)].copy()
    m["sign"] = m["possessionId"].map(signs).astype(int)
    first = -(-m["startFrame"] // stride) * stride  # first grid frame in the interval
    n = ((m["endFrame"] - first) // stride + 1).clip(lower=0)
    rep = m.loc[m.index.repeat(n)].copy()
    rep["frame"] = first.loc[rep.index] + stride * rep.groupby(level=0).cumcount()
    rep = rep.sort_values("startFrame").drop_duplicates(["frame", "defPlayerId"], keep="last")

    players = tracking.loc[tracking["team"] != "ball", ["frame", "raw_player_id", "x", "y"]]
    players = players.assign(ok=tracking["pred_error"] <= max_pred_error)
    players["raw_player_id"] = players["raw_player_id"].astype(int)
    ball = tracking.loc[tracking["team"] == "ball", ["frame", "x", "y"]]
    d = (
        rep[["frame", "chanceId", "defPlayerId", "offPlayerId", "sign"]]
        .astype({"defPlayerId": int, "offPlayerId": int})
        .merge(players, left_on=["frame", "defPlayerId"], right_on=["frame", "raw_player_id"])
        .drop(columns="raw_player_id")
        .rename(columns={"x": "x_def", "y": "y_def", "ok": "ok_def"})
        .merge(players, left_on=["frame", "offPlayerId"], right_on=["frame", "raw_player_id"])
        .drop(columns="raw_player_id")
        .rename(columns={"x": "mx", "y": "my", "ok": "ok_man"})
        .merge(ball.rename(columns={"x": "bx", "y": "by"}), on="frame")
        .merge(ball_velocity(tracking), left_on="frame", right_index=True, how="left")
    )
    for c in ("x_def", "y_def", "mx", "my", "bx", "by", "bvx", "bvy"):
        d[c] = d[c] * d["sign"]
    keep = d["ok_def"] & d["ok_man"] & (d["mx"] < 0) & (d["bx"] < 0)
    d = d[keep].rename(
        columns={"chanceId": "chance_id", "defPlayerId": "def_id", "offPlayerId": "man_id"}
    )
    d["dx_def"], d["dy_def"] = d.pop("x_def"), d.pop("y_def")
    return d.assign(game_id=game_id)[
        [
            "game_id",
            "frame",
            "chance_id",
            "def_id",
            "man_id",
            "dx_def",
            "dy_def",
            "mx",
            "my",
            "bx",
            "by",
            "bvx",
            "bvy",
        ]
    ].reset_index(drop=True)


@dataclass
class TypicalDefender:
    """Predicts a defender's position from their man's and the ball's positions.

    With ``velocity`` (default) the ball's velocity is a feature too; rows
    without it are dropped when fitting.
    """

    velocity: bool = True

    max_iter: int = 300
    learning_rate: float = 0.1
    max_leaf_nodes: int = 31
    min_samples_leaf: int = 50
    seed: int = 0
    models: dict = field(default_factory=dict, repr=False)

    def _model(self) -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(
            max_iter=self.max_iter,
            learning_rate=self.learning_rate,
            max_leaf_nodes=self.max_leaf_nodes,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.seed,
        )

    def fit(self, pairs: pd.DataFrame, mirror: bool = True) -> TypicalDefender:
        """Fit on :func:`pair_frames` rows (optionally mirrored in ``y``)."""
        if self.velocity:
            pairs = pairs.dropna(subset=["bvx", "bvy"])
        man = pairs[["mx", "my"]].to_numpy(float)
        ball = pairs[["bx", "by"]].to_numpy(float)
        vel = pairs[["bvx", "bvy"]].to_numpy(float) if self.velocity else np.zeros_like(man)
        off = pairs[["dx_def", "dy_def"]].to_numpy(float) - man
        if mirror:
            man, ball, vel, off = (np.vstack([a, a * FLIP]) for a in (man, ball, vel, off))
        X = features(man, ball, vel if self.velocity else None)
        self.models = {k: self._model().fit(X, off[:, j]) for j, k in enumerate(("dx", "dy"))}
        return self

    def predict(
        self, man: np.ndarray, ball: np.ndarray, ball_v: np.ndarray | None = None
    ) -> np.ndarray:
        """Typical defender positions ``(n, 2)`` for men at ``man`` with the ball at ``ball``.

        ``ball`` and ``ball_v`` (needed when fitted with velocity) may be one
        point (broadcast) or one per man. Predictions are symmetrised: the mean
        of the prediction and its mirror image.
        """
        man = np.asarray(man, float).reshape(-1, 2)
        ball = np.broadcast_to(np.asarray(ball, float).reshape(-1, 2), man.shape)
        if self.velocity:
            if ball_v is None:
                raise ValueError("this model was fitted with ball velocity; pass ball_v")
            vel = np.broadcast_to(np.asarray(ball_v, float).reshape(-1, 2), man.shape)
        out = []
        for s in (np.array([1.0, 1.0]), FLIP):
            X = features(man * s, ball * s, vel * s if self.velocity else None)
            off = np.column_stack([self.models["dx"].predict(X), self.models["dy"].predict(X)])
            out.append(man + off * s)
        return (out[0] + out[1]) / 2
