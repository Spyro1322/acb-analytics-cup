"""Shot value surface: expected points of a shot by location and contest.

All coordinates are in the attack frame (offense attacks the hoop at negative x;
see :func:`acb.tracking.to_attack_frame`). Court geometry is FIBA.

The value of a shot from zone ``z`` with contest state ``c`` (contested or not):

    V(z, c) = pts(z) * p(z, c) + FT(k, c)

* ``p(z, c)``: league FG% of the zone from the season aggregates, shifted on the
  logit scale by the contest effect of its shot class ``k`` (2 or 3 points).
  The aggregates give zone and contest only separately, plus a contested x
  (2 vs 3) cross, so this additive-logit combination is a modelling choice.
* ``FT(k, c)``: expected free-throw points per attempt from fouls, from the
  event shots (foul rate by class and contest) and league FT%.

:class:`ContestModel` turns defender geometry into ``P(contested)``, so
``E[V] = P * V(z, contested) + (1 - P) * V(z, uncontested)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

# --- FIBA geometry in the attack frame (feet) -------------------------------------------
BASELINE_X = -91.86 / 2
HOOP_X, HOOP_Y = -40.75, 0.0  # fitted exactly from shots.location vs shots.distance
RA_RADIUS = 4.10  # 1.25 m
PAINT_HALF_WIDTH = 8.04  # 4.9 m wide
PAINT_X_END = BASELINE_X + 19.03  # 5.8 m deep
THREE_RADIUS = 22.15  # 6.75 m
CORNER_THREE_Y = 21.65  # 6.6 m from the hoop line
CORNER_X_END = HOOP_X + float(np.sqrt(THREE_RADIUS**2 - CORNER_THREE_Y**2))
FAR_DISTANCE = 32.8  # beyond this (frontcourt) SkillCorner uses "far"

ZONES = (
    "restricted_area",
    "paint_non_ra",
    "mid_range",
    "corner_3",
    "above_break_3",
    "far",
    "backcourt",
)
THREE_ZONES = frozenset({"corner_3", "above_break_3", "far", "backcourt"})

#: Event ``region`` strings mapped to aggregate zones (for validation).
REGION_TO_ZONE = {
    "ra": "restricted_area",
    "key": "paint_non_ra",
    "middle two": "mid_range",
    "left wing two": "mid_range",
    "right wing two": "mid_range",
    "left corner two": "mid_range",
    "right corner two": "mid_range",
    "left corner three": "corner_3",
    "right corner three": "corner_3",
    "left wing three": "above_break_3",
    "right wing three": "above_break_3",
    "middle three": "above_break_3",
    "far": "far",
    "backcourt": "backcourt",
}


def hoop_distance(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Distance (ft) from the attacked hoop."""
    return np.hypot(np.asarray(x) - HOOP_X, np.asarray(y) - HOOP_Y)


def is_three(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """True where a shot would be worth 3 points (FIBA line)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    corner = (x <= CORNER_X_END) & (np.abs(y) >= CORNER_THREE_Y)
    arc = (x > CORNER_X_END) & (hoop_distance(x, y) >= THREE_RADIUS)
    return corner | arc


def zone_of(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Aggregate shot zone for each location (see :data:`ZONES`)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = hoop_distance(x, y)
    three = is_three(x, y)
    in_paint = (x <= PAINT_X_END) & (np.abs(y) <= PAINT_HALF_WIDTH)
    corner = (x <= CORNER_X_END) & (np.abs(y) >= CORNER_THREE_Y)
    return np.select(
        [
            x > 0,
            d <= RA_RADIUS,
            in_paint,
            ~three,
            d > FAR_DISTANCE,
            corner,
        ],
        ["backcourt", "restricted_area", "paint_non_ra", "mid_range", "far", "corner_3"],
        default="above_break_3",
    )


# --- league tables ----------------------------------------------------------------------


@dataclass
class LeagueTables:
    """League totals from the shot aggregates (FIBA box-score convention)."""

    zones: pd.DataFrame  # index zone: attempts, fg, pps (per box-score attempt)
    contest: pd.DataFrame  # index (k, contested): attempts, fg
    ft_pct: float
    fouled_miss_rate: float  # fouled misses / all shot events, league-wide


def league_shot_tables(aggregates: pd.DataFrame) -> LeagueTables:
    """League totals from ``acb_shotsaggregates`` (per-team rows only).

    Aggregate ``attempts`` exclude field goals missed while fouled (FIBA
    convention), so FG% here is per box-score attempt, not per shot event;
    ``fouled_miss_rate`` is what :meth:`ValueSurface.from_tables` needs to convert.
    """
    a = aggregates[aggregates["team_name"] != "total"]
    s = a.sum(numeric_only=True)
    zones = pd.DataFrame(
        {
            "attempts": [s[f"zone_{z}_attempts"] for z in ZONES],
            "fg": [s[f"zone_{z}_mades"] / s[f"zone_{z}_attempts"] for z in ZONES],
            "pps": [s[f"zone_{z}_total_points"] / s[f"zone_{z}_attempts"] for z in ZONES],
        },
        index=pd.Index(ZONES, name="zone"),
    )
    rows = []
    for c in ("contested", "uncontested"):
        for k, name in ((2, "two"), (3, "three")):
            n = s[f"{c}_{name}_attempts"]
            rows.append(
                {
                    "k": k,
                    "contested": c == "contested",
                    "attempts": n,
                    "fg": s[f"{c}_{name}_mades"] / n,
                }
            )
    contest = pd.DataFrame(rows).set_index(["k", "contested"])
    fouled_misses = s["fouled_fg_attempts"] - s["fouled_fg_mades"]
    return LeagueTables(
        zones=zones,
        contest=contest,
        ft_pct=float(s["ft_mades"] / s["ft_attempts"]),
        fouled_miss_rate=float(fouled_misses / (s["attempts"] + fouled_misses)),
    )


def fouled_miss_rates(shots: pd.DataFrame, league_rate: float) -> tuple[pd.Series, pd.Series]:
    """Share of shot events that are fouled misses, by zone and by (class, contested).

    Estimated from the event shots (needs ``zone``, ``three``, ``contested``,
    ``fouled``, ``outcome``) and rescaled so the overall rate equals the
    league-wide ``league_rate`` from the aggregates.
    """
    fm = (shots["fouled"] & ~shots["outcome"]).astype(float)
    scale = league_rate / fm.mean()
    by_zone = (fm.groupby(shots["zone"]).mean() * scale).clip(upper=0.5)
    k = np.where(shots["three"], 3, 2)
    by_class = (fm.groupby([k, shots["contested"]]).mean() * scale).clip(upper=0.5)
    by_class.index.names = ["k", "contested"]
    return by_zone, by_class


def ft_points_per_attempt(shots: pd.DataFrame, ft_pct: float) -> pd.Series:
    """Expected free-throw points per field-goal attempt, by (class, contested).

    A fouled make earns 1 free throw, a fouled miss 2 or 3. ``shots`` is the
    event table (needs ``three``, ``contested``, ``fouled``, ``outcome``).
    """
    s = shots.assign(k=np.where(shots["three"], 3, 2))
    n_ft = np.where(s["fouled"], np.where(s["outcome"], 1, s["k"]), 0)
    return s.assign(ftp=n_ft * ft_pct).groupby(["k", "contested"])["ftp"].mean().rename("ft_points")


@dataclass
class ValueSurface:
    """V(zone, contested) in expected points per attempt (FG + FT)."""

    table: pd.DataFrame  # index zone: pts, fg_contested, fg_open, v_contested, v_open

    @classmethod
    def from_tables(
        cls,
        league: LeagueTables,
        ft: pd.Series,
        fm_zone: pd.Series,
        fm_class: pd.Series,
    ) -> ValueSurface:
        """Build V from league tables, FT points and fouled-miss rates.

        FG% is first converted from per box-score attempt to per shot event,
        ``p_event = p_attempt * (1 - fouled_miss_rate)``, for zones and for the
        (class, contested) table. Then each zone's FG% is shifted on the logit
        scale by the contest effect of its class.
        """
        contest = league.contest.copy()
        contest["fg"] = contest["fg"] * (1 - fm_class.reindex(contest.index).fillna(0.0))
        rows = {}
        for z in ZONES:
            k = 3 if z in THREE_ZONES else 2
            p_zone = league.zones.loc[z, "fg"] * (1 - fm_zone.get(z, 0.0))
            cls_tab = contest.loc[k]
            # class-average FG% over both contest states, to centre the shifts
            p_k = (cls_tab["fg"] * cls_tab["attempts"]).sum() / cls_tab["attempts"].sum()
            base = logit(np.clip(p_zone, 1e-4, 1 - 1e-4))
            p_c = expit(base + logit(cls_tab.loc[True, "fg"]) - logit(p_k))
            p_u = expit(base + logit(cls_tab.loc[False, "fg"]) - logit(p_k))
            rows[z] = {
                "pts": k,
                "fg_contested": p_c,
                "fg_open": p_u,
                "v_contested": k * p_c + ft.get((k, True), 0.0),
                "v_open": k * p_u + ft.get((k, False), 0.0),
            }
        return cls(pd.DataFrame.from_dict(rows, orient="index").rename_axis("zone"))

    def expected_points(
        self, x: np.ndarray, y: np.ndarray, p_contested: np.ndarray | float
    ) -> np.ndarray:
        """Expected points of a shot from (x, y) given P(contested)."""
        t = self.table.loc[zone_of(x, y)]
        p = np.asarray(p_contested, float)
        return p * t["v_contested"].to_numpy() + (1 - p) * t["v_open"].to_numpy()


# --- contest model ----------------------------------------------------------------------

CONTEST_FEATURES = ("def_dist", "three", "closing_speed")


def _design(df: pd.DataFrame, use_speed: bool) -> np.ndarray:
    d = np.clip(df["def_dist"].to_numpy(float), 0, 30)
    t = df["three"].to_numpy(float)
    cols = [d, np.log1p(d), t, t * d]
    if use_speed:
        v = np.clip(df["closing_speed"].to_numpy(float), -15, 25)
        cols += [v, t * v]
    return np.column_stack(cols)


@dataclass
class ContestModel:
    """Logistic P(contested | defender distance, shot class[, closing speed]).

    Distance-only by default: optimised ("ghost") positions have no velocity, and
    closing speed barely helps (leave-one-game-out log loss 0.461 -> 0.455).
    """

    use_speed: bool = False
    C: float = 1.0

    def fit(self, df: pd.DataFrame) -> ContestModel:
        """Fit on rows with ``def_dist``, ``three``, (``closing_speed``), ``contested``."""
        self.model_ = LogisticRegression(C=self.C, max_iter=1000)
        self.model_.fit(_design(df, self.use_speed), df["contested"].astype(int))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """P(contested) for each row."""
        return self.model_.predict_proba(_design(df, self.use_speed))[:, 1]

    def predict_array(self, def_dist: np.ndarray, three: np.ndarray) -> np.ndarray:
        """Fast P(contested) from arrays (distance-only model), for inner loops.

        Same result as :meth:`predict` without building a DataFrame; used by
        the optimiser, which calls it tens of thousands of times per moment.
        """
        if self.use_speed:
            raise ValueError("predict_array supports the distance-only model")
        d = np.clip(np.asarray(def_dist, float), 0, 30)
        t = np.broadcast_to(np.asarray(three, float), d.shape)
        w = self.model_.coef_[0]
        z = self.model_.intercept_[0] + w[0] * d + w[1] * np.log1p(d) + w[2] * t + w[3] * t * d
        return expit(z)


def shot_features(game_id: int, tracking: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per located, non-heave shot with contest-model features and outcomes.

    Columns: ``id``, ``game_id``, ``zone`` (from ``location``), ``three``,
    ``contested``, ``outcome``, ``fouled``, ``pts`` (FG points), ``def_dist``
    (event ``closestDefDist``), ``def_dist_trk`` (same pair, from tracking) and
    ``closing_speed`` (ft/s of the closest defender toward the shooter at
    release, from smoothed tracking; positive = closing). Pass ``tracking`` to
    reuse an already-smoothed frame.
    """
    from acb.io import load_events, load_tracking
    from acb.tracking import smooth

    shots = load_events(game_id, "shots")
    shots = shots[
        shots["location"].notna() & shots["closestDefId"].notna() & shots["shotType"].ne("heave")
    ].copy()
    if tracking is None:
        t = load_tracking(game_id)
        tracking = smooth(t[t["team"] != "ball"])
    idx = tracking.set_index(["frame", "raw_player_id"])[["x_s", "y_s", "vx", "vy"]]
    idx = idx[~idx.index.duplicated()]

    def at(frame: int, pid) -> np.ndarray:
        try:
            return idx.loc[(int(frame), int(pid))].to_numpy(float)
        except KeyError:
            return np.full(4, np.nan)

    shooter = np.array([at(f, p) for f, p in zip(shots["startFrame"], shots["shooterId"])])
    defender = np.array([at(f, p) for f, p in zip(shots["startFrame"], shots["closestDefId"])])
    gap = shooter[:, :2] - defender[:, :2]
    dist = np.hypot(gap[:, 0], gap[:, 1])
    unit = gap / np.where(dist > 0, dist, np.nan)[:, None]
    closing = (defender[:, 2:] * unit).sum(axis=1)

    loc = np.array(shots["location"].tolist(), float)
    return pd.DataFrame(
        {
            "id": shots["id"].to_numpy(),
            "game_id": game_id,
            "zone": zone_of(loc[:, 0], loc[:, 1]),
            "region": shots["region"].to_numpy(),
            "three": shots["three"].astype(bool).to_numpy(),
            "contested": shots["contested"].astype(bool).to_numpy(),
            "contest_level": shots["contestLevel"].to_numpy(),
            "outcome": shots["outcome"].astype(bool).to_numpy(),
            "fouled": shots["fouled"].astype(bool).to_numpy(),
            "pts": np.where(shots["outcome"], np.where(shots["three"], 3, 2), 0),
            "def_dist": shots["closestDefDist"].astype(float).to_numpy(),
            "def_dist_trk": dist,
            "closing_speed": closing,
        }
    )


def fit_value_models(games: list[int] | None = None) -> tuple[ValueSurface, ContestModel]:
    """Build the default value surface and distance-only contest model from the data.

    Same recipe as ``notebooks/02_value_surface.ipynb``: season aggregates for
    zone FG%, the event shots of ``games`` (default: all 10) for FT points,
    fouled-miss rates and the contest model.
    """
    from acb.config import data_dir
    from acb.io import list_games

    games = list_games() if games is None else games
    shots = pd.concat([shot_features(g) for g in games], ignore_index=True)
    agg = pd.read_csv(data_dir() / "aggregates" / "acb_shotsaggregates_20252026.csv")
    league = league_shot_tables(agg)
    ft = ft_points_per_attempt(shots, league.ft_pct)
    fm_zone, fm_class = fouled_miss_rates(shots, league.fouled_miss_rate)
    surface = ValueSurface.from_tables(league, ft, fm_zone, fm_class)
    contest = ContestModel().fit(shots.dropna(subset=["closing_speed"]))
    return surface, contest
