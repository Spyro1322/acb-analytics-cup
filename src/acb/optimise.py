"""Ghost defenders: counterfactual optimisation of defensive positions.

At a moment of a play (by default 0.5 s into a drive) the offense's five
positions and the on-ball defender are kept as observed; the other defenders
may move within what they could have reached. The optimiser looks for the
positions that minimise the offense's expected value, and the **positioning
gap** is ``value(actual) - value(ghost)`` in expected points.

The pieces are swappable, mirroring Objective / Constraint / Algorithm:

* :class:`BestOptionObjective`: soft maximum over the offense's options (the
  driver's rim attempt and a catch-and-shoot for each teammate), valued with
  :class:`acb.value.ValueSurface` and :class:`acb.value.ContestModel`.
* :class:`MovementConstraint`: max distance from the real position, in bounds,
  minimum spacing between defenders.
* :class:`DualAnnealing` (``scipy.optimize.dual_annealing``) and
  :class:`RandomSearch` (baseline).

The objective is a modelling choice, not ground truth: its parameters are
explicit so their effect can be checked (sensitivity variants).
All coordinates are in the attack frame (offense attacks the hoop at negative x).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from typing import Protocol

import numpy as np
import pandas as pd
from scipy.optimize import dual_annealing

from acb.config import FPS
from acb.value import HOOP_X, HOOP_Y, ContestModel, ValueSurface, is_three, zone_of

#: Court half-dimensions (FIBA 28 m x 15 m), feet.
HALF_LENGTH = 91.86 / 2
HALF_WIDTH = 49.21 / 2

#: 99.9th percentile of smoothed player speed (ft/s); the max is tracking jumps.
MAX_SPEED_FT_S = 21.6

HOOP = np.array([HOOP_X, HOOP_Y])


# --- scene ------------------------------------------------------------------------------


@dataclass
class Scene:
    """One frozen moment: five attackers, five defenders, who has the ball.

    ``fixed`` marks defenders that may not move (the on-ball defender by
    default). ``driver_speed`` (ft/s) is the ball handler's observed speed.
    """

    attackers: np.ndarray  # (5, 2)
    defenders: np.ndarray  # (5, 2)
    ball: int  # index of the ball handler in ``attackers``
    fixed: np.ndarray  # (5,) bool
    driver_speed: float = 12.0
    attacker_ids: tuple = ()
    defender_ids: tuple = ()
    meta: dict = field(default_factory=dict)

    @property
    def free(self) -> np.ndarray:
        """Indices of defenders the optimiser may move."""
        return np.flatnonzero(~self.fixed)

    def with_fixed(self, extra: int | list[int]) -> Scene:
        """Copy with more defenders held at their real positions."""
        fixed = self.fixed.copy()
        fixed[np.atleast_1d(extra)] = True
        return replace(self, fixed=fixed)


# --- objective --------------------------------------------------------------------------


class Objective(Protocol):
    """Offense value of a defensive configuration (the defense minimises it)."""

    def bind(self, scene: Scene) -> Callable[[np.ndarray], float]:
        """Fast ``f(defenders (5, 2)) -> expected points`` for one scene."""
        ...


@dataclass(frozen=True)
class BestOptionObjective:
    """Soft maximum of the offense's options at the frozen moment.

    Options:

    * **Rim attempt** by the ball handler from ``rim_offset`` ft in front of the
      hoop (restricted-area value), reached after ``t = distance / driver speed``,
      and scaled by the chance the drive gets through the help defenders near
      the driver->rim lane.
    * **Catch-and-shoot** by each teammate at their current spot, valued by
      zone, released ``t = pass_release_s + distance / pass_speed +
      catch_shoot_s`` from now, and scaled by the chance the pass gets through
      the defenders near its lane.

    Each option's contest comes from the closest defender's distance to the spot
    *now*, ``d``, projected to the release with the closing model

        d_release = floor + (d - floor) * exp(-t / tau)      (d > floor)

    fitted on the 10 games (nearest defender to the release spot 0.5 s and 1 s
    before the shot vs at release, median fit; 2s: floor 2.0 ft, tau 0.59 s;
    3s: floor 2.5 ft, tau 0.88 s; leave-one-game-out tau 0.58-0.63 and
    0.84-0.89). ``P(contested)`` is the :class:`ContestModel` at ``d_release``.

    Lanes: each help defender (not the on-ball defender) at distance ``l`` from
    a lane stops it with probability ``stop * exp(-l^2 / 2 sigma^2)``,
    independently. Drive lane: ``stop`` 0.45, ``sigma`` 4.8 ft, chosen by how
    well the objective at the real positions predicts the chance's points
    (leave-one-game-out MSE over 659 drives; the most local setting within one
    SE of the best, :func:`acb.calibrate.one_se_choice`). Without the term the
    objective predicts points no better than the mean (MSE 1.224 vs 1.215).
    Wider settings (sigma up to 14 ft) fit equally well, so the data says help
    matters more firmly than where exactly it stands; a sensitivity variant.
    Pass lane: not calibrated (incomplete passes have no ``receiverLoc``);
    passes are about 98.5% complete, so the default is small (0.1, 2 ft).

    The options are combined by a soft maximum, ``T log mean(exp(v / T))`` with
    temperature ``T`` = ``temperature`` (points): between ``max - T log n`` and
    the best option's value and increasing in every option, so it rewards a
    defense that takes away more than one option. (A softmax-weighted mean is
    not monotone: the optimiser would *raise* weak options to dilute the best.)
    ``weight`` in :meth:`options` is each option's softmax share.
    """

    surface: ValueSurface
    contest: ContestModel
    temperature: float = 0.1
    close_floor_2: float = 2.0  # ft
    close_tau_2: float = 0.59  # s
    close_floor_3: float = 2.5
    close_tau_3: float = 0.88
    rim_offset: float = 3.0  # ft in front of the hoop centre
    min_drive_speed: float = 8.0  # ft/s floor for the driver's time to the rim
    pass_release_s: float = 0.3
    pass_speed: float = 40.0  # ft/s
    catch_shoot_s: float = 0.4
    drive_stop: float = 0.45  # P(stop) for a helper standing on the drive lane
    drive_sigma: float = 4.8  # ft
    lane_sigma: float = 2.0  # ft, width of a defender's reach across a passing lane
    lane_max_deflect: float = 0.1  # P(stop) for a defender standing on the pass lane
    lane_end_margin: float = 3.0  # ft trimmed from both lane ends (passer / receiver)
    include_passes: bool = True

    def _prepare(self, scene: Scene) -> dict:
        att = scene.attackers
        drv = att[scene.ball]
        others = np.array([i for i in range(len(att)) if i != scene.ball])

        # Rim attempt by the driver.
        to_drv = drv - HOOP
        n = np.linalg.norm(to_drv)
        rim = HOOP + (to_drv / n if n > 1e-6 else np.array([1.0, 0.0])) * self.rim_offset
        t_rim = np.linalg.norm(drv - rim) / max(scene.driver_speed, self.min_drive_speed)
        rim_row = self.surface.table.loc["restricted_area"]

        # Catch-and-shoot spots.
        spots = att[others]
        dist_pass = np.linalg.norm(spots - drv, axis=1)
        t_pass = self.pass_release_s + dist_pass / self.pass_speed + self.catch_shoot_s
        tab = self.surface.table.loc[zone_of(spots[:, 0], spots[:, 1])]
        three = np.concatenate([[False], is_three(spots[:, 0], spots[:, 1])])
        times = np.concatenate([[t_rim], t_pass])

        # Passing lanes, trimmed at both ends; precomputed for the inner loop.
        u = (spots - drv) / np.maximum(dist_pass, 1e-6)[:, None]
        m = self.lane_end_margin
        lane_a = drv + u * m
        ab = (spots - u * m) - lane_a

        w = self.contest.model_.coef_[0]
        return {
            "drive_a": drv,
            "drive_ab": rim - drv,
            "drive_ab2": max(float(((rim - drv) ** 2).sum()), 1e-9),
            "targets": np.vstack([rim, spots]),
            "floor": np.where(three, self.close_floor_3, self.close_floor_2),
            "shrink": np.exp(-times / np.where(three, self.close_tau_3, self.close_tau_2)),
            "three": three,
            # logistic P(contested): b0 + b1 d + b2 log1p(d) (+ class terms folded in)
            "b0": self.contest.model_.intercept_[0] + w[2] * three,
            "b1": w[0] + w[3] * three,
            "b2": np.full(len(three), w[1]),
            "v_c": np.concatenate([[rim_row["v_contested"]], tab["v_contested"].to_numpy()]),
            "v_o": np.concatenate([[rim_row["v_open"]], tab["v_open"].to_numpy()]),
            "lane_a": lane_a,
            "lane_ab": ab,
            "lane_ab2": np.maximum((ab**2).sum(axis=1), 1e-9),
            "lane_ok": dist_pass > 2 * m + 1.0,
            "lane_def": ~scene.fixed,  # the on-ball defender is not a lane defender
            "labels": ["rim"]
            + [f"cs_{scene.attacker_ids[i]}" if scene.attacker_ids else f"cs_{i}" for i in others],
        }

    def _evaluate(self, p: dict, defenders: np.ndarray) -> tuple:
        tg = p["targets"]
        dx = tg[:, 0:1] - defenders[:, 0]
        dy = tg[:, 1:2] - defenders[:, 1]
        d = np.sqrt((dx * dx + dy * dy).min(axis=1))
        fl = p["floor"]
        eff = np.where(d > fl, fl + (d - fl) * p["shrink"], d)
        e = np.minimum(eff, 30.0)
        p_c = 1.0 / (1.0 + np.exp(-(p["b0"] + p["b1"] * e + p["b2"] * np.log1p(e))))
        value = p_c * p["v_c"] + (1.0 - p_c) * p["v_o"]
        p_through = np.ones(len(value))
        q = defenders[p["lane_def"]]  # help defenders, (m, 2)
        ap = q - p["drive_a"]
        t = np.clip((ap @ p["drive_ab"]) / p["drive_ab2"], 0.0, 1.0)
        r = ap - t[:, None] * p["drive_ab"]
        dl2 = (r * r).sum(axis=1)
        p_through[0] = np.prod(1.0 - self.drive_stop * np.exp(-0.5 * dl2 / self.drive_sigma**2))
        if self.include_passes:
            ap = q[None, :, :] - p["lane_a"][:, None, :]  # (k, m, 2)
            ab = p["lane_ab"][:, None, :]
            t = np.clip((ap * ab).sum(axis=2) / p["lane_ab2"][:, None], 0.0, 1.0)
            r = ap - t[..., None] * ab
            dl2 = (r * r).sum(axis=2)
            stop = self.lane_max_deflect * np.exp(-0.5 * dl2 / self.lane_sigma**2)
            p_through[1:] = np.where(p["lane_ok"], np.prod(1.0 - stop, axis=1), 1.0)
        else:
            p_through[1:] = 0.0  # rim-only variant
        value = value * p_through
        z = value / self.temperature
        ez = np.exp(z - z.max())
        s = ez.sum()
        lse = self.temperature * (z.max() + np.log(s / len(z)))
        return float(lse), value, eff, p_c, p_through, ez / s

    def bind(self, scene: Scene) -> Callable[[np.ndarray], float]:
        prep = self._prepare(scene)
        return lambda defenders: self._evaluate(prep, defenders)[0]

    def options(self, scene: Scene, defenders: np.ndarray | None = None) -> pd.DataFrame:
        """Per-option breakdown (for explanation and sanity checks)."""
        prep = self._prepare(scene)
        d = scene.defenders if defenders is None else defenders
        _, value, eff, p_c, p_through, w = self._evaluate(prep, d)
        return pd.DataFrame(
            {
                "option": prep["labels"],
                "x": prep["targets"][:, 0],
                "y": prep["targets"][:, 1],
                "contest_ft": eff,
                "p_contested": p_c,
                "p_through": p_through,
                "value": value,
                "weight": w,
            }
        )


# --- constraint -------------------------------------------------------------------------


@dataclass(frozen=True)
class MovementConstraint:
    """Where a ghost defender may stand.

    * within ``max_speed * window_s`` ft of their real position (21.6 ft/s x
      0.5 s = 10.8 ft by default);
    * inside the court;
    * at least ``min_sep`` ft from every other defender (or the real distance,
      if the pair was already closer, so the actual positions are feasible).

    Distance and court limits are enforced by projection; spacing by a
    quadratic penalty of ``penalty_weight`` points per ft squared.
    """

    max_speed: float = MAX_SPEED_FT_S
    window_s: float = 0.5
    min_sep: float = 3.0
    penalty_weight: float = 1.0

    @property
    def radius(self) -> float:
        return self.max_speed * self.window_s

    def bounds(self, scene: Scene) -> list[tuple[float, float]]:
        """Box bounds for the flattened free-defender coordinates."""
        out = []
        for x, y in scene.defenders[scene.free]:
            out.append((max(x - self.radius, -HALF_LENGTH), min(x + self.radius, HALF_LENGTH)))
            out.append((max(y - self.radius, -HALF_WIDTH), min(y + self.radius, HALF_WIDTH)))
        return out

    def project(self, scene: Scene, free_xy: np.ndarray) -> np.ndarray:
        """Full (5, 2) defender array with free defenders pulled onto the feasible disc."""
        real = scene.defenders[scene.free]
        delta = free_xy.reshape(-1, 2) - real
        n = np.linalg.norm(delta, axis=1)
        scale = np.where(n > self.radius, self.radius / np.maximum(n, 1e-9), 1.0)
        pos = real + delta * scale[:, None]
        pos[:, 0] = np.clip(pos[:, 0], -HALF_LENGTH, HALF_LENGTH)
        pos[:, 1] = np.clip(pos[:, 1], -HALF_WIDTH, HALF_WIDTH)
        out = scene.defenders.copy()
        out[scene.free] = pos
        return out

    def separation_thresholds(self, scene: Scene) -> np.ndarray:
        """(5, 5) minimum allowed distance per defender pair."""
        real = np.linalg.norm(scene.defenders[:, None] - scene.defenders[None], axis=2)
        thr = np.minimum(self.min_sep, real)
        np.fill_diagonal(thr, 0.0)
        return thr

    def violation(self, defenders: np.ndarray, thr: np.ndarray) -> np.ndarray:
        """Per-pair shortfall below the threshold (ft), upper triangle."""
        d = np.linalg.norm(defenders[:, None] - defenders[None], axis=2)
        return np.triu(np.maximum(thr - d, 0.0), k=1)


# --- algorithms -------------------------------------------------------------------------


@dataclass
class SearchResult:
    x: np.ndarray
    fun: float
    nfev: int


class Algorithm(Protocol):
    def minimise(
        self, fun: Callable[[np.ndarray], float], bounds: list, x0: np.ndarray
    ) -> SearchResult: ...


@dataclass(frozen=True)
class DualAnnealing:
    """Generalised simulated annealing (``scipy.optimize.dual_annealing``)."""

    maxiter: int = 300
    no_local_search: bool = False
    seed: int = 0

    def minimise(self, fun, bounds, x0) -> SearchResult:
        res = dual_annealing(
            fun,
            bounds,
            x0=x0,
            maxiter=self.maxiter,
            no_local_search=self.no_local_search,
            seed=self.seed,
        )
        return SearchResult(np.asarray(res.x), float(res.fun), int(res.nfev))


@dataclass(frozen=True)
class RandomSearch:
    """Baseline: best of ``n`` uniform draws inside the bounds (plus the start)."""

    n: int = 5000
    seed: int = 0

    def minimise(self, fun, bounds, x0) -> SearchResult:
        rng = np.random.default_rng(self.seed)
        lo, hi = np.array(bounds).T
        best_x, best_f = np.asarray(x0, float), fun(np.asarray(x0, float))
        for x in rng.uniform(lo, hi, size=(self.n, len(lo))):
            f = fun(x)
            if f < best_f:
                best_x, best_f = x, f
        return SearchResult(best_x, float(best_f), self.n + 1)


# --- optimise ---------------------------------------------------------------------------


@dataclass
class GhostResult:
    """Outcome of one optimisation."""

    value_actual: float
    value_ghost: float
    ghost: np.ndarray  # (5, 2) optimised defender positions
    moved_ft: np.ndarray  # (5,) distance from the real position
    nfev: int
    max_sep_violation: float

    @property
    def gap(self) -> float:
        """Positioning gap in expected points (>= 0)."""
        return self.value_actual - self.value_ghost


def optimise(
    scene: Scene,
    objective: Objective,
    constraint: MovementConstraint | None = None,
    algorithm: Algorithm | None = None,
) -> GhostResult:
    """Find the ghost positions of the free defenders that minimise the offense's value.

    The real positions are the starting point and always feasible, so the
    result is never worse than the actual configuration (gap >= 0).
    """
    constraint = constraint or MovementConstraint()
    algorithm = algorithm or DualAnnealing()
    f = objective.bind(scene)
    thr = constraint.separation_thresholds(scene)
    value_actual = f(scene.defenders)
    if len(scene.free) == 0:
        return GhostResult(value_actual, value_actual, scene.defenders.copy(), np.zeros(5), 1, 0.0)

    def fun(x: np.ndarray) -> float:
        d = constraint.project(scene, x)
        pen = (constraint.violation(d, thr) ** 2).sum()
        return f(d) + constraint.penalty_weight * pen

    x0 = scene.defenders[scene.free].ravel()
    res = algorithm.minimise(fun, constraint.bounds(scene), x0)
    if res.fun < value_actual:
        ghost = constraint.project(scene, res.x)
    else:
        ghost = scene.defenders.copy()
    return GhostResult(
        value_actual=value_actual,
        value_ghost=f(ghost),
        ghost=ghost,
        moved_ft=np.linalg.norm(ghost - scene.defenders, axis=1),
        nfev=res.nfev,
        max_sep_violation=float(constraint.violation(ghost, thr).max()),
    )


def attribute(
    scene: Scene,
    objective: Objective,
    constraint: MovementConstraint | None = None,
    algorithm: Algorithm | None = None,
    full: GhostResult | None = None,
) -> pd.DataFrame:
    """Per-defender share of the gap by leave-one-out re-optimisation.

    For each free defender, re-optimise with that defender held at their real
    position; their ``share`` is how much worse the best defense becomes
    (``value_ghost`` without them minus with them). Shares need not add up to
    the gap: defenders can substitute for each other.
    """
    full = full or optimise(scene, objective, constraint, algorithm)
    rows = []
    for i in scene.free:
        r = optimise(scene.with_fixed(int(i)), objective, constraint, algorithm)
        rows.append(
            {
                "def_idx": int(i),
                "def_id": scene.defender_ids[i] if scene.defender_ids else int(i),
                "value_held": r.value_ghost,
                "share": max(r.value_ghost - full.value_ghost, 0.0),
                "moved_ft": float(full.moved_ft[i]),
            }
        )
    return pd.DataFrame(rows)


# --- scenes from SkillCorner data -------------------------------------------------------

#: Default moment: 0.5 s after the event (drive start or screen), 12 frames at 25 fps.
DRIVE_DELAY_FRAMES = round(0.5 * FPS)
PICK_DELAY_FRAMES = round(0.5 * FPS)

#: Skip pick moments where the ball is further than this from the handler (ft):
#: the handler has already passed or lost it.
MAX_BALL_DIST_FT = 5.0


def scene_at(
    frame: int,
    handler: int,
    off_team: int,
    def_team: int,
    tracking: pd.DataFrame,
    sign: int,
    on_ball_ids: list,
    meta: dict,
) -> Scene | None:
    """Scene at ``frame`` with ``handler`` on the ball, or None if not usable.

    Needs 5 attackers and 5 defenders in tracking, the handler among them, and
    an on-ball defender: the first id in ``on_ball_ids`` that is on the court.
    ``tracking`` is raw (court coordinates); ``sign`` is the attack sign
    (:func:`acb.tracking.possession_signs`). Adds ``frame``, ``ball_dist``
    (handler to ball, ft; NaN without a ball row), ``sign`` and
    ``max_pred_error`` to ``meta``.
    """
    at = tracking[tracking["frame"] == frame]
    rows = at[at["team"] != "ball"]
    off = rows[rows["team_id"] == off_team].sort_values("raw_player_id")
    dfn = rows[rows["team_id"] == def_team].sort_values("raw_player_id")
    if len(off) != 5 or len(dfn) != 5 or pd.isna(handler):
        return None
    att_ids = tuple(int(p) for p in off["raw_player_id"])
    def_ids = tuple(int(p) for p in dfn["raw_player_id"])
    handler = int(handler)
    if handler not in att_ids:
        return None
    on_ball = next(
        (int(d) for d in on_ball_ids if d is not None and not pd.isna(d) and int(d) in def_ids),
        None,
    )
    if on_ball is None:
        return None

    me = off[off["raw_player_id"] == handler].iloc[0]
    ball = at[at["team"] == "ball"]
    ball_dist = (
        float(np.hypot(ball["x"].iloc[0] - me["x"], ball["y"].iloc[0] - me["y"]))
        if len(ball)
        else np.nan
    )
    speed = float(me["speed"])
    return Scene(
        attackers=off[["x", "y"]].to_numpy(float) * sign,
        defenders=dfn[["x", "y"]].to_numpy(float) * sign,
        ball=att_ids.index(handler),
        fixed=np.array([d == on_ball for d in def_ids]),
        driver_speed=speed if np.isfinite(speed) else 12.0,
        attacker_ids=att_ids,
        defender_ids=def_ids,
        meta={
            **meta,
            "frame": frame,
            "sign": int(sign),
            "def_team_id": int(def_team),
            "ball_dist": ball_dist,
            "max_pred_error": float(rows["pred_error"].max()),
        },
    )


def _on_ball_from_matchups(matchups: pd.DataFrame | None, frame: int, handler) -> int | None:
    from acb.help import assignments_at

    if matchups is None or pd.isna(handler):
        return None
    inv = {o: d for d, o in assignments_at(matchups, frame).items()}
    return inv.get(int(handler))


def drive_scene(
    drive: pd.Series,
    tracking: pd.DataFrame,
    sign: int,
    matchups: pd.DataFrame | None = None,
    delay_frames: int = DRIVE_DELAY_FRAMES,
) -> Scene | None:
    """Scene at ``startFrame + delay_frames`` of a drive, or None if not usable.

    The on-ball defender is ``ballhandlerDefId``, else the ``matchups``
    assignment at that frame. See :func:`scene_at`.
    """
    frame = int(drive["startFrame"]) + delay_frames
    handler = drive["ballhandlerId"]
    on_ball = [drive.get("ballhandlerDefId"), _on_ball_from_matchups(matchups, frame, handler)]
    meta = {
        "kind": "drive",
        "game_id": int(drive["gameId"]),
        "event_id": drive["id"],
        "chance_id": drive["chanceId"],
        "category": drive["category"],
        "end_type": drive["endType"],
    }
    return scene_at(
        frame, handler, drive["offTeamId"], drive["defTeamId"], tracking, sign, on_ball, meta
    )


def pick_scene(
    pick: pd.Series,
    tracking: pd.DataFrame,
    sign: int,
    matchups: pd.DataFrame | None = None,
    delay_frames: int = PICK_DELAY_FRAMES,
    max_ball_dist: float = MAX_BALL_DIST_FT,
) -> Scene | None:
    """Scene ``delay_frames`` after a pick's screen ``frame``, or None if not usable.

    The ball handler must still have the ball (within ``max_ball_dist`` ft).
    The on-ball defender is the ``matchups`` assignment at that frame (it
    follows switches), else ``ballhandlerDefId``. The screener's defender is
    free to move. See :func:`scene_at`.
    """
    frame = int(pick["frame"]) + delay_frames
    handler = pick["ballhandlerId"]
    on_ball = [_on_ball_from_matchups(matchups, frame, handler), pick.get("ballhandlerDefId")]
    meta = {
        "kind": "pick",
        "game_id": int(pick["gameId"]),
        "event_id": pick["id"],
        "chance_id": pick["chanceId"],
        "category": pick["bhrDefType"],
        "end_type": pick["scrDefType"],
    }
    s = scene_at(
        frame, handler, pick["offTeamId"], pick["defTeamId"], tracking, sign, on_ball, meta
    )
    if s is None or not (s.meta["ball_dist"] <= max_ball_dist):
        return None
    return s


def game_scenes(
    game_id: int,
    tracking: pd.DataFrame | None = None,
    kinds: tuple[str, ...] = ("drive",),
) -> Iterator[Scene]:
    """Yield a :class:`Scene` for every usable drive and/or pick of a game."""
    from acb.io import load_events, load_tracking
    from acb.tracking import possession_signs

    if tracking is None:
        tracking = load_tracking(game_id)
    matchups = load_events(game_id, "matchups")
    signs = possession_signs(load_events(game_id, "possessions"))
    builders = {"drive": ("drives", drive_scene), "pick": ("picks", pick_scene)}
    for kind in kinds:
        family, build = builders[kind]
        for _, e in load_events(game_id, family).iterrows():
            if e["possessionId"] not in signs.index:
                continue
            m = matchups[matchups["chanceId"] == e["chanceId"]]
            s = build(e, tracking, int(signs[e["possessionId"]]), m)
            if s is not None:
                yield s


def game_drive_scenes(game_id: int, tracking: pd.DataFrame | None = None) -> Iterator[Scene]:
    """Yield a :class:`Scene` for every usable drive of a game."""
    return game_scenes(game_id, tracking, ("drive",))
