"""Optimiser tests on synthetic scenes (no SkillCorner files needed)."""

import numpy as np
import pandas as pd
import pytest

from acb.optimise import (
    HALF_WIDTH,
    BestOptionObjective,
    DualAnnealing,
    MovementConstraint,
    RandomSearch,
    Scene,
    attribute,
    drive_scene,
    optimise,
    pick_scene,
)
from acb.value import ZONES, ContestModel, ValueSurface


@pytest.fixture(scope="module")
def objective():
    # Value surface: rim 1.25 / 1.60, threes 1.05 / 1.20, the rest lower.
    v = {
        "restricted_area": (1.25, 1.60),
        "paint_non_ra": (0.90, 1.30),
        "mid_range": (0.80, 1.20),
        "corner_3": (1.10, 1.25),
        "above_break_3": (1.00, 1.15),
        "far": (0.40, 0.40),
        "backcourt": (0.15, 0.15),
    }
    table = pd.DataFrame(
        {
            "pts": [3 if "3" in z or z in ("far", "backcourt") else 2 for z in ZONES],
            "v_contested": [v[z][0] for z in ZONES],
            "v_open": [v[z][1] for z in ZONES],
        },
        index=pd.Index(ZONES, name="zone"),
    )
    rng = np.random.default_rng(0)
    d = rng.uniform(0, 15, 2000)
    three = rng.random(2000) < 0.4
    p = 1 / (1 + np.exp(-(3.0 - 0.6 * d + 1.5 * three)))
    shots = pd.DataFrame({"def_dist": d, "three": three, "contested": rng.random(2000) < p})
    return BestOptionObjective(ValueSurface(table), ContestModel().fit(shots))


def _scene(helper=(-30.0, 2.0)):
    """Driver attacks from the right slot; defender 1 is the helper near the lane."""
    attackers = np.array(
        [[-25.0, 5.0], [-40.0, 22.5], [-40.0, -22.5], [-22.0, -18.0], [-15.0, 10.0]]
    )
    defenders = np.array([[-23.0, 5.0], list(helper), [-37.0, -19.0], [-24.0, -14.0], [-18.0, 9.0]])
    return Scene(
        attackers=attackers,
        defenders=defenders,
        ball=0,
        fixed=np.array([True, False, False, False, False]),
        driver_speed=14.0,
        attacker_ids=(1, 2, 3, 4, 5),
        defender_ids=(11, 12, 13, 14, 15),
    )


def test_predict_array_matches_predict(objective):
    df = pd.DataFrame({"def_dist": [0.0, 2.5, 6.0, 40.0], "three": [False, True, False, True]})
    np.testing.assert_allclose(
        objective.contest.predict_array(df["def_dist"], df["three"]),
        objective.contest.predict(df),
    )


def test_help_in_the_lane_lowers_the_rim_option(objective):
    in_lane = objective.options(_scene(helper=(-32.0, 3.0))).set_index("option")
    far = objective.options(_scene(helper=(-38.0, 16.0))).set_index("option")
    assert in_lane.loc["rim", "value"] < far.loc["rim", "value"]
    assert in_lane.loc["rim", "p_through"] < far.loc["rim", "p_through"]


def test_leaving_a_shooter_raises_their_option(objective):
    # Helper 12 guarded the left-corner shooter (attacker 2); leaving him opens the shot.
    home = objective.options(_scene(helper=(-38.0, 20.0))).set_index("option")
    away = objective.options(_scene(helper=(-32.0, 3.0))).set_index("option")
    assert away.loc["cs_2", "contest_ft"] > home.loc["cs_2", "contest_ft"]
    assert away.loc["cs_2", "value"] > home.loc["cs_2", "value"]


def test_soft_max_is_monotone_and_bounded(objective):
    s = _scene()
    f = objective.bind(s)
    opts = objective.options(s)
    v = f(s.defenders)
    t = objective.temperature
    assert opts["value"].max() - t * np.log(len(opts)) - 1e-9 <= v <= opts["value"].max() + 1e-9


@pytest.mark.parametrize("algorithm", [DualAnnealing(maxiter=60), RandomSearch(n=400)])
def test_optimise_respects_constraints(objective, algorithm):
    s = _scene()
    c = MovementConstraint()
    r = optimise(s, objective, c, algorithm)
    assert r.gap >= 0
    assert r.value_ghost <= r.value_actual
    np.testing.assert_array_equal(r.ghost[0], s.defenders[0])  # on-ball defender fixed
    assert (r.moved_ft <= c.radius + 1e-6).all()
    assert (np.abs(r.ghost[:, 1]) <= HALF_WIDTH).all()
    assert r.max_sep_violation < 0.2


def test_annealing_beats_or_matches_random_search(objective):
    s = _scene(helper=(-38.0, 16.0))
    da = optimise(s, objective, algorithm=DualAnnealing(maxiter=100))
    rs = optimise(s, objective, algorithm=RandomSearch(n=300))
    assert da.value_ghost <= rs.value_ghost + 1e-3


def test_nothing_free_means_no_gap(objective):
    s = _scene().with_fixed([1, 2, 3, 4])
    r = optimise(s, objective)
    assert r.gap == 0
    np.testing.assert_array_equal(r.ghost, s.defenders)


def test_attribute_one_row_per_free_defender(objective):
    s = _scene(helper=(-38.0, 16.0))
    alg = DualAnnealing(maxiter=40)
    out = attribute(s, objective, algorithm=alg)
    assert list(out["def_id"]) == [12, 13, 14, 15]
    assert (out["share"] >= 0).all()


def test_separation_thresholds_keep_actual_feasible():
    s = _scene()
    s.defenders[2] = s.defenders[3] + [1.0, 0.0]  # two defenders 1 ft apart
    c = MovementConstraint()
    thr = c.separation_thresholds(s)
    assert thr[2, 3] == pytest.approx(1.0)
    assert c.violation(s.defenders, thr).max() == 0


def _tracking(sign: int) -> tuple[pd.Series, pd.DataFrame]:
    s = _scene()
    rows = []
    for team, ids, pos, tid in (
        ("home", s.attacker_ids, s.attackers, 100),
        ("away", s.defender_ids, s.defenders, 200),
    ):
        for pid, (x, y) in zip(ids, pos):
            rows.append(
                {
                    "frame": 112,
                    "team": team,
                    "team_id": tid,
                    "raw_player_id": pid,
                    "x": x * sign,
                    "y": y * sign,
                    "speed": 14.0,
                    "pred_error": 1.0,
                }
            )
    drive = pd.Series(
        {
            "id": "d1",
            "gameId": 1,
            "chanceId": "c1",
            "startFrame": 100,
            "endFrame": 130,
            "ballhandlerId": 1,
            "ballhandlerDefId": 11,
            "offTeamId": 100,
            "defTeamId": 200,
            "category": "iso",
            "endType": "kickout",
        }
    )
    return drive, pd.DataFrame(rows)


@pytest.mark.parametrize("sign", [1, -1])
def test_drive_scene_from_tracking(sign):
    drive, tracking = _tracking(sign)
    s = drive_scene(drive, tracking, sign, delay_frames=12)
    ref = _scene()
    np.testing.assert_allclose(s.attackers, ref.attackers)
    np.testing.assert_allclose(s.defenders, ref.defenders)
    assert s.ball == 0
    assert list(s.fixed) == [True, False, False, False, False]
    assert s.meta["frame"] == 112


def test_drive_scene_needs_ten_players():
    drive, tracking = _tracking(1)
    assert drive_scene(drive, tracking.iloc[:-1], 1, delay_frames=12) is None


def _pick(tracking: pd.DataFrame, ball_xy: tuple[float, float]) -> tuple[pd.Series, pd.DataFrame]:
    ball = {
        "frame": 112,
        "team": "ball",
        "team_id": pd.NA,
        "raw_player_id": pd.NA,
        "x": ball_xy[0],
        "y": ball_xy[1],
        "speed": 0.0,
        "pred_error": 0.0,
    }
    tracking = pd.concat([tracking, pd.DataFrame([ball])], ignore_index=True)
    pick = pd.Series(
        {
            "id": "p1",
            "gameId": 1,
            "chanceId": "c1",
            "frame": 100,
            "ballhandlerId": 1,
            "ballhandlerDefId": 11,
            "offTeamId": 100,
            "defTeamId": 200,
            "bhrDefType": "over",
            "scrDefType": "soft",
        }
    )
    return pick, tracking


def test_pick_scene_needs_the_handler_on_the_ball():
    _, tracking = _tracking(1)
    pick, with_ball = _pick(tracking, (-25.0, 5.5))  # ball at the handler
    s = pick_scene(pick, with_ball, 1, delay_frames=12)
    assert s.meta["kind"] == "pick" and s.meta["ball_dist"] < 1
    pick, passed = _pick(tracking, (-40.0, 22.0))  # ball already in the corner
    assert pick_scene(pick, passed, 1, delay_frames=12) is None


def test_pick_on_ball_defender_follows_matchups():
    _, tracking = _tracking(1)
    pick, with_ball = _pick(tracking, (-25.0, 5.0))
    # after a switch, defender 15 has the handler
    m = pd.DataFrame(
        {"startFrame": [0], "endFrame": [200], "defPlayerId": [15], "offPlayerId": [1]}
    )
    s = pick_scene(pick, with_ball, 1, matchups=m, delay_frames=12)
    assert list(s.fixed) == [False, False, False, False, True]
