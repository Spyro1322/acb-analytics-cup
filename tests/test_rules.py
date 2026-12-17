"""Coaching-rule checks on synthetic scenes."""

import numpy as np
import pandas as pd

from acb.optimise import Scene
from acb.rules import check_moment, help_fit, logistic_fit, matchup_index, paint_distance, weak_side


def _scene(defenders):
    # Handler on the right wing (y > 0); attacker 2 in the strong-side corner,
    # attacker 3 on the weak-side wing, 4 weak-side corner, 5 top.
    attackers = np.array(
        [[-25.0, 12.0], [-42.0, 22.5], [-28.0, -15.0], [-42.0, -22.5], [-15.0, 0.0]]
    )
    return Scene(
        attackers=attackers,
        defenders=np.array(defenders, float),
        ball=0,
        fixed=np.array([True, False, False, False, False]),
        driver_speed=12.0,
        attacker_ids=(1, 2, 3, 4, 5),
        defender_ids=(11, 12, 13, 14, 15),
        meta={"event_id": "d1"},
    )


HOME = [[-27.0, 11.0], [-41.0, 20.0], [-30.0, -12.0], [-40.0, -19.0], [-18.0, 0.0]]


def test_paint_distance():
    d = paint_distance(np.array([[-40.0, 0.0], [-40.0, 11.04], [-20.0, 0.0]]))
    np.testing.assert_allclose(d, [0.0, 3.0, 6.89], atol=0.01)


def test_matchups_fill_missing_by_distance():
    s = _scene(HOME)
    np.testing.assert_array_equal(matchup_index(s, {12: 2}), [0, 1, 2, 3, 4])
    np.testing.assert_array_equal(matchup_index(s, {}), [0, 1, 2, 3, 4])


def test_rules_real_vs_ghost():
    s = _scene(HOME)
    ghost = np.array(HOME)
    ghost[1] = [-36.0, 8.0]  # corner defender helps off the strong-side corner
    ghost[2] = [-37.0, -6.0]  # weak-side wing defender sinks into the paint
    out = check_moment(s, ghost, {}).set_index(["def_id", "rule"])
    assert out.loc[(12, "strong_corner_stay"), "actual"]
    assert not out.loc[(12, "strong_corner_stay"), "ghost"]
    assert not out.loc[(13, "weak_side_help"), "actual"]
    assert out.loc[(13, "weak_side_help"), "ghost"]
    rim = out.xs("rim_protected", level="rule")
    assert len(rim) == 1 and rim["ghost"].iloc[0]
    assert (out.xs("goal_side", level="rule")["actual"]).all()


def test_side_rules_skip_ball_in_the_middle():
    s = _scene(HOME)
    s.attackers[0] = [-20.0, 1.0]
    out = check_moment(s, np.array(HOME), {})
    assert set(out["rule"]) == {"goal_side", "rim_protected"}


def test_context_columns():
    s = _scene(HOME)
    out = check_moment(s, np.array(HOME), {}).set_index(["def_id", "rule"])
    assert out["handler_dist"].nunique() == 1
    assert out.loc[(12, "goal_side"), "man_zone"] == "corner_3"
    assert out.loc[(13, "weak_side_help"), "paint_actual"] > 0


def test_logistic_fit_recovers_coefficients():
    rng = np.random.default_rng(1)
    x = rng.uniform(10, 35, 20000)
    y = rng.random(20000) < 1 / (1 + np.exp(-(5.0 - 0.25 * x)))
    np.testing.assert_allclose(logistic_fit(x, y), [5.0, -0.25], rtol=0.08)


def test_help_fit_threshold_and_weak_side():
    rng = np.random.default_rng(2)
    x = rng.uniform(10, 35, 5000)
    rules = pd.DataFrame(
        {
            "rule": "weak_side_help",
            "handler_dist": x,
            "actual": rng.random(5000) < 1 / (1 + np.exp(-(x - 25.0) * -0.4)),
            "ghost": rng.random(5000) < 1 / (1 + np.exp(-(x - 18.0) * -0.4)),
            "man_zone": np.where(x > 20, "corner_3", "mid_range"),
        }
    )
    w = weak_side(rules)
    assert w["shooter"].sum() == (x > 20).sum()
    grid = np.array([18.0, 25.0])
    a, g = help_fit(w, "actual", grid), help_fit(w, "ghost", grid)
    assert abs(a[0] - 25) < 1 and abs(g[0] - 18) < 1
    assert abs(a[2] - 0.5) < 0.05
