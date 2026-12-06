"""Coaching-rule checks on synthetic scenes."""

import numpy as np

from acb.optimise import Scene
from acb.rules import check_moment, matchup_index, paint_distance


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
